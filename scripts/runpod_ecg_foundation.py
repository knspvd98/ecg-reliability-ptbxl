"""Fit a voltage-conditioned ECGFounder head for three PTB-XL endpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from ecg_reliability.calibration.conformal_site import calibrate_for_site, predict_with_conformal_site
from ecg_reliability.governance.license_guard import assert_commercial_clean
from ecg_reliability.models.foundation_ecg import (
    ECGFOUNDER_EMBED_DIM,
    PHYS_DIM,
    VoltageFiLMECGFounder,
    VoltageFiLMHead,
    ecgfounder_z_normalize,
    extract_ecg_physics_vector,
)

# 3 clinical endpoints: ABNORMAL (1 - NORM), URGENT (MI | STTC | CD), HYP (voltage-sensitive)
ENDPOINT_NAMES = ["ABNORMAL", "URGENT", "HYP"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_binary_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    y = np.asarray(y_true, dtype=bool)
    p = np.asarray(probs, dtype=np.float64)
    if y.sum() == 0 or y.sum() == len(y):
        return {
            "n": int(len(y)),
            "positives": int(y.sum()),
            "auroc": float("nan"),
            "ap": float("nan"),
            "brier": float("nan"),
        }
    return {
        "n": int(len(y)),
        "positives": int(y.sum()),
        "auroc": float(roc_auc_score(y, p)),
        "ap": float(average_precision_score(y, p)),
        "brier": float(np.mean((p - y.astype(np.float64)) ** 2)),
    }


def extract_features_batched(
    model: VoltageFiLMECGFounder,
    signals_mv: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract (N, 1024) ECGFounder embeddings + (N, 28) mV physics vectors in fp16."""
    model.eval()
    n = len(signals_mv)
    embs = np.empty((n, ECGFOUNDER_EMBED_DIM), dtype=np.float32)
    phys = np.empty((n, PHYS_DIM), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            raw = signals_mv[start:end]
            phys[start:end] = extract_ecg_physics_vector(raw)
            xz = torch.from_numpy(ecgfounder_z_normalize(raw)).to(device)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                h = model.extract_embedding(xz)
            embs[start:end] = h.float().cpu().numpy()
    return embs, phys


def train_head_on_cached(
    h_tr: np.ndarray,
    u_tr: np.ndarray,
    y_tr: np.ndarray,
    h_va: np.ndarray,
    u_va: np.ndarray,
    y_va: np.ndarray,
    *,
    use_physics: bool,
    epochs: int = 40,
    lr: float = 2e-3,
    seed: int = 42,
) -> tuple[VoltageFiLMHead, dict[str, float]]:
    torch.manual_seed(seed)
    head = VoltageFiLMHead(embed_dim=h_tr.shape[1], phys_dim=u_tr.shape[1], num_classes=y_tr.shape[1])
    if not use_physics:
        for p in head.phys_norm.parameters():
            p.requires_grad = False
        for p in head.film.parameters():
            p.requires_grad = False

    pos_counts = np.maximum(y_tr.sum(axis=0), 1.0)
    neg_counts = np.maximum(len(y_tr) - pos_counts, 1.0)
    pos_weight = torch.tensor(neg_counts / pos_counts, dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW([p for p in head.parameters() if p.requires_grad], lr=lr, weight_decay=1e-3)

    ds = TensorDataset(torch.from_numpy(h_tr), torch.from_numpy(u_tr), torch.from_numpy(y_tr.astype(np.float32)))
    loader = DataLoader(ds, batch_size=256, shuffle=True)

    best_ap = -1.0
    best_state = None
    h_va_t = torch.from_numpy(h_va)
    u_va_t = torch.from_numpy(u_va if use_physics else np.zeros_like(u_va))

    for _ in range(epochs):
        head.train()
        for hb, ub, yb in loader:
            if not use_physics:
                ub = torch.zeros_like(ub)
            logits, _ = head(hb, ub)
            loss = criterion(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            val_logits, _ = head(h_va_t, u_va_t)
            val_probs = torch.sigmoid(val_logits).numpy()
            macro_ap = float(
                np.mean([average_precision_score(y_va[:, i], val_probs[:, i]) for i in range(y_va.shape[1])])
            )
            if macro_ap > best_ap:
                best_ap = macro_ap
                best_state = {k: v.clone() for k, v in head.state_dict().items()}

    if best_state is not None:
        head.load_state_dict(best_state)
    head.eval()
    return head, {"best_val_macro_ap": best_ap}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--finetune-epochs", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    assert_commercial_clean(["ptb-xl", "ningbo", "sph", "georgia", "ecgfounder"], commercial=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    started = time.monotonic()

    # Expect pre-prepared memmap/npz bundles in data-dir:
    # ptbxl_500hz.npz: signals (N, 12, 5000) float32/int16, fold (N,), site (N,), patient_id (N,), y (N, 3)
    # optional sph_500hz.npz, georgia_500hz.npz
    ptb = np.load(args.data_dir / "ptbxl_500hz.npz", allow_pickle=False)
    sig = ptb["signals"]
    scale_mv = 0.001 if sig.dtype == np.int16 else 1.0
    signals_mv = sig.astype(np.float32) * scale_mv
    fold = ptb["fold"]
    site = ptb["site"]
    patient = ptb["patient_id"]
    y = ptb["y"]

    held_sites = np.isin(patient, patient[np.isin(site, [1, 2])])
    tr_ix = np.flatnonzero(~held_sites & np.isin(fold, [1, 2, 3, 4, 5, 6]))
    va_ix = np.flatnonzero(~held_sites & (fold == 7))
    cal_ix = np.flatnonzero(~held_sites & (fold == 9))
    f8_ix = np.flatnonzero(fold == 8)
    f10_ix = np.flatnonzero(fold == 10)
    s1_ix = np.flatnonzero(site == 1)
    s2_ix = np.flatnonzero(site == 2)

    # Disjointness check between train/val/cal and held-out sets
    src_pats = set(patient[np.concatenate([tr_ix, va_ix, cal_ix])])
    assert not (src_pats & set(patient[s1_ix]))
    assert not (src_pats & set(patient[s2_ix]))
    assert not (src_pats & set(patient[f10_ix]))

    model = VoltageFiLMECGFounder(num_classes=3, checkpoint_path=args.checkpoint, commercial=True).to(device)
    print(f"Loaded ECGFounder on {device}. Extracting Stage 1A embeddings...", flush=True)
    h_all, u_all = extract_features_batched(model, signals_mv, device=device, batch_size=64)

    # Stage 1A: Compare z-only ECGFounder vs Voltage-FiLM ECGFounder on cached embeddings
    head_z, meta_z = train_head_on_cached(
        h_all[tr_ix],
        u_all[tr_ix],
        y[tr_ix],
        h_all[va_ix],
        u_all[va_ix],
        y[va_ix],
        use_physics=False,
        seed=args.seed,
    )
    head_vf, meta_vf = train_head_on_cached(
        h_all[tr_ix],
        u_all[tr_ix],
        y[tr_ix],
        h_all[va_ix],
        u_all[va_ix],
        y[va_ix],
        use_physics=True,
        seed=args.seed,
    )

    def eval_head(head_obj: VoltageFiLMHead, idx: np.ndarray, use_phys: bool) -> np.ndarray:
        with torch.no_grad():
            u_in = torch.from_numpy(u_all[idx] if use_phys else np.zeros_like(u_all[idx]))
            logits, _ = head_obj(torch.from_numpy(h_all[idx]), u_in)
            return logits.numpy()

    report: dict[str, object] = {
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "stage1a_meta": {"z_only": meta_z, "voltage_film": meta_vf},
        "stage1a_ptbxl": {},
        "stage1b_ptbxl": {},
        "external": {},
    }

    cohorts = {"fold8": f8_ix, "fold10": f10_ix, "site1": s1_ix, "site2": s2_ix}
    for cname, cix in cohorts.items():
        lz = eval_head(head_z, cix, False)
        lvf = eval_head(head_vf, cix, True)
        report["stage1a_ptbxl"][cname] = {
            ep: {
                "z_only": compute_binary_metrics(y[cix, i], 1.0 / (1.0 + np.exp(-lz[:, i]))),
                "voltage_film": compute_binary_metrics(y[cix, i], 1.0 / (1.0 + np.exp(-lvf[:, i]))),
            }
            for i, ep in enumerate(ENDPOINT_NAMES)
        }

    # Stage 1B: Fine-tune top 2 stages + Voltage-FiLM head with differential LR
    torch.manual_seed(args.seed)
    model.head.load_state_dict(head_vf.state_dict())
    model.set_trainable_stages(n_top_stages=2)
    pos_counts = np.maximum(y[tr_ix].sum(axis=0), 1.0)
    neg_counts = np.maximum(len(tr_ix) - pos_counts, 1.0)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(neg_counts / pos_counts, dtype=torch.float32, device=device)
    )

    backbone_params = [p for n, p in model.backbone.named_parameters() if p.requires_grad]
    head_params = list(model.head.parameters())
    opt = torch.optim.AdamW(
        [{"params": backbone_params, "lr": 1e-4}, {"params": head_params, "lr": 5e-4}],
        weight_decay=1e-3,
    )

    tr_ds = TensorDataset(
        torch.from_numpy(ecgfounder_z_normalize(signals_mv[tr_ix])),
        torch.from_numpy(u_all[tr_ix]),
        torch.from_numpy(y[tr_ix].astype(np.float32)),
    )
    tr_loader = DataLoader(tr_ds, batch_size=32, shuffle=True)

    best_va_ap = -1.0
    best_path = args.output_dir / "ecgfounder_voltage_film_best.pt"

    def predict_full(idx: np.ndarray) -> np.ndarray:
        model.eval()
        out_logits = []
        with torch.inference_mode():
            for s in range(0, len(idx), 64):
                b = idx[s : s + 64]
                xz = torch.from_numpy(ecgfounder_z_normalize(signals_mv[b])).to(device)
                up = torch.from_numpy(u_all[b]).to(device)
                with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                    out = model(xz, up)["logits"]
                out_logits.append(out.float().cpu().numpy())
        return np.concatenate(out_logits, axis=0)

    for epoch in range(1, args.finetune_epochs + 1):
        model.train()
        for xb, ub, yb in tr_loader:
            xb, ub, yb = xb.to(device), ub.to(device), yb.to(device)
            opt.zero_grad()
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(xb, ub)["logits"]
                loss = criterion(logits, yb)
            loss.backward()
            opt.step()
        va_logits = predict_full(va_ix)
        va_probs = 1.0 / (1.0 + np.exp(-va_logits))
        va_ap = float(np.mean([average_precision_score(y[va_ix, i], va_probs[:, i]) for i in range(3)]))
        print(f"Stage 1B epoch {epoch}: val_macro_ap={va_ap:.4f}", flush=True)
        if va_ap > best_va_ap:
            best_va_ap = va_ap
            torch.save(model.state_dict(), best_path)

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    predict_full(cal_ix)
    for cname, cix in cohorts.items():
        cl = predict_full(cix)
        cp = 1.0 / (1.0 + np.exp(-cl))
        res_c = {ep: compute_binary_metrics(y[cix, i], cp[:, i]) for i, ep in enumerate(ENDPOINT_NAMES)}
        # Site-calibration simulation on N=150 (first 150 records) vs remaining records for site1/site2
        if cname in ("site1", "site2") and len(cix) > 300:
            cal_sub, eval_sub = cix[:150], cix[150:]
            lock_abn = calibrate_for_site(cl[:150, 0], y[cal_sub, 0], alpha_fnr=0.02)
            pred_abn = predict_with_conformal_site(cl[150:, 0], lock_abn)
            res_c["site_calibration_n150_abnormal"] = {
                "eval_n": int(len(eval_sub)),
                "fnr": float(np.mean(~pred_abn["positive_decisions"][y[eval_sub, 0] == 1])),
                "specificity": float(np.mean(~pred_abn["positive_decisions"][y[eval_sub, 0] == 0])),
            }
        report["stage1b_ptbxl"][cname] = res_c

    # External panels (SPH / Georgia) if staged
    for ext_name in ("sph_500hz.npz", "georgia_500hz.npz"):
        epath = args.data_dir / ext_name
        if epath.exists():
            ed = np.load(epath, allow_pickle=False)
            esig = ed["signals"]
            emv = esig.astype(np.float32) * (0.001 if esig.dtype == np.int16 else 1.0)
            ey = ed["y"]
            # Predict with best Stage 1B model
            el_list = []
            model.eval()
            with torch.inference_mode():
                for s in range(0, len(emv), 64):
                    raw = emv[s : s + 64]
                    xz = torch.from_numpy(ecgfounder_z_normalize(raw)).to(device)
                    up = torch.from_numpy(extract_ecg_physics_vector(raw)).to(device)
                    with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                        el_list.append(model(xz, up)["logits"].float().cpu().numpy())
            el = np.concatenate(el_list, axis=0)
            ep = 1.0 / (1.0 + np.exp(-el))
            # Column 0 = ABNORMAL (if available), Column 2 = HYP/LVH
            report["external"][ext_name] = {
                "n": int(len(emv)),
                "hyp_lvh": compute_binary_metrics(ey[:, 2], ep[:, 2]),
                "abnormal": compute_binary_metrics(ey[:, 0], ep[:, 0])
                if ey.shape[1] >= 1 and ey[:, 0].sum() > 0
                else None,
            }

    report["elapsed_seconds"] = time.monotonic() - started
    report["best_checkpoint_sha256"] = sha256_file(best_path)
    (args.output_dir / "phase1_ecg_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Phase 1 ECG complete.", flush=True)


if __name__ == "__main__":
    main()
