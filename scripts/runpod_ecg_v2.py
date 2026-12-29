"""Train and calibrate frozen ECGFounder heads on PTB-XL and optional external records."""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import wfdb
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from ecg_reliability.calibration.conformal_site import (
    calibrate_for_site,
    predict_with_conformal_site,
)
from ecg_reliability.data.foundation_splits import check_ptbxl, check_splits
from ecg_reliability.governance.license_guard import assert_commercial_clean
from ecg_reliability.models.foundation_ecg import (
    ECGFOUNDER_EMBED_DIM,
    PHYS_DIM,
    PHYS_DIM_V2,
    VoltageFiLMECGFounder,
    VoltageFiLMHead,
    ecgfounder_z_normalize,
    extract_ecg_physics_vector_v2,
)

ENDPOINT_NAMES = ["ABNORMAL", "AFIB_AFL", "LVH", "MI_ISCHEMIA", "CONDUCTION_BLOCK", "URGENT"]


# SNOMED-CT codes used in Georgia 12-lead ECG (PhysioNet Challenge 2021)
SNOMED_NORM = {"426783006"}
SNOMED_AFIB = {"164889003", "164890007"}
SNOMED_LVH = {"164873001"}
SNOMED_MI_ISCH = {"164865005", "164861001", "164867002", "429622005", "59931005", "428750005"}
SNOMED_CD = {"164909002", "59118001", "270492004", "164907000", "445118002", "713427006", "713426002"}


def load_georgia_wfdb(root_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load Georgia 500Hz WFDB records with #Dx SNOMED comments into (N,12,5000) float32 mV + y6."""
    hea_files = sorted(root_dir.rglob("*.hea"))
    sigs, ys = [], []
    for hf in hea_files:
        try:
            rec = wfdb.rdrecord(str(hf.with_suffix("")))
            if rec.p_signal is None or rec.p_signal.shape[1] != 12 or abs(rec.fs - 500.0) > 5.0:
                continue
            dx = set()
            for c in rec.comments:
                if c.startswith("Dx:"):
                    dx.update(x.strip() for x in c[3:].split(",") if x.strip())
            if not dx:
                continue
            arr = rec.p_signal.T.astype(np.float32)
            arr = np.pad(arr, ((0, 0), (0, max(0, 5000 - arr.shape[1]))), mode="edge")[:, :5000]
            if not np.isfinite(arr).all():
                continue
            y = np.zeros(6, dtype=np.uint8)
            y[0] = 0 if dx == SNOMED_NORM else 1
            y[1] = 1 if (dx & SNOMED_AFIB) else 0
            y[2] = 1 if (dx & SNOMED_LVH) else 0
            y[3] = 1 if (dx & SNOMED_MI_ISCH) else 0
            y[4] = 1 if (dx & SNOMED_CD) else 0
            y[5] = 1 if (y[1] or y[3] or y[4]) else 0
            sigs.append(arr)
            ys.append(y)
        except Exception:
            continue
    return (
        (np.stack(sigs, axis=0), np.stack(ys, axis=0))
        if sigs
        else (np.zeros((0, 12, 5000), np.float32), np.zeros((0, 6), np.uint8))
    )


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


def extract_6_endpoints_ptbxl(zip_path: Path) -> np.ndarray:
    """Derive 6 exact clinical endpoints directly from PTB-XL scp_codes."""
    with zipfile.ZipFile(zip_path) as zf:
        root = next(n.split("/")[0] for n in zf.namelist() if n.endswith("ptbxl_database.csv"))
        db = pd.read_csv(io.BytesIO(zf.read(f"{root}/ptbxl_database.csv")))
        scp = pd.read_csv(io.BytesIO(zf.read(f"{root}/scp_statements.csv")), index_col=0)
    diag_scp = scp[scp["diagnostic"] == 1]

    y = np.zeros((len(db), 6), dtype=np.uint8)
    for i, s in enumerate(db["scp_codes"].tolist()):
        codes = ast.literal_eval(s)
        cset = set(codes.keys())
        supers = {str(diag_scp.loc[k, "diagnostic_class"]) for k in cset if k in diag_scp.index}
        is_norm = supers == {"NORM"}
        has_afib = bool(cset & {"AFIB", "AFLT"})
        has_lvh = "LVH" in cset
        has_mi_isch = bool(supers & {"MI", "STTC"})
        has_cd = "CD" in supers
        y[i, 0] = 0 if is_norm else 1
        y[i, 1] = 1 if has_afib else 0
        y[i, 2] = 1 if has_lvh else 0
        y[i, 3] = 1 if has_mi_isch else 0
        y[i, 4] = 1 if has_cd else 0
        y[i, 5] = 1 if (has_mi_isch or has_cd or has_afib) else 0
    return y


def extract_features_v2(
    model: VoltageFiLMECGFounder,
    signals_mv: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
    fs: float = 500.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract (N, 1024) ECGFounder embeddings + (N, 40) Kors-VCG physics vectors."""
    model.eval()
    n = len(signals_mv)
    embs = np.empty((n, ECGFOUNDER_EMBED_DIM), dtype=np.float32)
    phys = np.empty((n, PHYS_DIM_V2), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            raw = signals_mv[start:end]
            phys[start:end] = extract_ecg_physics_vector_v2(raw, fs=fs)
            xz = torch.from_numpy(ecgfounder_z_normalize(raw)).to(device)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                h = model.extract_embedding(xz)
            embs[start:end] = h.float().cpu().numpy()
            if end % 5000 < batch_size or end == n:
                print(f"  extracted {end}/{n}", flush=True)
    return embs, phys


def train_head_v2(
    h_tr: np.ndarray,
    u_tr: np.ndarray,
    y_tr: np.ndarray,
    h_va: np.ndarray,
    u_va: np.ndarray,
    y_va: np.ndarray,
    *,
    mode: str,  # "z_only" | "v1_28" | "v2_40"
    epochs: int = 60,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-2,
    dropout: float = 0.25,
    label_smoothing: float = 0.02,
    seed: int = 42,
) -> tuple[VoltageFiLMHead, dict[str, float]]:
    torch.manual_seed(seed)
    phys_dim = PHYS_DIM if mode == "v1_28" else PHYS_DIM_V2
    head = VoltageFiLMHead(
        embed_dim=h_tr.shape[1],
        phys_dim=phys_dim,
        num_classes=y_tr.shape[1],
        hidden=96,  # Controlled identical capacity across z_only, v1_28, v2_40
        dropout=dropout,
    )
    if mode == "z_only":
        for p in head.phys_norm.parameters():
            p.requires_grad = False
        for p in head.film.parameters():
            p.requires_grad = False

    def slice_u(u: np.ndarray) -> np.ndarray:
        if mode == "v1_28":
            return u[:, :PHYS_DIM]
        if mode == "v2_40":
            return u
        return np.zeros((len(u), PHYS_DIM_V2), dtype=np.float32)

    u_tr_m = slice_u(u_tr)
    u_va_m = slice_u(u_va)

    # Moderate positive weight cap (sqrt ratio, max 4.0) to prevent Brier inflation on rare classes.
    pos_counts = np.maximum(y_tr.sum(axis=0), 1.0)
    neg_counts = np.maximum(len(y_tr) - pos_counts, 1.0)
    pw = np.clip(np.sqrt(neg_counts / pos_counts), 1.0, 4.0)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, dtype=torch.float32))

    # Standardize continuous physics features on train split only (save mean/std inside metadata).
    if mode != "z_only":
        u_mean = u_tr_m.mean(axis=0, keepdims=True)
        u_std = np.maximum(u_tr_m.std(axis=0, keepdims=True), 1e-5)
        u_tr_s = ((u_tr_m - u_mean) / u_std).astype(np.float32)
        u_va_s = ((u_va_m - u_mean) / u_std).astype(np.float32)
    else:
        u_mean = np.zeros((1, phys_dim), dtype=np.float32)
        u_std = np.ones((1, phys_dim), dtype=np.float32)
        u_tr_s, u_va_s = u_tr_m, u_va_m

    opt = torch.optim.AdamW(
        [p for p in head.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    y_smooth = y_tr.astype(np.float32) * (1.0 - label_smoothing) + 0.5 * label_smoothing
    ds = TensorDataset(torch.from_numpy(h_tr), torch.from_numpy(u_tr_s), torch.from_numpy(y_smooth))
    loader = DataLoader(ds, batch_size=256, shuffle=True)

    best_score = -1.0
    best_state = None
    h_va_t = torch.from_numpy(h_va)
    u_va_t = torch.from_numpy(u_va_s)

    for _ in range(epochs):
        head.train()
        for hb, ub, yb in loader:
            logits, _ = head(hb, ub)
            loss = criterion(logits, yb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            opt.step()
        sched.step()

        head.eval()
        with torch.no_grad():
            vl, _ = head(h_va_t, u_va_t)
            vp = torch.sigmoid(vl).numpy()
            aps = [
                average_precision_score(y_va[:, i], vp[:, i])
                for i in range(y_va.shape[1])
                if y_va[:, i].sum() > 0 and y_va[:, i].sum() < len(y_va)
            ]
            macro_ap = float(np.mean(aps)) if aps else -1.0
            if macro_ap > best_score:
                best_score = macro_ap
                best_state = {k: v.clone() for k, v in head.state_dict().items()}

    if best_state is not None:
        head.load_state_dict(best_state)
    head.eval()
    return head, {
        "best_val_macro_ap": best_score,
        "u_mean": u_mean.squeeze(0).tolist(),
        "u_std": u_std.squeeze(0).tolist(),
    }


def eval_head_mode(
    head: VoltageFiLMHead,
    h: np.ndarray,
    u: np.ndarray,
    meta: dict,
    mode: str,
) -> np.ndarray:
    if mode == "v1_28":
        um = u[:, :PHYS_DIM]
    elif mode == "v2_40":
        um = u
    else:
        um = np.zeros((len(u), PHYS_DIM_V2), dtype=np.float32)
    if mode != "z_only":
        mean = np.asarray(meta["u_mean"], dtype=np.float32)
        std = np.asarray(meta["u_std"], dtype=np.float32)
        um = (um - mean) / std
    with torch.no_grad():
        logits, _ = head(torch.from_numpy(h), torch.from_numpy(um))
        return logits.numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--ptbxl-zip", type=Path, default=None)
    parser.add_argument("--georgia-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    assert_commercial_clean(["ptb-xl", "ningbo", "sph", "georgia", "ecgfounder"], commercial=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    started = time.monotonic()

    assert device.type == "cuda" or args.device == "cpu", f"Unexpected device {device}"
    print(f"Using device: {device}", flush=True)

    # Load PTB-XL 500Hz
    ptb = np.load(args.data_dir / "ptbxl_500hz.npz", allow_pickle=False)
    sig = ptb["signals"]
    signals_mv = sig.astype(np.float32) * (0.001 if sig.dtype == np.int16 else 1.0)
    fold = ptb["fold"]
    site = ptb["site"]
    patient = ptb["patient_id"]

    if "y6" in ptb.files:
        y6 = ptb["y6"]
    elif args.ptbxl_zip is not None and args.ptbxl_zip.exists():
        check_ptbxl(ptb, args.ptbxl_zip)
        y6 = extract_6_endpoints_ptbxl(args.ptbxl_zip)
    else:
        raise ValueError("Provide either y6 inside ptbxl_500hz.npz or --ptbxl-zip")

    held_sites = np.isin(patient, patient[np.isin(site, [1, 2])])
    tr_ix = np.flatnonzero(~held_sites & np.isin(fold, [1, 2, 3, 4, 5, 6]))
    va_ix = np.flatnonzero(~held_sites & (fold == 7))
    cal_ix = np.flatnonzero(~held_sites & (fold == 9))
    f8_ix = np.flatnonzero(fold == 8)
    f10_ix = np.flatnonzero(fold == 10)
    s1_ix = np.flatnonzero(site == 1)
    s2_ix = np.flatnonzero(site == 2)
    check_splits(patient, tr_ix, va_ix, f10_ix, s1_ix, s2_ix)

    src_pats = set(patient[np.concatenate([tr_ix, va_ix, cal_ix])])
    assert not (src_pats & set(patient[s1_ix]))
    assert not (src_pats & set(patient[s2_ix]))
    assert not (src_pats & set(patient[f10_ix]))

    model = VoltageFiLMECGFounder(num_classes=6, checkpoint_path=args.checkpoint, commercial=True).to(device)
    print("Extracting PTB-XL 500Hz ECGFounder embeddings + 40-dim Kors-VCG physics...", flush=True)
    h_ptb, u_ptb = extract_features_v2(model, signals_mv, device=device, batch_size=64, fs=500.0)

    # Optional Ningbo 500Hz multi-center train augmentation (CC BY 4.0)
    h_tr, u_tr, y_tr = h_ptb[tr_ix], u_ptb[tr_ix], y6[tr_ix]
    ningbo_path = args.data_dir / "ningbo_500hz.npz"
    ningbo_n = 0
    if ningbo_path.exists():
        nb = np.load(ningbo_path, allow_pickle=False)
        nsig = nb["signals"]
        nmv = nsig.astype(np.float32) * (0.001 if nsig.dtype == np.int16 else 1.0)
        ny6 = nb["y6"]
        print(f"Extracting Ningbo 500Hz ({len(nmv)} records)...", flush=True)
        h_nb, u_nb = extract_features_v2(model, nmv, device=device, batch_size=64, fs=500.0)
        h_tr = np.concatenate([h_tr, h_nb], axis=0)
        u_tr = np.concatenate([u_tr, u_nb], axis=0)
        y_tr = np.concatenate([y_tr, ny6], axis=0)
        ningbo_n = int(len(nmv))

    # Train 3-way ablation: z_only vs v1_28 vs v2_40 (Kors-VCG + Wilson VG + Median-Beat)
    heads = {}
    metas = {}
    for mode in ("z_only", "v1_28", "v2_40"):
        print(f"Training mode={mode} on {len(h_tr)} records...", flush=True)
        hd, mt = train_head_v2(
            h_tr,
            u_tr,
            y_tr,
            h_ptb[va_ix],
            u_ptb[va_ix],
            y6[va_ix],
            mode=mode,
            seed=args.seed,
        )
        heads[mode] = hd
        metas[mode] = mt
        print(f"  {mode}: val_macro_ap={mt['best_val_macro_ap']:.4f}", flush=True)

    # Store the fitted head and calibration parameters.
    head_path = args.output_dir / "ecg_v2_voltage_film_head.pt"
    torch.save(
        {
            "state_dict": heads["v2_40"].state_dict(),
            "endpoints": ENDPOINT_NAMES,
            "embed_dim": ECGFOUNDER_EMBED_DIM,
            "phys_dim": PHYS_DIM_V2,
            "hidden": 96,
            "dropout": 0.25,
            "u_mean": metas["v2_40"]["u_mean"],
            "u_std": metas["v2_40"]["u_std"],
            "ningbo_train_n": ningbo_n,
        },
        head_path,
    )

    report: dict[str, object] = {
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "head_sha256": sha256_file(head_path),
        "endpoints": ENDPOINT_NAMES,
        "train_n": int(len(h_tr)),
        "ningbo_train_n": ningbo_n,
        "val_macro_ap": {m: metas[m]["best_val_macro_ap"] for m in ("z_only", "v1_28", "v2_40")},
        "ptbxl": {},
        "conformal_site_eval": {},
        "external": {},
    }

    cohorts = {"fold8": f8_ix, "fold10": f10_ix, "site1": s1_ix, "site2": s2_ix}
    for cname, cix in cohorts.items():
        c_res = {}
        for mode in ("z_only", "v1_28", "v2_40"):
            lg = eval_head_mode(heads[mode], h_ptb[cix], u_ptb[cix], metas[mode], mode)
            pr = 1.0 / (1.0 + np.exp(-lg))
            c_res[mode] = {ep: compute_binary_metrics(y6[cix, i], pr[:, i]) for i, ep in enumerate(ENDPOINT_NAMES)}
        report["ptbxl"][cname] = c_res

    # Fit source conformal lock on PTB-XL fold 9 (ABNORMAL index 0, URGENT index 5)
    cal_lg = eval_head_mode(heads["v2_40"], h_ptb[cal_ix], u_ptb[cal_ix], metas["v2_40"], "v2_40")
    src_lock_abn = calibrate_for_site(
        cal_lg[:, 0], y6[cal_ix, 0], alpha_fnr=0.02, min_positives_for_crc=150, g_values=u_ptb[cal_ix, 0]
    )
    src_lock_urg = calibrate_for_site(
        cal_lg[:, 5], y6[cal_ix, 5], alpha_fnr=0.02, min_positives_for_crc=150, g_values=u_ptb[cal_ix, 0]
    )

    locks_json = {"abnormal_source": src_lock_abn.to_dict(), "urgent_source": src_lock_urg.to_dict()}
    for cname, cix in (("site1", s1_ix), ("site2", s2_ix), ("fold10", f10_ix)):
        lg = eval_head_mode(heads["v2_40"], h_ptb[cix], u_ptb[cix], metas["v2_40"], "v2_40")
        if len(cix) > 300:
            # Site calibration on first 250 records using hierarchical backoff to source lock
            lock_s = calibrate_for_site(
                lg[:250, 0],
                y6[cix[:250], 0],
                alpha_fnr=0.02,
                min_positives_for_crc=150,
                source_fallback_cutoff=src_lock_abn.global_cutoff,
                urgent_quantile_neg=0.90,
                g_values=u_ptb[cix[:250], 0],
            )
            pred = predict_with_conformal_site(lg[250:, 0], lock_s)
            yt = y6[cix[250:], 0] == 1
            yu = y6[cix[250:], 5] == 1
            routes = pred["routes"]
            report["conformal_site_eval"][cname] = {
                "eval_n": int(len(yt)),
                "backoff_used": lock_s.backoff_used,
                "fnr_ucb95": lock_s.fnr_upper_bound_95,
                "abnormal_sensitivity": float(np.mean(routes[yt] != "SAFE_NORMAL")),
                "urgent_sensitivity": float(np.mean(routes[yu] != "SAFE_NORMAL")),
                "safe_normal_clearance": float(np.mean(routes[~yt] == "SAFE_NORMAL")),
                "urgent_rate": float(np.mean(routes == "URGENT")),
                "review_rate": float(np.mean(routes == "REVIEW_REQUIRED")),
            }
            locks_json[f"{cname}_abnormal"] = lock_s.to_dict()

    (args.output_dir / "ecg_v2_conformal_locks.json").write_text(json.dumps(locks_json, indent=2) + "\n")

    # External Georgia 500Hz WFDB directory (USA, CC BY 4.0)
    if args.georgia_dir is not None and args.georgia_dir.exists():
        gsig, gy = load_georgia_wfdb(args.georgia_dir)
        if len(gsig) > 0:
            print(f"Evaluating external Georgia 500Hz ({len(gsig)} records)...", flush=True)
            h_g, u_g = extract_features_v2(model, gsig, device=device, batch_size=64, fs=500.0)
            g_res = {"n": int(len(gsig))}
            for mode in ("z_only", "v1_28", "v2_40"):
                lg = eval_head_mode(heads[mode], h_g, u_g, metas[mode], mode)
                pr = 1.0 / (1.0 + np.exp(-lg))
                g_res[mode] = {ep: compute_binary_metrics(gy[:, i], pr[:, i]) for i, ep in enumerate(ENDPOINT_NAMES)}
            report["external"]["georgia_500hz_wfdb"] = g_res

    # External panels: Georgia 500Hz & SPH 500Hz (if npz staged)
    for ext_name in ("georgia_500hz.npz", "sph_500hz.npz"):
        epath = args.data_dir / ext_name
        if not epath.exists():
            continue
        ed = np.load(epath, allow_pickle=False)
        esig = ed["signals"]
        emv = esig.astype(np.float32) * (0.001 if esig.dtype == np.int16 else 1.0)
        ey = ed["y"]
        print(f"Evaluating external {ext_name} ({len(emv)} records)...", flush=True)
        h_ext, u_ext = extract_features_v2(model, emv, device=device, batch_size=64, fs=500.0)
        ext_res = {"n": int(len(emv))}
        for mode in ("z_only", "v1_28", "v2_40"):
            lg = eval_head_mode(heads[mode], h_ext, u_ext, metas[mode], mode)
            pr = 1.0 / (1.0 + np.exp(-lg))
            ext_res[mode] = {
                "lvh": compute_binary_metrics(ey[:, 2], pr[:, 2]),
                "abnormal": compute_binary_metrics(ey[:, 0], pr[:, 0])
                if ey[:, 0].sum() > 0 and ey[:, 0].sum() < len(ey)
                else None,
            }
        report["external"][ext_name] = ext_res

    report["elapsed_seconds"] = time.monotonic() - started
    (args.output_dir / "phase1_ecg_v2_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Sprint 2 ECG v2 complete.", flush=True)


if __name__ == "__main__":
    main()
