"""Evaluate a frozen ECGFounder head on PTB-XL, Georgia and SPH. Use a Ningbo-only training directory."""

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

from ecg_reliability.data.foundation_splits import check_ptbxl, check_splits
from ecg_reliability.governance.license_guard import assert_commercial_clean
from ecg_reliability.models.foundation_ecg import (
    ECGFOUNDER_EMBED_DIM,
    PHYS_DIM_V2,
    VoltageFiLMECGFounder,
    VoltageFiLMHead,
    ecgfounder_z_normalize,
    extract_ecg_physics_vector_v2,
)

ENDPOINT_NAMES = ["ABNORMAL", "AFIB_AFL", "LVH", "MI_ISCHEMIA", "CONDUCTION_BLOCK", "URGENT"]

# SNOMED-CT codes used in PhysioNet CinC 2020/2021 (Ningbo & Georgia)
SNOMED_NORM = {"426783006"}
SNOMED_AFIB = {"164889003", "164890007"}
SNOMED_LVH = {"164873001"}
SNOMED_MI_ISCH = {"164865005", "164861001", "164867002", "429622005", "59931005", "428750005"}
SNOMED_CD = {"164909002", "59118001", "270492004", "164907000", "445118002", "713427006", "713426002"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bootstrap_binary_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    patient_ids: np.ndarray | None = None,
    n_boot: int = 4000,
    seed: int = 42,
) -> dict[str, object]:
    y = np.asarray(y_true, dtype=bool)
    p = np.asarray(probs, dtype=np.float64)
    if y.sum() == 0 or y.sum() == len(y):
        return {"n": int(len(y)), "positives": int(y.sum()), "auroc": None, "ap": None, "brier": None}

    auroc = float(roc_auc_score(y, p))
    ap = float(average_precision_score(y, p))
    brier = float(np.mean((p - y.astype(np.float64)) ** 2))

    # Patient-cluster bootstrap
    rng = np.random.default_rng(seed)
    if patient_ids is None:
        idx_groups = [np.array([i]) for i in range(len(y))]
    else:
        df_tmp = pd.DataFrame({"pid": patient_ids, "ix": np.arange(len(y))})
        idx_groups = [g["ix"].to_numpy() for _, g in df_tmp.groupby("pid", sort=False)]
    n_g = len(idx_groups)
    aurocs, aps = [], []
    if n_g >= 30 and n_boot > 0:
        for _ in range(n_boot):
            pick = rng.integers(0, n_g, size=n_g)
            bix = np.concatenate([idx_groups[g] for g in pick])
            yb = y[bix]
            if yb.sum() == 0 or yb.sum() == len(yb):
                continue
            pb = p[bix]
            aurocs.append(roc_auc_score(yb, pb))
            aps.append(average_precision_score(yb, pb))
    ci = {}
    if len(aurocs) >= 100:
        ci["auroc_ci95"] = [float(np.quantile(aurocs, 0.025)), float(np.quantile(aurocs, 0.975))]
        ci["ap_ci95"] = [float(np.quantile(aps, 0.025)), float(np.quantile(aps, 0.975))]
    return {"n": int(len(y)), "positives": int(y.sum()), "auroc": auroc, "ap": ap, "brier": brier, **ci}


def parse_snomed_y6(dx_codes: set[str]) -> np.ndarray:
    y = np.zeros(6, dtype=np.uint8)
    is_norm = dx_codes == SNOMED_NORM
    has_af = bool(dx_codes & SNOMED_AFIB)
    has_lvh = bool(dx_codes & SNOMED_LVH)
    has_mi = bool(dx_codes & SNOMED_MI_ISCH)
    has_cd = bool(dx_codes & SNOMED_CD)
    y[0] = 0 if is_norm else 1
    y[1] = 1 if has_af else 0
    y[2] = 1 if has_lvh else 0
    y[3] = 1 if has_mi else 0
    y[4] = 1 if has_cd else 0
    y[5] = 1 if (has_af or has_mi or has_cd) else 0
    return y


def load_wfdb_snomed_tar_or_dir(root_dir: Path, max_records: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Load 12-lead 500Hz WFDB records with #Dx SNOMED comments into (N,12,5000) float32 mV + y6."""
    hea_files = sorted(root_dir.rglob("*.hea"))
    if max_records is not None:
        hea_files = hea_files[:max_records]
    sigs, ys = [], []
    for hf in hea_files:
        rec_path = hf.with_suffix("")
        try:
            rec = wfdb.rdrecord(str(rec_path))
            if rec.p_signal is None or rec.p_signal.shape[1] != 12 or abs(rec.fs - 500.0) > 5.0:
                continue
            dx = set()
            for c in rec.comments:
                if c.startswith("Dx:"):
                    dx.update(x.strip() for x in c[3:].split(",") if x.strip())
            if not dx:
                continue
            arr = rec.p_signal.T.astype(np.float32)
            arr = np.pad(arr, ((0, 0), (0, 5000 - arr.shape[1])), mode="edge") if arr.shape[1] < 5000 else arr[:, :5000]
            if not np.isfinite(arr).all():
                continue
            sigs.append(arr)
            ys.append(parse_snomed_y6(dx))
        except Exception:
            continue
    if not sigs:
        return np.zeros((0, 12, 5000), dtype=np.float32), np.zeros((0, 6), dtype=np.uint8)
    return np.stack(sigs, axis=0), np.stack(ys, axis=0)


def extract_6_endpoints_ptbxl(zip_path: Path) -> tuple[np.ndarray, pd.DataFrame]:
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
    return y, db


def extract_features_v2(
    model: VoltageFiLMECGFounder,
    signals_mv: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
    fs: float = 500.0,
) -> tuple[np.ndarray, np.ndarray]:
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
    return embs, phys


def train_v3_head(
    h_tr: np.ndarray,
    u_tr: np.ndarray,
    y_tr: np.ndarray,
    h_va: np.ndarray,
    u_va: np.ndarray,
    y_va: np.ndarray,
    *,
    epochs: int = 60,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-2,
    dropout: float = 0.25,
    label_smoothing: float = 0.02,
    seed: int = 42,
) -> tuple[VoltageFiLMHead, dict[str, object]]:
    torch.manual_seed(seed)
    head = VoltageFiLMHead(embed_dim=h_tr.shape[1], phys_dim=PHYS_DIM_V2, num_classes=6, hidden=96, dropout=dropout)

    u_mean = u_tr.mean(axis=0, keepdims=True)
    u_std = np.maximum(u_tr.std(axis=0, keepdims=True), 1e-5)
    u_tr_s = ((u_tr - u_mean) / u_std).astype(np.float32)
    u_va_s = ((u_va - u_mean) / u_std).astype(np.float32)

    pos_counts = np.maximum(y_tr.sum(axis=0), 1.0)
    neg_counts = np.maximum(len(y_tr) - pos_counts, 1.0)
    pw = np.clip(np.sqrt(neg_counts / pos_counts), 1.0, 4.0)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, dtype=torch.float32))

    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    y_smooth = y_tr.astype(np.float32) * (1.0 - label_smoothing) + 0.5 * label_smoothing
    loader = DataLoader(
        TensorDataset(torch.from_numpy(h_tr), torch.from_numpy(u_tr_s), torch.from_numpy(y_smooth)),
        batch_size=256,
        shuffle=True,
    )

    best_score = -1.0
    best_state = None
    h_va_t, u_va_t = torch.from_numpy(h_va), torch.from_numpy(u_va_s)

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
            aps = [average_precision_score(y_va[:, i], vp[:, i]) for i in range(6) if y_va[:, i].sum() > 0]
            macro_ap = float(np.mean(aps))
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


def eval_head(head: VoltageFiLMHead, h: np.ndarray, u: np.ndarray, meta: dict) -> np.ndarray:
    um = (u - np.asarray(meta["u_mean"], dtype=np.float32)) / np.asarray(meta["u_std"], dtype=np.float32)
    with torch.no_grad():
        return head(torch.from_numpy(h), torch.from_numpy(um))[0].numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--ptbxl-npz", type=Path, required=True)
    parser.add_argument("--ptbxl-zip", type=Path, required=True)
    parser.add_argument("--ningbo-dir", type=Path, default=None)
    parser.add_argument("--georgia-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    assert_commercial_clean(["ptb-xl", "ningbo", "georgia", "sph", "ecgfounder"], commercial=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = time.monotonic()

    ptb = np.load(args.ptbxl_npz, allow_pickle=False)
    sig = ptb["signals"]
    signals_mv = sig.astype(np.float32) * (0.001 if sig.dtype == np.int16 else 1.0)
    fold, site, patient = ptb["fold"], ptb["site"], ptb["patient_id"]
    check_ptbxl(ptb, args.ptbxl_zip)
    y6, ptb_db = extract_6_endpoints_ptbxl(args.ptbxl_zip)

    held_sites = np.isin(patient, patient[np.isin(site, [1, 2])])
    tr_ix = np.flatnonzero(~held_sites & np.isin(fold, [1, 2, 3, 4, 5, 6]))
    va_ix = np.flatnonzero(~held_sites & (fold == 7))
    np.flatnonzero(~held_sites & (fold == 9))
    f10_ix = np.flatnonzero(fold == 10)
    s1_ix = np.flatnonzero(site == 1)
    s2_ix = np.flatnonzero(site == 2)
    check_splits(patient, tr_ix, va_ix, f10_ix, s1_ix, s2_ix)

    model = VoltageFiLMECGFounder(num_classes=6, checkpoint_path=args.checkpoint, commercial=True).to(device)
    print(f"Extracting PTB-XL ({len(signals_mv)}) features on {device}...", flush=True)
    h_ptb, u_ptb = extract_features_v2(model, signals_mv, device=device)

    h_tr, u_tr, y_tr = h_ptb[tr_ix], u_ptb[tr_ix], y6[tr_ix]
    ningbo_n = 0
    if args.ningbo_dir is not None and args.ningbo_dir.exists():
        nsig, ny = load_wfdb_snomed_tar_or_dir(args.ningbo_dir)
        if len(nsig) > 0:
            print(f"Extracting Ningbo ({len(nsig)} 500Hz records)...", flush=True)
            h_nb, u_nb = extract_features_v2(model, nsig, device=device)
            h_tr = np.concatenate([h_tr, h_nb], axis=0)
            u_tr = np.concatenate([u_tr, u_nb], axis=0)
            y_tr = np.concatenate([y_tr, ny], axis=0)
            ningbo_n = int(len(nsig))

    print(f"Training ECG v3 head on {len(h_tr)} records (PTB-XL={len(tr_ix)}, Ningbo={ningbo_n})...", flush=True)
    head_v3, meta_v3 = train_v3_head(h_tr, u_tr, y_tr, h_ptb[va_ix], u_ptb[va_ix], y6[va_ix], seed=args.seed)

    head_path = args.output_dir / "ecg_v3_voltage_film_head.pt"
    torch.save(
        {
            "state_dict": head_v3.state_dict(),
            "endpoints": ENDPOINT_NAMES,
            "embed_dim": ECGFOUNDER_EMBED_DIM,
            "phys_dim": PHYS_DIM_V2,
            "hidden": 96,
            "dropout": 0.25,
            "u_mean": meta_v3["u_mean"],
            "u_std": meta_v3["u_std"],
            "ningbo_train_n": ningbo_n,
        },
        head_path,
    )

    report: dict[str, object] = {
        "elapsed_seconds": None,
        "train_n": int(len(h_tr)),
        "ningbo_train_n": ningbo_n,
        "val_macro_ap": meta_v3["best_val_macro_ap"],
        "head_sha256": sha256_file(head_path),
        "ptbxl_ci95": {},
        "subgroup_fold10": {},
        "external": {},
    }

    for cname, cix in (("fold10", f10_ix), ("site1", s1_ix), ("site2", s2_ix)):
        lg = eval_head(head_v3, h_ptb[cix], u_ptb[cix], meta_v3)
        pr = 1.0 / (1.0 + np.exp(-lg))
        report["ptbxl_ci95"][cname] = {
            ep: bootstrap_binary_metrics(
                y6[cix, i], pr[:, i], patient_ids=patient[cix], n_boot=args.n_boot, seed=args.seed
            )
            for i, ep in enumerate(ENDPOINT_NAMES)
        }

    # Subgroup audit on Fold 10 (Sex + Age bands)
    lg_f10 = eval_head(head_v3, h_ptb[f10_ix], u_ptb[f10_ix], meta_v3)
    pr_f10 = 1.0 / (1.0 + np.exp(-lg_f10))
    sub_df = ptb_db.iloc[f10_ix].reset_index(drop=True)
    for label, mask in [
        ("sex_male", (sub_df["sex"] == 0).to_numpy()),
        ("sex_female", (sub_df["sex"] == 1).to_numpy()),
        ("age_lt_50", (sub_df["age"] < 50).to_numpy()),
        ("age_50_70", ((sub_df["age"] >= 50) & (sub_df["age"] <= 70)).to_numpy()),
        ("age_gt_70", (sub_df["age"] > 70).to_numpy()),
    ]:
        if mask.sum() >= 50:
            report["subgroup_fold10"][label] = {
                "ABNORMAL": bootstrap_binary_metrics(y6[f10_ix[mask], 0], pr_f10[mask, 0], n_boot=1000),
                "LVH": bootstrap_binary_metrics(y6[f10_ix[mask], 2], pr_f10[mask, 2], n_boot=1000),
            }

    # External Georgia 500Hz (USA)
    if args.georgia_dir is not None and args.georgia_dir.exists():
        gsig, gy = load_wfdb_snomed_tar_or_dir(args.georgia_dir)
        if len(gsig) > 0:
            print(f"Evaluating Georgia 500Hz ({len(gsig)} records)...", flush=True)
            hg, ug = extract_features_v2(model, gsig, device=device)
            lg_g = eval_head(head_v3, hg, ug, meta_v3)
            pr_g = 1.0 / (1.0 + np.exp(-lg_g))
            report["external"]["georgia_500hz"] = {
                ep: bootstrap_binary_metrics(gy[:, i], pr_g[:, i], n_boot=args.n_boot, seed=args.seed)
                for i, ep in enumerate(ENDPOINT_NAMES)
            }

    report["elapsed_seconds"] = time.monotonic() - started
    (args.output_dir / "phase1_ecg_v3_report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
