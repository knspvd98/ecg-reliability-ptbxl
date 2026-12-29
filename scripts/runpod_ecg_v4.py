"""Compare balanced frozen ECGFounder heads with 28 or 40 signal features."""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import re
import time
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import wfdb
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from ecg_reliability.calibration.conformal_site import calibrate_for_site
from ecg_reliability.data.foundation_splits import check_ptbxl, check_splits
from ecg_reliability.decision.input_gate import ECGPhysicsGateConfig, inspect_ecg_physics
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


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        mask = (p >= bins[i]) & (p < bins[i + 1] if i < n_bins - 1 else p <= bins[i + 1])
        if mask.any():
            ece += (mask.sum() / n) * abs(float(p[mask].mean() - y[mask].mean()))
    return float(ece)


def fit_platt_calibrators(val_logits: np.ndarray, y_val: np.ndarray) -> list[dict[str, float]]:
    cals = []
    for c in range(val_logits.shape[1]):
        yc = y_val[:, c].astype(int)
        zc = val_logits[:, c].reshape(-1, 1)
        if yc.sum() == 0 or yc.sum() == len(yc):
            cals.append({"a": 1.0, "b": 0.0})
            continue
        lr = LogisticRegression(C=1.0, solver="lbfgs")
        lr.fit(zc, yc)
        cals.append({"a": float(lr.coef_[0, 0]), "b": float(lr.intercept_[0])})
    return cals


def apply_platt(logits: np.ndarray, cals: list[dict[str, float]]) -> np.ndarray:
    out = np.empty_like(logits, dtype=np.float64)
    for c, cal in enumerate(cals):
        out[:, c] = expit(cal["a"] * logits[:, c] + cal["b"])
    return out


def bootstrap_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    patient_ids: np.ndarray | None = None,
    n_boot: int = 4000,
    seed: int = 42,
) -> dict[str, object]:
    y = np.asarray(y_true, dtype=bool)
    p = np.asarray(probs, dtype=np.float64)
    if y.sum() == 0 or y.sum() == len(y):
        return {"n": int(len(y)), "positives": int(y.sum()), "auroc": None, "ap": None, "brier": None, "ece": None}
    auroc = float(roc_auc_score(y, p))
    ap = float(average_precision_score(y, p))
    brier = float(np.mean((p - y.astype(np.float64)) ** 2))
    ece = expected_calibration_error(y, p)

    rng = np.random.default_rng(seed)
    if patient_ids is None:
        groups = [np.array([i]) for i in range(len(y))]
    else:
        df_tmp = pd.DataFrame({"pid": patient_ids, "ix": np.arange(len(y))})
        groups = [g["ix"].to_numpy() for _, g in df_tmp.groupby("pid", sort=False)]
    n_g = len(groups)
    aurocs, aps = [], []
    if n_g >= 30 and n_boot > 0:
        for _ in range(n_boot):
            pick = rng.integers(0, n_g, size=n_g)
            bix = np.concatenate([groups[g] for g in pick])
            yb = y[bix]
            if yb.sum() == 0 or yb.sum() == len(yb):
                continue
            pb = p[bix]
            aurocs.append(roc_auc_score(yb, pb))
            aps.append(average_precision_score(yb, pb))
    res: dict[str, object] = {
        "n": int(len(y)),
        "positives": int(y.sum()),
        "auroc": auroc,
        "ap": ap,
        "brier": brier,
        "ece": ece,
    }
    if len(aurocs) >= 100:
        res["auroc_ci95"] = [float(np.quantile(aurocs, 0.025)), float(np.quantile(aurocs, 0.975))]
        res["ap_ci95"] = [float(np.quantile(aps, 0.025)), float(np.quantile(aps, 0.975))]
    return res


def parse_snomed_y6(dx: set[str]) -> np.ndarray:
    y = np.zeros(6, dtype=np.uint8)
    y[0] = 0 if dx == SNOMED_NORM else 1
    y[1] = 1 if (dx & SNOMED_AFIB) else 0
    y[2] = 1 if (dx & SNOMED_LVH) else 0
    y[3] = 1 if (dx & SNOMED_MI_ISCH) else 0
    y[4] = 1 if (dx & SNOMED_CD) else 0
    y[5] = 1 if (y[1] or y[3] or y[4]) else 0
    return y


def load_wfdb_dir(
    root_dir: Path, *, id_range: tuple[int, int] | None = None, prefix: str = "JS"
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load 500Hz WFDB records with optional strict numeric ID range filter (separates Shaoxing vs Ningbo)."""
    hea_files = sorted(root_dir.rglob("*.hea"))
    pat = re.compile(rf"{prefix}(\d+)$")
    sigs, ys, ids = [], [], []
    seen = set()
    for hf in hea_files:
        stem = hf.stem
        if id_range is not None:
            m = pat.fullmatch(stem)
            if not m:
                continue
            num = int(m.group(1))
            if not (id_range[0] <= num <= id_range[1]):
                continue
        if hf.stem in seen:
            raise ValueError("Duplicate WFDB record name")
        seen.add(hf.stem)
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
            sigs.append(arr)
            ys.append(parse_snomed_y6(dx))
            ids.append(stem)
        except (OSError, ValueError, IndexError) as exc:
            warnings.warn(f"Skipping unreadable WFDB record ({type(exc).__name__})", stacklevel=2)
            continue
    if not sigs:
        return np.zeros((0, 12, 5000), np.float32), np.zeros((0, 6), np.uint8), []
    return np.stack(sigs, axis=0), np.stack(ys, axis=0), ids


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
        y[i, 0] = 0 if supers == {"NORM"} else 1
        y[i, 1] = 1 if (cset & {"AFIB", "AFLT"}) else 0
        y[i, 2] = 1 if "LVH" in cset else 0
        y[i, 3] = 1 if (supers & {"MI", "STTC"}) else 0
        y[i, 4] = 1 if "CD" in supers else 0
        y[i, 5] = 1 if (y[i, 1] or y[i, 3] or y[i, 4]) else 0
    return y, db


def extract_features(
    model: VoltageFiLMECGFounder, signals_mv: np.ndarray, device: torch.device, batch_size: int = 64
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    n = len(signals_mv)
    embs = np.empty((n, ECGFOUNDER_EMBED_DIM), dtype=np.float32)
    phys = np.empty((n, PHYS_DIM_V2), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            raw = signals_mv[start:end]
            phys[start:end] = extract_ecg_physics_vector_v2(raw, fs=500.0)
            xz = torch.from_numpy(ecgfounder_z_normalize(raw)).to(device)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                h = model.extract_embedding(xz)
            embs[start:end] = h.float().cpu().numpy()
    return embs, phys


def train_balanced_head(
    h_ptb_tr: np.ndarray,
    u_ptb_tr: np.ndarray,
    y_ptb_tr: np.ndarray,
    h_nb_tr: np.ndarray,
    u_nb_tr: np.ndarray,
    y_nb_tr: np.ndarray,
    h_va: np.ndarray,
    u_va: np.ndarray,
    y_va: np.ndarray,
    *,
    mode: str,  # "z_only" | "v1_28" | "v2_40"
    device: torch.device,
    epochs: int = 50,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-2,
    dropout: float = 0.25,
    seed: int = 42,
) -> tuple[VoltageFiLMHead, dict[str, object]]:
    """Train with 1:1 balanced PTB-XL:Ningbo batches and identical hidden=96 capacity."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    phys_dim = PHYS_DIM if mode == "v1_28" else PHYS_DIM_V2
    head = VoltageFiLMHead(
        embed_dim=ECGFOUNDER_EMBED_DIM, phys_dim=phys_dim, num_classes=6, hidden=96, dropout=dropout
    ).to(device)
    if mode == "z_only":
        for p in head.phys_norm.parameters():
            p.requires_grad = False
        for p in head.film.parameters():
            p.requires_grad = False

    def sl(u: np.ndarray) -> np.ndarray:
        if mode == "v1_28":
            return u[:, :PHYS_DIM]
        if mode == "v2_40":
            return u
        return np.zeros((len(u), PHYS_DIM_V2), dtype=np.float32)

    up_m, un_m, uv_m = sl(u_ptb_tr), sl(u_nb_tr), sl(u_va)
    if mode != "z_only":
        all_u = np.concatenate([up_m, un_m], axis=0) if len(un_m) else up_m
        u_mean = all_u.mean(axis=0, keepdims=True)
        u_std = np.maximum(all_u.std(axis=0, keepdims=True), 1e-5)
        up_s = ((up_m - u_mean) / u_std).astype(np.float32)
        un_s = ((un_m - u_mean) / u_std).astype(np.float32) if len(un_m) else un_m
        uv_s = ((uv_m - u_mean) / u_std).astype(np.float32)
    else:
        u_mean = np.zeros((1, phys_dim), dtype=np.float32)
        u_std = np.ones((1, phys_dim), dtype=np.float32)
        up_s, un_s, uv_s = up_m, un_m, uv_m

    # Standard BCEWithLogitsLoss for well-calibrated probabilities (no artificial shift)
    criterion = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW([p for p in head.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    has_nb = len(h_nb_tr) > 0
    bs_half = 128 if has_nb else 256
    n_steps = max(1, len(h_ptb_tr) // bs_half)

    hp_t = torch.from_numpy(h_ptb_tr).to(device)
    up_t = torch.from_numpy(up_s).to(device)
    yp_t = torch.from_numpy(y_ptb_tr.astype(np.float32)).to(device)
    if has_nb:
        hn_t = torch.from_numpy(h_nb_tr).to(device)
        un_t = torch.from_numpy(un_s).to(device)
        yn_t = torch.from_numpy(y_nb_tr.astype(np.float32)).to(device)
    hva_t = torch.from_numpy(h_va).to(device)
    uva_t = torch.from_numpy(uv_s).to(device)

    best_ap = -1.0
    best_state = None
    for _ in range(epochs):
        head.train()
        for _ in range(n_steps):
            ip = rng.integers(0, len(h_ptb_tr), size=bs_half)
            if has_nb:
                inb = rng.integers(0, len(h_nb_tr), size=bs_half)
                hb = torch.cat([hp_t[ip], hn_t[inb]], dim=0)
                ub = torch.cat([up_t[ip], un_t[inb]], dim=0)
                yb = torch.cat([yp_t[ip], yn_t[inb]], dim=0)
            else:
                hb, ub, yb = hp_t[ip], up_t[ip], yp_t[ip]
            logits, _ = head(hb, ub)
            loss = criterion(logits, yb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            opt.step()
        sched.step()
        head.eval()
        with torch.no_grad():
            vl = head(hva_t, uva_t)[0].cpu().numpy()
            vp = expit(vl)
            map6 = float(
                np.mean([average_precision_score(y_va[:, i], vp[:, i]) for i in range(6) if y_va[:, i].sum() > 0])
            )
            if map6 > best_ap:
                best_ap = map6
                best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    head.load_state_dict(best_state)
    head.eval()
    return head, {
        "best_val_macro_ap": best_ap,
        "u_mean": u_mean.squeeze(0).tolist(),
        "u_std": u_std.squeeze(0).tolist(),
    }


def predict_head(
    head: VoltageFiLMHead, h: np.ndarray, u: np.ndarray, meta: dict, mode: str, device: torch.device
) -> np.ndarray:
    um = (
        u[:, :PHYS_DIM]
        if mode == "v1_28"
        else (u if mode == "v2_40" else np.zeros((len(u), PHYS_DIM_V2), dtype=np.float32))
    )
    if mode != "z_only":
        um = (um - np.asarray(meta["u_mean"], dtype=np.float32)) / np.asarray(meta["u_std"], dtype=np.float32)
    with torch.no_grad():
        return head(torch.from_numpy(h).to(device), torch.from_numpy(um).to(device))[0].cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--ptbxl-npz", type=Path, required=True)
    parser.add_argument("--ptbxl-zip", type=Path, required=True)
    parser.add_argument(
        "--arrhythmia-dir",
        type=Path,
        default=None,
        help="PhysioNet ecg-arrhythmia root (split strictly into Ningbo JS10647-45551 and Shaoxing JS00001-10646)",
    )
    parser.add_argument("--georgia-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    assert_commercial_clean(["ptb-xl", "ningbo", "georgia", "ecgfounder"], commercial=True)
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
    cal_ix = np.flatnonzero(~held_sites & (fold == 9))
    f10_ix = np.flatnonzero(fold == 10)
    s1_ix = np.flatnonzero(site == 1)
    s2_ix = np.flatnonzero(site == 2)
    check_splits(patient, tr_ix, va_ix, f10_ix, s1_ix, s2_ix)

    model = VoltageFiLMECGFounder(num_classes=6, checkpoint_path=args.checkpoint, commercial=True).to(device)
    print(f"Extracting PTB-XL ({len(signals_mv)}) features on {device}...", flush=True)
    h_ptb, u_ptb = extract_features(model, signals_mv, device=device)

    # Use disjoint record ranges for training and external evaluation.
    h_nb, u_nb, y_nb = (
        np.zeros((0, ECGFOUNDER_EMBED_DIM), np.float32),
        np.zeros((0, PHYS_DIM_V2), np.float32),
        np.zeros((0, 6), np.uint8),
    )
    h_sx, u_sx, y_sx, _sx_ids = (
        np.zeros((0, ECGFOUNDER_EMBED_DIM), np.float32),
        np.zeros((0, PHYS_DIM_V2), np.float32),
        np.zeros((0, 6), np.uint8),
        [],
    )
    if args.arrhythmia_dir is not None and args.arrhythmia_dir.exists():
        nsig, ny, nids = load_wfdb_dir(args.arrhythmia_dir, id_range=(10647, 45551), prefix="JS")
        ssig, sy, sids = load_wfdb_dir(args.arrhythmia_dir, id_range=(1, 10646), prefix="JS")
        # Hard overlap guard
        assert not (set(nids) & set(sids)), "Leakage between Ningbo and Shaoxing"
        print(f"Strict split verified: Ningbo train={len(nsig)}, Shaoxing external={len(ssig)}", flush=True)
        if len(nsig) > 0:
            h_nb, u_nb = extract_features(model, nsig, device=device)
            y_nb = ny
        if len(ssig) > 0:
            h_sx, u_sx = extract_features(model, ssig, device=device)
            y_sx, _sx_ids = sy, sids

    h_g, u_g, y_g = (
        np.zeros((0, ECGFOUNDER_EMBED_DIM), np.float32),
        np.zeros((0, PHYS_DIM_V2), np.float32),
        np.zeros((0, 6), np.uint8),
    )
    if args.georgia_dir is not None and args.georgia_dir.exists():
        gsig, gy, _ = load_wfdb_dir(args.georgia_dir, id_range=None)
        if len(gsig) > 0:
            print(f"Extracting Georgia 500Hz USA ({len(gsig)} records)...", flush=True)
            h_g, u_g = extract_features(model, gsig, device=device)
            y_g = gy

    heads, metas, platt_cals = {}, {}, {}
    for mode in ("z_only", "v1_28", "v2_40"):
        print(f"Training 1:1 balanced ECG v4 mode={mode} (PTB-XL={len(tr_ix)}, Ningbo={len(h_nb)})...", flush=True)
        hd, mt = train_balanced_head(
            h_ptb[tr_ix],
            u_ptb[tr_ix],
            y6[tr_ix],
            h_nb,
            u_nb,
            y_nb,
            h_ptb[va_ix],
            u_ptb[va_ix],
            y6[va_ix],
            mode=mode,
            device=device,
            seed=args.seed,
        )
        va_lg = predict_head(hd, h_ptb[va_ix], u_ptb[va_ix], mt, mode, device)
        heads[mode] = hd
        metas[mode] = mt
        platt_cals[mode] = fit_platt_calibrators(va_lg, y6[va_ix])
        print(f"  {mode}: val_macro_ap={mt['best_val_macro_ap']:.4f}", flush=True)

    # Save compact v4 head + Platt calibrators
    head_path = args.output_dir / "ecg_v4_balanced_head.pt"
    torch.save(
        {
            "state_dict": heads["v2_40"].cpu().state_dict(),
            "endpoints": ENDPOINT_NAMES,
            "embed_dim": ECGFOUNDER_EMBED_DIM,
            "phys_dim": PHYS_DIM_V2,
            "hidden": 96,
            "dropout": 0.25,
            "u_mean": metas["v2_40"]["u_mean"],
            "u_std": metas["v2_40"]["u_std"],
            "platt_cals": platt_cals["v2_40"],
            "ptbxl_train_n": int(len(tr_ix)),
            "ningbo_train_n": int(len(h_nb)),
        },
        head_path,
    )
    heads["v2_40"].to(device)

    report: dict[str, object] = {
        "ptbxl_train_n": int(len(tr_ix)),
        "ningbo_train_n": int(len(h_nb)),
        "shaoxing_external_n": int(len(h_sx)),
        "georgia_external_n": int(len(h_g)),
        "val_macro_ap": {m: metas[m]["best_val_macro_ap"] for m in ("z_only", "v1_28", "v2_40")},
        "head_sha256": sha256_file(head_path),
        "ptbxl": {},
        "external": {},
        "jics_stress_fold10_v2_40": {},
    }

    for cname, cix in (("fold10", f10_ix), ("site1", s1_ix), ("site2", s2_ix)):
        c_res = {}
        for mode in ("z_only", "v1_28", "v2_40"):
            lg = predict_head(heads[mode], h_ptb[cix], u_ptb[cix], metas[mode], mode, device)
            pr = apply_platt(lg, platt_cals[mode])
            c_res[mode] = {
                ep: bootstrap_metrics(
                    y6[cix, i], pr[:, i], patient_ids=patient[cix], n_boot=args.n_boot, seed=args.seed
                )
                for i, ep in enumerate(ENDPOINT_NAMES)
            }
        report["ptbxl"][cname] = c_res

    for ext_name, hx, ux, yx in (("georgia_500hz_usa", h_g, u_g, y_g), ("shaoxing_500hz_china", h_sx, u_sx, y_sx)):
        if len(hx) == 0:
            continue
        e_res = {"n": int(len(hx))}
        for mode in ("z_only", "v1_28", "v2_40"):
            lg = predict_head(heads[mode], hx, ux, metas[mode], mode, device)
            pr = apply_platt(lg, platt_cals[mode])
            e_res[mode] = {
                ep: bootstrap_metrics(yx[:, i], pr[:, i], n_boot=args.n_boot, seed=args.seed)
                for i, ep in enumerate(ENDPOINT_NAMES)
            }
        report["external"][ext_name] = e_res

    # JICS Stress-Test Table on PTB-XL Fold 10 for v2_40 (+ Physics Gate catch rate)
    base_sigs = signals_mv[f10_ix]

    def _perturb(arr: np.ndarray, kind: str) -> np.ndarray:
        out = arr.copy()
        if kind == "precordial_dropout":
            out[:, 6:12, :] = 0.0
        elif kind == "limb_dropout":
            out[:, 0:6, :] = 0.0
        elif kind == "gain_0.8x":
            out *= 0.8
        elif kind == "gain_1.2x":
            out *= 1.2
        elif kind == "ra_la_swap":
            out[:, 0] = -arr[:, 0]
            out[:, 1], out[:, 2] = arr[:, 2].copy(), arr[:, 1].copy()
            out[:, 3], out[:, 4] = arr[:, 4].copy(), arr[:, 3].copy()
        return out

    cfg_g = ECGPhysicsGateConfig()
    for kind in ("clean", "precordial_dropout", "limb_dropout", "gain_0.8x", "gain_1.2x", "ra_la_swap"):
        psig = _perturb(base_sigs, kind)
        hp, up = extract_features(model, psig, device=device)
        lg = predict_head(heads["v2_40"], hp, up, metas["v2_40"], "v2_40", device)
        pr = apply_platt(lg, platt_cals["v2_40"])
        rej = np.mean(
            [inspect_ecg_physics(psig[i], fs_hz=500.0, config=cfg_g)["reject"] for i in range(0, len(psig), 4)]
        )
        report["jics_stress_fold10_v2_40"][kind] = {
            "macro_auroc": float(np.mean([roc_auc_score(y6[f10_ix, c], pr[:, c]) for c in range(6)])),
            "lvh_auroc": float(roc_auc_score(y6[f10_ix, 2], pr[:, 2])),
            "lvh_ap": float(average_precision_score(y6[f10_ix, 2], pr[:, 2])),
            "abnormal_ece": expected_calibration_error(y6[f10_ix, 0], pr[:, 0]),
            "physics_gate_reject_rate": float(rej),
        }

    # Export real calibrated source conformal locks (Fold 9)
    cal_lg = predict_head(heads["v2_40"], h_ptb[cal_ix], u_ptb[cal_ix], metas["v2_40"], "v2_40", device)
    locks = {
        "abnormal_source": calibrate_for_site(
            cal_lg[:, 0], y6[cal_ix, 0], alpha_fnr=0.02, min_positives_for_crc=150, g_values=u_ptb[cal_ix, 0]
        ).to_dict(),
        "urgent_source": calibrate_for_site(
            cal_lg[:, 5], y6[cal_ix, 5], alpha_fnr=0.02, min_positives_for_crc=150, g_values=u_ptb[cal_ix, 0]
        ).to_dict(),
    }
    (args.output_dir / "ecg_v4_conformal_locks.json").write_text(json.dumps(locks, indent=2) + "\n")

    report["elapsed_seconds"] = time.monotonic() - started
    (args.output_dir / "phase1_ecg_v4_report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
