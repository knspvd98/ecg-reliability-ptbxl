"""Fine-tune two ECGFounder stages and a 40-feature voltage-conditioned head."""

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


def ece_score(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        m = (p >= bins[i]) & (p < bins[i + 1] if i < n_bins - 1 else p <= bins[i + 1])
        if m.any():
            ece += (m.sum() / n) * abs(float(p[m].mean() - y[m].mean()))
    return float(ece)


def fit_platt(val_logits: np.ndarray, y_val: np.ndarray) -> list[dict[str, float]]:
    cals = []
    for c in range(val_logits.shape[1]):
        yc = y_val[:, c].astype(int)
        if yc.sum() == 0 or yc.sum() == len(yc):
            cals.append({"a": 1.0, "b": 0.0})
            continue
        lr = LogisticRegression(C=1.0, solver="lbfgs").fit(val_logits[:, c].reshape(-1, 1), yc)
        cals.append({"a": float(lr.coef_[0, 0]), "b": float(lr.intercept_[0])})
    return cals


def apply_platt(logits: np.ndarray, cals: list[dict[str, float]]) -> np.ndarray:
    out = np.empty_like(logits, dtype=np.float64)
    for c, cal in enumerate(cals):
        out[:, c] = expit(cal["a"] * logits[:, c] + cal["b"])
    return out


def metrics_dict(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float | None]:
    y = np.asarray(y_true, dtype=bool)
    p = np.asarray(probs, dtype=np.float64)
    if y.sum() == 0 or y.sum() == len(y):
        return {"n": int(len(y)), "positives": int(y.sum()), "auroc": None, "ap": None, "brier": None, "ece": None}
    return {
        "n": int(len(y)),
        "positives": int(y.sum()),
        "auroc": float(roc_auc_score(y, p)),
        "ap": float(average_precision_score(y, p)),
        "brier": float(np.mean((p - y.astype(np.float64)) ** 2)),
        "ece": ece_score(y, p),
    }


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
    root_dir: Path, *, id_range: tuple[int, int] | None = None, prefix: str = "JS", max_n: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    hea_files = sorted(root_dir.rglob("*.hea"))
    pat = re.compile(rf"{prefix}(\d+)$")
    sigs, ys = [], []
    seen = set()
    for hf in hea_files:
        if id_range is not None:
            m = pat.fullmatch(hf.stem)
            if not m or not (id_range[0] <= int(m.group(1)) <= id_range[1]):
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
            if max_n is not None and len(sigs) >= max_n:
                break
        except (OSError, ValueError, IndexError) as exc:
            warnings.warn(f"Skipping unreadable WFDB record ({type(exc).__name__})", stacklevel=2)
            continue
    return (
        (np.stack(sigs, axis=0), np.stack(ys, axis=0))
        if sigs
        else (np.zeros((0, 12, 5000), np.float32), np.zeros((0, 6), np.uint8))
    )


def extract_6_endpoints_ptbxl(zip_path: Path) -> np.ndarray:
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
    return y


def augment_ecg_batch(xb: torch.Tensor) -> torch.Tensor:
    """Fast GPU JICS robustness augmentations on z-normalized (B, 12, 5000)."""
    b = xb.shape[0]
    out = xb.clone()
    # Light Gaussian noise (p=0.35)
    m_n = torch.rand(b, 1, 1, device=xb.device) < 0.35
    out = torch.where(m_n, out + 0.03 * torch.randn_like(out), out)
    # Random single-lead dropout (p=0.15)
    for i in range(b):
        if torch.rand(1).item() < 0.15:
            lead = int(torch.randint(0, 12, (1,)).item())
            out[i, lead] = 0.0
    return out


def predict_model(
    model: VoltageFiLMECGFounder, sigs_mv: np.ndarray, u_std: np.ndarray, device: torch.device, batch_size: int = 64
) -> np.ndarray:
    model.eval()
    outs = []
    with torch.inference_mode():
        for s in range(0, len(sigs_mv), batch_size):
            e = min(s + batch_size, len(sigs_mv))
            xz = torch.from_numpy(ecgfounder_z_normalize(sigs_mv[s:e])).to(device)
            up = torch.from_numpy(u_std[s:e]).to(device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                lg = model(xz, up)["logits"]
            outs.append(lg.float().cpu().numpy())
    return np.concatenate(outs, axis=0)


def extract_physics_chunked(sigs_mv: np.ndarray, fs: float = 500.0, chunk_size: int = 2048) -> np.ndarray:
    """Chunked Kors-VCG physics extraction to avoid 62 GB container OOM."""
    chunks = []
    for s in range(0, len(sigs_mv), chunk_size):
        e = min(s + chunk_size, len(sigs_mv))
        chunks.append(extract_ecg_physics_vector_v2(sigs_mv[s:e], fs=fs).astype(np.float32))
    return np.concatenate(chunks, axis=0)


def load_delta(model, path, *, expected_sha256=None):
    """Restore the head and two residual stages on an initialized ECGFounder model."""
    if expected_sha256 is not None and sha256_file(path) != expected_sha256:
        raise ValueError("Checkpoint checksum mismatch")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["endpoints"] != ENDPOINT_NAMES or set(state["top2_stages"]) != {"stage_0", "stage_1"}:
        raise ValueError("Unexpected checkpoint layout")
    for key in ("u_mean", "u_std"):
        values = np.asarray(state[key])
        if values.shape != (PHYS_DIM_V2,) or not np.isfinite(values).all():
            raise ValueError("Invalid feature normalization")
    if np.any(np.asarray(state["u_std"]) <= 0):
        raise ValueError("Invalid feature scale")
    if expected_sha256 is not None and len(state["platt_cals"]) != len(ENDPOINT_NAMES):
        raise ValueError("Incomplete calibration")
    model.head.load_state_dict(state["head_state"])
    for i, stage in enumerate(list(model.backbone.stage_list)[-2:]):
        stage.load_state_dict(state["top2_stages"][f"stage_{i}"])
    return state


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--ptbxl-npz", type=Path, required=True)
    parser.add_argument("--ptbxl-zip", type=Path, required=True)
    parser.add_argument("--arrhythmia-dir", type=Path, required=True)
    parser.add_argument("--georgia-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    assert_commercial_clean(["ptb-xl", "ningbo", "georgia", "ecgfounder"], commercial=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA is required for training")
    started = time.monotonic()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    ptb = np.load(args.ptbxl_npz, allow_pickle=False)
    sig = ptb["signals"]
    ptb_mv = sig.astype(np.float32) * (0.001 if sig.dtype == np.int16 else 1.0)
    fold, site, patient = ptb["fold"], ptb["site"], ptb["patient_id"]
    check_ptbxl(ptb, args.ptbxl_zip)
    y_ptb = extract_6_endpoints_ptbxl(args.ptbxl_zip)

    held_sites = np.isin(patient, patient[np.isin(site, [1, 2])])
    tr_ix = np.flatnonzero(~held_sites & np.isin(fold, [1, 2, 3, 4, 5, 6]))
    va_ix = np.flatnonzero(~held_sites & (fold == 7))
    f10_ix = np.flatnonzero(fold == 10)
    s1_ix = np.flatnonzero(site == 1)
    s2_ix = np.flatnonzero(site == 2)
    check_splits(patient, tr_ix, va_ix, f10_ix, s1_ix, s2_ix)

    print("Loading strict Ningbo (JS10647..45551) + Shaoxing (JS00001..10646) + Georgia...", flush=True)
    nb_mv, y_nb = load_wfdb_dir(args.arrhythmia_dir, id_range=(10647, 45551), prefix="JS")
    sx_mv, y_sx = load_wfdb_dir(args.arrhythmia_dir, id_range=(1, 10646), prefix="JS")
    g_mv, y_g = load_wfdb_dir(args.georgia_dir, id_range=None)
    print(
        f"Loaded: PTB-XL tr={len(tr_ix)}, Ningbo tr={len(nb_mv)}, Shaoxing ext={len(sx_mv)}, Georgia ext={len(g_mv)}",
        flush=True,
    )

    print("Precomputing 40-dim Kors-VCG + Wilson VG + Median-Beat physics vectors (chunked)...", flush=True)
    u_ptb_raw = extract_physics_chunked(ptb_mv, fs=500.0, chunk_size=2048)
    u_nb_raw = extract_physics_chunked(nb_mv, fs=500.0, chunk_size=2048)
    u_sx_raw = extract_physics_chunked(sx_mv, fs=500.0, chunk_size=2048)
    u_g_raw = extract_physics_chunked(g_mv, fs=500.0, chunk_size=2048)

    u_all_tr = np.concatenate([u_ptb_raw[tr_ix], u_nb_raw], axis=0)
    u_mean = u_all_tr.mean(axis=0, keepdims=True)
    u_std = np.maximum(u_all_tr.std(axis=0, keepdims=True), 1e-5)
    u_ptb = ((u_ptb_raw - u_mean) / u_std).astype(np.float32)
    u_nb = ((u_nb_raw - u_mean) / u_std).astype(np.float32)
    u_sx = ((u_sx_raw - u_mean) / u_std).astype(np.float32)
    u_g = ((u_g_raw - u_mean) / u_std).astype(np.float32)
    print(
        f"Physics done in {time.monotonic() - started:.1f}s. Shapes: ptb={u_ptb.shape}, nb={u_nb.shape}, sx={u_sx.shape}, g={u_g.shape}",
        flush=True,
    )

    ptb_mv_tr = ptb_mv[tr_ix]

    model = VoltageFiLMECGFounder(num_classes=6, checkpoint_path=args.checkpoint, commercial=True).to(device)
    model.head = VoltageFiLMHead(
        embed_dim=ECGFOUNDER_EMBED_DIM, phys_dim=PHYS_DIM_V2, num_classes=6, hidden=96, dropout=0.25
    ).to(device)

    # Phase 1: 2 epochs frozen-backbone warm-up on head only
    # Phase 2: unfreeze top 2 residual stages with low differential LR (3e-5 backbone, 3e-4 head)
    criterion = nn.BCEWithLogitsLoss()
    bs_half = args.batch_size // 2
    steps_per_epoch = max(1, (len(tr_ix) * 2) // args.batch_size)

    best_val_ap = -1.0
    best_path = args.output_dir / "ecg_v5_e2e_top2_head.pt"

    def save_compact():
        # Store the two trainable stages in fp16 and retain the head in fp32.
        top2 = {f"stage_{i}": st.state_dict() for i, st in enumerate(list(model.backbone.stage_list)[-2:])}
        torch.save(
            {
                "head_state": model.head.cpu().state_dict(),
                "top2_stages": {k: {pk: pv.cpu().half() for pk, pv in v.items()} for k, v in top2.items()},
                "endpoints": ENDPOINT_NAMES,
                "u_mean": u_mean.squeeze(0).tolist(),
                "u_std": u_std.squeeze(0).tolist(),
            },
            best_path,
        )
        model.head.to(device)

    for epoch in range(1, args.epochs + 1):
        if epoch == 1:
            model.set_trainable_stages(n_top_stages=0)
            opt = torch.optim.AdamW(model.head.parameters(), lr=1.2e-3, weight_decay=1e-2)
            print("Phase 1: Frozen-backbone head warm-up (epochs 1-2)", flush=True)
        elif epoch == 3:
            model.set_trainable_stages(n_top_stages=2)
            bb_params = [p for p in model.backbone.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(
                [{"params": bb_params, "lr": 3e-5}, {"params": model.head.parameters(), "lr": 3e-4}],
                weight_decay=1e-2,
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs - 2), eta_min=2e-6)
            print("Phase 2: Unfrozen top-2 ECGFounder stages (lr=3e-5) + Voltage-FiLM head (lr=3e-4)", flush=True)

        model.train()
        for _ in range(steps_per_epoch):
            ip = rng.integers(0, len(tr_ix), size=bs_half)
            inb = rng.integers(0, len(nb_mv), size=bs_half)
            raw_b = np.concatenate([ptb_mv_tr[ip], nb_mv[inb]], axis=0)
            xb = torch.from_numpy(ecgfounder_z_normalize(raw_b)).to(device)
            ub = torch.from_numpy(np.concatenate([u_ptb[tr_ix[ip]], u_nb[inb]], axis=0)).to(device)
            yb = torch.from_numpy(np.concatenate([y_ptb[tr_ix[ip]], y_nb[inb]], axis=0).astype(np.float32)).to(device)
            xb = augment_ecg_batch(xb)
            opt.zero_grad()
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(xb, ub)["logits"]
                loss = criterion(logits.float(), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        if epoch >= 3:
            sched.step()

        va_lg = predict_model(model, ptb_mv[va_ix], u_ptb[va_ix], device)
        va_p = expit(va_lg)
        map6 = float(
            np.mean(
                [average_precision_score(y_ptb[va_ix, c], va_p[:, c]) for c in range(6) if y_ptb[va_ix, c].sum() > 0]
            )
        )
        print(
            f"Epoch {epoch:02d}/{args.epochs}: val_macro_ap={map6:.4f} (best={max(best_val_ap, map6):.4f})", flush=True
        )
        if map6 > best_val_ap:
            best_val_ap = map6
            save_compact()

    best_obj = load_delta(model, best_path)
    model.eval()

    va_lg = predict_model(model, ptb_mv[va_ix], u_ptb[va_ix], device)
    platt_cals = fit_platt(va_lg, y_ptb[va_ix])
    best_obj["platt_cals"] = platt_cals
    torch.save(best_obj, best_path)

    report = {
        "elapsed_seconds": time.monotonic() - started,
        "best_val_macro_ap": best_val_ap,
        "head_sha256": sha256_file(best_path),
        "ptbxl": {},
        "external": {},
    }
    for name, ix in (("fold10", f10_ix), ("site1", s1_ix), ("site2", s2_ix)):
        lg = predict_model(model, ptb_mv[ix], u_ptb[ix], device)
        pr = apply_platt(lg, platt_cals)
        report["ptbxl"][name] = {ep: metrics_dict(y_ptb[ix, c], pr[:, c]) for c, ep in enumerate(ENDPOINT_NAMES)}

    for ename, emv, eu, ey in (("georgia_500hz_usa", g_mv, u_g, y_g), ("shaoxing_500hz_china", sx_mv, u_sx, y_sx)):
        lg = predict_model(model, emv, eu, device)
        pr = apply_platt(lg, platt_cals)
        report["external"][ename] = {ep: metrics_dict(ey[:, c], pr[:, c]) for c, ep in enumerate(ENDPOINT_NAMES)}

    (args.output_dir / "phase1_ecg_v5_report.json").write_text(json.dumps(report, indent=2) + "\n")

    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
