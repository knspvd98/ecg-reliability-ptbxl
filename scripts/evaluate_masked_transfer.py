"""Locked three-model transfer evaluation on the already exposed SPH/Georgia panels."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ecg_reliability.models.resnet1d import ResNet1D

BATCH = 64
HYP = 4
BOOTSTRAPS = 4000


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prep(wave: np.ndarray, ix: np.ndarray, scale: float) -> torch.Tensor:
    x = np.asarray(wave[ix], dtype=np.float32) * 0.001
    x -= x.mean(axis=2, keepdims=True)
    x /= scale
    return torch.from_numpy(x)


def ap(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y, bool)
    order = np.argsort(-score, kind="stable")
    precision = np.cumsum(y[order]) / np.arange(1, len(y) + 1)
    return float(precision[y[order]].sum() / max(int(y.sum()), 1))


def top_tp(y: np.ndarray, score: np.ndarray, multiplicity: np.ndarray, quota: int) -> int:
    order = np.argsort(-score, kind="stable")
    false_alarm_mass = np.cumsum(multiplicity[order] * (~y[order]))
    chosen = (multiplicity[order] > 0) & (false_alarm_mass <= quota)
    return int((multiplicity[order][chosen] * y[order][chosen]).sum())


def predict(model: torch.nn.Module, wave: np.ndarray, scale: float, device: torch.device) -> np.ndarray:
    model.eval()
    parts = []
    with torch.inference_mode():
        for start in range(0, len(wave), BATCH):
            ix = np.arange(start, min(start + BATCH, len(wave)))
            parts.append(model(prep(wave, ix, scale).to(device)).cpu().numpy())
    return np.concatenate(parts, axis=0)


def load_model(path: Path, outputs: int, device: torch.device) -> ResNet1D:
    model = ResNet1D(in_channels=12, num_classes=outputs, hidden_dim=32, dropout=0.2).to(device)
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    state = checkpoint.get("state_dict", checkpoint)
    model.load_state_dict(state, strict=True)
    return model


def panel_stats(y: np.ndarray, score: np.ndarray, cutoff: float) -> dict[str, float | int]:
    predicted = score >= cutoff
    tp = int(np.sum(predicted & y))
    fp = int(np.sum(predicted & ~y))
    return {
        "records": int(len(y)),
        "positive_records": int(y.sum()),
        "average_precision": ap(y, score),
        "frozen_cutoff": float(cutoff),
        "true_positives_at_cutoff": tp,
        "false_positives_at_cutoff": fp,
        "review_records_at_cutoff": int(predicted.sum()),
    }


def paired_bootstrap(
    y: np.ndarray, scores: dict[str, np.ndarray], groups: np.ndarray, rng: np.random.Generator
) -> dict[str, object]:
    unique, inv = np.unique(groups, return_inverse=True)
    delta = {name: np.empty(BOOTSTRAPS, dtype=np.int16) for name in scores if name != "baseline"}
    for b in range(BOOTSTRAPS):
        patient_m = np.bincount(rng.integers(0, len(unique), size=len(unique)), minlength=len(unique))
        mult = patient_m[inv]
        quota = int(round(0.10 * int((mult * (~y)).sum())))
        base = top_tp(y, scores["baseline"], mult, quota)
        for name in delta:
            delta[name][b] = top_tp(y, scores[name], mult, quota) - base
    result: dict[str, object] = {
        "draws": BOOTSTRAPS,
        "clusters": int(len(unique)),
        "workload": "rebuild each ranking at 10% of resampled negative-record mass",
        "candidate_minus_baseline_true_positive_quantiles_95pct": {},
    }
    result["candidate_minus_baseline_true_positive_quantiles_95pct"] = {
        name: np.quantile(draw, [0.025, 0.975]).tolist() for name, draw in delta.items()
    }
    result["candidate_minus_baseline_true_positive_quantiles_bonferroni_4"] = {
        name: np.quantile(draw, [0.00625, 0.99375]).tolist() for name, draw in delta.items()
    }
    result["point_delta_at_10pct_negative_workload"] = {
        name: top_tp(y, scores[name], np.ones(len(y), np.int64), int(round(0.10 * int((~y).sum()))))
        - top_tp(y, scores["baseline"], np.ones(len(y), np.int64), int(round(0.10 * int((~y).sum()))))
        for name in delta
    }
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--test", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--baseline-fold8", type=Path, required=True)
    p.add_argument("--ptb-only", type=Path, required=True)
    p.add_argument("--mixed", type=Path, required=True)
    p.add_argument("--panel", action="append", required=True, help="name=panel.npz (two panels)")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    device = torch.device(a.device)
    torch.set_num_threads(4)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    meta = np.load(a.root / "ptb500_metadata.npz", allow_pickle=False)
    ptb = np.load(a.root / "ptb100_signals.npy", mmap_mode="r")
    train_ix = np.flatnonzero(np.isin(meta["fold"], [1, 2, 3, 4, 5, 6]))
    cal_ix = np.flatnonzero(meta["fold"] == 9)
    scale = float(
        np.sqrt(np.var(ptb[train_ix].astype(np.float32) * 0.001, axis=2).sum(dtype=np.float64) / (len(train_ix) * 12))
    )
    models = {
        "baseline": load_model(a.baseline, 5, device),
        "ptb_masked": load_model(a.ptb_only, 1, device),
        "mixed_masked": load_model(a.mixed, 1, device),
    }
    cutoffs: dict[str, float] = {}
    ycal = np.asarray(meta["labels"][cal_ix, HYP], bool)
    for name, model in models.items():
        logits = predict(model, ptb[cal_ix], scale, device)[:, HYP if name == "baseline" else 0]
        cutoffs[name] = float(np.quantile(logits[~ycal], 0.90, method="linear"))
    report: dict[str, object] = {
        "protocol": {
            "selection": "PTB fold-7 HYP AP with patience 4",
            "cutoffs": "each model's 90% specificity score quantile fitted on PTB-XL fold 9 only",
            "external_primary_workload": "rank at 10% of negative records; rebuild in each paired bootstrap",
            "bootstrap_draws": BOOTSTRAPS,
            "seed": 613,
            "familywise_comparisons": 4,
            "scope": "SPH and Georgia were previously exposed and are exploratory; reserve a distinct source for confirmation",
        },
        "model_cutoffs_from_fold9": cutoffs,
        "checkpoint_hashes": {
            "baseline": digest(a.baseline),
            "ptb_masked": digest(a.ptb_only),
            "mixed_masked": digest(a.mixed),
        },
    }
    rng = np.random.default_rng(613)
    ptb_test = np.load(a.test, allow_pickle=False)
    ptb_y = np.asarray(ptb_test["labels"][:, HYP], bool)
    ptb_groups = np.asarray(ptb_test["patient"])
    ptb_score_paths = {
        "baseline": a.baseline_fold8,
        "ptb_masked": a.ptb_only.parent / "fold8-scores.npz",
        "mixed_masked": a.mixed.parent / "fold8-scores.npz",
    }
    ptb_scores = {name: np.load(path, allow_pickle=False)["hyp_logit"] for name, path in ptb_score_paths.items()}
    report["ptbxl_fold8"] = {
        "scope": "previously studied PTB-XL cohort; exploratory",
        "panel_sha256": digest(a.test),
        "patient_linkage_available": True,
        "models": {key: panel_stats(ptb_y, value, cutoffs[key]) for key, value in ptb_scores.items()},
        "paired_patient_cluster_bootstrap": paired_bootstrap(ptb_y, ptb_scores, ptb_groups, rng),
    }
    for specification in a.panel:
        name, path_text = specification.split("=", 1)
        path = Path(path_text)
        data = np.load(path, allow_pickle=False)
        wave = data["signals"]
        y = data["labels"].astype(bool)
        groups = data["patient"]
        if wave.ndim != 3 or wave.shape[1:] != (12, 1000) or len(wave) != len(y):
            raise ValueError(f"unexpected panel shape for {name}")
        scores = {
            key: predict(model, wave, scale, device)[:, HYP if key == "baseline" else 0]
            for key, model in models.items()
        }
        report[name] = {
            "source": str(path),
            "panel_sha256": digest(path),
            "patient_linkage_available": bool(data["patient_linkage"].item()) if "patient_linkage" in data else True,
            "models": {key: panel_stats(y, score, cutoffs[key]) for key, score in scores.items()},
            "paired_patient_cluster_bootstrap": paired_bootstrap(y, scores, groups, rng),
        }
        np.savez_compressed(a.output.with_name(f"{a.output.stem}-{name}-scores.npz"), **scores)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in {"checkpoint_hashes"}}, indent=2))


if __name__ == "__main__":
    main()
