"""Matched PTB-XL 100 Hz control and single-lead dropout training.

The source folds, patient/site exclusions, and held-out fold 8 follow the
workspace's PTB-XL protocol. Checkpoints contain optimizer and scheduler state.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from ecg_reliability.models.resnet1d import ResNet1D

HYP = 4
BATCH_SIZE = 64
MAX_EPOCHS = 20
SEED = 42
DROPOUT_RATE = 0.25
HARD_NEGATIVE_FRACTION = 0.10
HARD_NEGATIVE_WEIGHT = 3.0
STOP_PATIENCE = 4
MIN_DELTA = 1e-4
BOOTSTRAPS = 4000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_state_sha256(state: dict[str, torch.Tensor]) -> str:
    """Hash tensor names, shapes, dtypes and bytes in a stable order."""
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def atomic_torch_save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    torch.save(value, temporary)
    temporary.replace(path)


def prepare_input(wave: np.ndarray, indices: np.ndarray, scale: float) -> torch.Tensor:
    batch = np.asarray(wave[indices], dtype=np.float32)
    batch *= 0.001
    batch -= batch.mean(axis=2, keepdims=True)
    batch /= scale
    return torch.from_numpy(batch)


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=bool)
    if not labels.any():
        return float("nan")
    order = np.argsort(-scores, kind="stable")
    truth = labels[order]
    precision = np.cumsum(truth) / np.arange(1, len(truth) + 1)
    return float(precision[truth].sum() / truth.sum())


def quota_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    quota: int,
    ids: np.ndarray | None = None,
    multiplicity: np.ndarray | None = None,
) -> tuple[int, int]:
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores)
    order = np.argsort(-scores, kind="stable") if ids is None else np.lexsort((np.asarray(ids).astype(str), -scores))
    weights = np.ones(len(labels), dtype=np.int64) if multiplicity is None else np.asarray(multiplicity, dtype=np.int64)
    ordered_labels = labels[order]
    ordered_weights = weights[order]
    false_alarm_mass = np.cumsum(ordered_weights * (~ordered_labels))
    selected = (ordered_weights > 0) & (false_alarm_mass <= quota)
    tp = int((ordered_weights[selected] * ordered_labels[selected]).sum())
    fp = int((ordered_weights[selected] * (~ordered_labels[selected])).sum())
    return tp, fp


def patient_bootstrap_delta(
    labels: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    patient: np.ndarray,
    ids: np.ndarray,
    seed: int,
    family_size: int = 4,
) -> dict[str, Any]:
    labels = np.asarray(labels, dtype=bool)
    patient = np.asarray(patient)
    unique, group = np.unique(patient, return_inverse=True)
    rng = np.random.default_rng(seed)
    draws = np.empty(BOOTSTRAPS, dtype=np.int16)
    for draw in range(BOOTSTRAPS):
        sampled = rng.integers(0, len(unique), size=len(unique))
        multiplicity_by_patient = np.bincount(sampled, minlength=len(unique))
        multiplicity = multiplicity_by_patient[group]
        negative_mass = int((multiplicity * (~labels)).sum())
        quota = int(round(0.10 * negative_mass))
        tp_a, _ = quota_metrics(labels, scores_a, quota, ids=ids, multiplicity=multiplicity)
        tp_b, _ = quota_metrics(labels, scores_b, quota, ids=ids, multiplicity=multiplicity)
        draws[draw] = tp_a - tp_b
    return {
        "draws": BOOTSTRAPS,
        "patient_clusters": int(len(unique)),
        "delta_a_minus_b_quantiles_95pct": np.quantile(draws, [0.025, 0.975]).tolist(),
        "bonferroni_interval_pct": 100 * (1 - 0.05 / family_size),
        "delta_a_minus_b_bonferroni_quantiles": np.quantile(
            draws, [0.025 / family_size, 1 - 0.025 / family_size]
        ).tolist(),
        "median": float(np.median(draws)),
    }


def evaluate(
    logits: np.ndarray,
    labels: np.ndarray,
    patients: np.ndarray,
    ids: np.ndarray,
    quota_fraction: float = 0.10,
) -> dict[str, Any]:
    truth = np.asarray(labels[:, HYP], dtype=bool)
    score = np.asarray(logits[:, HYP], dtype=np.float64)
    quota = int(round(quota_fraction * int((~truth).sum())))
    tp, fp = quota_metrics(truth, score, quota, ids=ids)
    selected = np.lexsort((np.asarray(ids).astype(str), -score))
    cum_fp = np.cumsum(~truth[selected])
    picked = selected[cum_fp <= quota]
    return {
        "records": int(len(truth)),
        "patients": int(np.unique(patients).size),
        "hyp_records": int(truth.sum()),
        "hyp_patients": int(np.unique(patients[truth]).size),
        "negative_records": int((~truth).sum()),
        "false_alarm_quota": quota,
        "hyp_average_precision": average_precision(truth, score),
        "hyp_true_positives": tp,
        "actual_false_positives": fp,
        "review_records": int(len(picked)),
        "positive_patients_detected": int(np.unique(patients[picked][truth[picked]]).size),
    }


def predict(
    model: nn.Module,
    wave: np.ndarray,
    indices: np.ndarray,
    scale: float,
    device: torch.device,
    mask_leads: np.ndarray | None = None,
) -> np.ndarray:
    model.eval()
    outputs: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(indices), BATCH_SIZE):
            batch_ix = indices[start : start + BATCH_SIZE]
            inputs = prepare_input(wave, batch_ix, scale).to(device)
            if mask_leads is not None:
                leads = torch.as_tensor(mask_leads[start : start + len(batch_ix)], device=device)
                inputs[torch.arange(len(batch_ix), device=device), leads, :] = 0.0
            outputs.append(model(inputs).float().cpu().numpy())
    return np.concatenate(outputs, axis=0)


def load_state(model: nn.Module, path: Path, device: torch.device) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    state = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    result = model.load_state_dict(state, strict=False)
    if result.missing_keys:
        raise ValueError(f"reference checkpoint is missing model parameters: {result.missing_keys}")
    unexpected = [key for key in result.unexpected_keys if not key.startswith("measure.")]
    if unexpected:
        raise ValueError(f"unexpected reference checkpoint parameters: {unexpected}")
    return checkpoint if isinstance(checkpoint, dict) else {"state_dict": state}


def save_history_csv(path: Path, history: list[dict[str, Any]]) -> None:
    fields = [
        "epoch",
        "train_loss",
        "val_loss",
        "val_hyp_average_precision",
        "val_hyp_true_positives_at_10pct_false_alarms",
        "val_actual_false_positives",
        "learning_rate",
        "epoch_seconds",
    ]
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for item in history:
            writer.writerow({key: item.get(key) for key in fields})
    temporary.replace(path)


def plot_history(path: Path, histories: dict[str, list[dict[str, Any]]]) -> Path:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        path = path.with_suffix(".svg")
        colors = {"control": "#245c86", "lead_dropout": "#b05b35"}
        width, height = 980, 390
        panels = [(60, 45, 400, 285), (535, 45, 400, 285)]
        svg = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            '<rect width="100%" height="100%" fill="white"/>',
            "<style>text{font:13px sans-serif;fill:#222}.grid{stroke:#ddd;stroke-width:1}</style>",
            '<text x="260" y="25" text-anchor="middle">Weighted BCE by epoch</text>',
            '<text x="735" y="25" text-anchor="middle">Fold-7 HYP average precision</text>',
        ]
        for x0, y0, w, h in panels:
            for frac in (0, 0.25, 0.5, 0.75, 1):
                y = y0 + frac * h
                svg.append(f'<path class="grid" d="M{x0} {y:.1f}H{x0 + w}"/>')
            svg.append(f'<path d="M{x0} {y0}V{y0 + h}H{x0 + w}" fill="none" stroke="#444"/>')
        for name, rows in histories.items():
            if not rows:
                continue
            color = colors.get(name, "#444")
            epochs = [r["epoch"] for r in rows]
            x_min, x_max = 1, max(1, max(epochs))
            for panel_i, key in enumerate(("val_loss", "val_hyp_average_precision")):
                x0, y0, w, h = panels[panel_i]
                vals = [float(r[key]) for r in rows]
                lo, hi = min(vals), max(vals)
                if hi <= lo:
                    hi = lo + 1.0
                pts = " ".join(
                    f"{x0 + (e - x_min) / max(1, x_max - x_min) * w:.1f},{y0 + h - (v - lo) / (hi - lo) * h:.1f}"
                    for e, v in zip(epochs, vals, strict=False)
                )
                svg.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.5"/>')
            svg.append(f'<text x="{70 + 150 * (list(histories).index(name))}" y="365" fill="{color}">{name}</text>')
        svg.append("</svg>")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(svg))
        return path

    figure, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for variant, history in histories.items():
        epochs = [row["epoch"] for row in history]
        axes[0].plot(epochs, [row["train_loss"] for row in history], marker="o", label=f"{variant} train")
        axes[0].plot(epochs, [row["val_loss"] for row in history], marker=".", linestyle="--", label=f"{variant} val")
        axes[1].plot(epochs, [row["val_hyp_average_precision"] for row in history], marker="o", label=variant)
    axes[0].set(xlabel="Epoch", ylabel="Weighted BCE", title="Training and validation loss")
    axes[1].set(xlabel="Epoch", ylabel="HYP average precision", title="Validation selection criterion")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def train_variant(
    variant: str,
    wave: np.ndarray,
    meta: Any,
    train_ix: np.ndarray,
    val_ix: np.ndarray,
    scale: float,
    pos_weight: torch.Tensor,
    device: torch.device,
    output_dir: Path,
    seed: int,
    encoder_initialization: Path | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    run_dir = output_dir / variant
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    order_rng = np.random.default_rng(seed)
    dropout_rng = np.random.default_rng(seed + 1)
    model = ResNet1D(in_channels=12, num_classes=5, hidden_dim=32, dropout=0.2).to(device)
    head_initialization_sha256 = tensor_state_sha256(model.head.state_dict())
    encoder_initialization_sha256 = sha256(encoder_initialization) if encoder_initialization is not None else None
    if encoder_initialization is not None:
        pretrained = torch.load(encoder_initialization, map_location="cpu", weights_only=False)
        pretrained_state = pretrained.get("model", pretrained.get("state_dict", pretrained))
        stem_state = {
            key.removeprefix("encoder.stem."): value
            for key, value in pretrained_state.items()
            if key.startswith("encoder.stem.")
        }
        layer_state = {
            key.removeprefix("encoder.layers."): value
            for key, value in pretrained_state.items()
            if key.startswith("encoder.layers.")
        }
        if not stem_state or not layer_state:
            raise ValueError(f"pretraining checkpoint has no compatible encoder: {encoder_initialization}")
        model.stem.load_state_dict(stem_state, strict=True)
        model.layers.load_state_dict(layer_state, strict=True)
        if tensor_state_sha256(model.head.state_dict()) != head_initialization_sha256:
            raise RuntimeError("loading the pretrained encoder changed the five-label classifier head")
        del pretrained, pretrained_state, stem_state, layer_state
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=1, threshold=MIN_DELTA, min_lr=1e-5
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    best_score = float("-inf")
    best_epoch = 0
    stale_epochs = 0
    history: list[dict[str, Any]] = []
    hardness = np.zeros(len(wave), dtype=np.float32)
    run_dir / "last.pt"
    best_path = run_dir / "best.pt"
    start_epoch = 0

    resume_path = run_dir / "resume.pt"
    if resume_path.exists():
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        if (
            checkpoint.get("seed") != seed
            or checkpoint.get("encoder_initialization_sha256") != encoder_initialization_sha256
            or checkpoint.get("head_initialization_sha256") != head_initialization_sha256
        ):
            raise ValueError(f"resume checkpoint initialization differs from requested run: {resume_path}")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = int(checkpoint["epoch"])
        best_score = float(checkpoint["best_score"])
        best_epoch = int(checkpoint["best_epoch"])
        stale_epochs = int(checkpoint["stale_epochs"])
        history = list(checkpoint["history"])
        if "hardness" in checkpoint:
            hardness = checkpoint["hardness"]
        order_rng.bit_generator.state = checkpoint["order_rng_state"]
        dropout_rng.bit_generator.state = checkpoint["dropout_rng_state"]
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        if device.type == "cuda" and checkpoint.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint["cuda_rng_state"]])
        random.setstate(checkpoint["python_rng_state"])

    if stale_epochs >= STOP_PATIENCE:
        start_epoch = MAX_EPOCHS
    for epoch in range(start_epoch, MAX_EPOCHS):
        model.train()
        epoch_start = time.monotonic()
        train_losses: list[float] = []
        order = order_rng.permutation(train_ix)
        hard_rows = np.zeros(len(wave), dtype=bool)
        if variant == "hard_negative" and epoch > 0:
            negatives = train_ix[np.asarray(meta["labels"][train_ix, HYP]) < 0.5]
            n_hard = max(1, int(math.ceil(HARD_NEGATIVE_FRACTION * len(negatives))))
            hardest = negatives[np.argsort(-hardness[negatives], kind="stable")[:n_hard]]
            hard_rows[hardest] = True
        for start in range(0, len(order), BATCH_SIZE):
            batch_ix = order[start : start + BATCH_SIZE]
            inputs = prepare_input(wave, batch_ix, scale)
            targets = torch.as_tensor(meta["labels"][batch_ix], dtype=torch.float32)
            if variant == "lead_dropout":
                masked = dropout_rng.random(len(batch_ix)) < DROPOUT_RATE
                if masked.any():
                    leads = dropout_rng.integers(0, 12, size=int(masked.sum()))
                    rows = np.flatnonzero(masked)
                    inputs[rows, leads, :] = 0.0
            inputs = inputs.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            if variant == "hard_negative":
                hardness[batch_ix] = torch.sigmoid(logits[:, HYP].detach()).float().cpu().numpy()
                losses = nn.functional.binary_cross_entropy_with_logits(
                    logits, targets, pos_weight=pos_weight, reduction="none"
                )
                negative = targets[:, HYP] < 0.5
                difficult = torch.as_tensor(hard_rows[batch_ix], dtype=torch.bool, device=device)
                low_weight = (1.0 - HARD_NEGATIVE_FRACTION * HARD_NEGATIVE_WEIGHT) / (1.0 - HARD_NEGATIVE_FRACTION)
                row_weight = torch.where(difficult, HARD_NEGATIVE_WEIGHT, low_weight)
                row_weight = torch.where(negative, row_weight, torch.ones_like(row_weight))
                losses[:, HYP] *= row_weight
                loss = losses.mean()
            else:
                loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))

        val_logits = predict(model, wave, val_ix, scale, device)
        val_y = np.asarray(meta["labels"][val_ix])
        val_hyp = val_y[:, HYP].astype(bool)
        val_score = average_precision(val_hyp, val_logits[:, HYP])
        val_quota = int(round(0.10 * int((~val_hyp).sum())))
        val_tp, val_fp = quota_metrics(val_hyp, val_logits[:, HYP], val_quota)
        val_loss = float(
            criterion(
                torch.as_tensor(val_logits, dtype=torch.float32, device=device),
                torch.as_tensor(val_y, dtype=torch.float32, device=device),
            )
            .detach()
            .cpu()
        )
        scheduler.step(val_score)
        learning_rate = float(optimizer.param_groups[0]["lr"])
        record = {
            "epoch": epoch + 1,
            "train_loss": float(np.mean(train_losses)),
            "val_loss": val_loss,
            "val_hyp_average_precision": val_score,
            "val_hyp_true_positives_at_10pct_false_alarms": val_tp,
            "val_actual_false_positives": val_fp,
            "learning_rate": learning_rate,
            "epoch_seconds": time.monotonic() - epoch_start,
        }
        history.append(record)
        improved = val_score > best_score + MIN_DELTA
        if improved:
            best_score = val_score
            best_epoch = epoch + 1
            stale_epochs = 0
            atomic_torch_save(
                best_path,
                {
                    "state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "epoch": epoch + 1,
                    "criterion": "fold7 HYP average precision",
                    "best_score": best_score,
                    "seed": seed,
                    "encoder_initialization_sha256": encoder_initialization_sha256,
                    "head_initialization_sha256": head_initialization_sha256,
                    "history": history,
                },
            )
        else:
            stale_epochs += 1
        atomic_torch_save(
            resume_path,
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "epoch": epoch + 1,
                "best_score": best_score,
                "best_epoch": best_epoch,
                "stale_epochs": stale_epochs,
                "history": history,
                "hardness": hardness,
                "order_rng_state": order_rng.bit_generator.state,
                "dropout_rng_state": dropout_rng.bit_generator.state,
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                "python_rng_state": random.getstate(),
                "seed": seed,
                "encoder_initialization_sha256": encoder_initialization_sha256,
                "head_initialization_sha256": head_initialization_sha256,
            },
        )
        save_history_csv(run_dir / "history.csv", history)
        print(
            json.dumps({"variant": variant, **record, "best_epoch": best_epoch, "stale_epochs": stale_epochs}),
            flush=True,
        )
        if stale_epochs >= STOP_PATIENCE:
            print(f"{variant} early_stop epoch={epoch + 1} best_epoch={best_epoch}", flush=True)
            break

    best = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best["state_dict"])
    val_logits = predict(model, wave, val_ix, scale, device)
    return {
        "best_epoch": best_epoch,
        "best_validation_hyp_ap": best_score,
        "epochs_completed": len(history),
        "history": history,
        "best_checkpoint_sha256": sha256(best_path),
        "resume_checkpoint_sha256": sha256(resume_path),
        "checkpoint_path": str(best_path),
        "resume_path": str(resume_path),
        "seed": seed,
        "encoder_initialization_sha256": encoder_initialization_sha256,
        "head_initialization_sha256": head_initialization_sha256,
        "model": model,
    }, val_logits


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--test-bundle", type=Path, required=True)
    parser.add_argument("--baseline-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=("control", "lead_dropout", "hard_negative"),
        default=("control", "lead_dropout"),
    )
    parser.add_argument("--reference-label", default="four_epoch_reference")
    args = parser.parse_args()
    root, output_dir = args.root, args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    random.seed(SEED)

    data = np.load(root / "ptb500_metadata.npz", allow_pickle=False)
    wave = np.load(root / "ptb100_signals.npy", mmap_mode="r")
    fold = data["fold"]
    patient = data["patient"]
    labels = data["labels"]
    ecg_id = data["ecg_id"]
    test = np.load(args.test_bundle, allow_pickle=False)
    if wave.shape != (8290, 12, 1000) or wave.dtype != np.int16:
        raise ValueError(f"unexpected source waveform array {wave.shape} {wave.dtype}")
    if labels.shape != (8290, 5) or len(np.unique(ecg_id)) != 8290:
        raise ValueError("unexpected source labels or duplicate ECG identifiers")
    test_wave, test_labels = test["signals"], test["labels"]
    test_patient, test_ids = test["patient"], test["ecg_id"]
    if test_wave.shape != (2129, 12, 1000) or test_wave.dtype != np.int16:
        raise ValueError("unexpected fold-8 waveforms")
    train_ix = np.flatnonzero(np.isin(fold, [1, 2, 3, 4, 5, 6]))
    val_ix = np.flatnonzero(fold == 7)
    test_ix = np.arange(len(test_patient))
    cal_ix = np.flatnonzero(fold == 9)
    if len(train_ix) != 6513 or len(val_ix) != 1077 or len(cal_ix) != 700:
        raise ValueError("source cohort counts differ from the locked patient/site split")
    if int(labels[train_ix, HYP].sum()) != 816 or int(labels[val_ix, HYP].sum()) != 121:
        raise ValueError("source HYP counts differ from the locked patient/site split")
    if len(test_ix) != 2129 or int(test_labels[:, HYP].sum()) != 268:
        raise ValueError("fold-8 labels differ from the locked test cohort")
    split_patients = [set(patient[train_ix]), set(patient[val_ix]), set(test_patient)]
    expected_patients = (5415, 890, 1854)
    if tuple(map(len, split_patients)) != expected_patients:
        raise ValueError(f"patient counts differ from the locked split: {tuple(map(len, split_patients))}")
    if any(split_patients[i] & split_patients[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("patient overlap across train, validation, and test")
    if len(np.unique(test_patient)) != 1854 or len(np.unique(test_ids)) != 2129:
        raise ValueError("fold-8 patient or ECG IDs differ from locked test cohort")
    if "site" in data and np.isin(data["site"], [1, 2]).any():
        raise ValueError("site-1/2 records remain in source metadata")
    site12_test_patients = set(test_patient[np.isin(test["site"], [1, 2])])
    if site12_test_patients & (split_patients[0] | split_patients[1]):
        raise ValueError("a site-1/2 test patient appears in train or validation")

    train_y = labels[train_ix].astype(np.float32)
    pos_weight = len(train_ix) / np.maximum(train_y.sum(axis=0), 1.0) - 1.0
    device = torch.device(args.device)
    pos_weight_t = torch.as_tensor(pos_weight, dtype=torch.float32, device=device)
    scale = float(
        np.sqrt(np.var(wave[train_ix].astype(np.float32) * 0.001, axis=2).sum(dtype=np.float64) / (len(train_ix) * 12))
    )
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("invalid source-only common scale")

    input_hashes = {
        "metadata_sha256": sha256(root / "ptb500_metadata.npz"),
        "source_signal_sha256": sha256(root / "ptb100_signals.npy"),
        "test_bundle_sha256": sha256(args.test_bundle),
        "baseline_checkpoint_sha256": sha256(args.baseline_checkpoint),
    }
    atomic_json(
        output_dir / "protocol.json",
        {
            "hypothesis": (
                "Hard-negative loss reweighting of the current top 10% source HYP-negative scores may improve queue-boundary sensitivity."
                if "hard_negative" in args.variants
                else "Randomly masking one lead in 25% of training examples may improve lead-fault robustness while preserving clean HYP ranking."
            ),
            "primary_selection": "Maximum fold-7 HYP average precision; patient groups remain disjoint.",
            "test": "Fold 8, evaluated once for each frozen finalist; previously studied in earlier PTB-XL research, so follow-up is exploratory.",
            "primary_test_contrast": f"{args.variants[-1]} minus {args.reference_label} HYP true positives at 10% of negative records",
            "paired_test_intervals": (
                "4000 patient-cluster bootstrap draws; one prespecified primary comparison"
                if len(args.variants) == 1
                else f"4000 patient-cluster bootstrap draws; Bonferroni adjustment across {len(args.variants)} contrasts"
            ),
            "training": {
                "train_folds": [1, 2, 3, 4, 5, 6],
                "validation_fold": 7,
                "test_fold": 8,
                "calibration_fold_reserved": 9,
                "max_epochs": MAX_EPOCHS,
                "batch_size": BATCH_SIZE,
                "optimizer": "AdamW lr=0.002",
                "scheduler": "ReduceLROnPlateau on fold-7 HYP AP, factor=0.5, patience=1",
                "early_stopping": {"criterion": "fold-7 HYP AP", "patience": STOP_PATIENCE, "min_delta": MIN_DELTA},
                "lead_dropout_probability": DROPOUT_RATE,
                "hard_negative_fraction": HARD_NEGATIVE_FRACTION,
                "hard_negative_weight": HARD_NEGATIVE_WEIGHT,
                "hard_negative_rule": "After epoch 1, weight the current top 10% source HYP-negative logits 3x and the rest 0.7778x; all records remain in each epoch and total negative HYP loss mass is preserved.",
                "seed": SEED,
            },
            "sizes": {
                "train": {
                    "records": len(train_ix),
                    "patients": len(split_patients[0]),
                    "hyp": int(labels[train_ix, HYP].sum()),
                },
                "validation": {
                    "records": len(val_ix),
                    "patients": len(split_patients[1]),
                    "hyp": int(labels[val_ix, HYP].sum()),
                },
                "test": {
                    "records": len(test_ix),
                    "patients": len(split_patients[2]),
                    "hyp": int(test_labels[:, HYP].sum()),
                },
                "calibration": {
                    "records": len(cal_ix),
                    "patients": len(np.unique(patient[cal_ix])),
                    "hyp": int(labels[cal_ix, HYP].sum()),
                },
            },
            "source_site_1_2_records_outside_test": 0,
            "test_site_1_2_records": int(np.isin(test["site"], [1, 2]).sum()),
            "source_hashes": input_hashes,
        },
    )

    # Preserve and evaluate the prior four-epoch, seed-42 comparator.
    old = ResNet1D(in_channels=12, num_classes=5, hidden_dim=32, dropout=0.2).to(device)
    load_state(old, args.baseline_checkpoint, device)
    old_val_logits = predict(old, wave, val_ix, scale, device)
    old_test_logits = predict(old, test_wave, np.arange(len(test_patient)), scale, device)
    test_order = np.argsort(test_ids.astype(str), kind="stable")
    masked_leads = np.empty(len(test_ids), dtype=np.int64)
    masked_leads[test_order] = np.arange(len(test_ids)) % 12
    old_masked_logits = (
        predict(old, test_wave, np.arange(len(test_patient)), scale, device, masked_leads)
        if args.reference_label == "four_epoch_reference" or "lead_dropout" in args.variants
        else None
    )
    old_val = evaluate(old_val_logits, labels[val_ix], patient[val_ix], ecg_id[val_ix])
    old_test = evaluate(old_test_logits, test_labels, test_patient, test_ids)
    del old
    if device.type == "cuda":
        torch.cuda.empty_cache()

    reports: dict[str, Any] = {
        args.reference_label: {
            "checkpoint": str(args.baseline_checkpoint),
            "validation": old_val,
            "test": old_test,
            **(
                {"test_one_lead_masked": evaluate(old_masked_logits, test_labels, test_patient, test_ids)}
                if old_masked_logits is not None
                else {}
            ),
        }
    }
    histories: dict[str, list[dict[str, Any]]] = {}
    finalists: dict[str, tuple[dict[str, Any], np.ndarray, np.ndarray]] = {}
    for variant in args.variants:
        summary, val_logits = train_variant(
            variant, wave, data, train_ix, val_ix, scale, pos_weight_t, device, output_dir, SEED
        )
        model = summary.pop("model")
        test_logits = predict(model, test_wave, np.arange(len(test_patient)), scale, device)
        masked_logits = (
            predict(model, test_wave, np.arange(len(test_patient)), scale, device, masked_leads)
            if variant == "lead_dropout" or args.reference_label == "adaptive_control"
            else None
        )
        summary["validation"] = evaluate(val_logits, labels[val_ix], patient[val_ix], ecg_id[val_ix])
        summary["test"] = evaluate(test_logits, test_labels, test_patient, test_ids)
        if masked_logits is not None:
            summary["test_one_lead_masked"] = evaluate(masked_logits, test_labels, test_patient, test_ids)
        histories[variant] = summary["history"]
        finalists[variant] = (
            summary,
            test_logits[:, HYP],
            masked_logits[:, HYP] if masked_logits is not None else None,
        )
        if masked_logits is not None:
            summary["masked_test_hyp_scores"] = masked_logits[:, HYP].tolist()
        reports[variant] = summary
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    comparison: dict[str, Any] = {}
    reference_scores = old_test_logits[:, HYP]
    comparisons = {f"{variant}_minus_{args.reference_label}": finalists[variant][1] for variant in args.variants}
    baselines = {name: reference_scores for name in comparisons}
    for offset, (name, scores) in enumerate(comparisons.items()):
        comparison[name] = patient_bootstrap_delta(
            test_labels[:, HYP].astype(bool),
            scores,
            baselines[name],
            test_patient,
            test_ids,
            SEED + 100 + offset,
            family_size=len(comparisons),
        )
    reports["paired_test_comparisons"] = comparison
    # Preserve only aggregate stress-test outcomes in the report.
    for variant in args.variants:
        reports[variant].pop("masked_test_hyp_scores", None)
    for name, (_, _scores, masked_scores) in finalists.items():
        if name == "lead_dropout" or args.reference_label == "adaptive_control":
            comparison[f"{name}_minus_{args.reference_label}_one_lead_masked"] = patient_bootstrap_delta(
                test_labels[:, HYP].astype(bool),
                masked_scores,
                old_masked_logits[:, HYP],
                test_patient,
                test_ids,
                SEED + 200,
            )
    reports["protocol"] = json.loads((output_dir / "protocol.json").read_text())
    atomic_json(output_dir / "result.json", reports)
    plot_path = plot_history(output_dir / "learning_curve.png", histories)
    print(
        json.dumps(
            {
                "result": str(output_dir / "result.json"),
                "plot": str(plot_path),
                "reference_test": old_test,
                "candidate_best_epochs": {variant: reports[variant]["best_epoch"] for variant in args.variants},
                "candidate_tests": {variant: reports[variant]["test"] for variant in args.variants},
                "paired_test_comparisons": comparison,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
