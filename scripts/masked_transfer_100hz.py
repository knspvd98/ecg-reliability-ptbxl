"""Masked-fragment pretraining and matched PTB-XL HYP transfer experiment."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ecg_reliability.models.resnet1d import ResNet1D

HYP = 4
BATCH = 64
PRETRAIN_STEPS = 1200
MAX_EPOCHS = 20
PATIENCE = 4
MIN_DELTA = 1e-4


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    torch.save(obj, tmp)
    tmp.replace(path)


def norm(wave: np.ndarray, ix: np.ndarray, scale: float) -> torch.Tensor:
    x = np.asarray(wave[ix], dtype=np.float32) * 0.001
    x -= x.mean(axis=2, keepdims=True)
    x /= scale
    return torch.from_numpy(x)


def ap(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y, bool)
    ix = np.argsort(-score, kind="stable")
    c = np.cumsum(y[ix]) / np.arange(1, len(ix) + 1)
    return float(c[y[ix]].sum() / max(1, y.sum()))


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MaskedResNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = ResNet1D(in_channels=12, num_classes=1, hidden_dim=32, dropout=0.2)
        self.decoder = nn.Sequential(
            nn.Conv1d(64, 64, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(64, 32, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(32, 12, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encoder.layers(self.encoder.stem(x))
        x = F.interpolate(x, size=1000, mode="linear", align_corners=False)
        return self.decoder(x)


def masked_batch(x: torch.Tensor, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    n, _, length = x.shape
    masked = torch.zeros((n, 1, length), dtype=torch.bool, device=x.device)
    for row in range(n):
        span = int(rng.integers(100, 251))
        start = int(rng.integers(0, length - span + 1))
        masked[row, :, start : start + span] = True
    corrupted = x.masked_fill(masked, 0.0)
    return corrupted, masked.expand_as(x)


def pretrain(
    name: str,
    mode: str,
    ptb: np.ndarray,
    external: np.ndarray,
    train_ix: np.ndarray,
    keep: np.ndarray,
    scale: float,
    out: Path,
    device: torch.device,
    steps: int,
    seed: int,
) -> dict[str, object]:
    run = out / "pretrain" / name
    run.mkdir(parents=True, exist_ok=True)
    checkpoint = run / "resume.pt"
    seed_all(seed)
    rng = np.random.default_rng(seed + 81)
    model = MaskedResNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    start = 0
    losses: list[dict[str, float]] = []
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start = int(state["step"])
        losses = state["history"]
        rng.bit_generator.state = state["numpy_rng"]
        torch.set_rng_state(state["torch_rng"].cpu())
        if device.type == "cuda" and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all([rng_state.cpu() for rng_state in state["cuda_rng"]])
    model.train()
    tic = time.monotonic()
    for step in range(start, steps):
        if mode == "ptb":
            rows = rng.choice(train_ix, BATCH, replace=True)
            batch = norm(ptb, rows, scale)
        else:
            half = BATCH // 2
            rows = rng.choice(train_ix, half, replace=True)
            extra = rng.choice(keep, BATCH - half, replace=True)
            a = norm(ptb, rows, scale)
            b = norm(external, extra, scale)
            batch = torch.cat([a, b], dim=0)
            batch = batch[torch.as_tensor(rng.permutation(BATCH))]
        batch = batch.to(device, non_blocking=True)
        inp, mask = masked_batch(batch, rng)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(inp)
        loss = ((prediction - batch).square() * mask).sum() / mask.sum().clamp_min(1)
        loss.backward()
        optimizer.step()
        if (step + 1) % 50 == 0 or step + 1 == steps:
            item = {"step": float(step + 1), "loss": float(loss.detach()), "elapsed_seconds": time.monotonic() - tic}
            losses.append(item)
            save(
                checkpoint,
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": step + 1,
                    "history": losses,
                    "numpy_rng": rng.bit_generator.state,
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                    "mode": mode,
                    "seed": seed,
                    "scale": scale,
                },
            )
            with (run / "history.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["step", "loss", "elapsed_seconds"])
                writer.writeheader()
                writer.writerows(losses)
            print(json.dumps({"phase": "pretrain", "variant": name, **item}), flush=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    final = torch.load(checkpoint, map_location="cpu", weights_only=False)
    return {
        "checkpoint": str(checkpoint),
        "steps": int(final["step"]),
        "checkpoint_sha256": sha(checkpoint),
        "elapsed_seconds": time.monotonic() - tic,
        "last_loss": losses[-1]["loss"] if losses else None,
    }


def finetune(
    name: str,
    pretrain_path: Path,
    ptb: np.ndarray,
    meta: np.lib.npyio.NpzFile,
    train_ix: np.ndarray,
    val_ix: np.ndarray,
    cal_ix: np.ndarray,
    test_wave: np.ndarray,
    scale: float,
    out: Path,
    device: torch.device,
    seed: int,
) -> dict[str, object]:
    run = out / "finetune" / name
    run.mkdir(parents=True, exist_ok=True)
    resume = run / "resume.pt"
    best_path = run / "best.pt"
    seed_all(seed)
    model = ResNet1D(in_channels=12, num_classes=1, hidden_dim=32, dropout=0.2).to(device)
    ssl = torch.load(pretrain_path, map_location=device, weights_only=False)
    model.stem.load_state_dict(
        {k[len("encoder.stem.") :]: v for k, v in ssl["model"].items() if k.startswith("encoder.stem.")}, strict=True
    )
    model.layers.load_state_dict(
        {k[len("encoder.layers.") :]: v for k, v in ssl["model"].items() if k.startswith("encoder.layers.")},
        strict=True,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=1, threshold=MIN_DELTA, min_lr=1e-5
    )
    y = np.asarray(meta["labels"], dtype=np.float32)[:, HYP]
    pos_weight = float((len(train_ix) - y[train_ix].sum()) / max(y[train_ix].sum(), 1))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    best = -float("inf")
    best_epoch = 0
    stale = 0
    history: list[dict[str, float]] = []
    start = 0
    rng = np.random.default_rng(seed + 7)
    if resume.exists():
        state = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start = int(state["epoch"])
        best = float(state["best"])
        best_epoch = int(state["best_epoch"])
        stale = int(state["stale"])
        history = state["history"]
        rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch_rng"].cpu())
        if device.type == "cuda" and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all([rng_state.cpu() for rng_state in state["cuda_rng"]])
    for epoch in range(start, MAX_EPOCHS):
        model.train()
        tic = time.monotonic()
        losses: list[float] = []
        order = rng.permutation(train_ix)
        for lo in range(0, len(order), BATCH):
            ix = order[lo : lo + BATCH]
            x = norm(ptb, ix, scale).to(device)
            target = torch.as_tensor(y[ix], device=device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x).squeeze(-1)
            loss = criterion(logits, target)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        scores = []
        with torch.inference_mode():
            for lo in range(0, len(val_ix), BATCH):
                ix = val_ix[lo : lo + BATCH]
                scores.extend(model(norm(ptb, ix, scale).to(device)).squeeze(-1).cpu().numpy().tolist())
        val_ap = ap(y[val_ix], np.asarray(scores))
        scheduler.step(val_ap)
        row = {
            "epoch": float(epoch + 1),
            "train_loss": float(np.mean(losses)),
            "val_hyp_ap": val_ap,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "seconds": time.monotonic() - tic,
        }
        history.append(row)
        improved = val_ap > best + MIN_DELTA
        if improved:
            best = val_ap
            best_epoch = epoch + 1
            stale = 0
            save(
                best_path,
                {
                    "state_dict": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "epoch": epoch + 1,
                    "selection": "maximum fold-7 HYP average precision",
                    "best_ap": best,
                    "pretrain_sha256": sha(pretrain_path),
                    "history": history,
                },
            )
        else:
            stale += 1
        save(
            resume,
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch + 1,
                "best": best,
                "best_epoch": best_epoch,
                "stale": stale,
                "history": history,
                "rng": rng.bit_generator.state,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                "pretrain_sha256": sha(pretrain_path),
            },
        )
        with (run / "history.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        print(
            json.dumps({"phase": "finetune", "variant": name, **row, "best_epoch": best_epoch, "stale": stale}),
            flush=True,
        )
        if stale >= PATIENCE:
            break
    best_state = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best_state["state_dict"])
    model.eval()

    def infer(wave: np.ndarray) -> np.ndarray:
        result: list[np.ndarray] = []
        with torch.inference_mode():
            for lo in range(0, len(wave), BATCH):
                ix = np.arange(lo, min(lo + BATCH, len(wave)))
                # `wave` here is a compact external array, not an index into PTB.
                x = np.asarray(wave[ix], dtype=np.float32) * 0.001
                x -= x.mean(axis=2, keepdims=True)
                x /= scale
                result.append(model(torch.from_numpy(x).to(device)).squeeze(-1).cpu().numpy())
        return np.concatenate(result)

    np.asarray(scores, dtype=np.float32)
    cal_scores: list[float] = []
    with torch.inference_mode():
        for lo in range(0, len(cal_ix), BATCH):
            ix = cal_ix[lo : lo + BATCH]
            cal_scores.extend(model(norm(ptb, ix, scale).to(device)).squeeze(-1).cpu().numpy().tolist())
    cutoff = float(np.quantile(np.asarray(cal_scores)[y[cal_ix] == 0], 0.90, method="linear"))
    test_scores: list[np.ndarray] = []
    with torch.inference_mode():
        for lo in range(0, len(test_wave), BATCH):
            ix = np.arange(lo, min(lo + BATCH, len(test_wave)))
            x = norm(test_wave, ix, scale).to(device)
            test_scores.append(model(x).squeeze(-1).cpu().numpy())
    test_score = np.concatenate(test_scores)
    np.savez_compressed(run / "fold8-scores.npz", hyp_logit=test_score, cutoff=np.float32(cutoff))
    return {
        "best_epoch": best_epoch,
        "best_fold7_ap": best,
        "cutoff_fold9_protocol": cutoff,
        "checkpoint": str(best_path),
        "checkpoint_sha256": sha(best_path),
        "resume_checkpoint_sha256": sha(resume),
        "fold8_score_path": str(run / "fold8-scores.npz"),
        "fold8_score_sha256": sha(run / "fold8-scores.npz"),
        "history": history,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--external", type=Path, required=True)
    p.add_argument("--keep", type=Path, required=True)
    p.add_argument("--test", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=PRETRAIN_STEPS)
    p.add_argument(
        "--arms",
        choices=("both", "mixed"),
        default="both",
        help="run both matched arms or only a replacement mixed arm using the same protocol",
    )
    p.add_argument("--benchmark-only", action="store_true")
    p.add_argument("--seed", type=int, default=611)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    torch.set_num_threads(4)
    device = torch.device(args.device)
    data = np.load(args.root / "ptb500_metadata.npz", allow_pickle=False)
    wave = np.load(args.root / "ptb100_signals.npy", mmap_mode="r")
    extra = np.load(args.external, mmap_mode="r")
    keep = np.load(args.keep, allow_pickle=False)
    fold = data["fold"]
    train_ix = np.flatnonzero(np.isin(fold, [1, 2, 3, 4, 5, 6]))
    val_ix = np.flatnonzero(fold == 7)
    cal_ix = np.flatnonzero(fold == 9)
    test = np.load(args.test, allow_pickle=False)
    test_wave = test["signals"]
    if wave.shape != (8290, 12, 1000) or extra.shape[1:] != (12, 1000) or test_wave.shape != (2129, 12, 1000):
        raise ValueError(f"unexpected waveform shapes: {wave.shape}, {extra.shape}, {test_wave.shape}")
    if len(train_ix) != 6513 or len(np.unique(data["patient"][train_ix])) != 5415:
        raise ValueError("PTB-XL fold 1-6 patient/site cohort changed")
    if len(val_ix) != 1077 or int(data["labels"][val_ix, HYP].sum()) != 121:
        raise ValueError("PTB-XL fold-7 validation cohort changed")
    if len(cal_ix) != 700 or int(data["labels"][train_ix, HYP].sum()) != 816:
        raise ValueError("PTB-XL train or fold-9 calibration cohort changed")
    if "site" in data.files and np.isin(data["site"], [1, 2]).any():
        raise ValueError("held-out PTB-XL institutions remain in source metadata")
    patient_sets = [set(data["patient"][ix]) for ix in (train_ix, val_ix, cal_ix)]
    patient_sets.append(set(test["patient"]))
    if any(
        patient_sets[i] & patient_sets[j] for i in range(len(patient_sets)) for j in range(i + 1, len(patient_sets))
    ):
        raise ValueError("patient overlap across PTB-XL train/validation/calibration/test")
    scale = float(
        np.sqrt(np.var(wave[train_ix].astype(np.float32) * 0.001, axis=2).sum(dtype=np.float64) / (len(train_ix) * 12))
    )
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = {
        "hypothesis": "Contiguous masked-fragment reconstruction on an independent ECG source improves cross-source HYP ranking beyond matched PTB-only masked pretraining and the long-run supervised ResNet baseline.",
        "additional_source": "Ningbo First Hospital only (PhysioNet ecg-arrhythmia v1.0.0 records JS10647-JS45551); Chapman-Shaoxing/SPH records excluded; waveform-only, 100-Hz μV, exact waveform duplicates screened against PTB-XL.",
        "ptb_pretrain_records": len(train_ix),
        "ptb_pretrain_patients": len(np.unique(data["patient"][train_ix])),
        "ptb_finetune_records": len(train_ix),
        "ptb_finetune_patients": len(np.unique(data["patient"][train_ix])),
        "validation_records": len(val_ix),
        "validation_patients": len(np.unique(data["patient"][val_ix])),
        "external_source_rows_after_dedup": int(len(keep)),
        "pretrain_steps_each": args.steps,
        "batch_size": BATCH,
        "pretrain_optimizer": "AdamW lr=0.001",
        "fine_tune_optimizer": "AdamW lr=0.002",
        "selection": "maximum fold-7 HYP average precision; early stopping patience 4; calibration fold 9 held for source-only 90% specificity cutoff",
        "held_out": ["PTB-XL site 1 and site 2", "SPH", "Georgia"],
        "test_cohort": "PTB-XL fold 8 plus preregistered SPH and Georgia records; previously used external cohorts are exploratory",
        "input_hashes": {
            "ptb_wave": sha(args.root / "ptb100_signals.npy"),
            "ptb_meta": sha(args.root / "ptb500_metadata.npz"),
            "additional_wave": sha(args.external),
            "keep_index": sha(args.keep),
            "fold8": sha(args.test),
            "baseline": sha(args.baseline),
        },
    }
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    seed_all(args.seed)
    reports: dict[str, object] = {"protocol": protocol}
    arms = (("ptb_masked", "ptb"), ("mixed_masked", "mixed"))
    if args.arms == "mixed":
        arms = (arms[1],)
    for name, mode in arms:
        pre_steps = 25 if args.benchmark_only else args.steps
        pre = pretrain(name, mode, wave, extra, train_ix, keep, scale, args.output, device, pre_steps, args.seed)
        reports[name + "_pretrain"] = pre
        if args.benchmark_only:
            continue
        ft = finetune(
            name,
            args.output / "pretrain" / name / "resume.pt",
            wave,
            data,
            train_ix,
            val_ix,
            cal_ix,
            test_wave,
            scale,
            args.output,
            device,
            args.seed,
        )
        reports[name + "_finetune"] = ft
        (args.output / "results.partial.json").write_text(json.dumps(reports, indent=2) + "\n")
    if args.benchmark_only:
        (args.output / "benchmark.json").write_text(json.dumps(reports, indent=2) + "\n")
        print(json.dumps({"benchmark_only": True, "output": str(args.output)}), flush=True)
        return
    baseline = ResNet1D(in_channels=12, num_classes=5, hidden_dim=32, dropout=0.2).to(device)
    ckpt = torch.load(args.baseline, map_location=device, weights_only=False)
    baseline.load_state_dict(ckpt.get("state_dict", ckpt), strict=False)
    baseline.eval()
    logits: list[np.ndarray] = []
    with torch.inference_mode():
        for lo in range(0, len(test_wave), BATCH):
            ix = np.arange(lo, min(lo + BATCH, len(test_wave)))
            logits.append(baseline(norm(test_wave, ix, scale).to(device)).cpu().numpy()[:, HYP])
    np.savez_compressed(args.output / "baseline-fold8-scores.npz", hyp_logit=np.concatenate(logits))
    reports["baseline"] = {
        "checkpoint": str(args.baseline),
        "checkpoint_sha256": sha(args.baseline),
        "fold8_score_path": str(args.output / "baseline-fold8-scores.npz"),
    }
    (args.output / "results.json").write_text(json.dumps(reports, indent=2) + "\n")
    print(json.dumps({"complete": True, "output": str(args.output), "baseline_sha256": sha(args.baseline)}), flush=True)


if __name__ == "__main__":
    main()
