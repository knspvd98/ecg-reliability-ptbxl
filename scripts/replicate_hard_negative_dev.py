"""Seed-43 development replication of hard-negative HYP reweighting."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
from pathlib import Path

import numpy as np
import torch


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--trainer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    spec = importlib.util.spec_from_file_location("ptb100_trainer", args.trainer)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load the frozen training implementation")
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)

    torch.set_num_threads(4)
    torch.manual_seed(43)
    random.seed(43)
    data = np.load(args.root / "ptb500_metadata.npz", allow_pickle=False)
    wave = np.load(args.root / "ptb100_signals.npy", mmap_mode="r")
    fold, patient, labels = data["fold"], data["patient"], data["labels"]
    ids = data["ecg_id"]
    train = np.flatnonzero(np.isin(fold, [1, 2, 3, 4, 5, 6]))
    val = np.flatnonzero(fold == 7)
    if (len(train), len(np.unique(patient[train])), int(labels[train, 4].sum())) != (6513, 5415, 816):
        raise ValueError("Source training split differs from the locked protocol")
    if (len(val), len(np.unique(patient[val])), int(labels[val, 4].sum())) != (1077, 890, 121):
        raise ValueError("Validation split differs from the locked protocol")
    if set(patient[train]) & set(patient[val]):
        raise ValueError("Patient overlap between training and validation")

    scale = float(
        np.sqrt(np.var(wave[train].astype(np.float32) * 0.001, axis=2).sum(dtype=np.float64) / (len(train) * 12))
    )
    weights = len(train) / np.maximum(labels[train].astype(np.float32).sum(0), 1.0) - 1.0
    device = torch.device("cuda")
    pos_weight = torch.as_tensor(weights, dtype=torch.float32, device=device)
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = {
        "purpose": "Seed replication on source folds only; fold 7 is the frozen development/selection cohort.",
        "seed": 43,
        "train_folds": [1, 2, 3, 4, 5, 6],
        "validation_fold": 7,
        "test_fold_8_accessed": False,
        "train": {
            "records": len(train),
            "patients": len(
                np.unique(patient[train]),
            ),
            "hyp": int(labels[train, 4].sum()),
        },
        "validation": {"records": len(val), "patients": len(np.unique(patient[val])), "hyp": int(labels[val, 4].sum())},
        "same_optimizer_scheduler_early_stop_and_epoch_cap": True,
        "contrast": "hard-negative reweighting versus uniform full-budget control at seed 43",
        "hard_negative_rule": "After epoch 1, weight top 10% of source HYP-negative scores 3x and remaining negatives 0.7778x; all records remain each epoch.",
        "trainer_sha256": sha(args.trainer),
        "metadata_sha256": sha(args.root / "ptb500_metadata.npz"),
        "signal_sha256": sha(args.root / "ptb100_signals.npy"),
        "interval_interpretation": "Development-only paired patient resampling is descriptive because fold 7 also selects the best epoch.",
    }
    trainer.atomic_json(args.output / "protocol.json", protocol)
    outcomes = {}
    logits = {}
    histories = {}
    for variant in ("control", "hard_negative"):
        summary, pred = trainer.train_variant(
            variant, wave, data, train, val, scale, pos_weight, device, args.output, 43
        )
        model = summary.pop("model")
        logits[variant] = pred[:, trainer.HYP]
        histories[variant] = summary["history"]
        outcomes[variant] = {
            "best_epoch": summary["best_epoch"],
            "best_validation_hyp_ap": summary["best_validation_hyp_ap"],
            "epochs_completed": summary["epochs_completed"],
            "validation": trainer.evaluate(pred, labels[val], patient[val], ids[val]),
            "best_checkpoint_sha256": summary["best_checkpoint_sha256"],
            "resume_checkpoint_sha256": summary["resume_checkpoint_sha256"],
        }
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    paired = trainer.patient_bootstrap_delta(
        labels[val, trainer.HYP].astype(bool),
        logits["hard_negative"],
        logits["control"],
        patient[val],
        ids[val],
        seed=143,
        family_size=1,
    )
    trainer.atomic_json(
        args.output / "result.json",
        {
            "protocol": protocol,
            "models": outcomes,
            "hard_negative_minus_control": paired,
            "test_evaluation": "Not run. Fold 8 remains untouched in this replication.",
        },
    )
    trainer.plot_history(args.output / "learning_curve.png", histories)
    print(json.dumps({"models": outcomes, "paired": paired}, indent=2), flush=True)


if __name__ == "__main__":
    main()
