from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ecg_reliability.data.dataset import CachedECGDataset
from ecg_reliability.evaluation.calibration_metrics import compute_calibration_report
from ecg_reliability.evaluation.metrics import compute_classification_metrics
from ecg_reliability.evaluation.reports import save_json
from ecg_reliability.evaluation.thresholding import sigmoid
from ecg_reliability.performance.device import configure_torch_runtime, resolve_device
from ecg_reliability.robustness.evaluate_robustness import evaluate_under_perturbations
from ecg_reliability.runtime import load_runtime_config, load_torch_model, model_name_from_config
from ecg_reliability.training.augmentations import AUGMENTATION_PROFILES
from ecg_reliability.training.train_torch import fit_torch_model


def _load_val_batch(manifest_path: str, limit: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    dataset = CachedECGDataset(manifest_path, split="val", limit=limit)
    loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)
    signals_all, labels_all = [], []
    for signals, labels, _ in loader:
        signals_all.append(signals.numpy())
        labels_all.append(labels.numpy())
    return np.concatenate(signals_all, axis=0), np.concatenate(labels_all, axis=0)


def _validation_stress_specs(seed: int, sampling_rate: int) -> dict[str, dict[str, Any]]:
    return {
        "gaussian_noise": {"std": 0.02, "seed": seed},
        "baseline_wander": {"amplitude": 0.05, "frequency_hz": 0.33, "sampling_rate": sampling_rate},
        "lead_dropout_single": {"lead_index": 0},
        "random_1_lead_dropout": {"type": "lead_dropout_random", "num_leads": 1, "seed": seed + 1000},
        "partial_flatline": {"type": "partial_flatline", "fraction": 0.5, "seed": seed + 5000},
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validation-only (fold 9) augmentation profile sweep without touching held-out test fold 10."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--model-name", default=None)
    parser.add_argument(
        "--profiles",
        nargs="+",
        default=list(AUGMENTATION_PROFILES.keys()),
        choices=list(AUGMENTATION_PROFILES.keys()),
    )
    parser.add_argument("--out-dir", default="outputs/augmentation_sweep")
    parser.add_argument("--max-val-records", type=int, default=None)
    args = parser.parse_args()

    base_config = load_runtime_config(args.config, args.override)
    model_name = model_name_from_config(base_config, args.model_name)
    if model_name == "xgboost":
        raise ValueError("Augmentation sweep supports PyTorch ECG models only.")

    device = resolve_device(base_config["training"]["device"])
    configure_torch_runtime(base_config)
    manifest_path = base_config["data"]["cache_manifest_path"]
    limit = base_config["data"].get("debug_max_records")
    val_signals, val_labels = _load_val_batch(
        manifest_path,
        limit=args.max_val_records if args.max_val_records is not None else limit,
    )
    stress_specs = _validation_stress_specs(
        seed=int(base_config["project"]["seed"]),
        sampling_rate=int(base_config["data"]["sampling_rate"]),
    )

    out_root = Path(args.out_dir) / model_name
    out_root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    for profile in args.profiles:
        cfg = copy.deepcopy(base_config)
        cfg["model"]["name"] = model_name
        cfg["training"]["augmentation"] = {
            "profile": profile,
            "p": AUGMENTATION_PROFILES[profile]["p"],
            "seed": int(base_config["project"]["seed"]),
        }
        profile_dir = out_root / profile
        fit_torch_model(
            config=cfg,
            manifest_path=manifest_path,
            output_dir=profile_dir,
            limit_train=limit,
            limit_val=limit,
        )
        model, _ = load_torch_model(profile_dir / "best.pt", device=device)

        def predict_proba(batch: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                logits = model(torch.tensor(batch, dtype=torch.float32, device=device)).cpu().numpy()
            return sigmoid(logits)

        clean_probs = predict_proba(val_signals)
        clean_metrics = compute_classification_metrics(val_labels, clean_probs)
        clean_cal = compute_calibration_report(val_labels, clean_probs)
        stress = evaluate_under_perturbations(val_signals, val_labels, predict_proba, stress_specs)
        mean_perturbed_auroc = float(
            np.mean([stress[name]["classification"]["macro_auroc"] for name in stress_specs])
        )
        mean_delta_auroc = float(
            np.mean([stress[name]["delta"]["delta_macro_auroc"] for name in stress_specs])
        )
        # Selection criterion: prioritize clean validation macro AUROC with a secondary tie-break on perturbed AUROC
        composite_val_score = float(0.7 * clean_metrics["macro_auroc"] + 0.3 * mean_perturbed_auroc)
        rows.append(
            {
                "profile": profile,
                "val_clean_macro_auroc": float(clean_metrics["macro_auroc"]),
                "val_clean_macro_auprc": float(clean_metrics["macro_auprc"]),
                "val_clean_macro_brier": float(clean_cal["macro_brier"]),
                "val_mean_perturbed_macro_auroc": mean_perturbed_auroc,
                "val_mean_delta_macro_auroc": mean_delta_auroc,
                "composite_val_score": composite_val_score,
                "checkpoint_path": str(profile_dir / "best.pt"),
            }
        )

    rows_sorted = sorted(rows, key=lambda r: (r["composite_val_score"], r["val_clean_macro_auroc"]), reverse=True)
    selected = rows_sorted[0]
    summary = {
        "model_name": model_name,
        "selection_split": "val_only_fold_9",
        "test_fold_touched": False,
        "selected_profile": selected["profile"],
        "selected_metrics": selected,
        "candidates": rows_sorted,
    }
    pd.DataFrame(rows_sorted).to_csv(out_root / "augmentation_sweep_val.csv", index=False)
    save_json(out_root / "augmentation_sweep_val.json", summary)
    summary_dir = Path("outputs/summary")
    summary_dir.mkdir(parents=True, exist_ok=True)
    save_json(summary_dir / "augmentation_sweep.json", summary)
    print(f"Selected validation augmentation profile for {model_name}: {selected['profile']}")


if __name__ == "__main__":
    main()
