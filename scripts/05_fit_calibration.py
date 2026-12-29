from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from ecg_reliability.calibration.apply import (
    apply_calibrator,
    cross_fit,
    load_calibrator,
    save_calibrator,
    select_best_method,
)
from ecg_reliability.calibration.evidence import digest, read_bundle, validate
from ecg_reliability.evaluation.calibration_metrics import compute_calibration_report
from ecg_reliability.evaluation.reports import save_json
from ecg_reliability.io import read_table
from ecg_reliability.runtime import load_runtime_config, model_name_from_config


def run(root, model, config, stage, weights=None):
    folder = root / "calibration" / model
    predictions = root / "predictions" / model
    index = read_table(config["data"]["index_path"])
    bins = int(config["calibration"]["num_bins"])
    partial = bool(config["data"].get("debug_max_records"))
    val = read_bundle(predictions / "raw/val")
    patients = validate(val, index, "val", partial=partial)
    methods = config["calibration"]["methods"]
    lock = folder / "lock.json"
    reports = folder / "reports.json"
    inputs = {k: digest(predictions / "raw/val" / f"{k}.npy") for k in val}
    inputs["patient_groups"] = hashlib.sha256(json.dumps(patients.tolist()).encode()).hexdigest()
    if stage != "locked":
        folder.mkdir(parents=True, exist_ok=True)
        results = cross_fit(methods, val["logits"], val["labels"], patients, bins, weights)
        best = select_best_method(results)
        lock.unlink(missing_ok=True)
        (folder / "test_reports.json").unlink(missing_ok=True)
        save_json(reports, dict(best_method=best, **{m: r["report"] for m, r in results.items()}))
        hashes = {}
        for method, result in results.items():
            path = folder / f"{method}.pkl"
            save_calibrator(path, method, result["calibrator"], result["report"])
            hashes[method] = digest(path)
            write_bundle(predictions, method, "val", val, result["oof"])
        save_json(
            lock,
            dict(
                bins=bins,
                reports=digest(reports),
                inputs=inputs,
                hashes=hashes,
                methods=methods,
                selection="patient_group_oof_macro_brier",
            ),
        )
        save_json(
            folder / "leakage_report.json",
            dict(
                calibration_fit_split="val",
                calibration_selection_split="val",
                test_used_for_fitting=False,
                test_used_for_method_selection=False,
                selected_method=best,
                val_n=len(patients),
                debug_not_scientific=partial,
            ),
        )
        print(f"{model} grouped validation: {best}")
    if stage == "development":
        return
    contract = json.loads(lock.read_text())
    if (
        inputs != contract["inputs"]
        or bins != contract["bins"]
        or methods != contract["methods"]
        or digest(reports) != contract["reports"]
    ):
        raise ValueError("Development evidence changed")
    test = read_bundle(predictions / "raw/test")
    validate(test, index, "test", partial=partial)
    held = {"selected_method_from_val": json.loads(reports.read_text())["best_method"]}
    for method, expected in contract["hashes"].items():
        path = folder / f"{method}.pkl"
        if digest(path) != expected:
            raise ValueError("Calibrator mismatch")
        fitted = load_calibrator(path)["calibrator"]
        p = test["probabilities"] if method == "raw" else apply_calibrator(fitted, test["logits"])
        p = write_bundle(predictions, method, "test", test, p)
        held[method] = compute_calibration_report(test["labels"], p, bins)
    save_json(folder / "test_reports.json", held)
    save_json(
        folder / "test_evidence.json",
        {
            "lock": digest(lock),
            "raw": {k: digest(predictions / "raw/test" / f"{k}.npy") for k in test},
            "methods": {
                m: digest(predictions / "calibrated" / m / "test/probabilities.npy") for m in contract["hashes"]
            },
        },
    )


def write_bundle(root, method, split, bundle, probabilities):
    folder = root / "calibrated" / method / split
    folder.mkdir(parents=True, exist_ok=True)
    p = probabilities.astype(np.float32)
    for key, values in dict(bundle, probabilities=p).items():
        np.save(folder / f"{key}.npy", values)
    return p


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--model-name")
    parser.add_argument("--stage", choices=["development", "locked", "both"], default="both")
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    parser.add_argument("--positive-weights", type=float, nargs=5)
    args = parser.parse_args()
    cfg = load_runtime_config(args.config, args.override)
    run(args.root, model_name_from_config(cfg, args.model_name), cfg, args.stage, args.positive_weights)
