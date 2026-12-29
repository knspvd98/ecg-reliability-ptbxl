"""Evaluate the frozen EchoNext queue policies on a local MIMIC score export."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from shd_screening import diagnostics, evaluate, mix

NAMES = ["lvef_lte_45", "lvwt_gte_13", "pasp_gte_45"]
PRESENT = ["lvef_present", "lvwt_present", "trgrad_present"]
MODEL_COLUMNS = [0, 1, 9, 11]
PRIMARY_QUOTA = 0.10


def compare(frame, predictions, policy, draws):
    labels = frame[["shd", *NAMES]].to_numpy(dtype=int)
    arms = {
        str(weight): mix(predictions[:, MODEL_COLUMNS], policy["prevalence"], weight) for weight in policy["weights"]
    }
    if len(frame) < 20 or len(np.unique(labels[:, 0])) < 2:
        return {"patients": len(frame), "status": "insufficient outcomes"}
    result = {"patients": len(frame), "composite": diagnostics(labels[:, 0], predictions[:, -1]), "policies": {}}
    ref = arms["0.0"]
    alternatives = [name for name in arms if name != "0.0"]
    boot = {name: [] for name in alternatives}
    rng = np.random.default_rng(42)
    for _ in range(draws):
        mult = np.bincount(rng.integers(0, len(frame), size=len(frame)), minlength=len(frame))
        base, _ = evaluate(labels, ref, PRIMARY_QUOTA, mult)
        for name in alternatives:
            value, _ = evaluate(labels, arms[name], PRIMARY_QUOTA, mult)
            boot[name].append(value - base)
    for quota in policy["quotas"]:
        details = {}
        base, _ = evaluate(labels, ref, quota)
        for name, scores in arms.items():
            value, counts = evaluate(labels, scores, quota)
            delta = value - base
            if quota == PRIMARY_QUOTA and name in boot:
                values = np.array(boot[name])
                tail = 0.025 / (len(alternatives) * len(delta))
                bounds = []
                for index, value in enumerate(delta):
                    component = values[:, index]
                    finite = component[np.isfinite(component)]
                    bounds.append(
                        np.quantile(finite, [tail, 1 - tail]).tolist()
                        if np.isfinite(value) and len(finite) >= 0.975 * draws
                        else None
                    )
                counts["delta_family95"] = bounds
            counts["delta_per_100_and_macro_pp"] = [float(v) if np.isfinite(v) else None for v in delta]
            details[name] = counts
        result["policies"][str(quota)] = details
    return result


def load_aligned(cohort, predictions_dir):
    frame = pd.read_csv(cohort, dtype={"ecg_path": str})
    paths = (predictions_dir / "kept_paths.txt").read_text().splitlines()
    score = np.load(predictions_dir / "probs.npy", allow_pickle=False)
    if (
        frame.subject_id.isna().any()
        or frame.subject_id.duplicated().any()
        or frame.ecg_path.isna().any()
        or frame.ecg_path.duplicated().any()
        or len(paths) != len(set(paths))
        or set(paths) != set(frame.ecg_path)
        or score.shape != (len(paths), 12)
        or not np.isfinite(score).all()
        or np.any((score < 0) | (score > 1))
    ):
        raise ValueError("Expected a complete aligned frozen prediction for each sampled patient")
    frame = frame.set_index("ecg_path").loc[paths].reset_index()
    if not frame[["shd", *NAMES, *PRESENT]].isin([0, 1]).all().all():
        raise ValueError("Unexpected echo outcome or availability encoding")
    stable = np.argsort(frame.ecg_path.to_numpy(), kind="stable")
    frame, score = frame.iloc[stable], score[stable]
    lag = frame.ecg_to_echo_days
    if not lag.between(0, 365).all():
        raise ValueError("Unexpected ECG-to-echo interval")
    return frame, score


def run(cohort, predictions_dir, lock):
    policy = json.loads(lock.read_text())
    if policy["kind"] != "echonext_mini" or policy["components"] != NAMES or 0.0 not in policy["weights"]:
        raise ValueError("Expected the preserved EchoNext-Mini policy lock")
    frame, score = load_aligned(cohort, predictions_dir)
    complete = frame[PRESENT].eq(1).all(axis=1).to_numpy()
    lag = frame.ecg_to_echo_days
    masks = {
        "all_paired": np.ones(len(frame), dtype=bool),
        "all_three_components_observed": complete,
        "echo_within_30_days": lag.le(30).to_numpy(),
    }
    summaries = {key: compare(frame[keep], score[keep], policy, policy["draws"]) for key, keep in masks.items()}
    return {
        "evaluation": "frozen policies; paired cohort conditional on receipt of TTE",
        "policy_sha256": hashlib.sha256(lock.read_bytes()).hexdigest(),
        "primary": "paired SHD yield per 100 slots and macro sensitivity at 10% capacity",
        "availability": frame[PRESENT].sum().to_dict(),
        "cohorts": summaries,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cohort", type=Path)
    parser.add_argument("prediction_dir", type=Path)
    parser.add_argument("policy_lock", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run(args.cohort, args.prediction_dir, args.policy_lock)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
