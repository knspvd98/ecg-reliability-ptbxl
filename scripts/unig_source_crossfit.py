"""Check whether the Uni-G auxiliary gain generalizes across disjoint source folds."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from gain_reliability import rank_matched
from unig_auxiliary import LOSS_WEIGHT, fit, scores, targets, waveform_scale
from voltage_reliability import HYP, LABELS, atomic, digest, freeze, site_split, threshold

FOLD_BANDS = ((1, 2), (3, 4), (5, 6))


def paired_interval(splits):
    rng = np.random.default_rng(2026)
    differences = np.zeros(4000, dtype=int)
    for data in splits:
        _, group = np.unique(data["patient"], return_inverse=True)
        n = group.max() + 1
        y = data["y"]
        order = {name: np.argsort(-raw, kind="stable") for name, raw in data["scores"].items()}
        for idx in range(len(differences)):
            mult = np.bincount(rng.integers(n, size=n), minlength=n)[group]
            quota = int((mult * ~y).sum() // 10)
            total = {}
            for name, ix in order.items():
                used = (mult[ix] * ~y[ix]).cumsum()
                total[name] = int((mult[ix] * y[ix] * (used <= quota)).sum())
            differences[idx] += total["joint"] - total["control"]
    return np.quantile(differences, [0.025, 0.975]).tolist()


def run(args):
    paths = [args.work / name for name in ("ecg/index.parquet", "ecg/signals.npy", "reliability-v2/inputs/unig.csv")]
    df = pd.read_parquet(paths[0])
    wave = np.load(paths[1], mmap_mode="r")
    source = site_split(df)["train"]
    y = df[LABELS].to_numpy(dtype="f")
    patients, folds = (df[name].to_numpy() for name in ("patient_id", "strat_fold"))
    if len(set(folds[source])) != 6:
        raise ValueError("Expected six source folds")
    freeze(
        args.cache / "protocol.json",
        dict(
            code=digest(Path(__file__)),
            inputs={str(p): digest(p) for p in paths},
            groups=FOLD_BANDS,
            seed=42,
            epochs=4,
            auxiliary_coefficient=LOSS_WEIGHT,
            primary="Sum of clean HYP detections at 90% specificity calculated separately within each fold band.",
            interval="Patient bootstrap within each assessment band. Conditions on trained checkpoints.",
        ),
    )
    result, sampling = {}, []
    for band in FOLD_BANDS:
        name = "-".join(map(str, band))
        mask = np.isin(folds[source], band)
        train, valid = source[~mask], source[mask]
        if set(patients[train]) & set(patients[valid]):
            raise ValueError("Source train and cross-fitting bands share patients")
        dest = args.cache / name
        dest.mkdir(exist_ok=True)
        scale = waveform_scale(wave, train)
        aux, known, center, spread = targets(paths[2], df.ecg_id, train)
        freeze(
            dest / "protocol.json",
            dict(
                train=hashlib.sha256(train.tobytes()).hexdigest(),
                assessment=hashlib.sha256(valid.tobytes()).hexdigest(),
                scale=scale,
                measurement_center=center.tolist(),
                measurement_scale=spread.tolist(),
            ),
        )
        checkpoint = {}
        z = {}
        truth = y[valid, HYP].astype(bool)
        for mode in ("control", "joint"):
            path = dest / f"{mode}.pt"
            model = fit(wave, y, aux, known, train, scale, 42, mode, path, args.deadline)
            z[mode] = scores(model, wave, valid, scale).astype(float)[:, HYP]
            checkpoint[mode] = digest(path)
            if mode == "control":
                cut = threshold(truth[:, None], z[mode][:, None])[0]
                quota = int((~truth & (z[mode] >= cut)).sum())
        row = dict(
            records=len(valid),
            patients=len(set(patients[valid])),
            positives=int(truth.sum()),
            fp_cap=quota,
            checkpoints=checkpoint,
            detected={k: rank_matched(truth, v, quota, np.ones(len(valid), int)) for k, v in z.items()},
        )
        result[name] = row
        sampling.append(dict(patient=patients[valid], y=truth, scores=z))
        atomic(args.cache / "progress.json", json.dumps(result, indent=2, allow_nan=False).encode())
        print(name, row["detected"], flush=True)
    sum_detections = {name: sum(row["detected"][name] for row in result.values()) for name in ("control", "joint")}
    freeze(
        args.output,
        dict(
            bands=result,
            total_detected=sum_detections,
            paired_delta_ci=paired_interval(sampling),
            total_fp=sum(row["fp_cap"] for row in result.values()),
            total_pos=sum(row["positives"] for row in result.values()),
            protocol=digest(args.cache / "protocol.json"),
            status="Patient-disjoint source cross-fitting, no new site use.",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "cache", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--deadline", type=int, default=1797787404)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    run(args)
