"""Replay source-locked ECG-to-wall-thickness models on the MIMIC echo sample."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from mimic_mini_queues import NAMES, PRESENT, load_aligned
from paired_metrics import freeze
from shd_atrial_distribution import diagnostic_rows
from shd_multitask import covariates, design
from shd_offset import sha
from shd_ordinal_thickness import WallModel, predict, target
from shd_screening import evaluate, splits
from sklearn.ensemble import HistGradientBoostingClassifier


def bootstrap(y, arms):
    n = len(y)
    k = n // 10
    order = {name: np.argsort(-value, kind="stable") for name, value in arms.items()}
    rng = np.random.default_rng(2026)
    pairs = {name: [] for name in arms if name != "ordinal"}
    for _ in range(4000):
        multiplicity = np.bincount(rng.integers(n, size=n), minlength=n)
        known = {}
        for name, rank in order.items():
            count = multiplicity[rank]
            selected = np.clip(k - np.r_[0, count.cumsum()[:-1]], 0, count)
            known[name] = int(selected @ y[rank])
        for name in pairs:
            pairs[name].append(known["ordinal"] - known[name])
    tail = 0.025 / len(pairs)
    return {name: np.quantile(values, [tail, 1 - tail]).tolist() for name, values in pairs.items()}


def run(args):
    protocol_path = args.cache / "protocol.json"
    spec = json.loads(protocol_path.read_text())
    development = json.loads(args.development.read_text())
    if spec["metadata"] != sha(args.metadata) or development["protocol"] != sha(protocol_path):
        raise ValueError("Ordinal model protocol differs")
    if not development["advances"]:
        raise ValueError("Ordinal model did not meet its source criterion")
    from shd_ordinal_thickness import __file__ as training_code

    if spec["code"] != sha(Path(training_code)):
        raise ValueError("Ordinal training or evaluation code changed after source fit")
    frame, p = load_aligned(args.private / "cohort_oneperpt_full.csv", args.private / "predictions")
    frame = frame.assign(sex=frame.gender.map({"M": "male", "F": "female"}), atrial_rate=np.nan)
    raw = covariates(frame)
    x = design(raw, np.array(spec["center"]), np.array(spec["scale"]))
    arms = {"mini_thickness": p[:, 1], "mini_shd": p[:, -1]}
    for name in ("binary", "ordinal"):
        path = args.cache / f"{name}.pt"
        if sha(path) != development["models"][name]:
            raise ValueError("Source-trained wall thickness model changed")
        model = WallModel().eval()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        arms[name] = predict(model, x)
    train = splits(pd.read_csv(args.metadata, low_memory=False))["train"]
    fit, yy = target(train)
    weight = 1 / train.loc[fit].groupby("patient_key").patient_key.transform("size").to_numpy()
    weight = (weight / weight.mean()).astype("f")
    boost = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, random_state=spec["seed"])
    boost.fit(covariates(train)[fit], yy >= 13, sample_weight=weight)
    arms["boosting"] = boost.predict_proba(raw)[:, 1]

    measured = frame.lvwt_present.to_numpy(bool)
    y = frame.lvwt_gte_13.to_numpy(int)
    if (y.astype(bool) & ~measured).any() or len(y) != 3811 or measured.sum() != 3607:
        raise ValueError("Expected original local echo cohort with known wall-measurement statuses")
    labels = frame[["shd", *NAMES]].to_numpy(int)
    scopes = {
        "all": np.ones(len(y), bool),
        "wall_observed": measured,
        "wall_observed_echo_30_days": measured & frame.ecg_to_echo_days.le(30).to_numpy(),
        "all_three_observed": frame[PRESENT].all(axis=1).to_numpy(bool),
    }
    results = {}
    for scope, mask in scopes.items():
        scope_y = y[mask]
        pred = {name: score[mask] for name, score in arms.items()}
        results[scope] = dict(
            patients=int(mask.sum()), known_wall=int((mask & measured).sum()), positives=int(scope_y.sum()), quotas={}
        )
        for quota in (0.05, 0.1, 0.2):
            exams = {}
            for name, score in pred.items():
                row = evaluate(labels[mask], score, quota)[1]
                chosen = np.argsort(-score, kind="stable")[: row["slots"]]
                row["selected_undocumented_wall"] = int((~measured[mask][chosen]).sum())
                exams[name] = row
            results[scope]["quotas"][str(quota)] = exams
        results[scope]["ordinal_delta_wall_ci"] = bootstrap(scope_y, pred)
        if measured[mask].all():
            results[scope]["wall_calibration"] = diagnostic_rows(scope_y[:, None], pred)
    freeze(
        args.output,
        dict(
            development=sha(args.development),
            protocol=sha(protocol_path),
            status="Exploratory wall-thickness endpoint on the previously evaluated echo referral sample",
            width_label="MIMIC harmonized wall thickness >=13 mm",
            counts_label_order=["shd", *NAMES],
            scopes=results,
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("metadata", "cache", "development", "private", "output"):
        ap.add_argument(name, type=Path)
    torch.set_num_threads(1)
    run(ap.parse_args())
