"""Calibrate and combine the three EchoNext outcomes with MIMIC counterparts."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from mimic_mini_queues import MODEL_COLUMNS, NAMES, PRESENT, load_aligned
from paired_metrics import freeze
from scipy.optimize import minimize
from scipy.special import expit, logit, logsumexp, softmax
from shd_atrial_distribution import Mini, diagnostic_rows, intervals
from shd_offset import sha
from shd_screening import METADATA_SHA, TARGET, evaluate, load_scores, mix, splits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

PATTERNS = np.asarray(list(itertools.product((0.0, 1.0), repeat=3)))
INTERACTION = np.column_stack([PATTERNS[:, i] * PATTERNS[:, j] for i, j in ((0, 1), (0, 2), (1, 2))])
OBSERVED = np.asarray([4, 2, 1])
PENALTY = 0.05


def calibrated(z, spec):
    return z * spec["coef"] + spec["intercept"]


def distribution(z, beta):
    return softmax(z @ PATTERNS.T + INTERACTION @ beta, axis=1)


def fit(z, y):
    specs = []
    for k in range(3):
        known = np.isin(y[:, k], [0, 1])
        model = LogisticRegression(C=1.0, max_iter=1000).fit(z[known][:, [k]], y[known, k].astype(int))
        specs.append({"coef": float(model.coef_[0, 0]), "intercept": float(model.intercept_[0])})
    complete = np.isin(y, [0, 1]).all(axis=1)
    zs = np.column_stack([calibrated(z[complete, k], p) for k, p in enumerate(specs)])
    logits = zs @ PATTERNS.T
    pattern = y[complete].astype(int) @ OBSERVED
    truth = INTERACTION[pattern]

    def objective(beta):
        scores = logits + INTERACTION @ beta
        penalty = 0.5 * PENALTY * beta @ beta
        loss = (logsumexp(scores, axis=1) - scores[np.arange(len(pattern)), pattern]).mean() + penalty
        grad = (softmax(scores, axis=1) @ INTERACTION - truth).mean(axis=0) + PENALTY * beta
        return loss, grad

    est = minimize(objective, np.zeros(3), jac=True, method="BFGS")
    if not est.success:
        raise ValueError("Composite dependence fit failed")
    return dict(margins=specs, dependence=est.x.tolist(), complete_train=int(complete.sum()))


def probabilities(zero, model, policy):
    selected = zero[:, MODEL_COLUMNS]
    z = np.column_stack([calibrated(selected[:, k], p) for k, p in enumerate(model["margins"])])
    p = expit(z)
    q = distribution(z, np.array(model["dependence"]))
    # Both union formulas target at least one of three components.
    arms = {
        "mini": expit(zero[:, -1]),
        "max_component": p.max(axis=1),
        "independent": 1 - (1 - p).prod(axis=1),
        "dependent": 1 - q[:, 0],
    }
    arms.update({f"blend_{w:g}": mix(expit(selected), policy["prevalence"], w) for w in policy["weights"] if w != 0})
    return arms


def develop(args, policy):
    if sha(args.metadata) != METADATA_SHA:
        raise ValueError("Expected official EchoNext metadata")
    mini = Mini(args.model_dir, args.inference_dir)
    val = splits(pd.read_csv(args.metadata, low_memory=False))["val"]
    rows, raw = load_scores(args.scores, "val", len(val), 512)
    keep = val[TARGET].iloc[rows].isin([0, 1]).to_numpy()
    raw, frame = raw[keep], val.iloc[rows[keep]]
    if hashlib.sha256(raw.tobytes()).hexdigest() != policy["val_scores_sha256"]:
        raise ValueError("Original development score lock differs")
    zero = mini.from_cache(raw, frame.atrial_rate.fillna(0).to_numpy())
    z = zero[:, MODEL_COLUMNS[:3]]
    y = frame[[f"{c}_flag" for c in NAMES]].to_numpy(float)
    group = frame.patient_key.to_numpy()
    complete = np.isin(y, [0, 1]).all(axis=1)
    broad = frame[TARGET].to_numpy(int)
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    oof = {}
    for train, test in cv.split(z, broad, group):
        model = fit(z[train], y[train])
        fold = probabilities(zero[test], model, policy)
        for name, values in fold.items():
            oof.setdefault(name, np.empty(len(y)))[test] = values
    targets = y[complete].astype(int)
    three = np.c_[targets.any(axis=1), targets]
    union = diagnostic_rows(three, {name: scores[complete] for name, scores in oof.items()})
    # Only the three-component outcomes are probability targets for the union.
    broad_queue = {name: evaluate(broad[:, None], score, 0.1)[1] for name, score in oof.items()}
    strongest = max(v["queue"]["detected"][0] for k, v in union.items() if k != "dependent")
    advance = (
        union["dependent"]["queue"]["detected"][0] > strongest
        and broad_queue["dependent"]["detected"][0] >= broad_queue["mini"]["detected"][0]
    )
    freeze(
        args.lock,
        dict(
            model=fit(z, y),
            broad_queue=broad_queue,
            complete_three=union,
            source_val_n=len(y),
            source_complete_n=int(complete.sum()),
            advances=advance,
            contract=mini.contract,
            old_policy=sha(args.policy),
            code=sha(Path(__file__)),
            rule="Advance if the joint union finds more three-component cases at 10% than all controls "
            "and broad SHD yield is at least Mini's.",
        ),
    )
    print(
        dict(
            advance=advance,
            union_counts={name: r["queue"]["detected"][0] for name, r in union.items()},
            broad_counts={name: r["detected"][0] for name, r in broad_queue.items()},
        ),
        flush=True,
    )


def evaluate_private(args, policy):
    lock = json.loads(args.lock.read_text())
    if not lock["advances"] or lock["old_policy"] != sha(args.policy) or lock["code"] != sha(Path(__file__)):
        raise ValueError("Source rule did not advance or protocol changed")
    frame, p = load_aligned(args.private / "cohort_oneperpt_full.csv", args.private / "predictions")
    if not ((p > 0) & (p < 1)).all():
        raise ValueError("Saturated cached score encountered")
    arms = probabilities(logit(p.astype(float)), lock["model"], policy)
    arms["mini"] = p[:, -1]
    y = frame[["shd", *NAMES]].to_numpy(int)
    scopes = {
        "all": np.ones(len(y), bool),
        "complete_echo": frame[PRESENT].all(axis=1).to_numpy(),
        "echo_30_days": frame.ecg_to_echo_days.le(30).to_numpy(),
    }
    found = {
        name: {
            str(cap): {arm: evaluate(y[rows], value[rows], cap)[1] for arm, value in arms.items()}
            for cap in (0.05, 0.1, 0.2)
        }
        for name, rows in scopes.items()
    }
    ci = intervals(y, {"zero": arms["mini"], "conditional": arms["dependent"]}, 0.1)
    if len(y) != 3811 or found["all"]["0.1"]["mini"]["detected"][0] != 329:
        raise ValueError("Frozen external Mini comparator did not replay")
    freeze(
        args.output,
        dict(
            counts=found,
            dependent_minus_mini_ci=ci,
            status="Exploratory because the MIMIC panel has informed prior research.",
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("metadata", "scores", "policy", "model_dir", "inference_dir", "lock"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--private", type=Path)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    policy = json.loads(args.policy.read_text())
    if policy["components"] != NAMES:
        raise ValueError("Expected the three MIMIC-aligned component labels")
    if args.private is None:
        develop(args, policy)
    else:
        evaluate_private(args, policy)
