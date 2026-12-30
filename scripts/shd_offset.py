"""Fit a grouped, regularized correction to the frozen EchoNext-Mini composite logit."""

import argparse
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from mimic_mini_queues import MODEL_COLUMNS, NAMES, PRESENT, load_aligned
from paired_metrics import freeze
from scipy.optimize import minimize
from scipy.special import expit, logit
from shd_screening import METADATA_SHA, TARGET, evaluate, load_scores, mix, splits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

OUTPUTS = [
    "lvef_lte_45",
    "lvwt_gte_13",
    "aortic_stenosis",
    "aortic_regurg",
    "mitral_regurg",
    "tricuspid_regurg",
    "pulm_regurg",
    "rv_dysfunction",
    "pericardial",
    "pasp_gte_45",
    "tr_max_gte_32",
    "shd",
]
PENALTIES = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def log_loss(z, y):
    return np.logaddexp(0.0, (1 - 2 * y) * z).mean()


def fit_offset(x, offset, y, strength):
    design = np.column_stack([np.ones(len(x)), x])

    def objective(beta):
        z = offset + design @ beta
        penalty = strength * beta[1:]
        loss = log_loss(z, y) + 0.5 * penalty @ beta[1:]
        gradient = design.T @ (expit(z) - y) / len(y)
        gradient[1:] += penalty
        return loss, gradient

    result = minimize(
        objective,
        np.zeros(design.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 2000},
    )
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError("Offset optimization failed")
    return result.x


def transformed(p):
    return logit(np.clip(p, 1e-6, 1 - 1e-6))


def develop(metadata, scores, policy):
    if sha(metadata) != METADATA_SHA:
        raise ValueError("Unexpected EchoNext development metadata")
    val = splits(pd.read_csv(metadata, low_memory=False))["val"]
    rows, p = load_scores(scores, "val", len(val), 512)
    frame = val.iloc[rows]
    keep = frame[TARGET].isin([0, 1])
    frame, p = frame.loc[keep], p[keep]
    if hashlib.sha256(p.tobytes()).hexdigest() != policy["val_scores_sha256"]:
        raise ValueError("Development predictions differ from frozen comparator")
    y = frame[TARGET].to_numpy(dtype=int)
    features = transformed(p)
    x, offset = features[:, :-1], features[:, -1]
    groups = frame.patient_key.to_numpy()
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    oof = np.empty((len(PENALTIES), len(y)))
    for train, test in folds.split(x, y, groups):
        scale = StandardScaler().fit(x[train])
        xt, xv = scale.transform(x[train]), scale.transform(x[test])
        for i, strength in enumerate(PENALTIES):
            beta = fit_offset(xt, offset[train], y[train], strength)
            oof[i, test] = offset[test] + beta[0] + xv @ beta[1:]
    losses = [float(log_loss(z, y)) for z in oof]
    best = PENALTIES[np.argmin(losses)]
    scale = StandardScaler().fit(x)
    beta = fit_offset(scale.transform(x), offset, y, best)
    old_scale = StandardScaler().fit(features)
    previous = LogisticRegression(C=1.0).fit(old_scale.transform(features), y)
    return dict(
        outputs=OUTPUTS,
        records=len(y),
        patients=len(set(groups)),
        positives=int(y.sum()),
        source_scores=policy["val_scores_sha256"],
        penalty=best,
        dev_log_loss=dict(zip(map(str, PENALTIES), losses, strict=False)),
        mini_log_loss=float(log_loss(offset, y)),
        offset=dict(
            mean=scale.mean_.tolist(), scale=scale.scale_.tolist(), coef=beta[1:].tolist(), intercept=float(beta[0])
        ),
        full=dict(
            mean=old_scale.mean_.tolist(),
            scale=old_scale.scale_.tolist(),
            coef=previous.coef_[0].tolist(),
            intercept=float(previous.intercept_[0]),
        ),
        primary="Offset vs frozen Mini at 381 slots; cases detected",
    )


def linear(spec, x):
    return ((x - spec["mean"]) / spec["scale"]) @ spec["coef"] + spec["intercept"]


def compare(frame, p, model, policy):
    y = frame[["shd", *NAMES]].to_numpy(dtype=int)
    mask = frame[PRESENT].to_numpy(dtype=bool)
    if (y[:, 1:].astype(bool) & ~mask).any():
        raise ValueError("Positive measurement label marked unobserved")
    if len(y) != 3811:
        raise ValueError("Original MIMIC paired cohort size did not replay")
    x = transformed(p)
    arms = dict(mini=p[:, -1], offset=x[:, -1] + linear(model["offset"], x[:, :-1]), full=linear(model["full"], x))
    arms.update(
        {f"blend_{w:g}": mix(p[:, MODEL_COLUMNS], policy["prevalence"], w) for w in policy["weights"] if w != 0}
    )
    results = {}
    orders = {name: np.argsort(-score, kind="stable") for name, score in arms.items()}
    rng = np.random.default_rng(42)
    for quota in policy["quotas"]:
        result = {name: evaluate(y, score, quota)[1] for name, score in arms.items()}
        k = result["mini"]["slots"]
        boot = {name: [] for name in arms if name != "offset"}
        for _ in range(policy["draws"]):
            mult = np.bincount(rng.integers(len(y), size=len(y)), minlength=len(y))
            available = mult @ y
            measures = {}
            for name, order in orders.items():
                counts = mult[order]
                selected = np.clip(k - np.r_[0, counts.cumsum()[:-1]], 0, counts)
                found = selected @ y[order]
                measures[name] = np.array([found[0], (100 * found[1:] / available[1:]).mean()])
            for name, values in boot.items():
                values.append(measures["offset"] - measures[name])
        for name, row in result.items():
            row["mean_component_recall"] = float(np.mean(row["coverage"][1:]))
            if name in boot:
                row["offset_minus_control"] = dict(
                    cases=result["offset"]["detected"][0] - row["detected"][0],
                    mean_recall_pp=100 * (np.mean(result["offset"]["coverage"][1:]) - row["mean_component_recall"]),
                    ci95=np.quantile(boot[name], [0.025, 0.975], axis=0).T.tolist(),
                    campaign_ci=np.quantile(boot[name], [0.025 / 3, 1 - 0.025 / 3], axis=0).T.tolist(),
                )
        results[str(quota)] = result
    primary = results["0.1"]
    if primary["mini"]["detected"][0] != 329 or sorted(
        row["detected"][0] for name, row in primary.items() if name.startswith("blend_")
    ) != [331, 331]:
        raise ValueError("Frozen MIMIC queue counts did not replay")
    return dict(
        patients=len(y),
        available=frame[PRESENT].sum().to_dict(),
        all_three_observed=int(mask.all(axis=1).sum()),
        component_positives=y[:, 1:].sum(0).tolist(),
        composite_positives=int(y[:, 0].sum()),
        quotas=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("metadata", type=Path)
    parser.add_argument("scores", type=Path)
    parser.add_argument("policy", type=Path)
    parser.add_argument("lock", type=Path)
    parser.add_argument("inference", type=Path)
    parser.add_argument("--private", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    assignments = ast.parse(args.inference.read_text()).body
    labels = next(
        ast.literal_eval(node.value)
        for node in assignments
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "LABELS" for t in node.targets)
    )
    if labels != OUTPUTS or [labels[i] for i in MODEL_COLUMNS] != [*NAMES, "shd"]:
        raise ValueError("Published MIMIC inference output layout differs")
    policy = json.loads(args.policy.read_text())
    if policy["components"] != NAMES or policy["kind"] != "echonext_mini":
        raise ValueError("Unexpected frozen component policy")
    if args.private is None:
        model = develop(args.metadata, args.scores, policy)
        freeze(args.lock, dict(model, policy_sha=sha(args.policy), inference_sha=sha(args.inference)))
    else:
        model = json.loads(args.lock.read_text())
        if (
            model["outputs"] != OUTPUTS
            or model["policy_sha"] != sha(args.policy)
            or model["inference_sha"] != sha(args.inference)
        ):
            raise ValueError("Frozen model input contract changed")
        frame, p = load_aligned(args.private / "cohort_oneperpt_full.csv", args.private / "predictions")
        freeze(args.output, compare(frame, p, model, policy))
