"""Learn an echo-outcome tabular representation with a matched single-target control."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from mimic_mini_queues import NAMES, PRESENT, load_aligned
from paired_metrics import freeze
from scipy.special import expit, logit
from shd_atrial_distribution import Mini, diagnostic_rows, intervals
from shd_offset import sha
from shd_screening import COMPONENTS, METADATA_SHA, TARGET, columns, load_scores, splits
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn

BINARY = [TARGET, *[f"{c}_flag" for c in COMPONENTS]]
CONTINUOUS = ["lvef_value", "ivs_measurement", "lvpw_measurement", "pasp_value", "tr_max_velocity_value"]
KINDS = ("single", "multi")


def covariates(frame):
    return np.delete(columns(frame), 2, axis=1)


def design(x, center, scale):
    missing = ~np.isfinite(x)
    return np.column_stack([np.clip(np.where(missing, 0, (x - center) / scale), -8, 8), missing]).astype("f")


def net():
    return nn.Sequential(
        nn.Linear(12, 48),
        nn.SiLU(),
        nn.Dropout(0.1),
        nn.Linear(48, 32),
        nn.SiLU(),
        nn.Linear(32, len(BINARY) + len(CONTINUOUS)),
    )


def trainer(train, x, weights, kind, cache, seed):
    torch.manual_seed(seed)
    model = net()
    path = cache / f"{kind}.pt"
    lock = path.with_suffix(".sha256")
    if path.exists():
        if sha(path) != lock.read_text():
            raise ValueError("Fitted echo checkpoint changed")
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return model.eval()
    binary = train[BINARY].to_numpy(dtype="f")
    observed = np.isin(binary, [0, 1])
    value = train[CONTINUOUS].apply(pd.to_numeric, errors="coerce").to_numpy(dtype="f")
    value[~np.isfinite(value)] = np.nan
    center = np.nanmedian(value, axis=0)
    spread = np.diff(np.nanpercentile(value, [25, 75], axis=0), axis=0)[0]
    if not np.all(spread > 0):
        raise ValueError("Echo continuous measures lack variability")
    scaled = np.clip((value - center) / spread, -6, 6).astype("f")
    xt, bt, bm, ct, cm, w = map(
        torch.as_tensor,
        (x, np.where(observed, binary, 0), observed, np.nan_to_num(scaled), np.isfinite(scaled), weights),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    rng = np.random.default_rng(seed)

    def masked_average(error, mask, weight):
        weighted = mask * weight[:, None]
        return ((error * weighted).sum(dim=0) / weighted.sum(dim=0).clamp_min(1.0)).mean()

    for epoch in range(12):
        for ix in np.array_split(rng.permutation(len(x)), 142):
            raw = model(xt[ix])
            binary_loss = nn.functional.binary_cross_entropy_with_logits(
                raw[:, : len(BINARY)], bt[ix], reduction="none"
            )
            loss = masked_average(binary_loss[:, :1], bm[ix, :1], w[ix])
            if kind == "multi":
                continuous_loss = nn.functional.smooth_l1_loss(raw[:, len(BINARY) :], ct[ix], reduction="none")
                loss = loss + 0.5 * masked_average(binary_loss[:, 1:], bm[ix, 1:], w[ix])
                loss = loss + 0.25 * masked_average(continuous_loss, cm[ix], w[ix])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if (epoch + 1) % 4 == 0:
            print(kind, epoch + 1, flush=True)
    tmp = path.with_suffix(".partial")
    torch.save(model.state_dict(), tmp)
    tmp.replace(path)
    lock.write_text(sha(path))
    return model.eval()


@torch.inference_mode()
def predictions(model, x):
    return model(torch.as_tensor(x)).numpy()


def dev_residual(zero, external, y, patient):
    # Use a fixed two-feature logit with out-of-fold predictions for assessment.
    z = np.column_stack([zero, external])
    fold = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    oof = np.empty(len(y))
    for train, valid in fold.split(z, y, patient):
        model = LogisticRegression(C=1.0, max_iter=1000).fit(z[train], y[train])
        oof[valid] = model.predict_proba(z[valid])[:, 1]
    model = LogisticRegression(C=1.0, max_iter=1000).fit(z, y)
    return oof, dict(weights=model.coef_[0].tolist(), bias=float(model.intercept_[0]))


def develop(args, mini, source, old_policy):
    train = source["train"]
    val = source["val"]
    x = covariates(train)
    center = np.nanmedian(x, axis=0)
    scale = np.nanstd(x, axis=0)
    if not np.all(scale > 0):
        raise ValueError("Source ECG measurements lack variability")
    weights = 1 / train.groupby("patient_key").patient_key.transform("size").to_numpy()
    weights = (weights / weights.mean()).astype("f")
    transformed = design(x, center, scale)
    freeze(
        args.cache / "protocol.json",
        dict(
            code=sha(Path(__file__)),
            metadata=sha(args.metadata),
            old_policy=sha(args.policy),
            mini=mini.contract,
            seed=args.seed,
            center=center.tolist(),
            scale=scale.tolist(),
            epochs=12,
            hidden=[48, 32],
            binary=BINARY,
            continuous=CONTINUOUS,
            train_records=len(train),
            train_patients=train.patient_key.nunique(),
            rule="Multi must outperform both matched single and full boosting on official development recall "
            "at 10%, and its grouped residual must outperform both Mini and matched single residual "
            "on the prespecified waveform subset.",
        ),
    )
    full = val[TARGET].isin([0, 1])
    val_x = covariates(val)
    val_design = design(val_x, center, scale)
    raw = {
        kind: predictions(trainer(train, transformed, weights, kind, args.cache, args.seed), val_design)
        for kind in KINDS
    }
    has_label = train[TARGET].isin([0, 1])
    boost = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, random_state=args.seed)
    boost.fit(x[has_label], train[TARGET].to_numpy()[has_label].astype(int), sample_weight=weights[has_label])
    boost_probability = boost.predict_proba(val_x)[:, 1]
    full_scores = {name: expit(z[full, 0]) for name, z in raw.items()}
    full_scores["boosting"] = boost_probability[full]
    population = val.loc[full, [TARGET]].to_numpy(int)
    full_rows = diagnostic_rows(population, full_scores)
    components = {}
    for k, label in enumerate(BINARY[1:], start=1):
        known = val[label].isin([0, 1])
        component_y = val.loc[known, [label]].to_numpy(int)
        if component_y.sum() and not component_y.all():
            components[label] = diagnostic_rows(component_y, {"multi": expit(raw["multi"][known, k])})
    rows, p = load_scores(args.scores, "val", len(val), 512)
    rows, p = rows[full.iloc[rows]], p[full.iloc[rows]]
    if hashlib.sha256(p.tobytes()).hexdigest() != old_policy["val_scores_sha256"]:
        raise ValueError("Prior development waveform score contract failed")
    frame = val.iloc[rows]
    y = frame[TARGET].to_numpy(int)
    zero = mini.from_cache(p, frame.atrial_rate.fillna(0).to_numpy())[:, -1]
    residual_scores = {"mini": expit(zero), "boosting": boost_probability[rows]}
    coefficients = {}
    for kind in KINDS:
        residual_scores[kind], coefficients[kind] = dev_residual(zero, raw[kind][rows, 0], y, frame.patient_key)
    pilot = diagnostic_rows(y[:, None], residual_scores)

    def count(row, name):
        return row[name]["queue"]["detected"][0]

    advance = count(full_rows, "multi") > max(count(full_rows, name) for name in ("single", "boosting")) and count(
        pilot, "multi"
    ) > max(count(pilot, name) for name in ("single", "mini"))
    freeze(
        args.lock,
        dict(
            protocol=sha(args.cache / "protocol.json"),
            full=full_rows,
            matched=pilot,
            component_development=components,
            coef=coefficients,
            advances=advance,
            checkpoints={name: sha(args.cache / f"{name}.pt") for name in KINDS},
        ),
    )
    print(
        json.dumps(
            {
                "full": {name: count(full_rows, name) for name in full_rows},
                "matched": {name: count(pilot, name) for name in pilot},
                "advances": advance,
            }
        ),
        flush=True,
    )


def private(args):
    fit = json.loads(args.lock.read_text())
    protocol_path = args.cache / "protocol.json"
    spec = json.loads(protocol_path.read_text())
    if sha(protocol_path) != fit["protocol"] or sha(Path(__file__)) != spec["code"]:
        raise ValueError("Source-locked multi-outcome model changed")
    frame, p = load_aligned(args.private / "cohort_oneperpt_full.csv", args.private / "predictions")
    frame = frame.assign(sex=frame.gender.map({"M": "male", "F": "female"}), atrial_rate=np.nan)
    x = design(covariates(frame), np.array(spec["center"]), np.array(spec["scale"]))
    # The MIMIC cache already uses the released atrial-rate zero rule.
    if not ((p[:, -1] > 0) & (p[:, -1] < 1)).all():
        raise ValueError("Composite score saturation requires original logits")
    zero = logit(p[:, -1].astype(float))
    arms = {"zero": p[:, -1]}
    for name in KINDS:
        path = args.cache / f"{name}.pt"
        if sha(path) != fit["checkpoints"][name]:
            raise ValueError("Model weights differ from source lock")
        model = net().eval()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        z = predictions(model, x)[:, 0]
        beta = fit["coef"][name]
        arms[name] = expit(np.c_[zero, z] @ beta["weights"] + beta["bias"])
    y = frame[["shd", *NAMES]].to_numpy(int)
    masks = {
        "all": np.ones(len(y), bool),
        "30_days": frame.ecg_to_echo_days.le(30).to_numpy(),
        "complete": frame[PRESENT].all(axis=1).to_numpy(),
    }
    groups = {
        key: {str(q): diagnostic_rows(y[mask], {n: a[mask] for n, a in arms.items()}, q) for q in (0.05, 0.1, 0.2)}
        for key, mask in masks.items()
    }
    if groups["all"]["0.1"]["zero"]["queue"]["detected"][0] != 329 or len(y) != 3811:
        raise ValueError("MIMIC comparator did not replay")
    ci = {
        key: intervals(y[mask], {"zero": arms["zero"][mask], "conditional": arms["multi"][mask]}, 0.1)
        for key, mask in masks.items()
    }
    freeze(
        args.output,
        dict(
            source_gate=fit["advances"],
            groups=groups,
            multi_minus_mini_ci=ci,
            status="Exploratory reuse of EchoNext and MIMIC comparison cohorts",
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("metadata", "scores", "policy", "model_dir", "inference_dir", "cache", "lock"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--private", type=Path)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    args.cache.mkdir(parents=True, exist_ok=True)
    if args.private is not None:
        private(args)
    else:
        if sha(args.metadata) != METADATA_SHA:
            raise ValueError("Changed EchoNext metadata")
        source = splits(pd.read_csv(args.metadata, low_memory=False))
        mini = Mini(args.model_dir, args.inference_dir)
        develop(args, mini, source, json.loads(args.policy.read_text()))
