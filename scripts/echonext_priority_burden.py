"""Test a fixed referral utility for patients with multiple confirmed echo abnormalities."""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from disk_allowance import require_space
from echonext_residual_queue import queue
from echonext_wall_thickness import METADATA_SHA, splits
from paired_metrics import freeze
from scipy.special import logit
from shd_offset import sha
from shd_screening import COMPONENTS, TARGET, load_scores
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

COMPONENT = ("lvef_lte_45", "lvwt_gte_13", "pasp_gte_45")
RELEASE = "https://physionet.org/content/echonext/1.1.1/"


def known_components(rows):
    components = rows[[f"{x}_flag" for x in COMPONENT]].to_numpy(int)
    known = np.column_stack(
        [rows.lvef_value.notna(), rows.ivs_measurement.notna() & rows.lvpw_measurement.notna(), rows.pasp_value.notna()]
    )
    confirmed = (known & (components == 1)).sum(1)
    incomplete = (~known).sum(1)
    low = confirmed >= 2
    high = confirmed + incomplete >= 2
    return components, known, low, high


def fit(x, y):
    means = StandardScaler().fit(x)
    lr = LogisticRegression(C=0.2, max_iter=1000).fit(means.transform(x), y)
    return means, lr


def serialize(pair):
    s, m = pair
    return dict(mean=s.mean_.tolist(), scale=s.scale_.tolist(), coef=m.coef_[0].tolist(), bias=float(m.intercept_[0]))


def model_scores(part, p):
    component, known, low, high = known_components(part)
    y = part[TARGET].to_numpy(int)
    raw = logit(p[:, [11, *[COMPONENTS.index(k) for k in COMPONENT]]].clip(1e-5, 1 - 1e-5))
    base = p[:, -1]
    estimates = {k: np.empty(len(y)) for k in ("calibrated_broad", "marginal_sum", "two_outcome")}
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=422)
    all_rows = np.arange(len(y))
    params = {}
    for train, val in [*cv.split(raw, y, part.patient_key), (all_rows, np.array([], int))]:
        if set(part.patient_key.iloc[train]) & set(part.patient_key.iloc[val]):
            raise ValueError("Overlapping EchoNext patients")
        confirmed_two = train[(low == high)[train]]
        joint = fit(raw[confirmed_two], low[confirmed_two])
        broad = fit(raw[train, :1], y[train])
        marginal = [
            fit(raw[train[known[train, k]], k + 1 : k + 2], component[train[known[train, k]], k]) for k in range(3)
        ]
        if len(val):

            def prob(model, x):
                scaler, lr = model
                return lr.predict_proba(scaler.transform(x))[:, 1]

            broad_p = prob(broad, raw[val, :1])
            estimates["calibrated_broad"][val] = broad_p
            estimates["marginal_sum"][val] = broad_p + 0.35 * np.mean(
                [prob(f, raw[val, k + 1 : k + 2]) for k, f in enumerate(marginal)], axis=0
            )
            estimates["two_outcome"][val] = broad_p + 0.35 * prob(joint, raw[val])
        else:
            params = dict(broad=serialize(broad), two=serialize(joint), marginal=[serialize(f) for f in marginal])
    return dict(mini=base, **estimates), params


def assess(p, rows):
    y = rows[TARGET].to_numpy(bool)
    z, known, low, high = known_components(rows)
    outcomes = np.column_stack([y, low, high & ~low, z * known])
    order = {name: np.argsort(-v, kind="stable") for name, v in p.items()}
    n = len(y)
    actual = np.ones(n, int)
    report = {}
    for name, arm in order.items():
        report[name] = {}
        for cap in (0.05, 0.10, 0.20):
            selected, k = queue(arm, n, actual, cap)
            report[name][str(cap)] = dict(
                referrals=k,
                count=(selected @ outcomes).tolist(),
                component_measurement_available=(selected @ known).tolist(),
            )
    controls = [k for k in order if k != "two_outcome"]
    rng = np.random.default_rng(413)
    stats = np.empty((4000, len(controls), 2), int)
    for row in stats:
        w = np.bincount(rng.integers(n, size=n), minlength=n)
        a = {key: queue(rank, n, w, 0.10)[0] @ outcomes[:, :2] for key, rank in order.items()}
        row[:] = [a["two_outcome"] - a[key] for key in controls]
    q = 0.025 / (2 * len(controls))
    return dict(
        n=n,
        outcomes=report,
        interval=dict(zip(controls, np.quantile(stats, [q, 1 - q], axis=0).transpose(1, 2, 0).tolist(), strict=False)),
        endpoint_order=("broad_shd", "confirmed_two_or_more", "uncertain_two_or_more", *COMPONENT),
    )


def run(args):
    require_space(args.work, 1_000_000)
    if time.time() >= args.deadline:
        raise TimeoutError("Current usage window ended")
    if sha(args.metadata) != METADATA_SHA:
        raise ValueError("EchoNext metadata changed")
    source = splits(pd.read_csv(args.metadata, low_memory=False))["val"]
    scores = args.work / "shd-screening-v1/mini-scores"
    ix, p = load_scores(scores, "val", len(source), 512)
    lock = args.cache / "protocol.json"
    freeze(
        lock,
        dict(
            code=sha(Path(__file__)),
            metadata=METADATA_SHA,
            source=RELEASE,
            objective="Value a second confirmed abnormality among EF, wall thickness and pulmonary pressure with fixed +.35 weight, while preserving any-SHD yield.",
            controls="Existing Mini broad score and equal weighting of calibrated marginal components over broad.",
            missingness="Train the two-component endpoint only when the missing measures cannot alter its value. Report unknown cases in selected queues.",
            gate="At least two additional confirmed multi-abnormality patients and no broad SHD case loss vs Mini and marginal-sum controls at identical 10% workload.",
        ),
    )
    p0, fit = model_scores(source.iloc[ix], p)
    values = assess(p0, source.iloc[ix])
    freeze(args.cache / "fit.json", fit)
    freeze(args.output, dict(protocol_sha256=sha(lock), fit_sha256=sha(args.cache / "fit.json"), development=values))
    print({k: v["0.1"] for k, v in values["outcomes"].items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("work", "metadata", "cache", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--deadline", required=True, type=int)
    with threadpool_limits(limits=1):
        run(p.parse_args())
