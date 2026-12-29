"""Does unlabeled target score mass recover an ECG false-alarm target across devices?"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from disk_allowance import require_space
from ecg_device_projection import DEVICES, MODELS, parts
from scipy.optimize import minimize_scalar
from scipy.stats import chi2
from sklearn.model_selection import GroupKFold
from voltage_reliability import HYP, digest, freeze, threshold

METHODS = ("source_frozen", "fixed_review_fraction", "negative_mass", "guarded_negative_mass")
PRIOR = "https://proceedings.mlr.press/v80/lipton18a.html"


def quantile(values, weight, q=0.9):
    order = np.argsort(values, kind="stable")
    count = np.cumsum(weight[order])
    if count[-1] <= 0:
        raise ValueError("Threshold needs nonzero negative mass")
    rank = np.searchsorted(count, q * count[-1])
    return float(np.nextafter(float(values[order[rank]]), np.inf))


def fit_mixture(source, labels, target):
    # Source score quantiles define the label-conditional histograms. Smoothing
    # prevents rare positive source samples from giving false certainties.
    unique = np.unique(np.quantile(source, np.arange(0.1, 1.0, 0.1)))
    bins = np.r_[-np.inf, unique, np.inf]
    hist = np.stack([np.histogram(source[labels == label], bins=bins)[0] for label in (0, 1)])
    probabilities = (hist + 0.5) / (hist + 0.5).sum(axis=1, keepdims=True)
    sample = np.histogram(target, bins=bins)[0]

    def negative_ll(prior):
        expected = (1 - prior) * probabilities[0] + prior * probabilities[1]
        return -sample @ np.log(expected)

    fit = minimize_scalar(negative_ll, bounds=(0.005, 0.5), method="bounded")
    prior = float(fit.x)
    likelihood = (1 - prior) * probabilities[0] + prior * probabilities[1]
    expected = len(target) * likelihood
    # Reference diagnostic only. Finite source uncertainty is ignored by this test.
    statistic = np.sum((sample - expected) ** 2 / expected)
    goodness = float(chi2.sf(statistic, max(1, len(sample) - 2)))
    posterior_negative = (1 - prior) * probabilities[0] / likelihood
    weight = posterior_negative[np.searchsorted(bins[1:-1], target, side="right")]
    return weight, prior, goodness


def evaluate(source_z, source_y, frozen, z, y, group):
    calls = {k: np.empty(len(z), dtype=bool) for k in METHODS}
    diagnostics = []
    for estimate, test in GroupKFold(2).split(z, groups=group):
        if set(group[estimate]) & set(group[test]):
            raise ValueError("Device calibration and assessment contain the same patient")
        weights, prevalence, test_probability = fit_mixture(source_z, source_y, z[estimate])
        counts = {
            "source_frozen": frozen,
            "fixed_review_fraction": quantile(z[estimate], np.ones(len(estimate))),
            "negative_mass": quantile(z[estimate], weights),
        }
        counts["guarded_negative_mass"] = counts["negative_mass"] if test_probability >= 0.01 else frozen
        for name, cut in counts.items():
            calls[name][test] = z[test] >= cut
        diagnostics.append(
            dict(
                n_prior_fit=len(estimate),
                n_assessed=len(test),
                estimated_prevalence=prevalence,
                goodness_approx_p=test_probability,
                cuts=counts,
            )
        )
    actual = {}
    for name, call in calls.items():
        actual[name] = dict(
            n=len(y),
            positives=int(y.sum()),
            tp=int((call & y).sum()),
            fp=int((call & ~y).sum()),
            false_positive_rate=float(call[~y].mean()),
            review_rate=float(call.mean()),
        )
    _, clusters = np.unique(group, return_inverse=True)
    n = clusters.max() + 1
    rng = np.random.default_rng(512)
    diffs = np.empty((4000, len(METHODS) - 1, 2), float)
    a = np.stack(list(calls.values()))
    for row in diffs:
        w = np.bincount(rng.integers(n, size=n), minlength=n)[clusters]
        alarms = np.abs((a @ (w * ~y)) / (w * ~y).sum() - 0.10)
        detections = a @ (w * y)
        row[:, 0] = alarms[1:] - alarms[0]
        row[:, 1] = detections[1:] - detections[0]
    tail = 0.025 / (len(DEVICES) * (len(METHODS) - 1) * 2)
    return dict(
        cases=actual,
        folds=diagnostics,
        ideal_negative_rate=0.10,
        observed_prevalence=float(y.mean()),
        interval_order=("absolute error in false-positive rate", "detected HYP cases"),
        paired_vs_source=dict(
            zip(METHODS[1:], np.quantile(diffs, [tail, 1 - tail], axis=0).transpose(1, 2, 0).tolist(), strict=False)
        ),
    )


def run(args):
    require_space(args.work, 1_000_000)
    df_file = args.work / "ecg/index.parquet"
    df = pd.read_parquet(df_file)
    base = args.work / "plan-12w/ecg-device"
    paths = [base / k / "scores.npz" for k in DEVICES]
    protocol = args.cache / "protocol.json"
    freeze(
        protocol,
        dict(
            input_sha256=digest(df_file),
            frozen_device_protocol=digest(base / "protocol.json"),
            score_sha256={p.parent.name: digest(p) for p in paths},
            code=digest(Path(__file__)),
            reference=PRIOR,
            model="Always use the historical matched common-scale encoder for each held device. No ranker selection.",
            mechanism="Estimated target negative score mass from a fitted smoothed label mixture. Test a frozen goodness-of-fit fallback.",
            boundary="Patient-disjoint two-way adaptation within PTB-XL source device validation. Label-free locally. No site 1/2 or external use.",
            endpoint="Absolute deviation from 10% false-positive rate with true positives and realized workload.",
            gate="Reduce absolute deviation by at least 1 percentage point on two devices and no more than 1 point worse on the third. Do not lose more than 2 pts sensitivity on any device.",
            limitation="Mixture goodness check is approximate and captures no source sample uncertainty. Threshold bootstrap conditions on fixed cross-fitted thresholds.",
        ),
    )
    y = df.HYP.to_numpy(dtype=bool)
    out = {}
    for device in DEVICES:
        if time.time() >= args.deadline:
            raise TimeoutError("Current usage window ended")
        design = parts(df, device)
        combined = np.unique(np.concatenate(list(design.values())))
        non_target, cutoff, target = (design[k] for k in ("calibration", "threshold", "assessment"))
        with np.load(base / device / "scores.npz", allow_pickle=False) as cached:
            model = cached["z"][MODELS.index("frozen"), :, HYP]
        if len(model) != len(combined):
            raise ValueError("Frozen device score shape changed")
        src, valid, test = (model[np.searchsorted(combined, ix)] for ix in (non_target, cutoff, target))
        frozen = threshold(y[cutoff, None], valid[:, None])[0]
        diag = evaluate(src, y[non_target], frozen, test, y[target], df.patient_id.iloc[target].to_numpy())
        freeze(args.cache / f"{device}.json", diag)
        print(device, {k: (v["tp"], v["fp"]) for k, v in diag["cases"].items()}, flush=True)
        out[device] = diag
    freeze(args.output, dict(protocol_sha256=digest(protocol), devices=out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "cache", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--deadline", type=int, required=True)
    run(parser.parse_args())
