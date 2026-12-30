"""Separate pulmonary-pressure risk from the probability of a documented measurement."""

import argparse
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from disk_allowance import require_space
from echonext_residual_queue import PRIVATE, queue, weight
from echonext_setting_queue import indicators
from echonext_wall_thickness import METADATA_SHA, splits
from paired_metrics import freeze
from shd_offset import sha
from shd_screening import COMPONENTS, columns, load_scores
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

TARGETS = (("pasp_gte_45", "pasp_value"), ("tr_max_gte_32", "tr_max_velocity_value"))
MODELS = ("encoded_flag", "measurement_only", "conditional", "factorized", "inverse_weighted")
REFERENCE = "https://pubmed.ncbi.nlm.nih.gov/29960993/"


def load_or_fit(path, x, y, patient, select, extra=None):
    if path is not None and path.exists():
        return joblib.load(path)
    model = HistGradientBoostingClassifier(
        max_iter=70, max_leaf_nodes=15, min_samples_leaf=60, l2_regularization=4.0, random_state=42
    )
    w = weight(patient[select])
    if extra is not None:
        w = w * extra[select]
        w = w / w.mean()
    model.fit(x[select], y[select], sample_weight=w)
    if path is not None:
        tmp = path.with_suffix(".partial")
        joblib.dump(model, tmp, compress=3)
        os.chmod(tmp, 0o600)
        tmp.replace(path)
    return model


def source_fit(args, private, seq, x, y, measured, patient, dev_x):
    rows = np.arange(len(y))
    included = np.flatnonzero(measured)
    if np.any(y & ~measured):
        raise ValueError("A positive published abnormality lacks its measurement")
    naive = load_or_fit(private / f"{seq}-flag.joblib", x, y, patient, rows)
    observed = load_or_fit(private / f"{seq}-measurement.joblib", x, measured, patient, rows)
    complete = load_or_fit(private / f"{seq}-conditional.joblib", x, y, patient, included)
    propensity_path = private / f"{seq}-measurement-oof.npy"
    if propensity_path.exists():
        propensity = np.load(propensity_path, allow_pickle=False)
    else:
        propensity = np.empty(len(y))
        for train, val in GroupKFold(4).split(x, measured, groups=patient):
            if time.time() >= args.deadline:
                raise TimeoutError("Current usage window ended")
            if set(patient[train]) & set(patient[val]):
                raise ValueError("Propensity validation patients overlap")
            est = load_or_fit(None, x, measured, patient, train)
            propensity[val] = est.predict_proba(x[val])[:, 1]
        partial = propensity_path.with_suffix(".partial")
        with os.fdopen(os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as f:
            np.save(f, propensity)
        partial.replace(propensity_path)
    if propensity.shape != (len(y),):
        raise ValueError("Invalid propensity checkpoint")
    weighted = load_or_fit(
        private / f"{seq}-inverse.joblib", x, y, patient, included, extra=1.0 / propensity.clip(0.2, 1.0)
    )
    base = naive.predict_proba(dev_x)[:, 1]
    probability_measurement = observed.predict_proba(dev_x)[:, 1]
    conditional = complete.predict_proba(dev_x)[:, 1]
    inverse = weighted.predict_proba(dev_x)[:, 1]
    return dict(
        encoded_flag=base,
        measurement_only=probability_measurement,
        conditional=conditional,
        factorized=conditional * probability_measurement,
        inverse_weighted=inverse,
    ), dict(
        oof_measurement_auc=float(roc_auc_score(measured, propensity)),
        measured_probability_quantiles=np.quantile(propensity[included], [0.01, 0.10, 0.5, 0.9]).tolist(),
        measured_clipped=int((propensity[included] < 0.2).sum()),
        measured_count=len(included),
        train_count=len(y),
        positives=int(y.sum()),
    )


def report(scores, y, measured):
    scope = {"all_referred": np.ones(len(y), bool), "measurement_known": measured}
    result = {}
    comparisons = [k for k in scores if k != "inverse_weighted"]
    for label, consider in scope.items():
        active_y = y[consider]
        known = measured[consider]
        n = len(known)
        counts = np.ones(n, int)
        order = {k: np.argsort(-v[consider], kind="stable") for k, v in scores.items()}
        row = {}
        for name, rank in order.items():
            row[name] = {}
            for fraction in (0.05, 0.10, 0.20):
                choice, slots = queue(rank, n, counts, fraction)
                row[name][str(fraction)] = dict(
                    slots=slots,
                    confirmed=int(choice @ active_y),
                    observed_below_cut=int(choice @ (known & ~active_y)),
                    unverified=int(choice @ ~known),
                    missed_confirmed=int((1 - choice) @ active_y),
                )
        rng = np.random.default_rng(662)
        stats = np.empty((2500, len(comparisons)), int)
        for i in range(len(stats)):
            copies = np.bincount(rng.integers(n, size=n), minlength=n)
            hits = {name: int(queue(rank, n, copies, 0.10)[0] @ active_y) for name, rank in order.items()}
            stats[i] = [hits["inverse_weighted"] - hits[name] for name in comparisons]
        tail = 0.025 / (len(comparisons) * len(scope) * len(TARGETS))
        result[label] = dict(
            n=n,
            known=int(known.sum()),
            positives=int(active_y.sum()),
            arms=row,
            ipw_minus=np.quantile(stats, [tail, 1 - tail], axis=0).T.tolist(),
            contrasts=comparisons,
        )
    return result


def run(args):
    require_space(args.work, 12_000_000)
    if sha(args.metadata) != METADATA_SHA:
        raise ValueError("EchoNext metadata differs from established release")
    data = splits(pd.read_csv(args.metadata, low_memory=False))
    train, dev = data["train"], data["val"]
    protocol = args.cache / "protocol.json"
    freeze(
        protocol,
        dict(
            code=sha(Path(__file__)),
            metadata=METADATA_SHA,
            targets=TARGETS,
            clinical_reference=REFERENCE,
            design="Patient-group out-of-fold ascertainment propensity; only pre-echo ECG and setting predictors. Clip weight at five.",
            primary="Number of confirmed elevated PASP measurements at 10% allocation with measured negatives and unverified exams separately.",
            falsification="Compare treating unmeasured as negative, measurement-only ranking, measured-only disease fit, factorized documented-positive risk, and Mini on its matched cohort.",
            advancement="2 extra confirmed cases per 100 slots over flag and measured-only controls, positive confidence bounds over both and no >2% increase in unverified slots. Positive direction among measured-only patients.",
            limitation="Inverse weighting requires selection on observed predictors for transport to patients with no reported measurement. Their outcomes are unknown and cannot validate that assumption.",
        ),
    )
    private = PRIVATE / "plan-12w-ascertainment" / sha(protocol)[:20]
    private.mkdir(mode=0o700, parents=True, exist_ok=True)
    x, x_dev = (np.column_stack([columns(t), indicators(t)[0]]) for t in (train, dev))
    group = train.patient_key.to_numpy()
    val, mini = load_scores(args.work / "shd-screening-v1/mini-scores", "val", len(dev), 512)
    findings = {}
    for name, value in TARGETS:
        if time.time() >= args.deadline:
            raise TimeoutError("Current usage window ended")
        part = args.cache / f"{name}.json"
        if part.exists():
            findings[name] = json.loads(part.read_text())
            continue
        y, y_dev = (d[f"{name}_flag"].eq(1).to_numpy() for d in (train, dev))
        m, m_dev = (np.isfinite(d[value].to_numpy(dtype=float)) for d in (train, dev))
        if np.any(y_dev & ~m_dev):
            raise ValueError("Published development outcomes contradict measurement presence")
        p, info = source_fit(args, private, name, x, y, m, group, x_dev)
        panel = {k: v[val] for k, v in p.items()}
        panel["mini"] = mini[:, COMPONENTS.index(name)]
        result = dict(
            train=info,
            full_development=report(p, y_dev, m_dev),
            matched_mini=report(panel, y_dev[val], m_dev[val]),
            saved_fit_sha256={f.name: sha(f) for f in private.glob(f"{name}-*.joblib")},
        )
        freeze(part, result)
        findings[name] = result
        print(
            name,
            {
                s: {k: (v["0.1"]["confirmed"], v["0.1"]["unverified"]) for k, v in b["arms"].items()}
                for s, b in result["full_development"].items()
            },
            flush=True,
        )
    freeze(args.output, dict(protocol_sha256=sha(protocol), outcomes=findings))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "metadata", "cache", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--deadline", type=int, required=True)
    with threadpool_limits(limits=1):
        run(parser.parse_args())
