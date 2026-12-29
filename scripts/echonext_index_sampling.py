"""Compare latest ECG supervision against equal-patient and random-index controls."""

import argparse
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from disk_allowance import require_space
from echonext_residual_queue import ENDPOINTS, PRIVATE, queue, tabular_fit
from echonext_wall_thickness import METADATA_SHA, splits
from paired_metrics import freeze
from shd_offset import sha
from shd_screening import columns, load_scores
from threadpoolctl import threadpool_limits

REFERENCE = "https://physionet.org/content/echonext/1.1.1/"


def score_queues(y, context, probabilities):
    n = len(y)
    group_labels = tuple(sorted(np.unique(context)))
    solid = np.column_stack([context == key for key in group_labels])
    orders = {key: np.argsort(-p, kind="stable") for key, p in probabilities.items()}
    contrasts = [key for key in orders if key != "latest"]
    actual = np.ones(n, int)
    positive = y == 1
    report = {}
    for key, rank in orders.items():
        measurements = {}
        for c in (0.05, 0.10, 0.20):
            referrals, slots = queue(rank, n, actual, c)
            baseline, _ = queue(orders["equal_patient"], n, actual, c)
            measurements[str(c)] = dict(
                slots=slots,
                detected=(referrals @ positive).tolist(),
                confirmed_added=(np.maximum(referrals - baseline, 0) @ positive).tolist(),
                confirmed_displaced=(np.maximum(baseline - referrals, 0) @ positive).tolist(),
                by_setting=list(
                    zip(
                        group_labels,
                        (referrals @ solid).tolist(),
                        ((referrals * positive[:, 0]) @ solid).tolist(),
                        strict=False,
                    )
                ),
            )
        report[key] = dict(queues=measurements, brier=float(np.mean((probabilities[key] - positive[:, 0]) ** 2)))
    rng = np.random.default_rng(128)
    samples = np.empty((4000, len(contrasts)), int)
    for row in samples:
        count = np.bincount(rng.integers(n, size=n), minlength=n)
        t = {key: int(queue(rank, n, count, 0.10)[0] @ positive[:, 0]) for key, rank in orders.items()}
        row[:] = [t["latest"] - t[key] for key in contrasts]
    q = 0.025 / (2 * len(contrasts))
    return dict(
        n=n,
        outcomes=report,
        latest_minus_adjusted95=dict(zip(contrasts, np.quantile(samples, [q, 1 - q], axis=0).T.tolist(), strict=False)),
    )


def run(args):
    require_space(args.work, 3_000_000)
    if sha(args.metadata) != METADATA_SHA:
        raise ValueError("EchoNext metadata changed")
    data = splits(pd.read_csv(args.metadata, low_memory=False))
    source, dev = data["train"], data["val"]
    patient = source.patient_key.to_numpy()
    y = source[ENDPOINTS[0]].to_numpy(dtype=float)
    objects = source.groupby("patient_key", sort=False).indices
    latest = np.flatnonzero(source.most_recent_ecg.eq(1).to_numpy())
    if len(latest) != len(objects) or len(set(patient[latest])) != len(objects):
        raise ValueError("Latest ECG must be unique for each training patient")
    rng = np.random.default_rng(411)
    random = np.array([records[rng.integers(len(records))] for records in objects.values()])
    baseline = PRIVATE / "plan-12w-residual/0-table.joblib"
    previous = json.loads((baseline.parent / "0-model.json").read_text())
    if previous["table_sha256"] != sha(baseline):
        raise ValueError("Existing paired control changed")
    protocol = args.cache / "protocol.json"
    freeze(
        protocol,
        dict(
            code=sha(Path(__file__)),
            source=METADATA_SHA,
            previous_model=sha(baseline),
            reference=REFERENCE,
            mechanism="Use one training ECG per patient to match latest-ECG validation. Compare latest with a fixed random ECG and the existing patient-balanced all-record fit.",
            inputs="Seven pre-echo ECG measurements. Latest indicator used for training selection only.",
            primary="At fixed 10% referrals at least two extra cases per 100 referrals over both controls and positive simultaneous lower bounds; check a matched Mini cohort.",
            sensitivity="5% and 20% selection, clinical setting allocation and component counts. Official development only.",
        ),
    )
    x, xdev = columns(source), columns(dev)
    private = PRIVATE / "window3-index" / sha(protocol)[:20]
    private.mkdir(mode=0o700, parents=True, exist_ok=True)
    scores = {"equal_patient": joblib.load(baseline).predict_proba(xdev)[:, 1]}
    model_hashes = {}
    for key, take in (("latest", latest), ("random_index", random)):
        if time.time() >= args.deadline:
            raise TimeoutError("Current usage window ended")
        path = private / f"{key}.joblib"
        if path.exists():
            model = joblib.load(path)
        else:
            model = tabular_fit(x, y, patient, take)
            temp = path.with_suffix(".partial")
            joblib.dump(model, temp, compress=3)
            os.chmod(temp, 0o600)
            temp.replace(path)
        model_hashes[key] = sha(path)
        scores[key] = model.predict_proba(xdev)[:, 1]
    truth = dev[list(ENDPOINTS)].to_numpy(float)
    settings = dev.location_setting.fillna("unknown").to_numpy()
    whole = score_queues(truth, settings, scores)
    ids, mini = load_scores(args.work / "shd-screening-v1/mini-scores", "val", len(dev), 512)
    matched = score_queues(truth[ids], settings[ids], dict({k: v[ids] for k, v in scores.items()}, mini=mini[:, -1]))
    freeze(
        args.output,
        dict(
            protocol_sha256=sha(protocol),
            weights=model_hashes,
            endpoint_order=ENDPOINTS,
            training_patients=len(objects),
            multi_ecg_patients=sum(len(v) > 1 for v in objects.values()),
            differing_labels=int((source.groupby("patient_key")[ENDPOINTS[0]].nunique() > 1).sum()),
            latest_different_than_random=len(set(latest) - set(random)),
            development=whole,
            matched=matched,
        ),
    )
    for key, b in (("full", whole), ("Mini matched", matched)):
        print(key, {k: v["queues"]["0.1"]["detected"][0] for k, v in b["outcomes"].items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "metadata", "cache", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--deadline", required=True, type=int)
    with threadpool_limits(limits=1):
        run(p.parse_args())
