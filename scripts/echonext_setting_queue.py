"""Distinguish EchoNext care-setting enrichment from improved within-setting ranking."""

import argparse
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from disk_allowance import require_space
from echonext_qrs_morphology import ranges
from echonext_residual_queue import ENDPOINTS, PRIVATE, correction, log_odds, offset_fit, tabular_fit
from echonext_wall_thickness import METADATA_SHA, splits
from paired_metrics import freeze
from scipy.special import expit
from shd_offset import sha
from shd_screening import columns, load_scores
from threadpoolctl import threadpool_limits

SETTINGS = ("emergency", "inpatient", "outpatient", "procedural", "unknown")
MODELS = ("table", "setting_prior", "setting_interaction")
PRIOR = "https://academic.oup.com/ehjdh/article/7/8/ztag147/8818122"


def indicators(frame):
    true = frame.location_setting.fillna("unknown").to_numpy()
    return np.column_stack([true == key for key in SETTINGS]).astype(float), true


def allocations(group, mult, quota):
    cells = np.bincount(group, weights=mult, minlength=len(SETTINGS))
    fractional = quota * cells / cells.sum()
    totals = np.floor(fractional).astype(int)
    order = np.argsort(-(fractional - totals), kind="stable")
    totals[order[: quota - totals.sum()]] += 1
    return totals


def get_selected(rank, mult, quota):
    copies = mult[rank]
    used = copies.cumsum() - copies
    return np.clip(quota - used, 0, copies)


def run_queues(y, setting, probs, trials=4000):
    group = np.column_stack([setting == s for s in SETTINGS]).argmax(1)
    n = len(y)
    positive = y == 1
    ranks = {k: np.argsort(-v, kind="stable") for k, v in probs.items()}
    within = {k: [rank[group[rank] == j] for j in range(len(SETTINGS))] for k, rank in ranks.items()}
    names = tuple(k for k in probs if k != "setting_interaction")

    def workload(mult, quota, model, stratified):
        rank = ranks[model]
        if stratified:
            per = allocations(group, mult, quota)
            picked = np.zeros(n, int)
            for loc, piece in enumerate(within[model]):
                picked[piece] = get_selected(piece, mult, per[loc])
        else:
            picked = np.zeros(n, int)
            picked[rank] = get_selected(rank, mult, quota)
        return picked

    masks = np.column_stack([group == i for i in range(len(SETTINGS))])
    ones = np.ones(n, int)
    evidence = {}
    for model in probs:
        detail = {}
        for fraction in (0.05, 0.1, 0.2):
            quota = int(n * fraction)
            detail[str(fraction)] = {}
            for key, stratified in (("pooled", False), ("proportional", True)):
                selected = workload(ones, quota, model, stratified)
                base = workload(ones, quota, "table", stratified)
                detected = selected @ positive
                detail[str(fraction)][key] = dict(
                    slots=quota,
                    detected=detected.tolist(),
                    by_setting_reviewed=(selected @ masks).tolist(),
                    by_setting_detected=((selected * positive[:, 0]) @ masks).tolist(),
                    added=((selected > base).astype(int) @ positive).tolist(),
                    displaced=((base > selected).astype(int) @ positive).tolist(),
                )
        evidence[model] = dict(**detail, brier=float(np.mean((probs[model] - positive[:, 0]) ** 2)))
    rng = np.random.default_rng(346)
    differences = np.empty((trials, len(names), 2), int)
    broad = positive[:, 0]
    for row in differences:
        counts = np.bincount(rng.integers(n, size=n), minlength=n)
        quota = int(counts.sum() * 0.1)
        for policy in (False, True):
            expected = workload(counts, quota, "setting_interaction", policy) @ broad
            row[:, int(policy)] = [expected - (workload(counts, quota, k, policy) @ broad) for k in names]
    tail = 0.025 / (len(names) * 2)
    adjusted = dict(
        zip(names, np.quantile(differences, [tail, 1 - tail], axis=0).transpose(1, 2, 0).tolist(), strict=False)
    )
    return dict(
        n=n,
        available=np.isin(y, [0, 1]).sum(0).tolist(),
        positives=positive.sum(0).tolist(),
        settings=SETTINGS,
        composition=(ones @ masks).tolist(),
        endpoints=ENDPOINTS,
        evidence=evidence,
        adjusted95=adjusted,
        interval_policy_order=("pooled", "proportional"),
    )


def run(args):
    require_space(args.work, 4_000_000)
    if sha(args.metadata) != METADATA_SHA:
        raise ValueError("EchoNext metadata changed")
    data = splits(pd.read_csv(args.metadata, low_memory=False))
    train, dev = data["train"], data["val"]
    forms, _ = indicators(train)
    valid_forms, valid_setting = indicators(dev)
    x, xv = columns(train), columns(dev)
    yi = train[ENDPOINTS[0]].to_numpy(dtype=float)
    ref_private = PRIVATE / "plan-12w-residual"
    original = ref_private / "0-table.joblib"
    cached_oof = ref_private / "0-scores.npz"
    previous_protocol = args.work / "plan-12w/shd/protocol.json"
    existing = json.loads((ref_private / "0-model.json").read_text())
    if existing["table_sha256"] != sha(original) or existing["protocol"] != sha(previous_protocol):
        raise ValueError("Changed frozen table control")
    freeze(
        args.cache / "protocol.json",
        dict(
            code=sha(Path(__file__)),
            metadata=METADATA_SHA,
            baseline=sha(original),
            oof=sha(cached_oof),
            review_order="Fixed 5%, 10%, 20%, either shared cohort rank or proportional capacity across care settings.",
            mechanism="Pre-echo care setting may change prior risk or interact with ECG measurements. Compare an offset-only prior with a same-capacity gradient boosted interaction model.",
            reference=PRIOR,
            setting=SETTINGS,
            endpoint="Broad echo-confirmed SHD, component counts as secondary.",
            gate="At least two added confirmed cases per 100 slots against table and setting prior with adjusted lower bounds above zero, including positive direction within proportional allocation.",
            limit="Previously exposed official validation. Workflow setting is a predictor of referral case mix; no causal interpretation or MIMIC transfer.",
        ),
    )
    private = PRIVATE / "plan-12w-setting"
    private.mkdir(mode=0o700, exist_ok=True)
    fit_path = private / "setting-interaction.joblib"
    freeze_path = private / "setting-prior.json"
    if fit_path.exists():
        updated = joblib.load(fit_path)
    else:
        if time.time() >= args.deadline:
            raise TimeoutError("Current usage window ended")
        matrix = np.column_stack([x, forms])
        updated = tabular_fit(matrix, yi, train.patient_key.to_numpy(), np.arange(len(yi)))
        temp = fit_path.with_suffix(".partial")
        joblib.dump(updated, temp, compress=3)
        os.chmod(temp, 0o600)
        temp.replace(fit_path)
    baseline = joblib.load(original)
    raw = baseline.predict_proba(xv)[:, 1]
    if freeze_path.exists():
        offset = json.loads(freeze_path.read_text())
    else:
        rows = np.concatenate([np.arange(a, b) for a, b in ranges(len(train), "train")])
        with np.load(cached_oof, allow_pickle=False) as input_data:
            oof = input_data["oof"]
        if len(oof) != len(rows):
            raise ValueError("Prior setting model needs paired OOF source risks")
        target = yi[rows]
        ok = np.isin(target, [0, 1])
        offset = offset_fit(forms[rows][ok], target[ok], oof[ok], train.patient_key.to_numpy()[rows][ok])
        freeze(freeze_path, offset)
    scores = dict(
        table=raw,
        setting_prior=expit(log_odds(raw) + correction(offset, valid_forms)),
        setting_interaction=updated.predict_proba(np.column_stack([xv, valid_forms]))[:, 1],
    )
    truth = dev[list(ENDPOINTS)].to_numpy(float)
    whole = run_queues(truth, valid_setting, scores)
    ids, p = load_scores(args.work / "shd-screening-v1/mini-scores", "val", len(dev), 512)
    matched = run_queues(truth[ids], valid_setting[ids], dict({k: v[ids] for k, v in scores.items()}, mini=p[:, -1]))
    freeze(
        args.output,
        dict(
            protocol_sha256=sha(args.cache / "protocol.json"),
            models_sha256=[sha(fit_path), sha(freeze_path)],
            full_development=whole,
            matched_mini_development=matched,
        ),
    )
    for name, table in (("full development", whole), ("Mini matched", matched)):
        print(
            name,
            {
                k: (v["0.1"]["pooled"]["detected"][0], v["0.1"]["proportional"]["detected"][0])
                for k, v in table["evidence"].items()
            },
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "metadata", "cache", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--deadline", type=int, required=True)
    with threadpool_limits(limits=1):
        run(parser.parse_args())
