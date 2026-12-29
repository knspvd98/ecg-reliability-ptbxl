"""Bound queue differences when a referenced echo measurement is unavailable."""

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from disk_allowance import require_space
from echonext_ascertainment import TARGETS
from echonext_residual_queue import PRIVATE, queue
from echonext_setting_queue import indicators
from echonext_wall_thickness import METADATA_SHA, splits
from paired_metrics import freeze
from shd_offset import sha
from shd_screening import columns
from threadpoolctl import threadpool_limits

CONTRASTS = (
    ("conditional", "encoded_flag"),
    ("inverse_weighted", "encoded_flag"),
    ("inverse_weighted", "conditional"),
    ("factorized", "encoded_flag"),
)


def exclusive_diff(a, b, confirmed, unmeasured):
    only_a = np.maximum(a - b, 0)
    only_b = np.maximum(b - a, 0)
    return (int((only_a - only_b) @ confirmed), int(only_a @ unmeasured), int(only_b @ unmeasured))


def analyze(score, y, measured):
    n = len(y)
    person = np.ones(n, dtype=int)
    missing = ~measured
    ranks = {name: np.argsort(-p, kind="stable") for name, p in score.items()}
    chosen = {name: queue(order, n, person, 0.10)[0] for name, order in ranks.items()}
    results = {}
    for a, b in CONTRASTS:
        change, extra_unknown, removed_unknown = exclusive_diff(chosen[a], chosen[b], y, missing)
        tipping = []
        for base_unknown_risk in (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0):
            shared_risk_effect = change + base_unknown_risk * (extra_unknown - removed_unknown)
            p_needed = (base_unknown_risk * removed_unknown - change) / extra_unknown if extra_unknown else None
            tipping.append(
                dict(
                    shared_assumed_unknown_prevalence=base_unknown_risk,
                    delta_at_equal_unknown_prevalence=shared_risk_effect,
                    candidate_unknown_prevalence_at_tie=p_needed,
                )
            )
        results[f"{a}_minus_{b}"] = dict(
            confirmed_delta=change,
            candidate_only_unknown=extra_unknown,
            control_only_unknown=removed_unknown,
            exact_bounds_over_all_unmeasured_assignments=[change - removed_unknown, change + extra_unknown],
            common_referrals=int(np.minimum(chosen[a], chosen[b]).sum()),
            sensitivity=tipping,
        )
    return dict(
        n=n,
        slots=n // 10,
        documented_negatives=int((measured & ~y).sum()),
        documented_positives=int(y.sum()),
        unreported=int(missing.sum()),
        comparisons=results,
    )


def run(args):
    require_space(args.work, 500_000)
    if time.time() >= args.deadline:
        raise TimeoutError("Current usage window ended")
    if sha(args.metadata) != METADATA_SHA:
        raise ValueError("EchoNext release mismatch")
    previous = args.work / "plan-12w/shd-ascertainment/protocol.json"
    directory = PRIVATE / "plan-12w-ascertainment" / sha(previous)[:20]
    protocol = args.cache / "protocol.json"
    freeze(
        protocol,
        dict(
            code=sha(Path(__file__)),
            metadata=METADATA_SHA,
            originating_fit_lock=sha(previous),
            contrasts=CONTRASTS,
            fraction=0.10,
            interpretation="Exact finite-cohort bounds when true unmeasured outcomes are arbitrary. Queue overlap cancels. Sensitivity values are assumptions.",
        ),
    )
    dev = splits(pd.read_csv(args.metadata, low_memory=False))["val"]
    x = np.column_stack([columns(dev), indicators(dev)[0]])
    record = {}
    for name, measurement in TARGETS:
        keys = dict(
            encoded_flag="flag", conditional="conditional", inverse_weighted="inverse", ascertainment="measurement"
        )
        models = {k: directory / f"{name}-{value}.joblib" for k, value in keys.items()}
        summary = json.loads((args.work / "plan-12w/shd-ascertainment" / f"{name}.json").read_text())
        if any(sha(f) != summary["saved_fit_sha256"][f.name] for f in models.values()):
            raise ValueError("Ascertainment model checksum changed")
        scores = {k: joblib.load(f).predict_proba(x)[:, 1] for k, f in models.items()}
        scores["factorized"] = scores.pop("ascertainment") * scores["conditional"]
        record[name] = analyze(
            scores, dev[f"{name}_flag"].eq(1).to_numpy(), np.isfinite(dev[measurement].to_numpy(float))
        )
        print(
            name,
            {k: row["exact_bounds_over_all_unmeasured_assignments"] for k, row in record[name]["comparisons"].items()},
            flush=True,
        )
    freeze(args.output, dict(protocol_sha256=sha(protocol), results=record))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "metadata", "cache", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--deadline", type=int, required=True)
    with threadpool_limits(limits=1):
        run(parser.parse_args())
