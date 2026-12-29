"""Falsify whether missing angle estimates explain the frozen EchoNext VCG result."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from echonext_residual_queue import PRIVATE, correction
from echonext_vector_queue import TARGETS, assess, collect, designs
from echonext_wall_thickness import METADATA_SHA, splits
from paired_metrics import freeze
from scipy.special import expit
from shd_offset import sha
from shd_screening import columns, load_scores
from threadpoolctl import threadpool_limits


def run(args):
    if time.time() >= args.deadline:
        raise TimeoutError("Current usage window ended")
    if sha(args.metadata) != METADATA_SHA:
        raise ValueError("Metadata release mismatch")
    base = args.work / "plan-12w/shd-vcg"
    lock = base / "protocol.json"
    private = PRIVATE / "plan-12w-vcg" / sha(lock)[:20]
    data = splits(pd.read_csv(args.metadata, low_memory=False))
    held = data["val"]
    # Require local checkpoint completeness. This sensitivity analysis never retrieves records.
    for split, blocks in (("train", 64), ("val", 32)):
        if len(list(private.glob(f"{split}-*.npz"))) != blocks:
            raise ValueError("Frozen VCG feature pilot is not complete")
    src = collect(args, data["train"], "train", None, private)
    dev = collect(args, held, "val", None, private)
    fill = np.nanmedian(columns(data["train"].iloc[src["indices"]]), axis=0)
    rows = held.iloc[dev["indices"]]
    design, valid_angle = designs(rows, dev, fill, 621)
    mini_ids, mini = load_scores(args.work / "shd-screening-v1/mini-scores", "val", len(held), 512)
    ix = np.searchsorted(mini_ids, dev["indices"])
    if not np.array_equal(mini_ids[ix], dev["indices"]):
        raise ValueError("Matched Mini comparison differs")
    freeze(
        args.cache / "protocol.json",
        dict(
            code=sha(Path(__file__)),
            previous_model_protocol=sha(lock),
            feasibility="Use frozen fitted arm predictions only. Check whether quality or reference availability masks an angle benefit.",
            subsets=("measured", "angle_and_measured", "angle_unclipped_and_measured"),
            primary="Confirmed cases at 10% workload within each subgroup.",
            interpretation="Exploratory and conditional. Cohorts shrink and intervals adjust across controls and endpoints within each subgroup.",
        ),
    )
    result = {}
    for i, target in enumerate(TARGETS):
        y = rows[target].to_numpy(dtype=float)
        if i == 0:
            measured = np.isfinite(rows.lvef_value.to_numpy(float))
        else:
            measured = np.isfinite(rows[["ivs_measurement", "lvpw_measurement"]].to_numpy(float)).all(1)
        weight_file = private / f"{target}-model.json"
        weights = json.loads(weight_file.read_text())
        arms = {name: expit(correction(weights[name], values)) for name, values in design.items()}
        arms["mini"] = mini[ix, i]
        scopes = dict(
            measured=measured,
            angle_and_measured=measured & valid_angle,
            angle_unclipped_and_measured=measured & valid_angle & ~dev["clipped"],
        )
        result[target] = dict(weight_sha256=sha(weight_file), comparisons={})
        for name, mask in scopes.items():
            eligible = mask & np.isin(y, [0, 1])
            probabilities = {k: v[eligible] for k, v in arms.items()}
            known = y[eligible].astype(bool)
            comparison, interval = assess(probabilities, known, ("amplitude", "matched_sham", "mini"))
            result[target]["comparisons"][name] = dict(
                n=len(known), positives=int(known.sum()), performance=comparison, spatial_minus_controls=interval
            )
            print(
                target, name, len(known), {k: value["0.1"]["detected"] for k, value in comparison.items()}, flush=True
            )
    freeze(args.output, dict(protocol_sha256=sha(args.cache / "protocol.json"), endpoints=result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "metadata", "cache", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--deadline", type=int, required=True)
    with threadpool_limits(limits=1):
        run(parser.parse_args())
