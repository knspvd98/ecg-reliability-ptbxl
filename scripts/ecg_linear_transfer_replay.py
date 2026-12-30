"""Replay the paired linear-control transfer intervals from frozen predictions."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from ecg_projection_transfer import COHORTS, aggregate, splits
from voltage_reliability import LABELS, digest, freeze

cache = Path("work/plan-12w/window3/ecg-transfer")
decision = cache / "decision.json"
rules = json.loads(decision.read_text())["calibrated"]
frame = pd.read_parquet("work/ecg/index.parquet")
partition = splits(frame)
comparisons = {}
for site in COHORTS:
    ix = partition[site]
    with np.load(cache / f"{site}.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["indices"], ix)
        z = f["scores"][[0, 2, 1]]
    result = aggregate(z, frame[LABELS].to_numpy()[ix], frame.patient_id.to_numpy()[ix], [rules[i] for i in (0, 2, 1)])
    comparisons[site] = dict(
        linear_minus_original_ci=result["projection_minus_adjusted95"]["original"],
        linear_minus_projection_ci=result["projection_minus_adjusted95"]["linear"],
    )
freeze(
    Path("outputs/plan-12w/window3/ecg-linear-transfer-sensitivity.json"),
    dict(frozen_decision_sha256=digest(decision), comparisons=comparisons),
)
