import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from shd_screening import evaluate, mix, pilot_rows


def test_review_uses_exact_quota_and_keeps_missing_component_unknown():
    labels = np.array([[1, np.nan, 1], [0, np.nan, 0], [1, np.nan, 0], [0, np.nan, 0]])
    value, counts = evaluate(labels, np.array([2, 2, 1, 0]), 0.5)
    assert counts == {"slots": 2, "detected": [1, 0, 1], "available": [2, 0, 1], "coverage": [0.5, None, 1.0]}
    assert value[0] == 50 and np.isnan(value[1])


def test_bootstrap_preserves_patient_multiplicity_at_boundary():
    label = np.array([[1], [0], [0]])
    _, counts = evaluate(label, np.array([3, 2, 1]), 0.5, np.array([3, 1, 0]))
    assert counts["slots"] == counts["detected"][0] == 2
    assert counts["available"] == [3]


def test_mix_endpoints_and_pilot_rows():
    scores = np.array([[0.15, 0.20, 0.9], [0.40, 0.35, 0.7], [0.01, 0.03, 0.2]])
    prevalence = np.array([0.1, 0.2])
    assert np.argsort(-mix(scores, prevalence, 0)).tolist() == [0, 1, 2]
    assert np.argsort(-mix(scores, prevalence, 1)).tolist() == [1, 0, 2]
    rows = pilot_rows(5442, 256)
    assert len(np.unique(rows)) == 256 and rows.min() >= 0 and rows.max() < 5442
