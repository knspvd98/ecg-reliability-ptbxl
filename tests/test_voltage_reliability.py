import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from paired_metrics import paired_decisions
from voltage_reliability import LABELS, amplitude, require_disjoint, run_pair


def test_voltage_decomposition_and_units():
    rng = np.random.default_rng(44)
    signals = rng.integers(-500, 500, (4, 12, 1000), dtype=np.int16)
    r, g, flat, clipped = amplitude(signals)
    rr, gg, *_ = amplitude(signals * 2 + 200)
    np.testing.assert_allclose(r.sum(axis=1), 0, atol=1e-12)
    np.testing.assert_allclose(np.exp(r + g), signals.std(axis=-1) * 0.001)
    np.testing.assert_allclose(rr, r, atol=1e-12)
    np.testing.assert_allclose(gg - g, np.log(2), atol=1e-12)
    assert not (flat | clipped).any()
    with pytest.raises(ValueError):
        amplitude(signals.astype(float))


def test_target_labels_cannot_change_frozen_fit(tmp_path):
    rng = np.random.default_rng(9)
    groups = np.arange(300) // 2
    y = np.tile(np.arange(300)[:, None] % 2, (1, 5))
    df = pd.DataFrame(y, columns=LABELS).assign(
        ecg_id=np.arange(300),
        patient_id=groups,
        site=0,
        device="x",
        scp_codes="{}",
        validated_by_human=True,
        baseline_drift=None,
        static_noise=None,
        burst_noise=None,
        electrodes_problems=None,
    )
    raw = rng.integers(-300, 300, (300, 12, 1000), dtype=np.int16)
    z = rng.normal(size=y.shape)
    parts = {9: np.arange(100), 7: np.arange(100, 200), 8: np.arange(200, 300)}

    def cache(values):
        return {
            k: dict(y=df[LABELS].to_numpy()[ii], ids=ii, patient=groups[ii], clean=values[ii], weights=np.ones(5))
            for k, ii in parts.items()
        }

    args = SimpleNamespace(cache=tmp_path, unig=None)
    run_pair(args, df, raw, "first", cache(z), cache(z + 0.1))
    df.loc[200:, LABELS] = 1 - df.loc[200:, LABELS]
    run_pair(args, df, raw, "second", cache(z), cache(z + 0.1))
    assert (tmp_path / "first/lock.json").read_bytes() == (tmp_path / "second/lock.json").read_bytes()
    np.testing.assert_array_equal(
        np.load(tmp_path / "first/8.npz")["probs"], np.load(tmp_path / "second/8.npz")["probs"]
    )
    with pytest.raises(ValueError, match="crosses"):
        require_disjoint(df, {7: np.array([2]), 8: np.array([3])})


def test_paired_intervals_and_review_ties():
    ids = np.arange(60)
    y = ids % 2 == 0
    data = paired_decisions(ids, ids // 2, y, ~y, y, np.ones(60), np.ones(60), (0.5, 0.5))
    assert data["fn_ci"] == [-100] * 4 and data["fp_ci"] == [-100] * 4
    assert data["review"]["reference"]["review"] == data["review"]["candidate"]["review"] == 6
    with pytest.raises(ValueError, match="Duplicate"):
        paired_decisions(np.zeros(60), ids // 2, y, ~y, y)
    sparse = paired_decisions(ids, ids, np.zeros(60), y, ~y)
    assert sparse["fn_ci"] is None and sparse["fn_per100"] is None
