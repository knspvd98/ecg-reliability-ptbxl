import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from echonext_wall_thickness import SHAPE, amplitude, batch_ranges, run, splits

PARAMS = dict(mean=[2.0] * 12, std=list(range(2, 14)), lowerbound=[-20.0] * 12, upperbound=[20.0] * 12)


def test_bounded_training_rows_and_inversion():
    windows = batch_ranges(72475, "train")
    assert sum(end - start for start, end in windows) == 4096
    assert all(not (a0 < b1 and b0 < a1) for (a0, a1), (b0, b1) in zip(windows[:-1], windows[1:], strict=False))
    t = np.sin(np.arange(2500) / 5)[None, None, :, None]
    a = np.arange(1, 13)[None, None, None, :]
    restored = t * a
    encoded = (restored - 2) / PARAMS["std"]
    obs = amplitude(encoded, PARAMS)
    np.testing.assert_allclose(np.exp(obs["relative"] + obs["global_scale"]), restored[:, 0].std(axis=1))
    assert obs["outside"] == 0 and not obs["flat"].any()


def test_eval_labels_cannot_change_frozen_training(tmp_path):
    rng = np.random.default_rng(42)
    meta = pd.DataFrame(
        dict(
            patient_key=[f"p{i}" for i in range(60)],
            split=np.repeat(["train", "val", "test"], 20),
            age_at_ecg=np.arange(60) + 21,
            sex=["male", "female"] * 30,
            qrs_duration=np.arange(60) + 70,
            ivs_measurement=np.linspace(0.7, 1.6, 60),
            lvpw_measurement=np.linspace(0.8, 1.7, 60),
        )
    )
    waves = {}
    for split in ("train", "val", "test"):
        x = np.clip(rng.normal(0, 8, (20, *SHAPE)), -20, 20)
        waves[f"EchoNext_{split}_waveforms.npy"] = (x - 2) / PARAMS["std"]

    def batches(name, n, ranges):
        assert len(waves[name]) == n
        return (waves[name][a:b] for a, b in ranges)

    target = tmp_path / "training.lock.json"
    first = run(meta, batches, PARAMS, target)
    before = target.read_bytes()
    meta.loc[meta.split == "test", "ivs_measurement"] = 2.8
    second = run(meta, batches, PARAMS, target)
    assert target.read_bytes() == before and first["test"] != second["test"] and first["val"] == second["val"]
    meta.loc[40, "patient_key"] = meta.loc[0, "patient_key"]
    with pytest.raises(ValueError, match="overlap"):
        splits(meta)


def test_byte_ranges_preserve_waveform_row_order():
    import io

    from echonext_wall_thickness import AuthorizedRanges

    source = np.arange(4 * 2500 * 12, dtype="float32").reshape(4, *SHAPE)
    out = io.BytesIO()
    np.save(out, source)
    raw = out.getvalue()
    remote = object.__new__(AuthorizedRanges)
    remote.read = lambda name, a, b: (raw[a : b + 1], len(raw))
    a, b = remote.waveforms("test.npy", 4, [(1, 3), (3, 4)])
    np.testing.assert_array_equal(a, source[1:3])
    np.testing.assert_array_equal(b, source[3:])
