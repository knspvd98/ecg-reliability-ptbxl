import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ecg_reliability.calibration.evidence import held_out_rows
from ecg_reliability.data.labels import TARGET_LABELS
from ecg_reliability.decision.selective import uncertainty_scores
from ecg_reliability.evaluation.thresholding import sigmoid

scripts = Path(__file__).resolve().parents[1] / "scripts"


def test_grouped_lock(tmp_path):
    run = runpy.run_path(str(scripts / "05_fit_calibration.py"))["run"]
    path = tmp_path / "index.csv"
    cfg = dict(data=dict(index_path=path), calibration=dict(methods=["isotonic"], num_bins=5))
    root = tmp_path / "predictions/net"
    cal = tmp_path / "calibration/net"
    rng = np.random.default_rng(10)
    records = []
    for i, split in enumerate(["val", "test"]):
        a = root / "raw" / split
        a.mkdir(parents=True)
        z = rng.normal(size=(40, 5)).astype("f")
        y = (z > 0).astype(int) ^ i
        ids = np.arange(40) + 40 * i
        for key, value in dict(ecg_ids=ids, logits=z, labels=y, probabilities=sigmoid(z)).items():
            np.save(a / f"{key}.npy", value)
        records.append(pd.DataFrame(y, columns=TARGET_LABELS).assign(ecg_id=ids, patient_id=ids // 2, split=split))
        pd.concat(records).to_csv(path, index=False)
        if not i:
            run(tmp_path, "net", cfg, "development")
            frozen = (cal / "lock.json").read_bytes()
            with pytest.raises(FileNotFoundError):
                held_out_rows(cal, root)
    run(tmp_path, "net", cfg, "locked")
    rows = held_out_rows(cal, root)
    assert next(r for r in rows if r["method"] == "isotonic")["macro_brier"] > 0.8
    records[1][TARGET_LABELS] = 1 - y
    pd.concat(records).to_csv(path, index=False)
    np.save(a / "labels.npy", 1 - y)
    run(tmp_path, "net", cfg, "locked")
    assert frozen == (cal / "lock.json").read_bytes()
    assert max(r["macro_brier"] for r in held_out_rows(cal, root)) < 0.3
    np.save(root / "calibrated/raw/test/ecg_ids.npy", ids[::-1])
    with pytest.raises(ValueError):
        held_out_rows(cal, root)


def test_suppressed_norm_is_priced_as_negative():
    _, risk = uncertainty_scores(np.array([[0.9, 0.8, 0, 0, 0]]), np.ones(5), np.ones(5))
    np.testing.assert_allclose(risk, [1.1])


def test_recovery_respects_independent_channels():
    api = runpy.run_path(str(scripts / "paired_voltage.py"))
    x = np.random.default_rng(4).normal(size=(2, 12, 100))
    x[:, 2:6] = 0
    x[1, 0] = 0
    fixed = api["recover"](x)
    np.testing.assert_allclose(fixed[0, 2], x[0, 1] - x[0, 0])
    np.testing.assert_array_equal(fixed[1], x[1])
    fault = api["perturb"](fixed, "electrode")
    np.testing.assert_array_equal(api["recover"](fault), fault)


def test_v1_hyp_redundant_lead_loss(monkeypatch):
    """Replay the frozen PTB-XL fold 8 comparison with no calibration or training."""
    import json
    import os

    if not os.environ.get("PTB_PAIRED_ROOT"):
        pytest.skip("Set PTB_PAIRED_ROOT to the v1 paired predictions")
    monkeypatch.syspath_prepend(str(scripts))
    import replay_voltage

    def reject_fit(*args, **kwargs):
        raise AssertionError("Prediction replay must not fit models")

    monkeypatch.setattr(replay_voltage, "cross_fit", reject_fit)
    root = Path(os.environ["PTB_PAIRED_ROOT"])
    lock = json.loads((root / "lock_42.json").read_text())
    assert lock["version"] == 1
    assert lock["rules"]["grid"]["condition"] == "limb"
    assert lock["rules"]["grid"]["label"] == "HYP"
    r = replay_voltage.replay(root, 42, 4)
    assert r["hyp_ap_delta_ci"][0] > 0
    for model in ("common", "tcn"):
        a = r[model]["targeted"]
        assert a["failure"]["full"]["pos"] == 268
        assert not a["failure"]["full"]["sparse"]
        assert a["failure"]["full"]["ci"][0] > 0
        assert a["fix"]["full"]["ci"][-1] < 0
        assert a["fix"]["full"]["fp_delta"] > 0
        assert a["clean"]["full"]["fp_delta"] == 0


def test_paired_ap_preserves_ties(monkeypatch):
    monkeypatch.syspath_prepend(str(scripts))
    import replay_voltage

    groups = np.repeat(np.arange(20), 2)
    y = np.tile([0, 1], 20)
    bounds = replay_voltage.paired_ap(groups, y, np.full(len(y), 0.5), y)
    np.testing.assert_allclose(bounds, 0.5)
