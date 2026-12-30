from __future__ import annotations

import numpy as np

from ecg_reliability.decision.input_gate import evaluate_ecg_physics_gate, inspect_ecg_physics


def _clean_ecg(fs: float = 500.0, gain: float = 1.0) -> np.ndarray:
    t = np.linspace(0.0, 10.0, int(10 * fs), endpoint=False)
    # Synthetic physiological QRS-like pulse train at 60 bpm (1 Hz)
    qrs = np.exp(-((t % 1.0 - 0.3) ** 2) / (2 * 0.015**2))
    # Lead I and II positive R-wave, III = II - I (Einthoven exact), aVR negative
    i_lead = 0.8 * gain * qrs
    ii_lead = 1.2 * gain * qrs
    iii_lead = ii_lead - i_lead
    avr = -0.5 * (i_lead + ii_lead)
    avl = i_lead - 0.5 * ii_lead
    avf = ii_lead - 0.5 * i_lead
    v = np.stack(
        [
            -0.5 * gain * qrs,
            0.2 * gain * qrs,
            0.7 * gain * qrs,
            1.1 * gain * qrs,
            1.3 * gain * qrs,
            1.0 * gain * qrs,
        ]
    )
    return np.vstack([i_lead, ii_lead, iii_lead, avr, avl, avf, v])


def test_clean_ecg_passes_physics_gate():
    sig = _clean_ecg(fs=500.0, gain=1.0)
    rep = inspect_ecg_physics(sig, fs_hz=500.0)
    assert rep["status"] == "PASS"
    assert rep["reject"] is False
    assert rep["metrics"]["einthoven_rel_residual"] < 1e-6
    assert rep["metrics"]["goldberger_rel_residual"] < 1e-6


def test_gain_and_unit_mismatch_rejected():
    low = _clean_ecg(gain=0.05)
    high = _clean_ecg(gain=50.0)
    assert inspect_ecg_physics(low)["reject"] is True
    assert "abnormal_low_gain" in inspect_ecg_physics(low)["reasons"]
    assert inspect_ecg_physics(high)["reject"] is True


def test_ra_la_lead_reversal_detected():
    sig = _clean_ecg()
    # Swap RA and LA: I -> -I, II <-> III, aVR <-> aVL
    swapped = sig.copy()
    swapped[0] = -sig[0]
    swapped[1], swapped[2] = sig[2].copy(), sig[1].copy()
    swapped[3], swapped[4] = sig[4].copy(), sig[3].copy()
    rep = inspect_ecg_physics(swapped)
    assert rep["reject"] is True
    assert "suspected_ra_la_lead_reversal" in rep["reasons"]


def test_hf_muscle_noise_and_batch_gate():
    rng = np.random.default_rng(7)
    clean = _clean_ecg()
    t = np.linspace(0.0, 10.0, 5000, endpoint=False)
    noisy = clean + 0.8 * np.sin(2 * np.pi * 80.0 * t) + 0.2 * rng.normal(size=clean.shape)
    batch = np.stack([clean, noisy])
    res = evaluate_ecg_physics_gate(batch, fs_hz=500.0)
    assert res["n_records"] == 2
    assert res["reject_mask"].tolist() == [False, True]
