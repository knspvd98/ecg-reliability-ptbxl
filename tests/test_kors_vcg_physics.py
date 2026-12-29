from __future__ import annotations

import numpy as np
import torch

from ecg_reliability.models.foundation_ecg import (
    PHYS_DIM_V2,
    VoltageFiLMHead,
    extract_ecg_physics_vector_v2,
    extract_kors_vcg_3d,
)


def _synthetic_12lead_ecg(fs: int = 500, duration_s: int = 10, hr_bpm: float = 75.0, scale: float = 1.0) -> np.ndarray:
    t = np.arange(fs * duration_s) / fs
    rr = 60.0 / hr_bpm
    sig = np.zeros((12, len(t)), dtype=np.float32)
    beat_times = np.arange(0.5, duration_s - 0.5, rr)
    for bt in beat_times:
        qrs = np.exp(-0.5 * ((t - bt) / 0.015) ** 2)
        twave = 0.25 * np.exp(-0.5 * ((t - (bt + 0.24)) / 0.045) ** 2)
        # Realistic amplitudes across leads (mV)
        amps = np.array([0.8, 1.0, 0.2, -0.9, 0.6, 0.6, -0.8, -0.4, 0.3, 0.9, 1.3, 1.1], dtype=np.float32)
        sig += amps[:, None] * (qrs + twave)[None, :]
    return sig * scale


def test_kors_vcg_and_v2_physics_vector_shape_and_spike_immunity():
    clean = _synthetic_12lead_ecg(hr_bpm=75.0, scale=1.0)
    spiked = clean.copy()
    spiked[10, 1234] = 8.0  # massive single-sample electrode artifact on V5

    vcg = extract_kors_vcg_3d(clean)
    assert vcg.shape == (3, 5000)
    assert np.isfinite(vcg).all()

    u_clean = extract_ecg_physics_vector_v2(clean, fs=500.0)
    u_spiked = extract_ecg_physics_vector_v2(spiked, fs=500.0)
    assert u_clean.shape == (1, PHYS_DIM_V2)
    assert np.isfinite(u_clean).all()
    assert np.isfinite(u_spiked).all()

    # Median-beat Sokolow-Lyon (index 28 + 10 = 38) is tested against a single-sample spike.
    assert abs(float(u_spiked[0, 38] - u_clean[0, 38])) < 0.05
    # Raw HR feature (index 39) should be near (75-70)/30 = 0.167
    assert abs(float(u_clean[0, 39]) - (75.0 - 70.0) / 30.0) < 0.25


def test_v2_voltage_film_head_identity_and_dropout():
    head = VoltageFiLMHead(embed_dim=1024, phys_dim=PHYS_DIM_V2, num_classes=6, dropout=0.25)
    head.eval()
    h = torch.randn(4, 1024)
    u = torch.randn(4, PHYS_DIM_V2)
    with torch.no_grad():
        logits, h_out = head(h, u)
    assert logits.shape == (4, 6)
    assert torch.allclose(h, h_out, atol=1e-6)
