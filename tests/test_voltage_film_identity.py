from __future__ import annotations

import numpy as np
import torch

from ecg_reliability.models.foundation_ecg import (
    VoltageFiLMECGFounder,
    ecgfounder_z_normalize,
    extract_ecg_physics_vector,
)


def test_voltage_film_is_exact_identity_at_init():
    torch.manual_seed(0)
    model = VoltageFiLMECGFounder(num_classes=3, checkpoint_path=None, commercial=True)
    model.eval()
    rng = np.random.default_rng(42)
    raw_mv = rng.normal(0.0, 0.3, size=(4, 12, 5000)).astype(np.float32)
    x_z = torch.from_numpy(ecgfounder_z_normalize(raw_mv))
    u_phys = torch.from_numpy(extract_ecg_physics_vector(raw_mv))

    with torch.no_grad():
        out = model(x_z, u_phys)
        assert torch.allclose(out["embedding_fm"], out["embedding_fused"], atol=1e-6)
        assert u_phys.shape == (4, 28)
        assert torch.isfinite(out["logits"]).all()


def test_physics_vector_recovers_uniform_gain_shift():
    rng = np.random.default_rng(1)
    base = rng.normal(0.0, 0.4, size=(2, 12, 5000)).astype(np.float32)
    scaled = base * 2.0
    u1 = extract_ecg_physics_vector(base)
    u2 = extract_ecg_physics_vector(scaled)
    # Overall log-scale g (col 0) shifts by log(2), while relative log-scales r_j (cols 1..12) are invariant.
    assert np.allclose(u2[:, 0] - u1[:, 0], np.log(2.0), atol=1e-5)
    assert np.allclose(u2[:, 1:13], u1[:, 1:13], atol=1e-5)
