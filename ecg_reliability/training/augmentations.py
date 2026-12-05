from __future__ import annotations

from typing import Any

import numpy as np
import torch

from ecg_reliability.robustness.perturbations import (
    amplitude_scaling_range,
    baseline_wander,
    gaussian_noise,
    lead_dropout_random,
    partial_flatline,
)

AUGMENTATION_PROFILES: dict[str, dict[str, Any]] = {
    "none": {
        "description": "Clean training without waveform or lead-loss augmentations.",
        "p": 0.0,
        "ops": [],
    },
    "mild_waveform": {
        "description": "Mild Gaussian noise, baseline wander, and gain jitter.",
        "p": 0.5,
        "ops": [
            {"name": "gaussian_noise", "std": 0.02, "prob": 0.5},
            {"name": "baseline_wander", "amplitude": 0.05, "frequency_hz": 0.33, "prob": 0.4},
            {"name": "amplitude_scaling", "scale_min": 0.9, "scale_max": 1.1, "prob": 0.5},
        ],
    },
    "lead_dropout_light": {
        "description": "Random single-lead dropout and partial flatline regularization.",
        "p": 0.5,
        "ops": [
            {"name": "lead_dropout_random", "num_leads": 1, "prob": 0.35},
            {"name": "partial_flatline", "fraction": 0.4, "prob": 0.25},
        ],
    },
    "combined_robust": {
        "description": "Combined mild waveform perturbations with light random lead dropout.",
        "p": 0.65,
        "ops": [
            {"name": "gaussian_noise", "std": 0.02, "prob": 0.4},
            {"name": "baseline_wander", "amplitude": 0.05, "frequency_hz": 0.33, "prob": 0.3},
            {"name": "amplitude_scaling", "scale_min": 0.9, "scale_max": 1.1, "prob": 0.4},
            {"name": "lead_dropout_random", "num_leads": 1, "prob": 0.25},
            {"name": "partial_flatline", "fraction": 0.4, "prob": 0.2},
        ],
    },
    "no_augmentation": {
        "description": "Published SJ-AITU sweep baseline without augmentation.",
        "p": 0.0,
        "ops": [],
    },
    "current_profile": {
        "description": "Published SJ-AITU baseline augmentation profile (noise std 0.01, gain 0.9-1.1, single/group lead dropout).",
        "p": 1.0,
        "ops": [
            {"name": "gaussian_noise", "std": 0.01, "prob": 0.2},
            {"name": "amplitude_scaling", "scale_min": 0.9, "scale_max": 1.1, "prob": 0.2},
            {"name": "baseline_wander", "amplitude": 0.03, "frequency_hz": 0.33, "prob": 0.15},
            {"name": "lead_dropout_random", "num_leads": 1, "prob": 0.08},
        ],
    },
    "stronger_signal_regularization": {
        "description": "Published SJ-AITU stronger waveform noise/wander/scaling regularization profile.",
        "p": 1.0,
        "ops": [
            {"name": "gaussian_noise", "std": 0.01, "prob": 0.3},
            {"name": "amplitude_scaling", "scale_min": 0.9, "scale_max": 1.1, "prob": 0.25},
            {"name": "baseline_wander", "amplitude": 0.03, "frequency_hz": 0.33, "prob": 0.25},
            {"name": "lead_dropout_random", "num_leads": 1, "prob": 0.08},
        ],
    },
    "stronger_dropout_regularization": {
        "description": "Published SJ-AITU validation-selected profile with stronger lead-dropout regularization.",
        "p": 1.0,
        "ops": [
            {"name": "gaussian_noise", "std": 0.01, "prob": 0.2},
            {"name": "amplitude_scaling", "scale_min": 0.9, "scale_max": 1.1, "prob": 0.2},
            {"name": "baseline_wander", "amplitude": 0.03, "frequency_hz": 0.33, "prob": 0.15},
            {"name": "lead_dropout_random", "num_leads": 1, "prob": 0.12},
        ],
    },
}


def resolve_augmentation_profile(aug_cfg: dict[str, Any] | None) -> dict[str, Any]:
    if not aug_cfg:
        return dict(AUGMENTATION_PROFILES["none"], profile="none")
    profile_name = str(aug_cfg.get("profile", "none") or "none")
    if profile_name not in AUGMENTATION_PROFILES:
        raise ValueError(
            f"Unknown augmentation profile {profile_name!r}; expected one of {sorted(AUGMENTATION_PROFILES)}"
        )
    spec = dict(AUGMENTATION_PROFILES[profile_name])
    spec["profile"] = profile_name
    if aug_cfg.get("p") is not None:
        spec["p"] = float(aug_cfg["p"])
    return spec


def augment_ecg_signal(
    signal: np.ndarray,
    profile_spec: dict[str, Any],
    *,
    sampling_rate: int = 100,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply a configured training-time augmentation profile to one ``(leads, samples)`` signal."""
    p_apply = float(profile_spec.get("p", 0.0))
    ops = profile_spec.get("ops", [])
    if p_apply <= 0.0 or not ops:
        return np.asarray(signal, dtype=np.float32)

    generator = rng if rng is not None else np.random.default_rng()
    if float(generator.random()) > p_apply:
        return np.asarray(signal, dtype=np.float32)

    out = np.asarray(signal, dtype=np.float32).copy()
    for op in ops:
        if float(generator.random()) > float(op.get("prob", 1.0)):
            continue
        op_name = str(op["name"])
        if op_name == "gaussian_noise":
            out = gaussian_noise(out, std=float(op.get("std", 0.02)), rng=generator)
        elif op_name == "baseline_wander":
            phase = float(generator.uniform(0.0, 2.0 * np.pi))
            out = baseline_wander(
                out,
                amplitude=float(op.get("amplitude", 0.05)),
                frequency_hz=float(op.get("frequency_hz", 0.33)),
                sampling_rate=sampling_rate,
                phase=phase,
            )
        elif op_name == "amplitude_scaling":
            out = amplitude_scaling_range(
                out,
                scale_min=float(op.get("scale_min", 0.9)),
                scale_max=float(op.get("scale_max", 1.1)),
                rng=generator,
            )
        elif op_name == "lead_dropout_random":
            out = lead_dropout_random(out, num_leads=int(op.get("num_leads", 1)), rng=generator)
        elif op_name == "partial_flatline":
            out = partial_flatline(out, fraction=float(op.get("fraction", 0.4)), rng=generator)
        else:
            raise ValueError(f"Unsupported augmentation op: {op_name!r}")
    return out.astype(np.float32)


def augment_ecg_batch(
    signals: torch.Tensor,
    profile_spec: dict[str, Any],
    *,
    sampling_rate: int = 100,
    rng: np.random.Generator | None = None,
) -> torch.Tensor:
    """Apply ``augment_ecg_signal`` across a ``(B, leads, samples)`` PyTorch batch on CPU."""
    p_apply = float(profile_spec.get("p", 0.0))
    if p_apply <= 0.0 or not profile_spec.get("ops"):
        return signals
    generator = rng if rng is not None else np.random.default_rng()
    batch_np = signals.detach().cpu().numpy()
    augmented = np.stack(
        [augment_ecg_signal(sample, profile_spec, sampling_rate=sampling_rate, rng=generator) for sample in batch_np],
        axis=0,
    )
    return torch.from_numpy(augmented).to(dtype=signals.dtype, device=signals.device)
