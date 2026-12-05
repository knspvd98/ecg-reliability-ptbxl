from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from ecg_reliability.decision.consistency import apply_norm_consistency_rule
from ecg_reliability.decision.harm import realized_harm
from ecg_reliability.decision.selective import uncertainty_scores


@dataclass(frozen=True)
class CompleteMissingLeadGateConfig:
    """Narrow complete-missing-lead input gate matching the SJ-AITU reliability study.

    Flags a lead as completely missing or flat when either:
    - at least ``zero_fraction_threshold`` of its samples lie within ``zero_tolerance`` of zero, or
    - its sample standard deviation falls below ``min_lead_std``.

    A record is routed to abstention when more than ``max_missing_leads`` leads are flagged.
    Partial flatline segments shorter than ``zero_fraction_threshold`` remain unflagged by design.
    """

    zero_fraction_threshold: float = 0.98
    min_lead_std: float = 1e-6
    max_missing_leads: int = 0
    zero_tolerance: float = 1e-8

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None) -> CompleteMissingLeadGateConfig:
        if not cfg:
            return cls()
        return cls(
            zero_fraction_threshold=float(cfg.get("zero_fraction_threshold", 0.98)),
            min_lead_std=float(cfg.get("min_lead_std", 1e-6)),
            max_missing_leads=int(cfg.get("max_missing_leads", 0)),
            zero_tolerance=float(cfg.get("zero_tolerance", 1e-8)),
        )


def inspect_signal_missing_leads(
    signal: np.ndarray,
    config: CompleteMissingLeadGateConfig | None = None,
) -> dict[str, Any]:
    """Inspect a single ``(leads, samples)`` ECG recording for complete missing or flat leads."""
    cfg = config or CompleteMissingLeadGateConfig()
    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D ECG signal (leads, samples), got shape {arr.shape}")

    zero_fractions = np.mean(np.abs(arr) <= cfg.zero_tolerance, axis=1)
    lead_stds = np.std(arr, axis=1)
    non_finite = ~np.all(np.isfinite(arr), axis=1)
    missing_mask = non_finite | (zero_fractions >= cfg.zero_fraction_threshold) | (lead_stds < cfg.min_lead_std)
    missing_indices = [int(idx) for idx in np.flatnonzero(missing_mask)]
    n_missing = len(missing_indices)
    return {
        "missing_lead_indices": missing_indices,
        "n_missing_leads": n_missing,
        "zero_fractions": [float(v) for v in zero_fractions],
        "lead_stds": [float(v) for v in lead_stds],
        "reject": bool(n_missing > cfg.max_missing_leads),
    }


def evaluate_complete_missing_lead_gate(
    signals: np.ndarray,
    config: CompleteMissingLeadGateConfig | None = None,
) -> dict[str, Any]:
    """Evaluate the complete-missing-lead input gate across a batch ``(N, leads, samples)``."""
    cfg = config or CompleteMissingLeadGateConfig()
    arr = np.asarray(signals, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D ECG batch (N, leads, samples), got shape {arr.shape}")

    zero_fractions = np.mean(np.abs(arr) <= cfg.zero_tolerance, axis=2)
    lead_stds = np.std(arr, axis=2)
    non_finite = ~np.all(np.isfinite(arr), axis=2)
    missing_lead_mask = non_finite | (zero_fractions >= cfg.zero_fraction_threshold) | (lead_stds < cfg.min_lead_std)
    missing_lead_counts = np.sum(missing_lead_mask, axis=1).astype(np.int64)
    reject_mask = missing_lead_counts > cfg.max_missing_leads
    return {
        "reject_mask": reject_mask,
        "missing_lead_counts": missing_lead_counts,
        "rejection_rate": float(np.mean(reject_mask)) if len(reject_mask) > 0 else 0.0,
        "n_rejected": int(np.sum(reject_mask)),
        "n_records": int(len(reject_mask)),
        "config": asdict(cfg),
    }


def _bootstrap_mean_diff(
    diffs: np.ndarray,
    *,
    n_bootstrap: int = 500,
    ci_level: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    n = len(diffs)
    if n == 0:
        return float("nan"), float("nan")
    if np.allclose(diffs, diffs[0]):
        val = float(diffs[0])
        return val, val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_bootstrap), n))
    means = np.mean(diffs[idx], axis=1)
    alpha = 1.0 - float(ci_level)
    return float(np.quantile(means, alpha / 2.0)), float(np.quantile(means, 1.0 - alpha / 2.0))


def evaluate_gated_selective_decision(
    signals: np.ndarray,
    probabilities: np.ndarray,
    labels: np.ndarray,
    *,
    fn_weights: np.ndarray,
    fp_weights: np.ndarray,
    threshold: float,
    abstain_cost: float,
    gate_config: CompleteMissingLeadGateConfig | None = None,
    n_bootstrap: int = 500,
    ci_level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare ungated vs. complete-missing-lead gated selective decision harm on a batch."""
    gate = evaluate_complete_missing_lead_gate(signals, config=gate_config)
    raw_decisions, uncertainty = uncertainty_scores(probabilities, fn_weights, fp_weights)
    base_decisions = apply_norm_consistency_rule(raw_decisions)
    realized = realized_harm(base_decisions, labels, fn_weights, fp_weights)

    ungated_accept = uncertainty <= float(threshold)
    gated_accept = ungated_accept & (~gate["reject_mask"])

    ungated_per_record_harm = np.where(ungated_accept, realized, float(abstain_cost)).astype(np.float64)
    gated_per_record_harm = np.where(gated_accept, realized, float(abstain_cost)).astype(np.float64)
    harm_diff = gated_per_record_harm - ungated_per_record_harm

    ci_low, ci_high = _bootstrap_mean_diff(
        harm_diff,
        n_bootstrap=n_bootstrap,
        ci_level=ci_level,
        seed=seed,
    )
    return {
        "ungated_coverage": float(np.mean(ungated_accept)),
        "gated_coverage": float(np.mean(gated_accept)),
        "gate_rejection_rate": float(gate["rejection_rate"]),
        "n_gate_rejected": int(gate["n_rejected"]),
        "n_records": int(gate["n_records"]),
        "ungated_expected_harm": float(np.mean(ungated_per_record_harm)),
        "gated_expected_harm": float(np.mean(gated_per_record_harm)),
        "mean_harm_difference": float(np.mean(harm_diff)),
        "harm_difference_ci_low": float(ci_low),
        "harm_difference_ci_high": float(ci_high),
        "ci_level": float(ci_level),
        "n_bootstrap": int(n_bootstrap),
        "gate_config": gate["config"],
    }
