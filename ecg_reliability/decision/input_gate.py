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


@dataclass(frozen=True)
class ECGPhysicsGateConfig:
    """Comprehensive ECG Physics Gate v2 (missing leads, gain sanity, clipping, lead reversal, SNR)."""

    zero_fraction_threshold: float = 0.98
    min_lead_std_mv: float = 1e-4
    max_missing_leads: int = 0
    zero_tolerance: float = 1e-8
    min_median_rms_mv: float = 0.03
    max_median_rms_mv: float = 3.5
    max_abs_mv: float = 20.0
    clipping_abs_mv: float = 32.0
    max_clipping_fraction: float = 0.01
    einthoven_max_rel_residual: float = 0.20
    goldberger_max_rel_residual: float = 0.20
    ra_la_corr_v6_threshold: float = -0.25
    max_baseline_power_ratio: float = 0.85
    max_hf_noise_power_ratio: float = 0.45
    max_mains_power_ratio: float = 0.35


def _spectral_noise_ratios(centered: np.ndarray, fs_hz: float) -> dict[str, float]:
    n_samples = centered.shape[-1]
    if n_samples < 32 or fs_hz <= 0:
        return {"baseline_ratio": 0.0, "hf_noise_ratio": 0.0, "mains_ratio": 0.0}
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / float(fs_hz))
    power = np.abs(np.fft.rfft(centered, axis=-1)) ** 2
    total_power = float(np.sum(power)) + 1e-12
    baseline_ratio = float(np.sum(power[:, freqs < 0.5]) / total_power)
    if fs_hz >= 150.0:
        hf_noise_ratio = float(np.sum(power[:, freqs > 40.0]) / total_power)
        mains_mask = ((freqs >= 48.5) & (freqs <= 51.5)) | ((freqs >= 58.5) & (freqs <= 61.5))
        mains_ratio = float(np.sum(power[:, mains_mask]) / total_power)
    else:
        hf_noise_ratio = 0.0
        mains_ratio = 0.0
    return {
        "baseline_ratio": baseline_ratio,
        "hf_noise_ratio": hf_noise_ratio,
        "mains_ratio": mains_ratio,
    }


def inspect_ecg_physics(
    signal_mv: np.ndarray,
    *,
    fs_hz: float = 500.0,
    config: ECGPhysicsGateConfig | None = None,
) -> dict[str, Any]:
    """Inspect a single 12-lead ECG `(12, samples)` in millivolts for physical validity.

    Canonical lead order assumed for limb checks:
    0:I, 1:II, 2:III, 3:aVR, 4:aVL, 5:aVF, 6:V1, 7:V2, 8:V3, 9:V4, 10:V5, 11:V6.
    """
    cfg = config or ECGPhysicsGateConfig()
    arr = np.asarray(signal_mv, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != 12:
        raise ValueError(f"Expected 12-lead ECG (12, samples) in mV, got shape {arr.shape}")

    reasons_reject: list[str] = []
    reasons_warn: list[str] = []

    if not np.isfinite(arr).all():
        reasons_reject.append("non_finite_samples")
        return {
            "status": "REJECT",
            "reject": True,
            "reasons": reasons_reject,
            "metrics": {},
        }

    centered = arr - arr.mean(axis=1, keepdims=True)
    lead_stds = centered.std(axis=1)
    zero_fractions = np.mean(np.abs(arr) <= cfg.zero_tolerance, axis=1)
    missing_mask = (zero_fractions >= cfg.zero_fraction_threshold) | (lead_stds < cfg.min_lead_std_mv)
    n_missing = int(np.sum(missing_mask))
    if n_missing > cfg.max_missing_leads:
        reasons_reject.append(f"missing_or_flat_leads:{n_missing}")

    median_rms = float(np.median(lead_stds))
    max_abs = float(np.max(np.abs(centered)))
    if max_abs > cfg.max_abs_mv:
        reasons_reject.append("abnormal_high_amplitude_or_unit_mismatch")
    elif median_rms < cfg.min_median_rms_mv:
        reasons_reject.append("abnormal_low_gain")
    elif median_rms > cfg.max_median_rms_mv:
        reasons_reject.append("abnormal_high_gain")

    clip_frac = float(np.mean(np.abs(arr) >= cfg.clipping_abs_mv))
    if clip_frac > cfg.max_clipping_fraction:
        reasons_reject.append("adc_clipping")

    # Einthoven & Goldberger consistency (only if limb leads are non-flat)
    einthoven_res = 0.0
    goldberger_res = 0.0
    ra_la_reversal = False
    if not missing_mask[:6].any():
        i_lead, ii_lead, iii_lead = centered[0], centered[1], centered[2]
        avr_lead, avl_lead, avf_lead = centered[3], centered[4], centered[5]
        einthoven_res = float(np.linalg.norm(i_lead + iii_lead - ii_lead) / (np.linalg.norm(ii_lead) + 1e-8))
        if einthoven_res > cfg.einthoven_max_rel_residual:
            reasons_warn.append("einthoven_law_violation")
        g_denom = np.linalg.norm(avr_lead) + np.linalg.norm(avl_lead) + np.linalg.norm(avf_lead) + 1e-8
        goldberger_res = float(np.linalg.norm(avr_lead + avl_lead + avf_lead) / g_denom)
        if goldberger_res > cfg.goldberger_max_rel_residual:
            reasons_warn.append("goldberger_law_violation")

        if not missing_mask[11]:
            v6_lead = centered[11]
            denom_i = (np.linalg.norm(i_lead) * np.linalg.norm(v6_lead)) + 1e-8
            corr_i_v6 = float(np.dot(i_lead, v6_lead) / denom_i)
            avr_pos_dom = float(np.max(avr_lead)) > float(np.abs(np.min(avr_lead)))
            i_neg_dom = float(np.max(i_lead)) < float(np.abs(np.min(i_lead)))
            if corr_i_v6 < cfg.ra_la_corr_v6_threshold and avr_pos_dom and i_neg_dom:
                ra_la_reversal = True
                reasons_reject.append("suspected_ra_la_lead_reversal")

    noise = _spectral_noise_ratios(centered, fs_hz=fs_hz)
    if noise["baseline_ratio"] > cfg.max_baseline_power_ratio:
        reasons_warn.append("severe_baseline_wander")
    if noise["hf_noise_ratio"] > cfg.max_hf_noise_power_ratio:
        reasons_reject.append("severe_high_frequency_noise")
    if noise["mains_ratio"] > cfg.max_mains_power_ratio:
        reasons_warn.append("strong_mains_interference")

    if reasons_reject:
        status = "REJECT"
    elif reasons_warn:
        status = "WARN"
    else:
        status = "PASS"

    return {
        "status": status,
        "reject": bool(reasons_reject),
        "reasons": reasons_reject + reasons_warn,
        "metrics": {
            "n_missing_leads": n_missing,
            "median_rms_mv": median_rms,
            "max_abs_mv": max_abs,
            "clipping_fraction": clip_frac,
            "einthoven_rel_residual": einthoven_res,
            "goldberger_rel_residual": goldberger_res,
            "ra_la_reversal": ra_la_reversal,
            **noise,
        },
    }


def evaluate_ecg_physics_gate(
    signals_mv: np.ndarray,
    *,
    fs_hz: float = 500.0,
    config: ECGPhysicsGateConfig | None = None,
) -> dict[str, Any]:
    """Batch evaluation of ECG Physics Gate v2 over `(N, 12, samples)` in mV."""
    arr = np.asarray(signals_mv, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[1] != 12:
        raise ValueError(f"Expected 3D ECG batch (N, 12, samples) in mV, got shape {arr.shape}")
    reports = [inspect_ecg_physics(arr[i], fs_hz=fs_hz, config=config) for i in range(len(arr))]
    reject_mask = np.array([r["reject"] for r in reports], dtype=bool)
    warn_mask = np.array([r["status"] == "WARN" for r in reports], dtype=bool)
    return {
        "n_records": len(reports),
        "n_rejected": int(reject_mask.sum()),
        "n_warned": int(warn_mask.sum()),
        "rejection_rate": float(reject_mask.mean()) if len(reports) else 0.0,
        "reject_mask": reject_mask,
        "warn_mask": warn_mask,
        "reports": reports,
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
