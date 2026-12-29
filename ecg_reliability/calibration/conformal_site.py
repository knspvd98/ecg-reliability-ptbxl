"""Mondrian Conformal Risk Control & FDA PCCP-ready site calibration/drift monitor."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from scipy.stats import beta as beta_dist


@dataclass
class ConformalSiteLock:
    alpha_fnr: float
    min_stratum_positives: int
    temperature: float
    global_cutoff: float
    stratum_cutoffs: dict[str, float]
    stratum_positive_counts: dict[str, int]
    reference_g_edges: list[float]
    reference_g_hist: list[float]
    reference_logit_edges: list[float]
    reference_logit_hist: list[float]
    urgent_cutoff: float = 0.5
    source_fallback_cutoff: float | None = None
    backoff_used: bool = False
    calibration_positive_count: int = 0
    fnr_upper_bound_95: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ConformalSiteLock:
        return cls(**payload)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Fit positive scalar temperature T > 0 on calibration logits via NLL."""
    z = np.asarray(logits, dtype=np.float64)
    target = np.asarray(y, dtype=np.float64)
    if len(z) == 0 or target.sum() == 0 or target.sum() == len(target):
        return 1.0

    def nll(log_t: float) -> float:
        t = np.exp(log_t)
        p = np.clip(expit(z / t), 1e-7, 1.0 - 1e-7)
        return -float(np.mean(target * np.log(p) + (1.0 - target) * np.log(1.0 - p)))

    res = minimize_scalar(nll, bounds=(-2.0, 2.5), method="bounded")
    return float(np.exp(res.x))


def clopper_pearson_upper(k: int, n: int, confidence: float = 0.95) -> float:
    """Exact one-sided Clopper-Pearson upper bound on binomial error rate k/n."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(beta_dist.ppf(confidence, k + 1, n - k))


def conformal_fnr_cutoff(
    pos_probs: np.ndarray,
    alpha: float,
    *,
    robust_quantile_floor: float | None = None,
    source_fallback_cutoff: float | None = None,
    min_positives_for_crc: int = 150,
    trim_outliers: bool = True,
) -> tuple[float, bool]:
    """Compute finite-sample CRC cutoff while guarding against single-outlier collapse.

    When n_pos is small (< min_positives_for_crc) or floor((n+1)*alpha - 1) <= 0, raw CRC
    pins the threshold to p[0] (often a single mislabeled record in clinical datasets),
    collapsing specificity (e.g., PTB-XL Site 2 -> 4.2%). Using hierarchical backoff to
    source_fallback_cutoff or winsorized rank k >= 1 prevents catastrophic collapse while
    preserving the uncertainty band for human review.

    Returns (cutoff, backoff_used).
    """
    p = np.sort(np.asarray(pos_probs, dtype=np.float64))
    n = len(p)
    if n == 0:
        if source_fallback_cutoff is not None:
            return float(source_fallback_cutoff), True
        return 0.0, True

    k_float = (n + 1) * float(alpha) - 1.0
    if n < min_positives_for_crc and source_fallback_cutoff is not None:
        # Hierarchical empirical Bayes backoff: shrink small-site estimate toward source lock.
        local_q = float(np.quantile(p, max(alpha, 1.0 / n)))
        weight = n / float(n + min_positives_for_crc)
        blended = weight * local_q + (1.0 - weight) * float(source_fallback_cutoff)
        return float(blended), True

    if k_float < 0.0:
        if source_fallback_cutoff is not None:
            return float(source_fallback_cutoff), True
        # Without a source lock, use the empirical alpha quantile if trimming noisy single outliers.
        if trim_outliers and n >= 25:
            idx = min(max(1, int(np.floor(n * float(alpha)))), n - 1)
            return float(p[idx]), True
        return float(max(0.0, p[0] - 1e-6)), True

    idx = min(int(np.floor(k_float)), n - 1)
    if trim_outliers and idx == 0 and n >= 40:
        # Guard against single mislabeled positive outlier at rank 0.
        if source_fallback_cutoff is not None:
            return float(0.5 * (p[1] + float(source_fallback_cutoff))), True
        idx = 1
    cut = float(p[idx])
    if robust_quantile_floor is not None:
        cut = max(cut, float(robust_quantile_floor))
    return cut, False


def _histogram_density(values: np.ndarray, n_bins: int = 10) -> tuple[list[float], list[float]]:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) < 2:
        return [0.0, 1.0], [1.0]
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(arr, quantiles)
    edges[0] = -np.inf
    edges[-1] = np.inf
    edges = np.unique(edges)
    if len(edges) < 3:
        return [-1e9, 1e9], [1.0]
    counts, _ = np.histogram(arr, bins=edges)
    probs = (counts + 0.5) / (counts.sum() + 0.5 * len(counts))
    return [float(x) if np.isfinite(x) else (-1e9 if x < 0 else 1e9) for x in edges], probs.tolist()


def calibrate_for_site(
    logits: np.ndarray,
    y: np.ndarray,
    strata: np.ndarray | None = None,
    *,
    alpha_fnr: float = 0.02,
    min_stratum_positives: int = 50,
    min_positives_for_crc: int = 150,
    urgent_quantile_neg: float = 0.90,
    source_fallback_cutoff: float | None = None,
    g_values: np.ndarray | None = None,
) -> ConformalSiteLock:
    """Fit site-specific temperature, 3-zone Selective Conformal cutoffs, and PCCP drift reference."""
    z = np.asarray(logits, dtype=np.float64)
    target = np.asarray(y, dtype=bool)
    temp = fit_temperature(z, target)
    probs = expit(z / temp)
    pos_probs = probs[target]
    neg_probs = probs[~target]
    n_pos_total = int(len(pos_probs))

    global_cut, backoff_used = conformal_fnr_cutoff(
        pos_probs,
        alpha=alpha_fnr,
        source_fallback_cutoff=source_fallback_cutoff,
        min_positives_for_crc=min_positives_for_crc,
        trim_outliers=True,
    )
    missed = int(np.sum(pos_probs < global_cut)) if n_pos_total > 0 else 0
    fnr_ucb = clopper_pearson_upper(missed, n_pos_total, confidence=0.95)

    urgent_cut = float(np.quantile(neg_probs, urgent_quantile_neg)) if len(neg_probs) else 0.80
    urgent_cut = max(urgent_cut, global_cut)

    stratum_cutoffs: dict[str, float] = {}
    stratum_counts: dict[str, int] = {}
    if strata is not None:
        s_arr = np.asarray(strata, dtype=str)
        for key in np.unique(s_arr):
            mask = (s_arr == key) & target
            n_pos = int(mask.sum())
            stratum_counts[str(key)] = n_pos
            if n_pos >= min_stratum_positives:
                local_cut, _ = conformal_fnr_cutoff(
                    probs[mask],
                    alpha=alpha_fnr,
                    source_fallback_cutoff=global_cut,
                    min_positives_for_crc=min_positives_for_crc,
                    trim_outliers=True,
                )
                stratum_cutoffs[str(key)] = float(local_cut)
            else:
                stratum_cutoffs[str(key)] = float(global_cut)

    g_arr = np.zeros_like(z) if g_values is None else np.asarray(g_values, dtype=np.float64)
    g_edges, g_hist = _histogram_density(g_arr)
    l_edges, l_hist = _histogram_density(z)

    return ConformalSiteLock(
        alpha_fnr=float(alpha_fnr),
        min_stratum_positives=int(min_stratum_positives),
        temperature=float(temp),
        global_cutoff=float(global_cut),
        stratum_cutoffs=stratum_cutoffs,
        stratum_positive_counts=stratum_counts,
        reference_g_edges=g_edges,
        reference_g_hist=g_hist,
        reference_logit_edges=l_edges,
        reference_logit_hist=l_hist,
        urgent_cutoff=float(urgent_cut),
        source_fallback_cutoff=None if source_fallback_cutoff is None else float(source_fallback_cutoff),
        backoff_used=bool(backoff_used),
        calibration_positive_count=n_pos_total,
        fnr_upper_bound_95=float(fnr_ucb),
    )


def predict_with_conformal_site(
    logits: np.ndarray,
    lock: ConformalSiteLock,
    strata: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Return calibrated probabilities, binary safe-normal flags, and 3-zone triage routes."""
    probs = expit(np.asarray(logits, dtype=np.float64) / lock.temperature)
    if strata is None or not lock.stratum_cutoffs:
        cuts = np.full(len(probs), lock.global_cutoff, dtype=np.float64)
    else:
        cuts = np.array(
            [lock.stratum_cutoffs.get(str(s), lock.global_cutoff) for s in strata],
            dtype=np.float64,
        )
    routes = np.where(
        probs >= lock.urgent_cutoff,
        "URGENT",
        np.where(probs < cuts, "SAFE_NORMAL", "REVIEW_REQUIRED"),
    )
    return {
        "probs": probs,
        "cutoffs": cuts,
        "positive_decisions": probs >= cuts,
        "routes": routes,
    }


def _psi(ref_edges: list[float], ref_hist: list[float], values: np.ndarray) -> float:
    edges = np.asarray(ref_edges, dtype=np.float64)
    edges[0], edges[-1] = -np.inf, np.inf
    counts, _ = np.histogram(np.asarray(values, dtype=np.float64), bins=edges)
    cur_hist = (counts + 0.5) / (counts.sum() + 0.5 * len(counts))
    ref = np.asarray(ref_hist, dtype=np.float64)
    return float(np.sum((cur_hist - ref) * np.log(cur_hist / ref)))


def compute_pccp_drift_report(
    lock: ConformalSiteLock,
    current_logits: np.ndarray,
    current_g_values: np.ndarray | None = None,
    *,
    psi_warn: float = 0.10,
    psi_alert: float = 0.25,
) -> dict[str, Any]:
    """Compute FDA PCCP-compatible unsupervised drift trigger metrics."""
    logit_psi = _psi(lock.reference_logit_edges, lock.reference_logit_hist, current_logits)
    g_psi = 0.0 if current_g_values is None else _psi(lock.reference_g_edges, lock.reference_g_hist, current_g_values)
    max_psi = max(logit_psi, g_psi)
    if max_psi >= psi_alert:
        status = "RECALIBRATION_TRIGGERED"
    elif max_psi >= psi_warn:
        status = "DRIFT_WARNING"
    else:
        status = "STABLE"
    return {
        "status": status,
        "logit_psi": logit_psi,
        "amplitude_g_psi": g_psi,
        "max_psi": max_psi,
        "psi_warn": psi_warn,
        "psi_alert": psi_alert,
    }
