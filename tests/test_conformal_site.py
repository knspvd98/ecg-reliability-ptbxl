from __future__ import annotations

import numpy as np

from ecg_reliability.calibration.conformal_site import (
    calibrate_for_site,
    compute_pccp_drift_report,
    predict_with_conformal_site,
)


def test_conformal_site_controls_fnr_and_detects_pccp_drift():
    rng = np.random.default_rng(123)
    n_cal = 400
    y_cal = rng.random(n_cal) < 0.35
    logits_cal = np.where(y_cal, rng.normal(1.8, 0.9, n_cal), rng.normal(-1.5, 0.9, n_cal))
    strata_cal = np.where(rng.random(n_cal) < 0.5, "siteA", "siteB")
    g_cal = rng.normal(-1.2, 0.25, n_cal)

    lock = calibrate_for_site(
        logits_cal, y_cal, strata=strata_cal, alpha_fnr=0.05, min_stratum_positives=20, g_values=g_cal
    )

    # Evaluate on exchangeable test set from the same site distribution
    n_test = 2000
    y_test = rng.random(n_test) < 0.35
    logits_test = np.where(y_test, rng.normal(1.8, 0.9, n_test), rng.normal(-1.5, 0.9, n_test))
    strata_test = np.where(rng.random(n_test) < 0.5, "siteA", "siteB")
    pred = predict_with_conformal_site(logits_test, lock, strata=strata_test)
    fnr = float(np.mean(~pred["positive_decisions"][y_test]))
    assert fnr <= 0.08  # Finite-sample CRC target 0.05 with tight margin

    # Same distribution => STABLE; shifted gain/logits => RECALIBRATION_TRIGGERED
    stable = compute_pccp_drift_report(lock, logits_test, rng.normal(-1.2, 0.25, n_test))
    assert stable["status"] == "STABLE"

    shifted = compute_pccp_drift_report(lock, logits_test - 2.0, rng.normal(-2.2, 0.25, n_test))
    assert shifted["status"] == "RECALIBRATION_TRIGGERED"


def test_conformal_site_avoids_single_outlier_collapse():
    rng = np.random.default_rng(7)
    n_pos = 90
    n_neg = 200
    y_cal = np.array([True] * n_pos + [False] * n_neg)
    pos_logits = rng.normal(2.2, 0.6, n_pos)
    pos_logits[0] = -4.5  # single mislabeled outlier (like PTB-XL Site 2!)
    neg_logits = rng.normal(-1.8, 0.6, n_neg)
    logits_cal = np.concatenate([pos_logits, neg_logits])

    lock = calibrate_for_site(
        logits_cal,
        y_cal,
        alpha_fnr=0.02,
        min_positives_for_crc=150,
        source_fallback_cutoff=0.25,
    )
    assert lock.backoff_used is True
    assert lock.global_cutoff > 0.15
    assert 0.0 < lock.fnr_upper_bound_95 <= 1.0

    pred = predict_with_conformal_site(logits_cal, lock)
    spec = float(np.mean(pred["routes"][~y_cal] == "SAFE_NORMAL"))
    assert spec >= 0.70  # No collapse to 4.2%!
