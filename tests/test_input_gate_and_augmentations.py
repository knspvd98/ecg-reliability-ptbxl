from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ecg_reliability.config import load_config
from ecg_reliability.decision.input_gate import (
    CompleteMissingLeadGateConfig,
    evaluate_complete_missing_lead_gate,
    evaluate_gated_selective_decision,
    inspect_signal_missing_leads,
)
from ecg_reliability.robustness.evaluate_robustness import evaluate_gated_decision_under_perturbations
from ecg_reliability.robustness.perturbations import (
    amplitude_scaling_range,
    apply_perturbation,
    lead_dropout_group,
    lead_dropout_random,
    lead_dropout_single,
    partial_flatline,
)
from ecg_reliability.training.augmentations import (
    AUGMENTATION_PROFILES,
    augment_ecg_batch,
    augment_ecg_signal,
    resolve_augmentation_profile,
)


def _synthetic_batch(n: int = 24, leads: int = 12, samples: int = 1000, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 10.0, samples, dtype=np.float32)
    base = np.sin(2.0 * np.pi * 1.2 * t)[None, None, :]
    noise = rng.normal(0.0, 0.35, size=(n, leads, samples)).astype(np.float32)
    return base + noise


def test_complete_missing_lead_gate_rejects_complete_dropouts_and_allows_partial_flatline() -> None:
    signals = _synthetic_batch(n=20)
    gate_cfg = CompleteMissingLeadGateConfig(zero_fraction_threshold=0.98, min_lead_std=1e-6, max_missing_leads=0)

    clean_res = evaluate_complete_missing_lead_gate(signals, config=gate_cfg)
    assert clean_res["rejection_rate"] == 0.0

    # Complete missing-lead failures must all be rejected (100%)
    for name, fn in [
        ("single", lambda s: lead_dropout_single(s, lead_index=3)),
        ("random_1", lambda s: lead_dropout_random(s, num_leads=1, seed=11)),
        ("random_2", lambda s: lead_dropout_random(s, num_leads=2, seed=12)),
        ("random_3", lambda s: lead_dropout_random(s, num_leads=3, seed=13)),
        ("limb", lambda s: lead_dropout_group(s, group="limb")),
        ("precordial", lambda s: lead_dropout_group(s, group="precordial")),
    ]:
        perturbed = np.stack([fn(sig) for sig in signals], axis=0)
        res = evaluate_complete_missing_lead_gate(perturbed, config=gate_cfg)
        assert res["rejection_rate"] == 1.0, f"Expected 100% rejection for {name}"

    # Partial flatline (50% of one lead) must NOT be rejected by the narrow complete-missing-lead gate
    partial = np.stack([partial_flatline(sig, fraction=0.5, seed=100 + i) for i, sig in enumerate(signals)], axis=0)
    partial_res = evaluate_complete_missing_lead_gate(partial, config=gate_cfg)
    assert partial_res["rejection_rate"] == 0.0

    # Mild waveform perturbations must NOT trigger the gate
    noisy = np.stack([apply_perturbation(sig, "gaussian_noise", std=0.02, seed=i) for i, sig in enumerate(signals)], axis=0)
    scaled = np.stack(
        [amplitude_scaling_range(sig, scale_min=0.9, scale_max=1.1, seed=i) for i, sig in enumerate(signals)],
        axis=0,
    )
    assert evaluate_complete_missing_lead_gate(noisy, config=gate_cfg)["rejection_rate"] == 0.0
    assert evaluate_complete_missing_lead_gate(scaled, config=gate_cfg)["rejection_rate"] == 0.0

    single_info = inspect_signal_missing_leads(lead_dropout_single(signals[0], lead_index=5), config=gate_cfg)
    assert single_info["reject"] is True
    assert single_info["missing_lead_indices"] == [5]


def test_gated_decision_reduces_harm_under_complete_dropout_with_bootstrap_ci() -> None:
    signals = _synthetic_batch(n=30)
    labels = np.zeros((30, 5), dtype=np.float32)
    labels[:, 1] = 1.0  # MI positive
    # Confident wrong predictions under missing leads -> high realized harm (2.5 per FN) vs abstain_cost (0.5)
    probs = np.tile(np.array([[0.95, 0.02, 0.02, 0.02, 0.02]], dtype=np.float32), (30, 1))
    fn_w = np.array([1.0, 2.5, 2.0, 2.0, 2.0], dtype=np.float32)
    fp_w = np.ones(5, dtype=np.float32)

    dropped = np.stack([lead_dropout_random(sig, num_leads=2, seed=i) for i, sig in enumerate(signals)], axis=0)
    gated = evaluate_gated_selective_decision(
        dropped,
        probs,
        labels,
        fn_weights=fn_w,
        fp_weights=fp_w,
        threshold=10.0,
        abstain_cost=0.5,
        n_bootstrap=100,
    )
    assert gated["gate_rejection_rate"] == 1.0
    assert gated["gated_expected_harm"] < gated["ungated_expected_harm"]
    assert gated["mean_harm_difference"] < 0.0
    assert gated["harm_difference_ci_low"] <= gated["mean_harm_difference"] <= gated["harm_difference_ci_high"]

    suite_res = evaluate_gated_decision_under_perturbations(
        signals,
        labels,
        lambda batch: probs,
        {
            "random_1_lead_dropout": {"type": "lead_dropout_random", "num_leads": 1, "seed": 42},
            "partial_flatline": {"type": "partial_flatline", "fraction": 0.5, "seed": 99},
        },
        fn_weights=fn_w,
        fp_weights=fp_w,
        thresholds={"0.95": 10.0},
        abstain_cost=0.5,
        n_bootstrap=50,
    )
    assert suite_res["random_1_lead_dropout"]["gate_rejection_rate"] == 1.0
    assert suite_res["random_1_lead_dropout"]["mean_harm_difference"] < 0.0
    assert suite_res["partial_flatline"]["gate_rejection_rate"] == 0.0
    assert suite_res["partial_flatline"]["mean_harm_difference"] == 0.0


def test_amplitude_scaling_range_and_training_augmentation_profiles() -> None:
    sig = _synthetic_batch(n=1)[0]
    s1 = amplitude_scaling_range(sig, scale_min=0.9, scale_max=1.1, seed=1)
    s2 = amplitude_scaling_range(sig, scale_min=0.9, scale_max=1.1, seed=2)
    ratio1 = float(np.median(s1[np.abs(sig) > 0.1] / sig[np.abs(sig) > 0.1]))
    ratio2 = float(np.median(s2[np.abs(sig) > 0.1] / sig[np.abs(sig) > 0.1]))
    assert 0.9 <= ratio1 <= 1.1
    assert 0.9 <= ratio2 <= 1.1
    assert not np.isclose(ratio1, ratio2)

    batch = torch.from_numpy(_synthetic_batch(n=4))
    for profile_name in AUGMENTATION_PROFILES:
        spec = resolve_augmentation_profile({"profile": profile_name})
        out = augment_ecg_batch(batch, spec, sampling_rate=100, rng=np.random.default_rng(42))
        assert out.shape == batch.shape
        if profile_name == "none":
            assert torch.allclose(out, batch)
        else:
            single_aug = augment_ecg_signal(sig, {**spec, "p": 1.0}, sampling_rate=100, rng=np.random.default_rng(42))
            assert single_aug.shape == sig.shape


def test_base_config_and_published_sj_aitu_snapshot_integrity() -> None:
    cfg = load_config("configs/base.yaml")
    gate = cfg["decision"]["input_gate"]
    assert gate["enabled"] is True
    assert gate["zero_fraction_threshold"] == 0.98
    assert gate["min_lead_std"] == 1e-6
    assert gate["max_missing_leads"] == 0
    assert cfg["robustness"]["perturbations"]["random_lead_dropout"]["counts"] == [1, 2, 3]
    assert cfg["robustness"]["perturbations"]["partial_flatline"]["enabled"] is True

    snap_dir = Path("results/published_sj_aitu_2026")
    manifest = json.loads((snap_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["doi"] == "10.37943/WWSQ922"
    assert manifest["provenance"] == "verified_runpod_claim_artifacts_2026_04_29"
    for rel in manifest["files"] + manifest["full_precision_tables"] + manifest["aggregate_summaries"]:
        path = snap_dir / rel
        assert path.exists(), f"Missing published snapshot file: {path}"
    t5 = pd.read_csv(snap_dir / "table_5_gated_decision_effect.csv")
    assert set(t5["perturbation"]) >= {"lead_dropout_single", "random_1_lead_dropout", "partial_flatline"}
    assert float(t5.loc[t5["perturbation"] == "partial_flatline", "gate_rejection_rate"].iloc[0]) == 0.0

    # Verify SHA256SUMS.txt integrity and zero local path leaks
    import hashlib

    checksum_lines = [
        line.strip()
        for line in (snap_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(checksum_lines) >= 30
    for line in checksum_lines:
        expected_hex, rel_path = line.split("  ", 1)
        target = snap_dir / rel_path
        assert target.exists(), f"Checksum target missing: {rel_path}"
        assert hashlib.sha256(target.read_bytes()).hexdigest() == expected_hex
        text = target.read_text(encoding="utf-8", errors="ignore")
        assert "/Users/" not in text and "/workspace/" not in text, f"Local path leak in {rel_path}"


def test_runner_and_workbench_emit_live_and_batch_input_gate(tmp_path: Path) -> None:
    from ecg_reliability.experiments.runner import generate_synthetic_ecg_cohort, run_model_experiment
    from ecg_reliability.workbench.data_access import WorkbenchDataAccess

    cohort = generate_synthetic_ecg_cohort(
        tmp_path / "synthetic",
        n_train_patients=8,
        n_val_patients=4,
        n_test_patients=4,
        records_per_patient=2,
        seed=42,
    )
    cfg = load_config("configs/debug.yaml")
    cfg["training"]["epochs"] = 1
    cfg["training"]["batch_size"] = 8
    cfg["training"]["eval_batch_size"] = 8
    cfg["training"]["num_workers"] = 0
    runs_root = tmp_path / "runs"

    manifest = run_model_experiment(
        config=cfg,
        model_name="simple_cnn",
        manifest_path=cohort["manifest_path"],
        execution_tier="synthetic_smoke",
        runs_root=runs_root,
        dataset_provenance=cohort,
        n_bootstrap=20,
        robustness_limit=6,
        xai_samples=1,
    )
    assert manifest["status"] == "completed"
    run_id = manifest["run_id"]
    gated_csv = runs_root / run_id / "robustness" / "gated_decision_summary.csv"
    assert gated_csv.exists()
    gated_df = pd.read_csv(gated_csv)
    assert "random_1_lead_dropout" in set(gated_df["perturbation"])
    assert "partial_flatline" in set(gated_df["perturbation"])
    assert float(gated_df.loc[gated_df["perturbation"] == "random_1_lead_dropout", "gate_rejection_rate"].iloc[0]) == 1.0
    assert float(gated_df.loc[gated_df["perturbation"] == "partial_flatline", "gate_rejection_rate"].iloc[0]) == 0.0

    da = WorkbenchDataAccess(runs_root=runs_root, outputs_root=tmp_path)
    sigs = da.list_signals(run_id, split="test", limit=2)["records"]
    ecg_id = sigs[0]["ecg_id"]

    drop_resp = da.apply_live_perturbation(
        run_id,
        {"ecg_id": ecg_id, "perturbation": "lead_dropout_single", "params": {"lead_index": 2}},
    )
    assert drop_resp["clean_input_gate"]["reject"] is False
    assert drop_resp["perturbed_input_gate"]["reject"] is True
    assert drop_resp["perturbed_input_gate"]["missing_lead_indices"] == [2]

    partial_resp = da.apply_live_perturbation(
        run_id,
        {"ecg_id": ecg_id, "perturbation": "partial_flatline", "params": {"fraction": 0.5, "lead_index": 2}},
    )
    assert partial_resp["perturbed_input_gate"]["reject"] is False

