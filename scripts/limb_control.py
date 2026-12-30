"""Paired limb-basis control for the frozen 100 Hz PTB-XL models."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from paired_voltage import TCN, ResNet1D, inputs
from replay_voltage import load, paired_ap

from ecg_reliability.calibration.apply import apply_calibrator, fit_calibrator

LIMB = np.array([[1, 0], [0, 1], [-1, 1], [-0.5, -0.5], [1, -0.5], [-0.5, 1]])


def overlap(a, b, groups):
    expected = sum(a[m].sum() * b[m].mean() for k in np.unique(groups) if (m := groups == k).any())
    return dict(
        a=int(a.sum()),
        b=int(b.sum()),
        both=int((a & b).sum()),
        union=int((a | b).sum()),
        expected=float(expected),
        n=len(a),
    )


def run(root, device):
    df = pd.read_parquet(root / "index.parquet")
    keep = df.strat_fold == 8
    waveform = np.load(root / "signals.npy", mmap_mode="r")[keep].astype("f") * 0.001
    derived = (LIMB @ waveform[:, :2]).astype("f")
    residual = waveform[:, 2:6] - derived[:, 2:]
    canonical = waveform.copy()
    canonical[:, :6] = derived
    zeroed = canonical.copy()
    zeroed[:, 2:6] = 0
    restored = zeroed.copy()
    restored[:, :6] = LIMB @ restored[:, :2]
    # Convert two alternative noiseless, full-rank coordinate systems.
    np.testing.assert_array_equal(restored, canonical)
    basis_residual = {}
    for rows in ([0, 2], [3, 4]):
        reconstructed = np.linalg.solve(LIMB[rows], derived[:, rows].astype(float))
        basis_residual[str(rows)] = float(np.max(abs(reconstructed - waveform[:, :2])))
    summary = dict(
        n=len(waveform),
        patients=int(df.loc[keep, "patient_id"].nunique()),
        residual_rms_uv=(1000 * np.sqrt(np.mean(residual**2, axis=(0, 2)))).tolist(),
        residual_max_uv=(1000 * np.max(abs(residual), axis=(0, 2))).tolist(),
        basis_max_mv=basis_residual,
    )
    result = {}
    for seed in (42, 43):
        plan = json.loads((root / f"lock_{seed}.json").read_text())
        cache = np.load(root / f"calibrated_{seed}.npz")
        missed = []
        hyp = 4
        for name, cls in [("common", ResNet1D), ("tcn", TCN)]:
            prefix = root / f"{name}_{seed}_4"
            p = load(prefix, 8)
            np.testing.assert_array_equal(p["ids"], df.loc[keep, "ecg_id"])
            model = cls(hidden_dim=32).eval().to(device)
            model.load_state_dict(torch.load(root / f"{prefix.name}.pt", weights_only=True, map_location=device))

            @torch.inference_mode()
            def predict(a, model=model, scale=float(p["scale"])):
                return np.concatenate([model(x.to(device)).cpu().numpy() for x in inputs(a, scale).split(64)])

            raw = predict(waveform)
            np.testing.assert_allclose(raw, p["clean"], atol=2e-5, rtol=2e-5)
            clean = predict(canonical)
            drop = predict(zeroed)
            fix = predict(restored)
            np.testing.assert_array_equal(clean, fix)
            cuts = np.asarray(plan[name]["cuts"])
            fold9 = load(prefix, 9)
            calibrator = fit_calibrator(plan[name]["method"], fold9["clean"], fold9["y"])
            np.testing.assert_allclose(apply_calibrator(calibrator, raw), cache[f"{name}_clean"], atol=1e-7)

            def flips(a, b, calibrator=calibrator, cuts=cuts):
                before = apply_calibrator(calibrator, a) >= cuts
                after = apply_calibrator(calibrator, b) >= cuts
                return (before != after).sum(0).tolist()

            result[f"{name}_{seed}"] = dict(
                saved_replay_max=float(abs(raw - p["clean"]).max()),
                exact_control_max=float(abs(clean - fix).max()),
                stored_vs_restored_max=float(abs(raw - fix).max()),
                canonical_restore_flips=flips(clean, fix),
                stored_restore_flips=flips(raw, fix),
                canonical_drop_flips=flips(clean, drop),
            )
            missed.append((cache[f"{name}_clean"][:, hyp] >= cuts[hyp]) & (cache[f"{name}_limb"][:, hyp] < cuts[hyp]))
        positive = p["y"][:, hyp].astype(bool)
        strata = df.loc[keep, "site"].fillna(-1).values
        result[f"overlap_{seed}"] = overlap(missed[0][positive], missed[1][positive], strata[positive])
        record = load(root / f"record_{seed}_4", 8, p)
        common = load(root / f"common_{seed}_4", 8, p)
        lead = load(root / f"lead_{seed}_4", 8, p)
        from sklearn.metrics import average_precision_score

        y = p["y"][:, hyp]
        result[f"amplitude_{seed}"] = dict(
            ap={
                key: average_precision_score(y, m["clean"][:, hyp])
                for key, m in [("per_lead", lead), ("per_record", record), ("training_scale", common)]
            },
            record_minus_lead=paired_ap(p["patient"], y, lead["clean"][:, hyp], record["clean"][:, hyp]),
            common_minus_record=paired_ap(p["patient"], y, record["clean"][:, hyp], common["clean"][:, hyp]),
        )
    return dict(summary=summary, models=result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("--device", default="mps")
    args = cli.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(run(args.root, args.device), indent=2))
