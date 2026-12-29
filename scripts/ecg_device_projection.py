"""Evaluate a refitted frozen ECG head under strict device-family exclusion."""

import argparse
import hashlib
import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from disk_allowance import require_space
from repeat_ecg_projection import fit_projection, operating_selection, predict, represent, save_weights
from sklearn.linear_model import LogisticRegression
from unig_auxiliary import fit as fit_encoder
from unig_auxiliary import waveform_scale
from unig_evaluate import counts
from voltage_reliability import HYP, LABELS, MI, NORM, atomic, digest, freeze, site_split, threshold

DEVICES = ("AT-6", "CS-12", "CS100")
MODELS = ("frozen", "linear", "projection")


def identity(ix):
    return hashlib.sha256(ix.tobytes()).hexdigest()


def parts(frame, dev):
    allowed = site_split(frame)
    families = frame.device.astype("string").str.strip().str.split().str[0].fillna("missing").to_numpy()
    is_target = families == dev
    avoid = frame.patient_id.isin(frame.patient_id[is_target]).to_numpy()
    other_device = (~avoid) & np.isin(families, DEVICES)
    return dict(
        train=allowed["train"][other_device[allowed["train"]]],
        assessment=allowed["train"][is_target[allowed["train"]]],
        threshold=allowed[7][other_device[allowed[7]]],
        calibration=allowed[9][other_device[allowed[9]]],
    )


def calibration(z, y, x):
    pred, spec = [], []
    for k, label in enumerate(LABELS):
        # Isolate rescaling from the ranking result by requiring a positive calibration slope.
        est = LogisticRegression().fit(z[:, [k]], y[:, k])
        if est.coef_[0, 0] <= 0.0:
            pred.append(np.full(len(x), y[:, k].mean()))
        else:
            pred.append(est.predict_proba(x[:, [k]])[:, 1])
        spec.append(dict(label=label, coef=float(max(0.0, est.coef_[0, 0])), intercept=float(est.intercept_[0])))
    return np.column_stack(pred), spec


def model_scores(args, cache, x, raw, design, df, y):
    train = design["train"]
    center = x[train].mean(0)
    spread = np.maximum(x[train].std(0), 1e-4)
    std = (x - center) / spread
    linear = [LogisticRegression(C=0.1, max_iter=1000).fit(std[train], y[train, k]) for k in range(y.shape[1])]
    freeze(
        cache / "linear.json",
        dict(
            center=center.tolist(),
            spread=spread.tolist(),
            coeff=[m.coef_[0].tolist() for m in linear],
            intercept=[float(m.intercept_[0]) for m in linear],
        ),
    )
    net = fit_projection(
        torch.from_numpy(std),
        torch.from_numpy(raw),
        torch.from_numpy(y),
        train,
        np.empty((0, 2)),
        np.empty((0, 2)),
        df.site.to_numpy(),
        "plain",
        args.seed,
    )
    save_weights(cache / "projection.pt", net, center, spread)
    return np.stack(
        (
            raw,
            np.column_stack([m.decision_function(std) for m in linear]),
            predict(net, torch.from_numpy(std), torch.from_numpy(raw)),
        )
    )


def paired_draws(y, patient, z, draws=4000):
    _, g = np.unique(patient, return_inverse=True)
    n = g.max() + 1
    rng = np.random.default_rng(54)
    order = np.argsort(-z, axis=1, kind="stable")
    result = np.empty((draws, 2), dtype=int)
    for row in result:
        w = np.bincount(rng.integers(n, size=n), minlength=n)[g]
        neg = w[order] * ~y[order]
        found = (w[order] * y[order] * (neg.cumsum(1) <= neg[0].sum() // 10)).sum(1)
        row[:] = found[-1] - found[:-1]
    return result


def summarize(df, y, model, design):
    target = design["assessment"]
    population = df.iloc[target]
    human = population.validated_by_human.eq(True).to_numpy()
    quiet = (
        population[["baseline_drift", "static_noise", "burst_noise", "electrodes_problems"]]
        .isna()
        .all(axis=1)
        .to_numpy()
    )
    truth = y[target].astype(bool)
    rows = {}
    calibration_fit, boot = {}, None
    z_target = model[:, target, HYP]
    for k, name in enumerate(MODELS):
        ix = design["calibration"]
        p, spec = calibration(model[k, ix], y[ix], model[k])
        cut = threshold(y[design["threshold"]], p[design["threshold"]])
        calibration_fit[name] = dict(calibration=spec, thresholds=cut.tolist())
        row = {}
        for c in (HYP, MI, NORM):
            label = truth[:, c]
            score = model[k, target, c]
            false_alarm_limit = (~label).sum() // 10
            rank_call = operating_selection(label, score, false_alarm_limit)
            calibrated_call = p[target, c] >= cut[c]
            row[LABELS[c]] = dict(
                fixed=counts(label, calibrated_call),
                matched=counts(label, rank_call),
                calibration_brier=float(np.mean((p[target, c] - label) ** 2)),
                matched_by_quality={
                    sub: counts(label[mask], rank_call[mask])
                    for sub, mask in (
                        ("marked_quality_issue", ~quiet),
                        ("no_quality_issue_marked", quiet),
                        ("validated_by_human", human),
                        ("other", ~human),
                    )
                },
            )
        rows[name] = row
    boot = paired_draws(truth[:, HYP], population.patient_id.to_numpy(), z_target)
    tail = 0.025 / (len(DEVICES) * 2)
    summary = dict(
        assessment_patients=population.patient_id.nunique(),
        outcomes=rows,
        projection_minus={
            name: np.quantile(boot[:, c], [tail, 1 - tail]).tolist() for c, name in enumerate(MODELS[:-1])
        },
    )
    return summary, calibration_fit


def run(args):
    require_space(args.work, 10_000_000)
    ix_file, wave_file = (args.work / "ecg" / f for f in ("index.parquet", "signals.npy"))
    df = pd.read_parquet(ix_file)
    wave = np.load(wave_file, mmap_mode="r")
    y = df[LABELS].to_numpy(dtype="f")
    freeze(
        args.cache / "protocol.json",
        dict(
            code=digest(Path(__file__)),
            projection_code=digest(Path(__file__).with_name("repeat_ecg_projection.py")),
            input={f.name: digest(f) for f in (ix_file, wave_file)},
            seed=args.seed,
            device_families=DEVICES,
            fit="Folds 1–6 excluding every patient with any ECG from the held device and all site 1/2 patients.",
            cut="Monotonic Platt calibration on non-held fold 9, 90% specificity locked on non-held fold 7.",
            scope="Previously exposed PTB-XL source records regrouped into true held-device families. Exploratory device holdout.",
            prior="https://proceedings.mlr.press/v32/donahue14.html",
            primary="HYP at matched 90% specificity within each device, alongside actual frozen cutoff performance.",
            gate="Positive direction across all three devices vs frozen and linear, 2 percentage points pooled improvement, simultaneous bounds above zero and no device false alarm increase >2 percentage points at locked cut.",
        ),
    )
    all_results = {}
    for dev in DEVICES:
        if time.time() >= args.deadline:
            raise TimeoutError("Current usage window ended")
        dest = args.cache / dev
        dest.mkdir(exist_ok=True)
        design = parts(df, dev)
        for a, b in (
            ("train", "assessment"),
            ("train", "threshold"),
            ("calibration", "threshold"),
            ("assessment", "calibration"),
            ("assessment", "threshold"),
        ):
            if set(df.patient_id.iloc[design[a]]) & set(df.patient_id.iloc[design[b]]):
                raise ValueError(f"{a} and {b} share a patient")
        freeze(
            dest / "split.json",
            {k: dict(n=len(v), sha256=identity(v), pos=y[v].sum(0).tolist()) for k, v in design.items()},
        )
        result_file = dest / "assessment.json"
        if result_file.exists():
            all_results[dev] = json.loads(result_file.read_text())
            continue
        checkpoint = dest / "encoder.pt"
        train = design["train"]
        scale = waveform_scale(wave, train)
        if not checkpoint.exists():
            fit_encoder(wave, y, None, None, train, scale, args.seed, "control", checkpoint, args.deadline)
        score_path = dest / "scores.npz"
        combined = np.unique(np.concatenate(list(design.values())))
        local = {k: np.searchsorted(combined, ix) for k, ix in design.items()}
        if score_path.exists():
            with np.load(score_path, allow_pickle=False) as data:
                z = data["z"]
        else:
            features, baseline = represent(checkpoint, scale, wave, combined)
            z = model_scores(args, dest, features, baseline, local, df.iloc[combined], y[combined])
            buffer = io.BytesIO()
            np.savez_compressed(buffer, z=z)
            atomic(score_path, buffer.getvalue())
        results, calibration_fit = summarize(df.iloc[combined], y[combined], z, local)
        frozen = dict(
            encoder_scale=scale,
            encoder_sha256=digest(checkpoint),
            heads={p.name: digest(p) for p in (dest / "linear.json", dest / "projection.pt")},
            **calibration_fit,
        )
        freeze(dest / "decision.json", frozen)
        freeze(result_file, results)
        all_results[dev] = results
        print(dev, {name: entry["HYP"]["matched"] for name, entry in results["outcomes"].items()}, flush=True)
    freeze(args.output, dict(protocol_sha256=digest(args.cache / "protocol.json"), devices=all_results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "cache", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--deadline", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args)
