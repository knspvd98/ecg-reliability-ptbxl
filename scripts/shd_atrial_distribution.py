"""Evaluate atrial-rate marginalization without fitting to MIMIC outcomes."""

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from mimic_mini_queues import MODEL_COLUMNS, NAMES, PRESENT, load_aligned
from paired_metrics import freeze
from scipy.special import expit, logit
from shd_offset import OUTPUTS, sha
from shd_screening import COMPONENTS, METADATA_SHA, TARGET, diagnostics, evaluate, load_scores, mix, splits
from sklearn.neighbors import NearestNeighbors

MEASURES = ["ventricular_rate", "pr_interval", "qrs_duration", "qt_corrected", "age_at_ecg"]
N_NEIGHBORS = 64


class AtrialDistribution:
    def __init__(self, train):
        # Cap each training patient's contribution to the conditional distribution.
        train = train.sort_values("most_recent_ecg", ascending=False, kind="stable").drop_duplicates("patient_key")
        x = train[MEASURES].to_numpy(float)
        x[:, 1] = np.where(x[:, 1] > 0, x[:, 1], np.nan)
        self.median = np.nanmedian(x, axis=0)
        self.spread = np.nanpercentile(x, 75, axis=0) - np.nanpercentile(x, 25, axis=0)
        self.atrial = train.atrial_rate.fillna(0).to_numpy()
        if np.any(self.atrial < 0) or not np.isfinite(self.atrial).all() or (self.spread <= 0).any():
            raise ValueError("Unexpected EchoNext rate or scaling range")
        design, pr_missing = self.features(train)
        self.groups = {}
        for status in (False, True):
            take = pr_missing == status
            model = NearestNeighbors(n_neighbors=N_NEIGHBORS, algorithm="kd_tree")
            self.groups[status] = model.fit(design[take]), self.atrial[take]
        self.n = len(train)

    def features(self, frame):
        x = frame[MEASURES].to_numpy(float, copy=True)
        x[:, 1] = np.where(x[:, 1] > 0, x[:, 1], np.nan)
        missing = ~np.isfinite(x)
        design = np.where(missing, 0, (x - self.median) / self.spread)
        return np.c_[np.clip(design, -8, 8), missing], missing[:, 1]

    def rates(self, frame):
        x, pr_missing = self.features(frame)
        draws = np.empty((len(x), N_NEIGHBORS))
        for status, (model, rates) in self.groups.items():
            take = pr_missing == status
            if take.any():
                draws[take] = rates[model.kneighbors(x[take], return_distance=False)]
        return draws


class Mini:
    def __init__(self, model_dir, inference_dir):
        self.model_dir = model_dir
        self.inference_dir = inference_dir
        transform_path = inference_dir / "tabular_transform_params.json"
        self.params = json.loads(transform_path.read_text())
        feature_order = self.params["feature_order"]
        self.i = feature_order.index("atrial_rate")
        self.tab_i = self.params["model_input_order"].index("atrial_rate")
        if self.tab_i != self.i + 1 or self.params["fillna_zero_before_scaling"] != ["atrial_rate", "pr_interval"]:
            raise ValueError("Unexpected released atrial/PR preprocessing")
        sys.path.insert(0, str(model_dir.resolve()))
        from resnet1d_tabular import ResNet1dWithTabular

        self.model = ResNet1dWithTabular(7, filter_size=16, num_classes=len(OUTPUTS)).eval()
        weight_path = model_dir / "weights.pt"
        state = torch.load(weight_path, map_location="cpu", weights_only=True)["model"]
        self.model.load_state_dict(state)
        layer = self.model.output
        if not isinstance(layer, torch.nn.Linear) or layer.out_features != len(OUTPUTS):
            raise ValueError("Unexpected Mini output head")
        self.raw_weight = (
            layer.weight.detach().numpy()[:, self.tab_i - 7].astype(float) / (self.params["scaler_scale"][self.i])
        )
        self.median = (
            self.params["scaler_mean"][self.i]
            + self.params["scaler_scale"][self.i] * (self.params["imputer_median_scaled"][self.i])
        )
        self.contract = dict(
            weights=sha(weight_path),
            scaler=sha(transform_path),
            model_code=sha(model_dir / "resnet1d_tabular.py"),
            inference=sha(inference_dir / "run_inference.py"),
            weight_per_bpm=self.raw_weight.tolist(),
            median_bpm=self.median,
        )
        self.check()

    @torch.inference_mode()
    def check(self):
        wave = torch.linspace(-2, 2, 3 * 2500 * 12).reshape(3, 1, 2500, 12)
        tab = torch.arange(21, dtype=torch.float32).reshape(3, 7) / 10
        captured = []
        hook = self.model.output.register_forward_pre_hook(lambda _, x: captured.append(x[0]))
        try:
            base = self.model((wave, tab))
            revised = tab.clone()
            revised[:, self.tab_i] += 2
            shifted = self.model((wave, revised))
        finally:
            hook.remove()
        torch.testing.assert_close(captured[0][:, -7:], tab)
        torch.testing.assert_close(captured[1][:, -7:], revised)
        torch.testing.assert_close(
            shifted - base, 2 * self.model.output.weight[:, self.tab_i - 7].expand_as(base), rtol=1e-4, atol=2e-6
        )

    def from_cache(self, probability, old_rate, native_logits=None):
        saturated = (probability <= 0) | (probability >= 1)
        if saturated.any() and (native_logits is None or not np.isfinite(native_logits[saturated]).all()):
            raise ValueError("Cached probability saturated. Direct logits required.")
        with np.errstate(divide="ignore"):
            logits = logit(probability.astype(float))
        if saturated.any():
            logits[saturated] = native_logits[saturated]
        return logits - np.asarray(old_rate).reshape(-1, 1) * self.raw_weight

    def scores(self, zero, frame, distribution):
        ventricular = frame.ventricular_rate.to_numpy(float)
        ventricular = np.where(np.isfinite(ventricular), ventricular, self.median)
        conditional = distribution.rates(frame)
        p = np.concatenate(
            [
                expit(z[:, None, :] + r[:, :, None] * self.raw_weight).mean(axis=1)
                for z, r in zip(
                    np.array_split(zero, max(1, len(zero) // 256)),
                    np.array_split(conditional, max(1, len(zero) // 256)),
                    strict=True,
                )
            ]
        )
        return {
            "zero": expit(zero),
            "median": expit(zero + self.median * self.raw_weight),
            "ventricular": expit(zero + ventricular[:, None] * self.raw_weight),
            "conditional": p,
        }


def diagnostic_rows(y, scores, quota=0.1):
    return {
        name: dict(queue=evaluate(y, values, quota)[1], calibration=diagnostics(y[:, 0], values))
        for name, values in scores.items()
    }


def develop(args, model, source, distribution, policy):
    val = source["val"]
    rows, p = load_scores(args.scores, "val", len(val), 512)
    frame = val.iloc[rows]
    keep = frame[TARGET].isin([0, 1])
    frame, p = frame.loc[keep], p[keep]
    import hashlib

    if hashlib.sha256(p.tobytes()).hexdigest() != policy["val_scores_sha256"]:
        raise ValueError("Cached development probability fingerprint differs")
    native_rate = frame.atrial_rate.fillna(0).to_numpy(float)
    zero = model.from_cache(p, native_rate)
    reconstructed = expit(zero + native_rate[:, None] * model.raw_weight)
    np.testing.assert_allclose(reconstructed, p, atol=1e-10, rtol=1e-10)
    arms = model.scores(zero, frame, distribution)
    outcomes = frame[[TARGET, *[f"{c}_flag" for c in COMPONENTS]]].to_numpy()
    primary = outcomes[:, [0]].astype(int)
    scores = {name: x[:, -1] for name, x in arms.items()}
    scores["native"] = p[:, -1]
    broad = diagnostic_rows(primary, scores)
    complete = np.isin(outcomes[:, [1, 2, 10]], [0, 1]).all(axis=1)
    targets = outcomes[complete][:, [1, 2, 10]].astype(int)
    three = diagnostic_rows(
        np.c_[targets.any(axis=1), targets], {name: score[complete] for name, score in scores.items()}
    )
    pr_missing = ~frame.pr_interval.gt(0).to_numpy()
    positive_rate = native_rate > 0
    estimates = distribution.rates(frame)
    atrial = {
        "pr_missing": int(pr_missing.sum()),
        "observed_positive_rate": int(positive_rate.sum()),
        "conditional_mean_mae": float(np.abs(estimates.mean(1) - native_rate)[positive_rate].mean()),
        "ventricular_mae": float(np.abs(frame.ventricular_rate.to_numpy() - native_rate)[positive_rate].mean()),
        "conditional_noncoverage_5_95": float(
            (native_rate[positive_rate] < np.quantile(estimates[positive_rate], 0.05, axis=1)).mean()
            + (native_rate[positive_rate] > np.quantile(estimates[positive_rate], 0.95, axis=1)).mean()
        ),
    }
    gate = (
        broad["conditional"]["queue"]["detected"][0] > broad["zero"]["queue"]["detected"][0]
        and three["conditional"]["queue"]["detected"][0] >= three["zero"]["queue"]["detected"][0]
    )
    freeze(
        args.lock,
        dict(
            contract=model.contract,
            code=sha(Path(__file__)),
            metadata=sha(args.metadata),
            policy=sha(args.policy),
            train_patients=distribution.n,
            neighbors=N_NEIGHBORS,
            atrial=atrial,
            primary="Conditional versus released zero at 10% review capacity, echo-confirmed cases",
            broad=broad,
            three_complete=three,
            advances=gate,
            pr_strata={
                str(status): diagnostic_rows(
                    primary[pr_missing == status], {name: score[pr_missing == status] for name, score in scores.items()}
                )
                for status in (False, True)
            },
        ),
    )


def private_inference(args, model, frame, cached_zero):
    os.environ["ECHONEXT_WORK"] = str(args.private.resolve())
    preprocess_model = args.inference_model or args.model_dir
    if sha(preprocess_model / "weights.pt") != model.contract["weights"]:
        raise ValueError("Preprocessing model and inference weights differ")
    os.environ["ECHONEXT_MODEL"] = str(preprocess_model.resolve())
    sys.path.insert(0, str(args.inference_dir.resolve()))
    upstream = importlib.import_module("run_inference")
    if upstream.LABELS != OUTPUTS:
        raise ValueError("MIMIC output labels changed")
    np.testing.assert_allclose(upstream.SCALE, model.params["scaler_scale"], atol=0, rtol=0)
    sample = np.unique(
        np.r_[
            np.linspace(0, len(frame) - 1, 8, dtype=int),
            np.flatnonzero(~frame.pr_interval.gt(0))[:4],
            np.flatnonzero(((cached_zero == 0) | (cached_zero == 1)).any(axis=1)),
        ]
    )
    raw = np.full(cached_zero.shape, np.nan)
    reconstruction_error = 0.0
    with torch.inference_mode():
        for block in np.array_split(sample, max(1, (len(sample) + 15) // 16)):
            rows = frame.iloc[block].to_dict("records")
            wave = []
            for row in rows:
                try:
                    wave.append(upstream.load_waveform(row["ecg_path"]))
                except Exception:
                    raise ValueError("Private direct waveform check failed") from None
            x = torch.tensor(upstream.norm_batch(np.stack(wave)), dtype=torch.float32)
            t = torch.tensor(upstream.tabular(rows, True), dtype=torch.float32)
            expect = -model.params["scaler_mean"][model.i] / model.params["scaler_scale"][model.i]
            np.testing.assert_allclose(t[:, model.tab_i].numpy(), expect, atol=1e-6, rtol=0)
            native = model.model((x, t))
            raw[block] = native.numpy()
            found = torch.sigmoid(native).numpy()
            residual = float(np.max(np.abs(found - cached_zero[block])))
            reconstruction_error = max(reconstruction_error, residual)
            if residual > 1e-4:
                raise ValueError("Private cached zero does not agree with matched direct inference")
    return raw, {"checked": len(sample), "max_probability_error": reconstruction_error}


def intervals(y, arms, quota):
    orders = {name: np.argsort(-p, kind="stable") for name, p in arms.items()}
    slots = int(quota * len(y))
    rng = np.random.default_rng(2026)
    diffs = []
    for _ in range(4000):
        mult = np.bincount(rng.integers(len(y), size=len(y)), minlength=len(y))
        counts = []
        for name in ("conditional", "zero"):
            order = orders[name]
            copies = mult[order]
            choose = np.clip(slots - np.r_[0, copies.cumsum()[:-1]], 0, copies)
            counts.append(choose @ y[order])
        diffs.append(counts[0] - counts[1])
    return np.quantile(diffs, [0.025 / 3, 1 - 0.025 / 3], axis=0).T.tolist()


def evaluate_private(args, model, distribution, policy):
    lock = json.loads(args.lock.read_text())
    if (
        lock["contract"] != model.contract
        or lock["policy"] != sha(args.policy)
        or lock["metadata"] != sha(args.metadata)
        or lock["code"] != sha(Path(__file__))
    ):
        raise ValueError("Frozen source model contract changed")
    pred = args.private / "predictions"
    frame, p = load_aligned(args.private / "cohort_oneperpt_full.csv", pred)
    paths = pd.Index((pred / "kept_paths.txt").read_text().splitlines())
    median = np.load(pred / "probs_atrial_median.npy", allow_pickle=False)[paths.get_indexer(frame.ecg_path)]
    raw, check = private_inference(args, model, frame, p)
    z = model.from_cache(p, 0, raw)
    values = model.scores(z, frame, distribution)
    median_error = float(np.max(np.abs(values["median"] - median)))
    if median_error > 1e-4:
        raise ValueError("Cached median reconstruction differs")
    values["zero"] = p
    values["median"] = median
    arms = {name: a[:, -1] for name, a in values.items()}
    blends = {f"blend_{w:g}": mix(p[:, MODEL_COLUMNS], policy["prevalence"], w) for w in policy["weights"] if w != 0}
    y = frame[["shd", *NAMES]].to_numpy(int)
    masks = {
        "all": np.ones(len(y), bool),
        "complete_echo": frame[PRESENT].all(axis=1).to_numpy(),
        "echo_30_days": frame.ecg_to_echo_days.le(30).to_numpy(),
        "pr_observed": frame.pr_interval.gt(0).to_numpy(),
    }
    result = {}
    for key, mask in masks.items():
        chosen = y[mask]
        result[key] = {
            str(q): diagnostic_rows(chosen, {n: s[mask] for n, s in arms.items()}, q) for q in (0.05, 0.1, 0.2)
        }
        result[key]["component_and_composite_delta_ci"] = intervals(
            chosen, {name: score[mask] for name, score in arms.items()}, 0.1
        )
    controls = {name: evaluate(y, score, 0.1)[1] for name, score in blends.items()}
    if len(y) != 3811 or result["all"]["0.1"]["zero"]["queue"]["detected"][0] != 329:
        raise ValueError("Original paired MIMIC queue did not replay")
    freeze(
        args.output,
        dict(
            phase="exploratory reuse of previously exposed MIMIC cohort",
            source_gate=lock["advances"],
            check=dict(check, median_max_error=median_error),
            patients=len(y),
            controls=controls,
            available=frame[PRESENT].sum().to_dict(),
            results=result,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("metadata", "scores", "policy", "model_dir", "inference_dir", "lock"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--private", type=Path)
    parser.add_argument("--inference-model", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if sha(args.metadata) != METADATA_SHA:
        raise ValueError("EchoNext source metadata differs")
    source = splits(pd.read_csv(args.metadata, low_memory=False))
    model = Mini(args.model_dir, args.inference_dir)
    distribution = AtrialDistribution(source["train"])
    policy = json.loads(args.policy.read_text())
    if args.private is None:
        develop(args, model, source, distribution, policy)
    elif args.output is not None:
        evaluate_private(args, model, distribution, policy)
    else:
        parser.error("Private evaluation requires an aggregate output file")
