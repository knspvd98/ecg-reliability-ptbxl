"""Pilot ECG-derived QRS morphology for echo-confirmed structural outcomes."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from beat_shape_reliability import find_beats, templates
from echonext_wall_thickness import METADATA_SHA, PARAM_SHA, AuthorizedRanges, amplitude, splits
from paired_metrics import freeze
from scipy.signal import resample_poly
from shd_atrial_distribution import diagnostic_rows
from shd_multitask import covariates
from shd_offset import sha
from shd_screening import TARGET
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from urllib3.exceptions import HTTPError as StreamError

COUNTS = {"train": 512, "val": 256}
WIDTH = 32
TRANSFER_ROWS = 8


def ranges(n, split):
    bounds = np.linspace(0, n, COUNTS[split] // WIDTH + 1, dtype=int)
    starts = (bounds[1:] + bounds[:-1] - WIDTH) // 2
    return [(int(a), int(a + WIDTH)) for a in starts]


def transform(wave, parameters, deadline):
    baseline = amplitude(wave, parameters)
    restored = wave[:, 0] * np.asarray(parameters["std"]) + np.asarray(parameters["mean"])
    x = resample_poly(restored.transpose(0, 2, 1), 2, 5, axis=-1).astype("f")
    x = x - x.mean(axis=2, keepdims=True)
    common = np.median(x.std(axis=2), axis=1)
    proxy = x / np.maximum(common[:, None, None], 1e-8) * 0.2
    proxy = np.clip(proxy * 1000, -32767, 32767).astype(np.int16)
    peaks = find_beats(proxy, np.arange(len(proxy)), deadline)
    t, good = templates(proxy, peaks, "aligned", 1.0)
    t = t.numpy()
    centered = t[:, :, 20:41]
    gradient = np.abs(np.diff(centered, axis=2)).mean(axis=1)
    dc = np.cumsum(gradient, axis=1)
    width = ((dc < 0.95 * dc[:, -1:]) & (dc > 0.05 * dc[:, -1:])).sum(1) * 10.0
    signal_range = centered.max(axis=2) - centered.min(axis=2)
    area = np.abs(centered).mean(2) / np.maximum(signal_range, 0.05)
    frontal = centered[:, [0, 1, 4, 5], :]
    chest = centered[:, 6:, :]
    early = gradient[:, :10].mean(axis=1)
    late = gradient[:, 10:].mean(axis=1)
    ratios = np.column_stack(
        [
            width,
            np.log((late + 0.001) / (early + 0.001)),
            np.log((np.abs(frontal).mean((1, 2)) + 0.005) / (np.abs(chest).mean((1, 2)) + 0.005)),
            area[:, [0, 1, 4, 6, 8, 10, 11]],
        ]
    )
    found = good.numpy() & baseline["finite"] & ~baseline["flat"]
    return (np.column_stack([baseline["relative"], baseline["global_scale"]]), ratios, found, baseline["clipped"])


class BoundedRanges(AuthorizedRanges):
    def __init__(self, auth, deadline):
        super().__init__(auth)
        self.deadline = deadline

    def read(self, name, start=None, end=None):
        for attempt in range(3):
            if time.time() >= self.deadline:
                raise TimeoutError("Campaign waveform cutoff")
            try:
                return super().read(name, start, end)
            except (requests.RequestException, StreamError, ValueError, OSError) as error:
                if isinstance(error, ValueError) and not any(
                    str(error).endswith(f"got {status}") for status in (429, 500, 502, 503, 504)
                ):
                    raise
                if attempt == 2:
                    raise
                time.sleep(min(2**attempt, max(0, self.deadline - time.time())))


def gather(args, reader, frame, split, params):
    windows = [
        (start, min(start + TRANSFER_ROWS, end))
        for first, end in ranges(len(frame), split)
        for start in range(first, end, TRANSFER_ROWS)
    ]
    directory = args.private_cache / sha(args.protocol)[:24]
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    a, m, good, clipping, checksums, sizes = [], [], [], [], [], []
    pending = {}
    for start, end in windows:
        file = directory / f"{split}-{start}-{end}.npz"
        if not file.exists():
            pending[start, end] = file
    if pending:
        for completed, (region, wave) in enumerate(
            zip(pending, reader.waveforms(f"EchoNext_{split}_waveforms.npy", len(frame), list(pending)), strict=True),
            start=len(windows) - len(pending) + 1,
        ):
            if time.time() >= args.deadline:
                raise TimeoutError("Campaign waveform cutoff")
            ref, morph, ok, clipped = transform(wave, params, args.deadline)
            file = pending[region]
            temporary = file.with_suffix(".partial")
            fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "wb") as handle:
                np.savez_compressed(
                    handle,
                    amp=ref,
                    morph=morph,
                    good=ok,
                    clipped=clipped,
                    checksum=hashlib.sha256(wave.tobytes()).hexdigest(),
                    source_bytes=wave.nbytes,
                )
            temporary.replace(file)
            print(split, "transfer checkpoint", completed, len(windows), flush=True)
    for start, end in windows:
        file = directory / f"{split}-{start}-{end}.npz"
        with np.load(file, allow_pickle=False) as saved:
            ref, morph, ok, clipped = (saved[key] for key in ("amp", "morph", "good", "clipped"))
            n = end - start
            if (ref.shape, morph.shape, ok.shape, clipped.shape) != ((n, 13), (n, 10), (n,), (n,)):
                raise ValueError("Invalid private feature checkpoint geometry")
            checksums.append(str(saved["checksum"].item()))
            sizes.append(int(saved["source_bytes"].item()))
        a.append(ref)
        m.append(morph)
        good.append(ok)
        clipping.append(clipped)
    indices = np.concatenate([np.arange(start, end) for start, end in windows])
    return dict(
        amp=np.concatenate(a),
        morph=np.concatenate(m),
        good=np.concatenate(good),
        clipped=np.concatenate(clipping),
        rows=frame.iloc[indices],
        blocks=checksums,
        ranges=windows,
        source_bytes=sum(sizes),
    )


def training_design(part, fill):
    base = covariates(part["rows"])
    base = np.where(np.isfinite(base), base, fill)
    voltage = np.column_stack([base, part["amp"]])
    return {
        "ecg_tabular": base,
        "full_trace_voltage": voltage,
        "beat_morphology": np.column_stack([voltage, part["morph"]]),
    }


def fit_outcome(train, label):
    fill = np.nanmedian(covariates(train["rows"]), axis=0)
    x = training_design(train, fill)
    yt = train["rows"][label].to_numpy(float)
    eligible = train["good"] & np.isin(yt, [0, 1])
    groups = train["rows"].patient_key.to_numpy()[eligible]
    _, inverse, count = np.unique(groups, return_counts=True, return_inverse=True)
    weight = 1.0 / count[inverse]
    models = {}
    for kind, design_matrix in x.items():
        scaler = StandardScaler().fit(design_matrix[eligible], sample_weight=weight)
        model = LogisticRegression(C=0.1, max_iter=1000).fit(
            scaler.transform(design_matrix[eligible]), yt[eligible].astype(int), sample_weight=weight
        )
        models[kind] = dict(
            mean=scaler.mean_.tolist(),
            scale=scaler.scale_.tolist(),
            coefficient=model.coef_[0].tolist(),
            intercept=float(model.intercept_[0]),
        )
    return dict(source_n=int(eligible.sum()), source_patients=len(count), models=models, fill=fill.tolist())


def evaluate_outcome(dev, label, fit):
    from scipy.special import expit

    x = training_design(dev, np.asarray(fit["fill"]))
    y = dev["rows"][label].to_numpy(float)
    eligible = dev["good"] & np.isin(y, [0, 1])
    p = {
        kind: expit(((x[kind][eligible] - model["mean"]) / model["scale"]) @ model["coefficient"] + model["intercept"])
        for kind, model in fit["models"].items()
    }
    y = y[eligible, None].astype(int)
    pairs = [(name, np.argsort(-scores, kind="stable")) for name, scores in p.items()]
    rng = np.random.default_rng(2026)
    draws = {name: [] for name in p if name != "beat_morphology"}
    slots = len(y) // 10
    if slots < 1:
        raise ValueError("Insufficient eligible development data for a 10% queue")
    for _ in range(4000):
        mult = np.bincount(rng.integers(len(y), size=len(y)), minlength=len(y))
        found = {}
        for name, order in pairs:
            copies = mult[order]
            selected = np.clip(slots - np.r_[0, copies.cumsum()[:-1]], 0, copies)
            found[name] = int(selected @ y[order, 0])
        for name, samples in draws.items():
            samples.append(found["beat_morphology"] - found[name])
    intervals = {name: np.quantile(samples, [0.025 / 4, 1 - 0.025 / 4]).tolist() for name, samples in draws.items()}
    return dict(
        development_n=len(y),
        development_positives=int(y.sum()),
        comparisons=diagnostic_rows(y, p),
        morphology_minus_control_adjusted95=intervals,
    )


def aggregate(part):
    return dict(
        range_sha256=part["blocks"],
        matched=int(part["good"].sum()),
        clipped=int(part["clipped"].sum()),
        source_bytes=part["source_bytes"],
    )


def run(args):
    params = args.reference / "echonext-normalization.json"
    if sha(args.metadata) != METADATA_SHA or sha(params) != PARAM_SHA:
        raise ValueError("Expected EchoNext 1.1.1 metadata and scaling parameters")
    source = splits(pd.read_csv(args.metadata, low_memory=False))
    if args.deadline <= time.time():
        raise TimeoutError("Campaign waveform cutoff")
    from physionet.auth import SavedLoginAuth, load_saved_login

    domain = "https://physionet.org"
    record = load_saved_login(domain)
    if record is None:
        raise SystemExit("Saved PhysioNet access unavailable")
    freeze(
        args.protocol,
        dict(
            code=sha(Path(__file__)),
            metadata=METADATA_SHA,
            scale=PARAM_SHA,
            counts=COUNTS,
            ranges={split: ranges(len(source[split]), split) for split in COUNTS},
            width=WIDTH,
            transport_rows=TRANSFER_ROWS,
            objective="Compare morphology with the full-trace voltage arm on identical eligible EchoNext patients.",
            endpoint=[TARGET, "lvwt_gte_13_flag"],
            intervals="Paired development patient bootstrap, four adjusted contrasts; conditional on fits.",
        ),
    )
    reader = BoundedRanges(SavedLoginAuth(domain, record), args.deadline)
    fit_path = args.protocol.with_suffix(".fit.json")
    labels = (TARGET, "lvwt_gte_13_flag")
    parameters = json.loads(params.read_text())
    protocol_sha = sha(args.protocol)
    try:
        if fit_path.exists():
            fit = json.loads(fit_path.read_text())
            if fit["protocol"] != protocol_sha:
                raise ValueError("Morphology training protocol changed")
        else:
            train = gather(args, reader, source["train"], "train", parameters)
            fit = dict(
                protocol=protocol_sha,
                training=aggregate(train),
                outcomes={label: fit_outcome(train, label) for label in labels},
            )
            freeze(fit_path, fit)
            del train
        dev = gather(args, reader, source["val"], "val", parameters)
    finally:
        reader.session.close()
    result = {label: evaluate_outcome(dev, label, fit["outcomes"][label]) for label in labels}
    freeze(
        args.output,
        dict(
            scope="Small source development pilot, no external claim or transfer fit.",
            source={"train": fit["training"], "val": aggregate(dev)},
            outcomes=result,
            protocol=protocol_sha,
            fitted_model=sha(fit_path),
        ),
    )
    print(
        {
            key: {name: r["queue"]["detected"][0] for name, r in val["comparisons"].items()}
            for key, val in result.items()
        },
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("metadata", "reference", "protocol", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--private-cache", required=True, type=Path)
    parser.add_argument("--deadline", type=int, default=1797787404)
    run(parser.parse_args())
