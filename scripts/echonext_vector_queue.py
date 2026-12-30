"""Test whether within-beat QRS–T geometry adds echo-referral value beyond amplitude."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from beat_shape_reliability import find_beats
from disk_allowance import require_space
from echonext_qrs_morphology import BoundedRanges, ranges
from echonext_residual_queue import PRIVATE, correction, offset_fit, queue
from echonext_wall_thickness import METADATA_SHA, PARAM_SHA, splits
from paired_metrics import freeze
from scipy.signal import resample_poly
from scipy.special import expit
from shd_offset import sha
from shd_screening import columns, load_scores
from threadpoolctl import threadpool_limits

KORS = np.array(
    [
        [0.38, -0.07, -0.13, 0.05, -0.01, 0.14, 0.06, 0.54],
        [-0.07, 0.93, 0.06, -0.02, -0.05, 0.06, -0.17, 0.13],
        [0.11, -0.23, -0.43, -0.06, -0.14, -0.20, -0.11, 0.31],
    ]
)
KORS_SOURCE = "https://www.frontiersin.org/journals/physiology/articles/10.3389/fphys.2022.856590/full"
TARGETS = ("lvef_lte_45_flag", "lvwt_gte_13_flag")
NAMES = ("amplitude", "matched_sham", "spatial", "mini")


def extraction(wave, qrs_duration, params, deadline):
    actual = (wave[:, 0] * np.asarray(params["std"]) + params["mean"]).transpose(0, 2, 1)
    finite = np.isfinite(actual).all(axis=(1, 2))
    clean = np.where(finite[:, None, None], actual, 0.0)
    x = resample_poly(clean, 2, 5, axis=-1)
    x = x - np.median(x, axis=2, keepdims=True)
    scales = x.std(axis=2)
    global_scale = np.median(scales, axis=1)
    limb = np.abs(x[:, 1] - x[:, 0] - x[:, 2]).mean(1)
    limb_ref = np.abs(x[:, :3]).mean((1, 2)).clip(1e-5)
    lead_check = (limb / limb_ref) < 0.18
    proxy = np.clip(x / global_scale[:, None, None].clip(1e-5) * 200, -32767, 32767).astype(np.int16)
    peaks = find_beats(proxy, np.arange(len(proxy)), deadline)
    xyz = KORS @ x[:, [0, 1, 6, 7, 8, 9, 10, 11]]
    logs = np.log(scales.clip(1e-5))
    baseline = np.column_stack([logs - logs.mean(1, keepdims=True), logs.mean(1)])
    bounds = np.asarray([params["lowerbound"], params["upperbound"]])
    clipped = np.isclose(actual[..., None], bounds.T[None, :, None], rtol=0.0, atol=3e-4).any(axis=(1, 2, 3))
    features = np.full((len(x), 13), np.nan)
    for j in np.flatnonzero(lead_check & finite & (global_scale > 1e-5)):
        p = peaks[j, peaks[j] >= 0]
        if len(p) < 3:
            continue
        rr = np.median(np.diff(p))
        good = (p > 27) & (p < xyz.shape[-1] - 46)
        p = p[good]
        if len(p) < 3:
            continue
        med = np.median(xyz[j][:, p[:, None] + np.arange(-25, 46)], axis=1)
        med -= np.median(med[:, :8], axis=1, keepdims=True)
        half_duration = np.clip(round(qrs_duration[j] / 20.0) if np.isfinite(qrs_duration[j]) else 6, 4, 13)
        q = med[:, 25 - half_duration : 26 + half_duration]
        t_start = max(12, half_duration + 4)
        t_end = min(40, int(rr * 0.60))
        if t_end - t_start < 6:
            continue
        t = med[:, 25 + t_start : 25 + t_end]
        q_peak = q[:, np.argmax(np.linalg.norm(q, axis=0))]
        t_peak = t[:, np.argmax(np.linalg.norm(t, axis=0))]
        q_avg, t_avg = q.mean(1), t.mean(1)
        norms = np.linalg.norm(np.stack([q_peak, t_peak, q_avg, t_avg]), axis=1)
        if norms.min() <= 1e-5:
            continue
        unit = np.stack([q_peak, t_peak, q_avg, t_avg]) / norms[:, None]
        cosine_peak = unit[0] @ unit[1]
        cosine_mean = unit[2] @ unit[3]
        features[j] = [*np.log(norms), *unit[0], *unit[2], cosine_peak, cosine_mean, rr]
    return baseline, features, lead_check, clipped


def collect(args, src, split, config, path):
    windows = [(a, min(a + 8, end)) for start, end in ranges(len(src), split) for a in range(start, end, 8)]
    missing = [(a, b) for a, b in windows if not (path / f"{split}-{a}-{b}.npz").exists()]
    if missing:
        from physionet.auth import SavedLoginAuth, load_saved_login

        domain = "https://physionet.org"
        state = load_saved_login(domain)
        if state is None:
            raise ValueError("Saved PhysioNet access unavailable")
        reader = BoundedRanges(SavedLoginAuth(domain, state), args.deadline)
        try:
            for k, ((a, b), wave) in enumerate(
                zip(missing, reader.waveforms(f"EchoNext_{split}_waveforms.npy", len(src), missing), strict=True),
                start=len(windows) - len(missing) + 1,
            ):
                if time.time() >= args.deadline:
                    raise TimeoutError("Current usage window ended")
                values = extraction(wave, src.qrs_duration.iloc[a:b].to_numpy(dtype=float), config, args.deadline)
                file = path / f"{split}-{a}-{b}.npz"
                tmp = file.with_suffix(".partial")
                with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as out:
                    np.savez_compressed(
                        out,
                        amplitude=values[0],
                        geometry=values[1],
                        lead_check=values[2],
                        clipped=values[3],
                        wave_sha256=hashlib.sha256(wave.tobytes()).hexdigest(),
                    )
                tmp.replace(file)
                if k % 4 == 0 or k == len(windows):
                    print(split, k, "/", len(windows), "private feature blocks", flush=True)
        finally:
            reader.session.close()
    items, hashes = {}, []
    for a, b in windows:
        file = path / f"{split}-{a}-{b}.npz"
        with np.load(file, allow_pickle=False) as block:
            hashes.append(str(block["wave_sha256"]))
            for k in ("amplitude", "geometry", "lead_check", "clipped"):
                if len(block[k]) != b - a:
                    raise ValueError("Feature rows do not match range request")
                items.setdefault(k, []).append(block[k])
    return dict(
        {k: np.concatenate(v) for k, v in items.items()},
        hashes=hashes,
        indices=np.concatenate([np.arange(a, b) for a, b in windows]),
    )


def designs(rows, arrays, fill, seed):
    tbl = columns(rows)
    x = np.column_stack([np.where(np.isfinite(tbl), tbl, fill), ~np.isfinite(tbl), arrays["amplitude"]])
    g = arrays["geometry"].copy()
    finite = np.isfinite(g).all(axis=1)
    # The fallback is shared by the three waveform arms.
    x = np.column_stack([x, finite, np.where(finite[:, None], g[:, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12]], 0.0)])
    geom = g[:, 10:12]
    rng = np.random.default_rng(seed)
    sham = geom * rng.choice([-1, 1], size=(len(x), 1))
    return dict(
        amplitude=x,
        spatial=np.column_stack([x, np.where(finite[:, None], geom, 0.0)]),
        matched_sham=np.column_stack([x, np.where(finite[:, None], sham, 0.0)]),
    ), finite


def assess(score, y, names):
    orders = {k: np.argsort(-p, kind="stable") for k, p in score.items()}
    out = {}
    n = len(y)
    unit = np.ones(n, int)
    for key, rank in orders.items():
        out[key] = {}
        for fraction in (0.05, 0.1, 0.2):
            member, slots = queue(rank, n, unit, fraction)
            out[key][str(fraction)] = dict(detected=int(member @ y), fp=int(slots - member @ y), slots=slots)
        out[key]["brier"] = float(np.mean((score[key] - y) ** 2))
    rng = np.random.default_rng(54)
    values = []
    for _ in range(4000):
        w = np.bincount(rng.integers(n, size=n), minlength=n)
        counts = {k: queue(rank, n, w, 0.1)[0] @ y for k, rank in orders.items()}
        values.append([counts["spatial"] - counts[k] for k in names])
    tail = 0.025 / (len(names) * len(TARGETS))
    return out, dict(zip(names, np.quantile(values, [tail, 1 - tail], axis=0).T.tolist(), strict=False))


def run(args):
    require_space(args.work, 2_000_000)
    normalization = args.reference / "echonext-normalization.json"
    if (sha(args.metadata), sha(normalization)) != (METADATA_SHA, PARAM_SHA):
        raise ValueError("EchoNext records or normalization differ from frozen reference")
    metadata = splits(pd.read_csv(args.metadata, low_memory=False))
    config = json.loads(normalization.read_text())
    protocol = args.cache / "protocol.json"
    freeze(
        protocol,
        dict(
            code=sha(Path(__file__)),
            metadata=METADATA_SHA,
            normalization=PARAM_SHA,
            sampling={k: ranges(len(metadata[k]), k) for k in ("train", "val")},
            source=KORS_SOURCE,
            matrix=KORS.tolist(),
            mechanism="Relative ventricular depolarization–repolarization orientation beyond QRS vectors, T/QRS magnitude, RR and all original table features.",
            falsification="Control preserves magnitudes and QRS axis but randomly sign-flips the two cosines at record level.",
            primary="Echo-confirmed LVEF <=45% and wall >=13mm yield at 10% fixed referrals, against matched amplitude, sham and Mini.",
            minimum="Two more cases than amplitude and Mini and simultaneous adjusted lower bounds above zero vs amplitude and sham.",
            fallback="On missing or poor geometry use common table and amplitude features with availability indicator.",
            limitation="Approximate fixed windows around a median beat, no manually delineated QRS/T. EchoNext dev is previously exposed.",
        ),
    )
    private = PRIVATE / "plan-12w-vcg" / sha(protocol)[:20]
    private.mkdir(mode=0o700, parents=True, exist_ok=True)
    source = collect(args, metadata["train"], "train", config, private)
    train = metadata["train"].iloc[source["indices"]]
    fill = np.nanmedian(columns(train), axis=0)
    x, ok = designs(train, source, fill, 620)
    fit = {}
    for target in TARGETS:
        label = train[target].to_numpy(dtype=float)
        known = np.isin(label, [0, 1])
        model = private / f"{target}-model.json"
        if model.exists():
            fit[target] = json.loads(model.read_text())
        else:
            fit[target] = {
                arm: offset_fit(z[known], label[known], np.zeros(known.sum()), train.patient_key.to_numpy()[known])
                for arm, z in x.items()
            }
            freeze(model, fit[target])
        print(target, "fit saved", flush=True)
    dev = collect(args, metadata["val"], "val", config, private)
    xdev, ok_dev = designs(metadata["val"].iloc[dev["indices"]], dev, fill, 621)
    ids, mini = load_scores(args.work / "shd-screening-v1/mini-scores", "val", len(metadata["val"]), 512)
    idx = np.searchsorted(ids, dev["indices"])
    if not np.array_equal(ids[idx], dev["indices"]):
        raise ValueError("Mini mismatch")
    final = {}
    for col, target in enumerate(TARGETS):
        label = metadata["val"].iloc[dev["indices"]][target].to_numpy(dtype=float)
        known = np.isin(label, [0, 1])
        scores = {arm: expit(correction(fit[target][arm], z[known])) for arm, z in xdev.items()}
        scores["mini"] = mini[idx, col][known]
        outcomes, intervals = assess(scores, label[known].astype(bool), ("amplitude", "matched_sham", "mini"))
        final[target] = dict(
            n=int(known.sum()), positives=int(label[known].sum()), outcomes=outcomes, spatial_minus_controls=intervals
        )
    audit = {
        k: dict(
            lead_check_passed=int(data["lead_check"].sum()),
            clipped=int(data["clipped"].sum()),
            good_geometry=int(flag.sum()),
            n=len(flag),
            wave_sha256=data["hashes"],
        )
        for k, data, flag in (("train", source, ok), ("development", dev, ok_dev))
    }
    freeze(args.output, dict(protocol_sha256=sha(protocol), outcomes=final, audit=audit))
    print({key: {k: v["0.1"]["detected"] for k, v in f["outcomes"].items()} for key, f in final.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "metadata", "reference", "cache", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--deadline", type=int, required=True)
    with threadpool_limits(limits=1):
        run(parser.parse_args())
