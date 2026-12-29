"""Measure whether depolarization–repolarization geometry adds waveform-only HYP yield."""

import argparse
import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from disk_allowance import require_space
from echonext_residual_queue import correction, offset_fit
from echonext_vector_queue import KORS_SOURCE, extraction
from repeat_ecg_projection import operating_selection
from scipy.signal import resample_poly
from unig_source_crossfit import FOLD_BANDS
from voltage_reliability import HYP, atomic, digest, freeze, site_split

KEYS = ("frozen", "plain", "voltage", "reflected_angles", "measured_angles")
MEASUREMENTS = "https://pubmed.ncbi.nlm.nih.gov/20417936/"


def create_features(wave, indices, deadline, cache):
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            return data["voltage"], data["geometry"], data["einthoven"]
    recon = dict(std=np.ones(12), mean=np.zeros(12), upperbound=np.full(12, 32.767), lowerbound=np.full(12, -32.768))
    values, details, checks = [], [], []
    for i in range(0, len(indices), 64):
        if time.time() >= deadline:
            raise TimeoutError("Current usage window ended")
        ix = indices[i : i + 64]
        # The shared extractor expects the public EchoNext grid. Apply the same
        # resampling path to all arms and pass no QRS measurement at inference.
        raw = wave[ix].astype("f") * 0.001
        resampled = resample_poly(raw, 5, 2, axis=-1).transpose(0, 2, 1)
        v, g, verified, _ = extraction(resampled[:, None], np.full(len(ix), np.nan), recon, deadline)
        values.append(v)
        details.append(g)
        checks.append(verified)
    arrays = np.concatenate(values), np.concatenate(details), np.concatenate(checks)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, voltage=arrays[0], geometry=arrays[1], einthoven=arrays[2])
    atomic(cache, buffer.getvalue())
    return arrays


def bootstrap(blocks):
    result = np.zeros((5000, len(KEYS) - 1), dtype=int)
    rng = np.random.default_rng(262)
    for truth, patient, scores in blocks:
        _, group = np.unique(patient, return_inverse=True)
        n = group.max() + 1
        order = np.argsort(-scores, axis=1, kind="stable")
        for row in result:
            w = np.bincount(rng.integers(n, size=n), minlength=n)[group]
            neg = (~truth[order] * w[order]).cumsum(1)
            count = (truth[order] * w[order] * (neg <= (w * ~truth).sum() // 10)).sum(1)
            row[:] += count[-1] - count[:-1]
    tails = 0.025 / (len(KEYS) - 1)
    return dict(zip(KEYS[:-1], np.quantile(result, [tails, 1 - tails], axis=0).T.tolist(), strict=False))


def run(args):
    require_space(args.work, 2_000_000)
    wave_path, frame_path = (args.work / "ecg" / name for name in ("signals.npy", "index.parquet"))
    df = pd.read_parquet(frame_path)
    wave = np.load(wave_path, mmap_mode="r")
    ix = site_split(df)["train"]
    raw_encoders = args.work / "plan-12w/ecg"
    frame = df.iloc[ix]
    groups = frame.patient_id.to_numpy()
    y = frame.HYP.to_numpy(dtype=bool)
    protocol = args.cache / "protocol.json"
    freeze(
        protocol,
        dict(
            input_sha256={p.name: digest(p) for p in (wave_path, frame_path)},
            encoder_lock=digest(raw_encoders / "protocol.json"),
            code=digest(Path(__file__)),
            extractor_sha256=digest(Path(__file__).with_name("echonext_vector_queue.py")),
            references=(KORS_SOURCE, MEASUREMENTS),
            arms=KEYS,
            seed=2028,
            hypothesis="Waveform-only peri-QRS–T angle encodes repolarization patterns beyond voltage and QRS magnitudes.",
            controls="Frozen and ordinary projection plus frozen logits with a same-family voltage/QRS magnitude correction, and a sign-randomized orientation correction.",
            primary="ECG HYP during fixed 10% false-positive rate. Separate diagnostic annotation from anatomical outcomes.",
            minimum="2 point increase in HYP sensitivity over ordinary projection and voltage correction; positive paired adjusted bounds vs voltage and sign-randomized angles.",
            caveat="Approximate fixed window and waveform-only fallback. Source internal only.",
        ),
    )
    wave_v, phase, lead_ok = create_features(wave, ix, args.deadline, args.cache / "features.npz")
    known = np.isfinite(phase).all(1)
    axes = np.where(known[:, None], phase[:, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12]], 0.0)
    magnitudes = np.c_[wave_v, axes, known]
    angle = np.where(known[:, None], phase[:, 10:12], 0.0)
    flipped = angle * np.random.default_rng(2028).choice([-1, 1], size=(len(angle), 1))
    design = dict(
        voltage=magnitudes, reflected_angles=np.c_[magnitudes, flipped], measured_angles=np.c_[magnitudes, angle]
    )
    result, gathered = {}, []
    for band in FOLD_BANDS:
        if time.time() >= args.deadline:
            raise TimeoutError("Current usage window ended")
        key = "-".join(map(str, band))
        mask = frame.strat_fold.isin(band).to_numpy()
        train, val = np.flatnonzero(~mask), np.flatnonzero(mask)
        if set(groups[train]) & set(groups[val]):
            raise ValueError("Training patient appears in the assessment band")
        folder = raw_encoders / key
        with np.load(folder / "features.npz", allow_pickle=False) as data:
            base = data["baseline"][:, HYP]
        saved = args.cache / f"{key}-fit.json"
        if saved.exists():
            fit = json.loads(saved.read_text())
        else:
            fit = {k: offset_fit(z[train], y[train], base[train], groups[train]) for k, z in design.items()}
            freeze(saved, fit)
        plain = np.load(folder / "plain.npy", allow_pickle=False)[:, HYP]
        logits = np.stack([base[val], plain, *(base[val] + correction(fit[k], z[val]) for k, z in design.items())])
        truth = y[val]
        negatives = (~truth).sum() // 10
        subset = wave_v[val, -1] <= np.median(wave_v[train, -1])
        scores = {}
        for k, z in zip(KEYS, logits, strict=False):
            selected = operating_selection(truth, z, negatives)
            scores[k] = dict(
                tp=int((selected & truth).sum()),
                fp=int((selected & ~truth).sum()),
                fn=int((~selected & truth).sum()),
                eligible_hyp=int(truth.sum()),
                lower_voltage_tp=int((selected & truth & subset).sum()),
                lower_voltage_pos=int((truth & subset).sum()),
                fallback_tp=int((selected & truth & ~known[val]).sum()),
            )
        result[key] = dict(
            n=len(val), lead_identity_passed=int(lead_ok[val].sum()), good_angles=int(known[val].sum()), outcomes=scores
        )
        gathered.append((truth, groups[val], logits))
        freeze(args.cache / f"{key}-outcomes.json", result[key])
        print(key, {k: v["tp"] for k, v in scores.items()}, flush=True)
    total = {k: sum(v["outcomes"][k]["tp"] for v in result.values()) for k in KEYS}
    print(total, flush=True)
    freeze(
        args.output,
        dict(
            protocol_sha256=digest(protocol),
            band_results=result,
            pooled_tp=total,
            angles_minus_controls=bootstrap(gathered),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "cache", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--deadline", type=int, required=True)
    torch.set_num_threads(1)
    run(parser.parse_args())
