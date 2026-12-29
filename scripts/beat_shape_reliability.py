"""Test QRS-aligned representative beats alongside a full voltage-preserving trace."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from gain_reliability import batches, rank_comparison, rank_matched
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt
from torch import nn
from unig_auxiliary import waveform_scale
from voltage_reliability import (
    HYP,
    LABELS,
    ResNet1D,
    atomic,
    digest,
    fit_head,
    freeze,
    inputs,
    predict,
    site_split,
    threshold,
)

QRS_BAND = butter(2, (5, 20), btype="bandpass", fs=100, output="sos")
OFFSETS = np.arange(-30, 50)
MAX_PEAKS = 36
NOISE = ["baseline_drift", "static_noise", "burst_noise", "electrodes_problems"]


def find_beats(wave, indices, deadline):
    peaks = np.full((len(indices), MAX_PEAKS), -1, dtype=np.int16)
    for start in range(0, len(indices), 64):
        if time.time() >= deadline:
            raise TimeoutError("Campaign beat extraction cutoff")
        window = indices[start : start + 64]
        raw = wave[window].astype("f") * 0.001
        lead_energy = np.square(sosfiltfilt(QRS_BAND, raw, axis=-1))
        smoothed = uniform_filter1d(np.sqrt(np.median(lead_energy, axis=1)), size=9, axis=-1)
        for j, trace in enumerate(smoothed):
            background = np.median(trace)
            scale = np.quantile(trace, 0.9) - background
            if scale <= 0.001:
                continue
            found, _ = find_peaks(
                trace, height=background + 0.65 * scale, distance=27, prominence=max(0.004, 0.7 * scale)
            )
            found = found[(found >= 50) & (found < 925)]
            if 3 <= len(found) <= MAX_PEAKS:
                rr = np.diff(found)
                if 29 <= np.median(rr) <= 180:
                    peaks[start + j, : len(found)] = found
    return peaks


def stored_beats(wave, indices, dest, deadline):
    path = dest / "beats.npy"
    lock = path.with_suffix(".sha256")
    if path.exists():
        if digest(path) != lock.read_text():
            raise ValueError("Beat marker cache fingerprint differs")
        beats = np.load(path, allow_pickle=False)
    else:
        beats = find_beats(wave, indices, deadline)
        temp = path.with_suffix(".partial.npy")
        np.save(temp, beats, allow_pickle=False)
        temp.replace(path)
        atomic(lock, digest(path).encode())
    if beats.shape != (len(indices), MAX_PEAKS):
        raise ValueError("Beat cache and index disagree")
    storage = np.full((len(wave), MAX_PEAKS), -1, dtype=np.int16)
    storage[indices] = beats
    return storage


def templates(wave, peaks, mode, scale):
    result = np.zeros((len(wave), 12, len(OFFSETS)), dtype="f")
    good = (peaks >= 0).sum(axis=1) >= 3
    for j in np.flatnonzero(good):
        center = peaks[j, peaks[j] >= 0]
        if mode == "misaligned":
            # Keep the number of crops while shifting each center before/after QRS.
            offset = np.resize([21, -19, 27, -23], len(center))
            center = np.clip(center + offset, 30, wave.shape[-1] - 51)
        sample = wave[j][:, center[:, None] + OFFSETS].astype("f") * 0.001
        sample -= np.median(sample[:, :, :10], axis=-1, keepdims=True)
        result[j] = np.median(sample, axis=1) / scale
    return torch.from_numpy(result), torch.from_numpy(good)


class BeatResNet(ResNet1D):
    def __init__(self):
        super().__init__(hidden_dim=32)
        self.beat = nn.Sequential(
            nn.Conv1d(12, 16, kernel_size=9, padding=4),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv1d(16, 16, kernel_size=7, stride=2, padding=3),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(4),
            nn.Flatten(),
        )
        self.fusion = nn.Linear(64, len(LABELS), bias=False)
        nn.init.zeros_(self.fusion.weight)

    def forward(self, trace, template, good):
        return super().forward(trace) + self.fusion(self.beat(template)) * good[:, None]


def batch(model, wave, peaks, ix, mode, scale):
    source = wave[ix]
    template, good = templates(source, peaks[ix], mode, scale)
    return model(inputs(source.astype("f") * 0.001, scale).to("mps"), template.to("mps"), good.to("mps"))


def fit(path, mode, wave, peaks, train, y, scale, deadline, seed):
    torch.manual_seed(seed)
    model = BeatResNet().to("mps")
    lock = path.with_suffix(".sha256")
    if path.exists():
        if digest(path) != lock.read_text():
            raise ValueError("Beat model checksum mismatch")
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return model
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.as_tensor(len(train) / y[train].sum(0) - 1, device="mps"))
    for epoch in range(4):
        for ix in batches(rng.permutation(train)):
            if time.time() >= deadline:
                raise TimeoutError("Campaign training cutoff")
            z = batch(model, wave, peaks, ix, mode, scale)
            loss = bce(z, torch.as_tensor(y[ix], device="mps"))
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(mode, epoch + 1, flush=True)
    tmp = path.with_suffix(".partial")
    torch.save(model.state_dict(), tmp)
    tmp.replace(path)
    atomic(lock, digest(path).encode())
    return model


@torch.inference_mode()
def prediction(model, wave, peaks, indices, mode, scale):
    model.eval()
    return np.concatenate([batch(model, wave, peaks, ix, mode, scale).cpu().numpy() for ix in batches(indices)]).astype(
        float
    )


def audit(wave, peaks, indices, rr, poor):
    marker = peaks[indices]
    count = (marker >= 0).sum(axis=1)
    good = count >= 3
    typical = np.array([np.mean(np.diff(p[p >= 0])) * 10 if g else np.nan for p, g in zip(marker, good, strict=False)])
    compare = good & np.isfinite(rr[indices]) & (rr[indices] > 0)
    noise = poor[indices]
    return dict(
        n=len(indices),
        aligned=int(good.sum()),
        fallback=int((~good).sum()),
        poor_n=int(noise.sum()),
        poor_aligned=int((good & noise).sum()),
        comparison_n=int(compare.sum()),
        median_rr_error_ms=float(np.median(np.abs(typical[compare] - rr[indices][compare]))),
    )


def run(args):
    index_path = args.work / "ecg/index.parquet"
    wave_path = args.work / "ecg/signals.npy"
    unig = args.work / "reliability-v2/inputs/unig.csv"
    df = pd.read_parquet(index_path)
    wave = np.load(wave_path, mmap_mode="r")
    info = pd.read_csv(unig, usecols=["ecg_id", "RR_Mean_Global"]).set_index("ecg_id", verify_integrity=True)
    rr = info.reindex(df.ecg_id).RR_Mean_Global.to_numpy()
    parts = site_split(df)
    source = parts["train"]
    fold = df.strat_fold.to_numpy()
    dev = source[fold[source] == 6] if args.stage == "select" else parts[7]
    train = source[fold[source] < 6] if args.stage == "select" else source
    if set(df.patient_id.iloc[train]) & set(df.patient_id.iloc[dev]):
        raise ValueError("Beat development cohort overlaps fitting patients")
    y = df[LABELS].to_numpy(dtype="f")
    scale = waveform_scale(wave, train)
    mode_pairs = ("misaligned", "aligned")
    stamp = dict(
        stage=args.stage,
        seed=args.seed,
        scale=scale,
        paths={str(p): digest(p) for p in (index_path, wave_path, unig, Path(__file__))},
        train=hashlib.sha256(train.tobytes()).hexdigest(),
        dev=hashlib.sha256(dev.tobytes()).hexdigest(),
        rules="Matched parameter count and compute, marker-shifted context arm, HYP at matched FP; "
        "missed marker falls back to full trace. Advance only on both source seeds.",
        parameters=sum(p.numel() for p in BeatResNet().parameters()),
        torch=torch.__version__,
    )
    freeze(args.cache / "protocol.json", stamp)
    epochs = np.union1d(train, dev) if args.stage == "select" else np.unique(np.concatenate(list(parts.values())))
    peaks = stored_beats(wave, epochs, args.cache, args.deadline)
    poor = df[NOISE].notna().any(axis=1).to_numpy()
    result = {"coverage": audit(wave, peaks, dev, rr, poor)}
    models = {}
    for mode in mode_pairs:
        path = args.cache / f"{mode}.pt"
        net = fit(path, mode, wave, peaks, train, y, scale, args.deadline, args.seed)
        z = prediction(net, wave, peaks, dev, mode, scale)[:, HYP]
        truth = y[dev, HYP].astype(bool)
        cut = threshold(truth[:, None], z[:, None])[0]
        quota = result["misaligned"]["fp_cap"] if mode == "aligned" else int((~truth & (z >= cut)).sum())
        result[mode] = dict(
            fp_cap=quota,
            tp=rank_matched(truth, z, quota, np.ones(len(dev), dtype=int)),
            positives=int(truth.sum()),
            checkpoint=digest(path),
        )
        models[mode] = net, z
        atomic(args.cache / "fit.json", json.dumps(result, indent=2, allow_nan=False).encode())
    if args.stage == "select":
        print(json.dumps(result), flush=True)
        return

    cal = parts[9]
    patient = df.patient_id.to_numpy()
    heads = {}
    for mode, (model, dev_z) in models.items():
        cal_z = prediction(model, wave, peaks, cal, mode, scale)[:, [HYP]]
        head = fit_head(cal_z, y[cal, HYP], patient[cal])
        cut = threshold(y[dev, HYP][:, None], predict(head, dev_z[:, None])[:, None])[0]
        heads[mode] = dict(head=head, cut=float(cut))
    freeze(args.cache / "decision.lock.json", dict(fit=result, heads=heads))
    sites = {}
    for site in (1, 2):
        ix = parts[site]
        yy = y[ix, HYP].astype(bool)
        scores = {
            mode: predict(heads[mode]["head"], prediction(model, wave, peaks, ix, mode, scale)[:, [HYP]])
            for mode, (model, _) in models.items()
        }
        observed = {}
        for mode, p in scores.items():
            selected = p >= heads[mode]["cut"]
            observed[mode] = dict(
                tp=int((yy & selected).sum()),
                fp=int((~yy & selected).sum()),
                fn=int((yy & ~selected).sum()),
                brier=float(((yy - p) ** 2).mean()),
            )
        sites[str(site)] = dict(
            coverage=audit(wave, peaks, ix, rr, poor),
            decisions=observed,
            matched=rank_comparison(
                yy, patient[ix], scores["misaligned"], scores["aligned"], observed["misaligned"]["fp"]
            ),
        )
    freeze(args.output, dict(sites=sites, panel="Exploratory reuse of PTB-XL site holdouts", source=result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("stage", choices=("select", "refit"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deadline", type=int, default=1797787404)
    parser.add_argument("--output", type=Path)
    opts = parser.parse_args()
    opts.cache.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    run(opts)
