"""Fit matched common-scale ResNets with and without Uni-G supervision."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from gain_reliability import batches, rank_matched
from torch import nn
from voltage_reliability import HYP, LABELS, ResNet1D, atomic, digest, freeze, inputs, site_split, threshold

LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
COLUMNS = [f"{wave}_Amp_{lead}" for wave in ("R", "S") for lead in LEADS] + ["QRS_Dur_Global"]
LOSS_WEIGHT = 0.25


def targets(path, ecg_ids, train):
    data = pd.read_csv(path, usecols=["ecg_id", *COLUMNS]).set_index("ecg_id", verify_integrity=True)
    raw = data.reindex(ecg_ids)[COLUMNS].to_numpy(dtype="f")
    valid = np.isfinite(raw)
    # Zero is a valid absent deflection. Mask invalid signs, bounds and durations.
    valid[:, :12] &= (raw[:, :12] >= 0) & (raw[:, :12] < 20)
    valid[:, 12:24] &= (raw[:, 12:24] <= 0) & (raw[:, 12:24] > -20)
    valid[:, 24] &= (raw[:, 24] > 0) & (raw[:, 24] < 400)
    masked = np.where(valid, raw, np.nan)
    center = np.nanmean(masked[train], axis=0)
    scale = np.nanstd(masked[train], axis=0)
    if not (np.isfinite(center) & (scale > 0)).all():
        raise ValueError("Auxiliary target lacks source variation")
    return np.nan_to_num((masked - center) / scale), valid, center, scale


class AuxiliaryResNet(ResNet1D):
    def __init__(self):
        super().__init__(hidden_dim=32, in_channels=12)
        self.measure = nn.Linear(self.head[-1].in_features, len(COLUMNS))

    def forward(self, x, measurements=False):
        hidden = self.head[1](self.head[0](self.layers(self.stem(x))))
        diagnosis = self.head[-1](self.head[2](hidden))
        return (diagnosis, self.measure(hidden)) if measurements else diagnosis


def waveform_scale(wave, train):
    total = sum(np.var(wave[ix].astype("f") * 0.001, axis=2).sum(dtype=float) for ix in np.array_split(train, 100))
    return float(np.sqrt(total / (len(train) * 12)))


def fit(wave, labels, aux, valid, train, scale, seed, mode, path, deadline):
    torch.manual_seed(seed)
    # Drawing auxiliary weights must not change the diagnosis dropout stream.
    with torch.random.fork_rng(devices=[]):
        net = AuxiliaryResNet()
    net.to("mps")
    fingerprint = path.with_suffix(".sha256")
    if path.exists():
        if digest(path) != fingerprint.read_text():
            raise ValueError(f"Checkpoint hash mismatch for {path}")
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return net

    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    weights = len(train) / labels[train].sum(0) - 1
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weights, device="mps"))
    order = np.random.default_rng(seed)
    started = time.monotonic()
    for epoch in range(4):
        for ix in batches(order.permutation(train)):
            if time.time() >= deadline:
                raise TimeoutError("Campaign training cutoff")
            x = inputs(wave[ix].astype("f") * 0.001, scale).to("mps")
            diagnosis, measurements = net(x, measurements=True)
            loss = criterion(diagnosis, torch.as_tensor(labels[ix], device="mps"))
            if mode != "control":
                subset = {"joint": slice(None), "amplitude": slice(24), "duration": slice(24, 25)}[mode]
                expected = torch.as_tensor(aux[ix, subset], device="mps")
                mask = torch.as_tensor(valid[ix, subset], device="mps")
                error = nn.functional.smooth_l1_loss(measurements[:, subset], expected, reduction="none")
                loss = loss + LOSS_WEIGHT * (error * mask).sum() / mask.sum().clamp_min(1)
            opt.zero_grad()
            loss.backward()
            opt.step()
        torch.mps.synchronize()
        print(mode, seed, epoch + 1, round(time.monotonic() - started, 1), flush=True)
    tmp = path.with_suffix(".partial")
    torch.save(net.state_dict(), tmp)
    tmp.replace(path)
    atomic(fingerprint, digest(path).encode())
    return net


@torch.inference_mode()
def scores(net, wave, indices, scale):
    net.eval()
    return np.concatenate(
        [net(inputs(wave[ix].astype("f") * 0.001, scale).to("mps")).cpu().numpy() for ix in batches(indices)]
    )


def run(args):
    wave_path = args.work / "ecg/signals.npy"
    index_path = args.work / "ecg/index.parquet"
    table = args.work / "reliability-v2/inputs/unig.csv"
    df = pd.read_parquet(index_path)
    wave = np.load(wave_path, mmap_mode="r")
    if len(wave) != len(df) or not df.ecg_id.is_unique or df.patient_id.isna().any():
        raise ValueError("Invalid signal index")
    parts = site_split(df)
    source = parts["train"]
    fold = df.strat_fold.to_numpy()[source]
    val = source[fold == 6]
    train = source[fold < 6] if args.stage == "select" else source
    if args.stage == "select" and set(df.patient_id.iloc[train]) & set(df.patient_id.iloc[val]):
        raise ValueError("Selection cohort shares training patients")
    scale = waveform_scale(wave, train)
    aux, valid, center, spread = targets(table, df.ecg_id, train)
    y = df[LABELS].to_numpy(dtype="f")
    dest = args.cache / f"{args.stage}-{args.seed}"
    dest.mkdir(parents=True, exist_ok=True)
    freeze(
        dest / "protocol.json",
        dict(
            files={str(p): digest(p) for p in (wave_path, index_path, table, Path(__file__))},
            partitions={
                str(k): hashlib.sha256(ix.tobytes()).hexdigest()
                for k, ix in {**parts, "fit": train, "selection": val}.items()
            },
            seed=args.seed,
            epochs=4,
            lr=0.002,
            loss_weight=LOSS_WEIGHT,
            modes=args.modes,
            deadline=args.deadline,
            scale=scale,
            columns=COLUMNS,
            mean=center.tolist(),
            std=spread.tolist(),
            fit_n=len(train),
            valid_train=valid[train].sum(0).tolist(),
            torch=torch.__version__,
            replay=[
                "unig_auxiliary.py",
                str(args.work),
                str(args.cache),
                args.stage,
                "--seed",
                str(args.seed),
                "--deadline",
                str(args.deadline),
                "--modes",
                *args.modes,
            ],
        ),
    )
    output = {}
    for mode in args.modes:
        path = dest / f"{mode}.pt"
        net = fit(wave, y, aux, valid, train, scale, args.seed, mode, path, args.deadline)
        output[mode] = {"checkpoint": digest(path)}
        if args.stage == "select":
            raw = scores(net, wave, val, scale).astype(float)
            truth = y[val, HYP].astype(bool)
            cut = threshold(y[val], raw)[HYP]
            quota = int((~truth & (raw[:, HYP] >= cut)).sum())
            matched = output["control"]["false_positives"] if mode != "control" else quota
            tp = rank_matched(truth, raw[:, HYP], matched, np.ones(len(val), dtype=int))
            output[mode].update(
                n=len(val),
                positives=int(truth.sum()),
                false_positives=quota,
                matched_false_positives=matched,
                matched_tp=tp,
            )
        atomic(dest / "fit.json", json.dumps(output, indent=2, allow_nan=False).encode())
        print(mode, output[mode], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("stage", choices=["select", "refit"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deadline", type=int, default=1797787405)
    parser.add_argument(
        "--modes", nargs="+", choices=["control", "joint", "amplitude", "duration"], default=["control", "joint"]
    )
    args = parser.parse_args()
    if args.modes[0] != "control" or len(set(args.modes)) != len(args.modes):
        parser.error("Use distinct modes with control first")
    run(args)
