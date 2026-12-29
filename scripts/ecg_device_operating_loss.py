"""Evaluate device-level operating point regularization on a frozen ECG encoder."""

import argparse
import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from disk_allowance import require_space
from ecg_device_projection import DEVICES, parts
from repeat_ecg_projection import Projection, operating_selection, predict, represent, save_weights
from torch.nn import functional as F
from unig_evaluate import counts
from voltage_reliability import HYP, LABELS, MI, NORM, atomic, digest, freeze, threshold

ARMS = ("frozen", "standard_projection", "pooled_operating", "device_operating")
REFERENCE = "https://proceedings.mlr.press/v80/agarwal18a.html"


def soft_operating_fit(x, base, labels, train, device, mode, deadline):
    seed = 42
    rng = np.random.default_rng(seed)
    negative_rng = np.random.default_rng(seed + 491)
    torch.manual_seed(seed)
    net = Projection(x.shape[1])
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.04)
    negatives = train[~labels[train, HYP].bool().numpy()]
    negative_pools = [negatives[device[negatives] == family] for family in np.unique(device[train])]
    if min(map(len, negative_pools)) < 25:
        raise ValueError("Insufficient negative training examples for one device")
    for _ in range(20):
        if time.time() >= deadline:
            raise TimeoutError("Current usage window ended")
        with torch.no_grad():
            reference = torch.quantile(base[negatives, HYP] + net.output(net(x[negatives]))[:, HYP], 0.9)
        for ix in np.array_split(rng.permutation(train), 16):
            fitted = base[ix] + net.output(net(x[ix]))
            loss = F.binary_cross_entropy_with_logits(fitted, labels[ix])
            per_device = []
            for pool in negative_pools:
                k = negative_rng.choice(pool, min(len(pool), 128), replace=False)
                raw = base[k, HYP] + net.output(net(x[k]))[:, HYP]
                per_device.append(torch.sigmoid((raw - reference) / 0.20).mean())
            fpr = torch.stack(per_device)
            error = (fpr.mean() - 0.10).square() if mode == "pooled_operating" else (fpr - 0.10).square().mean()
            loss = loss + 8.0 * error
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return net


def compare(y, predictions, cutoff, assessment, group):
    result = {}
    selections = {}
    for name, raw in zip(ARMS, predictions, strict=False):
        limits = threshold(y[cutoff], raw[cutoff])
        main = {}
        for k in (HYP, MI, NORM):
            actual = y[assessment, k].astype(bool)
            z = raw[assessment, k]
            selected = z >= limits[k]
            match = operating_selection(actual, z, (~actual).sum() // 10)
            main[LABELS[k]] = dict(
                fixed=counts(actual, selected), at_equal_specificity=counts(actual, match), cutoff=float(limits[k])
            )
            if k == HYP:
                selections[name] = selected
        result[name] = main
    _, g = np.unique(group[assessment], return_inverse=True)
    n = g.max() + 1
    rng = np.random.default_rng(61)
    truth = y[assessment, HYP].astype(bool)
    switches = np.stack([selections["device_operating"].astype(int) - selections[k] for k in ARMS[:-1]])
    drawn = np.empty((4000, len(ARMS) - 1, 2), float)
    for row in drawn:
        weights = np.bincount(rng.integers(n, size=n), minlength=n)[g]
        row[:, 0] = switches @ (weights * ~truth) / (weights * ~truth).sum()
        row[:, 1] = switches @ (weights * truth) / (weights * truth).sum()
    a = 0.025 / (len(DEVICES) * (len(ARMS) - 1) * 2)
    return dict(
        outcomes=result,
        primary_interval_order=("FPR difference", "sensitivity difference"),
        device_penalty_minus=dict(
            zip(ARMS[:-1], np.quantile(drawn, [a, 1 - a], axis=0).transpose(1, 2, 0).tolist(), strict=False)
        ),
    )


def run(args):
    require_space(args.work, 10_000_000)
    index, signals = (args.work / "ecg" / name for name in ("index.parquet", "signals.npy"))
    frame = pd.read_parquet(index)
    wave = np.load(signals, mmap_mode="r")
    previous = args.work / "plan-12w/ecg-device"
    y = frame[LABELS].to_numpy(dtype="f")
    source = frame.device.astype("string").str.strip().str.split().str[0].fillna("other").to_numpy()
    protocol = args.cache / "protocol.json"
    freeze(
        protocol,
        dict(
            index_sha256=digest(index),
            signals_sha256=digest(signals),
            source_fit=digest(previous / "protocol.json"),
            code=digest(Path(__file__)),
            reference=REFERENCE,
            arms=ARMS,
            families=DEVICES,
            hypothesis="An operating-point penalty on each training device can reduce false alarm drift at new devices relative to the same pooled penalty.",
            match="Reuse original held-device frozen encoders and ordinary projection. Identical patient partitions, shape, epochs, seed and calibration cut rules.",
            primary="Fixed source cutoff held-device FPR and HYP sensitivity. Source calibration for reporting on fold 7. 90%-specificity ranking secondary.",
            gate="Decrease absolute error from 10% FPR by at least 1 point on at least two devices vs standard projection and pooled penalty, without a >2 point loss in sensitivity.",
            scope="Exploratory regrouping only, no devices from sites 1/2 used.",
        ),
    )
    result = {}
    for family in DEVICES:
        if time.time() >= args.deadline:
            raise TimeoutError("Current usage window ended")
        dest = args.cache / family
        dest.mkdir(exist_ok=True)
        summary = dest / "result.json"
        if summary.exists():
            result[family] = json.loads(summary.read_text())
            continue
        prior = previous / family
        decision = json.loads((prior / "decision.json").read_text())
        design = parts(frame, family)
        indices = np.unique(np.concatenate(list(design.values())))
        use = {k: np.searchsorted(indices, ix) for k, ix in design.items()}
        tr, dv = use["train"], use["assessment"]
        for other in (dv, use["threshold"], use["calibration"]):
            if set(frame.patient_id.iloc[indices[tr]]) & set(frame.patient_id.iloc[indices[other]]):
                raise ValueError("Training patient crossed a held partition")
        checkpoint = prior / "encoder.pt"
        if digest(checkpoint) != decision["encoder_sha256"]:
            raise ValueError("Frozen encoder checksum mismatch")
        with np.load(prior / "scores.npz", allow_pickle=False) as saved:
            legacy = saved["z"][[0, 2]]
        features_file = dest / "features.npz"
        if features_file.exists():
            with np.load(features_file, allow_pickle=False) as data:
                hidden, raw = data["feature"], data["baseline"]
        else:
            hidden, raw = represent(checkpoint, decision["encoder_scale"], wave, indices)
            buffer = io.BytesIO()
            np.savez_compressed(buffer, feature=hidden, baseline=raw)
            atomic(features_file, buffer.getvalue())
        np.testing.assert_allclose(raw, legacy[0], atol=0.0003, rtol=0.0002)
        mean, scale = hidden[tr].mean(0), hidden[tr].std(0).clip(1e-4)
        x = torch.from_numpy((hidden - mean) / scale)
        base, labels = torch.from_numpy(raw), torch.from_numpy(y[indices])
        packed = [legacy[0], legacy[1]]
        for name in ARMS[2:]:
            scorefile = dest / f"{name}.npy"
            if scorefile.exists():
                z = np.load(scorefile, allow_pickle=False)
            else:
                net = soft_operating_fit(x, base, labels, tr, source[indices], name, args.deadline)
                save_weights(dest / f"{name}.pt", net, mean, scale)
                z = predict(net, x, base)
                buffer = io.BytesIO()
                np.save(buffer, z)
                atomic(scorefile, buffer.getvalue())
            packed.append(z)
        result[family] = compare(
            y[indices], np.stack(packed), use["threshold"], dv, frame.patient_id.to_numpy()[indices]
        )
        freeze(summary, result[family])
        print(family, {k: v["HYP"]["fixed"] for k, v in result[family]["outcomes"].items()}, flush=True)
    freeze(args.output, dict(protocol_sha256=digest(protocol), results=result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "cache", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--deadline", type=int, required=True)
    torch.set_num_threads(1)
    run(parser.parse_args())
