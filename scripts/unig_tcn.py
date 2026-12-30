"""Replicate the ECG measurement-supervision comparison with a TCN backbone."""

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
from unig_auxiliary import COLUMNS, LOSS_WEIGHT, scores, targets, waveform_scale
from voltage_reliability import HYP, LABELS, TCN, atomic, digest, freeze, inputs, site_split, threshold


class AuxiliaryTCN(TCN):
    def __init__(self):
        super().__init__(hidden_dim=32)
        self.measure = nn.Linear(self.head[-1].in_features, len(COLUMNS))

    def forward(self, x, measurements=False):
        hidden = self.network(x).mean(dim=-1)
        diagnosis = self.head[-1](hidden)
        return (diagnosis, self.measure(hidden)) if measurements else diagnosis


def fit(wave, y, train, target, valid, scale, path, deadline, auxiliary):
    torch.manual_seed(42)
    model = AuxiliaryTCN().to("mps")
    lock = path.with_suffix(".sha256")
    if path.exists():
        if digest(path) != lock.read_text():
            raise ValueError("TCN checkpoint hash mismatch")
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return model
    order = np.random.default_rng(42)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.as_tensor(len(train) / y[train].sum(0) - 1, device="mps"))
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    for epoch in range(4):
        for ids in batches(order.permutation(train)):
            if time.time() >= deadline:
                raise TimeoutError("Campaign training cutoff")
            x = inputs(wave[ids].astype("f") * 0.001, scale).to("mps")
            z, measure = model(x, True)
            loss = criterion(z, torch.as_tensor(y[ids], device="mps"))
            if auxiliary:
                a = torch.as_tensor(target[ids], device="mps")
                mask = torch.as_tensor(valid[ids], device="mps")
                error = nn.functional.smooth_l1_loss(measure, a, reduction="none")
                loss = loss + LOSS_WEIGHT * (error * mask).sum() / mask.sum().clamp_min(1)
            opt.zero_grad()
            loss.backward()
            opt.step()
        print("joint" if auxiliary else "control", epoch + 1, flush=True)
    temp = path.with_suffix(".partial")
    torch.save(model.state_dict(), temp)
    temp.replace(path)
    atomic(lock, digest(path).encode())
    return model


def run(args):
    paths = [args.work / name for name in ("ecg/index.parquet", "ecg/signals.npy", "reliability-v2/inputs/unig.csv")]
    df = pd.read_parquet(paths[0])
    wave = np.load(paths[1], mmap_mode="r")
    parts = site_split(df)
    source = parts["train"]
    folds = df.strat_fold.to_numpy()
    dev = source[folds[source] == 6]
    train = source[folds[source] < 6]
    if set(df.patient_id.iloc[train]) & set(df.patient_id.iloc[dev]):
        raise ValueError("TCN source fold shares patients")
    scale = waveform_scale(wave, train)
    a, valid, _, _ = targets(paths[2], df.ecg_id, train)
    y = df[LABELS].to_numpy(dtype="f")
    freeze(
        args.cache / "protocol.json",
        dict(
            base=digest(Path(__file__)),
            inputs={str(p): digest(p) for p in paths},
            torch=torch.__version__,
            train=hashlib.sha256(train.tobytes()).hexdigest(),
            development=hashlib.sha256(dev.tobytes()).hexdigest(),
            scale=scale,
            epochs=4,
            losses=[1.0, LOSS_WEIGHT],
            rule="Replication if joint increases fold-6 HYP detections at matched FP.",
        ),
    )
    result = {}
    quota = None
    for name in ("control", "joint"):
        path = args.cache / f"{name}.pt"
        model = fit(wave, y, train, a, valid, scale, path, args.deadline, name == "joint")
        z = scores(model, wave, dev, scale).astype(float)
        truth = y[dev, HYP].astype(bool)
        if quota is None:
            quota = int((~truth & (z[:, HYP] >= threshold(y[dev], z)[HYP])).sum())
        result[name] = dict(
            n=len(dev),
            positives=int(truth.sum()),
            fp_cap=quota,
            tp=rank_matched(truth, z[:, HYP], quota, np.ones(len(dev), int)),
            checkpoint=digest(path),
        )
        atomic(args.cache / "fit.json", json.dumps(result, indent=2).encode())
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--deadline", type=int, default=1797787404)
    opts = parser.parse_args()
    opts.cache.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    run(opts)
