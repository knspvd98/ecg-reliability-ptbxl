"""Distinguish ventricular and atrial ECG findings within the HYP superclass."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from gain_reliability import batches, rank_matched
from hyp_hard_negatives import restore
from torch import nn
from unig_auxiliary import AuxiliaryResNet, scores, waveform_scale
from voltage_reliability import HYP, LABELS, atomic, digest, freeze, inputs, site_split, threshold

from ecg_reliability.data.labels import build_diagnostic_superclass_map, parse_scp_codes

GROUPS = {"left_ventricular": ("LVH", "SEHYP"), "right_ventricular": ("RVH",), "atrial": ("LAO/LAE", "RAO/RAE")}


def outcomes(df, table):
    if digest(table) != "ad05b0b1fcae83bb1230755ad9cfc7c96f303feddc08a4a9ad5bdc9ca63bac8f":
        raise ValueError("Official PTB-XL 1.0.3 statements checksum differs")
    mapping = build_diagnostic_superclass_map(pd.read_csv(table, index_col=0))
    if {key for key, value in mapping.items() if value == "HYP"} != {
        key for members in GROUPS.values() for key in members
    }:
        raise ValueError("Unexpected HYP class composition")
    obs = [parse_scp_codes(row) for row in df.scp_codes]
    sub = np.array([[any(key in row for key in members) for members in GROUPS.values()] for row in obs])
    np.testing.assert_array_equal(sub.any(1), df.HYP.to_numpy(dtype=bool))
    return sub.astype("f")


def fit(wave, y, sub, indices, scale, seed, path, deadline):
    if path.exists():
        return restore(path)
    torch.manual_seed(seed)
    with torch.random.fork_rng(devices=[]):
        model = AuxiliaryResNet()
    model.to("mps")
    order = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    weights = len(indices) / y[indices].sum(0) - 1
    class_bce = nn.BCEWithLogitsLoss(pos_weight=torch.as_tensor(weights, device="mps"))
    subtype_weight = np.sqrt(len(indices) / sub[indices].sum(0) - 1)
    subtype_bce = nn.BCEWithLogitsLoss(pos_weight=torch.as_tensor(subtype_weight, device="mps"))
    for epoch in range(4):
        for ix in batches(order.permutation(indices)):
            if time.time() >= deadline:
                raise TimeoutError("Campaign ECG subtype cutoff")
            x = inputs(wave[ix].astype("f") * 0.001, scale).to("mps")
            z, details = model(x, measurements=True)
            class_loss = class_bce(z, torch.as_tensor(y[ix], device="mps"))
            subtype_loss = subtype_bce(details[:, : len(GROUPS)], torch.as_tensor(sub[ix], device="mps"))
            loss = class_loss + 0.25 * subtype_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
        print("subtypes", seed, epoch + 1, flush=True)
    tmp = path.with_suffix(".partial")
    torch.save(model.state_dict(), tmp)
    tmp.replace(path)
    atomic(path.with_suffix(".sha256"), digest(path).encode())
    return model


def run(args):
    signal_path = args.work / "ecg/signals.npy"
    index_path = args.work / "ecg/index.parquet"
    df = pd.read_parquet(index_path)
    wave = np.load(signal_path, mmap_mode="r")
    source = site_split(df)["train"]
    fold = df.strat_fold.to_numpy()
    train, val = source[fold[source] < 6], source[fold[source] == 6]
    if set(df.patient_id.iloc[train]) & set(df.patient_id.iloc[val]):
        raise ValueError("Subtype model shares patients across development")
    sub = outcomes(df, args.statements)
    scale = waveform_scale(wave, train)
    y = df[LABELS].to_numpy(dtype="f")
    control = args.control / "control.pt"
    spec = json.loads((args.control / "protocol.json").read_text())
    train_sha = hashlib.sha256(train.tobytes()).hexdigest()
    if spec["seed"] != args.seed or spec["scale"] != scale or spec["partitions"]["fit"] != train_sha:
        raise ValueError("Historical waveform control differs")
    freeze(
        args.cache / "protocol.json",
        dict(
            code=digest(Path(__file__)),
            trace=digest(signal_path),
            index=digest(index_path),
            input_labels=digest(args.statements),
            control=digest(control),
            groups=GROUPS,
            train=train_sha,
            dev=hashlib.sha256(val.tobytes()).hexdigest(),
            train_positives=sub[train].sum(0).astype(int).tolist(),
            seed=args.seed,
            scoring="Primary supervised HYP head only. Advance on positive matched FP differences across seeds.",
        ),
    )
    path = args.cache / "subtype.pt"
    models = {"control": restore(control), "subtype": fit(wave, y, sub, train, scale, args.seed, path, args.deadline)}
    z = {name: scores(model, wave, val, scale).astype(float)[:, HYP] for name, model in models.items()}
    label = y[val, HYP].astype(bool)
    cut = threshold(label[:, None], z["control"][:, None])[0]
    quota = int((~label & (z["control"] >= cut)).sum())
    result = {}
    for name, p in z.items():
        order = np.argsort(-p, kind="stable")
        selected = order[(~label[order]).cumsum() <= quota]
        result[name] = dict(
            total=rank_matched(label, p, quota, np.ones(len(label), int)),
            groups=dict(zip(GROUPS, sub[val[selected]].sum(0).astype(int).tolist(), strict=False)),
        )
    freeze(
        args.output,
        dict(
            development=result,
            fp_cap=quota,
            positives=int(label.sum()),
            n=len(label),
            source_groups=dict(zip(GROUPS, sub[val].sum(0).astype(int).tolist(), strict=False)),
            control=digest(control),
            candidate=digest(path),
            protocol=digest(args.cache / "protocol.json"),
        ),
    )
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "statements", "control", "cache", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deadline", type=int, default=1797787404)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    run(args)
