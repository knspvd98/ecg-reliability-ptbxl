"""Weight source-only out-of-fold HYP negatives near the 90%-specificity cutoff."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from gain_reliability import batches, rank_matched
from scipy.stats import rankdata
from sklearn.model_selection import GroupKFold
from torch import nn
from unig_auxiliary import AuxiliaryResNet, scores, waveform_scale
from unig_auxiliary import fit as fit_control
from voltage_reliability import HYP, LABELS, atomic, digest, freeze, inputs, site_split, threshold


def restore(path):
    if digest(path) != path.with_suffix(".sha256").read_text():
        raise ValueError("Weighting model checkpoint fingerprint mismatch")
    model = AuxiliaryResNet()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to("mps")


def mining(wave, y, train, group, cache, seed, deadline):
    rank = np.full(len(wave), np.nan)
    details = []
    for n, (fit_ix, test_ix) in enumerate(GroupKFold(2).split(train, y[train, HYP], group[train])):
        fit_indices, test_indices = train[fit_ix], train[test_ix]
        if set(group[fit_indices]) & set(group[test_indices]):
            raise ValueError("Hard-negative mining reused patient outcomes")
        path = cache / f"mining-{n}.pt"
        scale = waveform_scale(wave, fit_indices)
        model = fit_control(wave, y, None, None, fit_indices, scale, seed, "control", path, deadline)
        z = scores(model, wave, test_indices, scale)[:, HYP]
        neg = y[test_indices, HYP] == 0
        rank[test_indices[neg]] = (rankdata(z[neg], method="average") - 0.5) / neg.sum()
        details.append(dict(heldout_n=len(test_indices), heldout_neg=int(neg.sum()), checkpoint=digest(path)))
    negative = train[y[train, HYP] == 0]
    if not np.isfinite(rank[negative]).all():
        raise ValueError("Incomplete out-of-fold negative mining")
    # Emphasize the neighborhood of the target operating point and cap outlier influence.
    boost = 1 + 2.0 * np.maximum(0, 1 - np.abs(rank[negative] - 0.9) / 0.1)
    weights = np.ones(len(wave), dtype="f")
    weights[negative] = boost / boost.mean()
    freeze(
        cache / "mining.json",
        dict(
            folds=details,
            negatives=len(negative),
            upweighted=int((weights[negative] > 1).sum()),
            max_weight=float(weights.max()),
            sha=hashlib.sha256(weights.tobytes()).hexdigest(),
        ),
    )
    return weights


def fit(wave, y, train, weight, scale, path, seed, deadline):
    if path.exists():
        return restore(path)
    torch.manual_seed(seed)
    with torch.random.fork_rng(devices=[]):
        model = AuxiliaryResNet().to("mps")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.as_tensor(len(train) / y[train].sum(0) - 1, device="mps"), reduction="none"
    )
    order = np.random.default_rng(seed)
    for epoch in range(4):
        for ix in batches(order.permutation(train)):
            if time.time() >= deadline:
                raise TimeoutError("Campaign training cutoff")
            z = model(inputs(wave[ix].astype("f") * 0.001, scale).to("mps"))
            error = criterion(z, torch.as_tensor(y[ix], device="mps"))
            correction = (weight[ix] - 1).astype("f")
            weighted_hyp = error[:, HYP] * torch.as_tensor(correction, device="mps")
            loss = error.mean() + weighted_hyp.sum() / error.numel()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print("hard negatives", seed, epoch + 1, flush=True)
    tmp = path.with_suffix(".partial")
    torch.save(model.state_dict(), tmp)
    tmp.replace(path)
    atomic(path.with_suffix(".sha256"), digest(path).encode())
    return model


def run(args):
    wave_path = args.work / "ecg/signals.npy"
    index = args.work / "ecg/index.parquet"
    df = pd.read_parquet(index)
    wave = np.load(wave_path, mmap_mode="r")
    source = site_split(df)["train"]
    fold = df.strat_fold.to_numpy()
    dev = source[fold[source] == 6]
    train = source[fold[source] < 6]
    group = df.patient_id.to_numpy()
    if set(group[train]) & set(group[dev]):
        raise ValueError("Hard-negative selection uses training patients")
    y = df[LABELS].to_numpy(dtype="f")
    scale = waveform_scale(wave, train)
    control_file = args.control / "control.pt"
    control_prot = json.loads((args.control / "protocol.json").read_text())
    train_sha = hashlib.sha256(train.tobytes()).hexdigest()
    if (
        control_prot["partitions"]["fit"] != train_sha
        or control_prot["scale"] != scale
        or control_prot["seed"] != args.seed
        or control_prot["torch"] != torch.__version__
    ):
        raise ValueError("Reused waveform-only control is not matched")
    freeze(
        args.cache / "protocol.json",
        dict(
            code=digest(Path(__file__)),
            control=digest(control_file),
            index=digest(index),
            signals=digest(wave_path),
            fit=train_sha,
            development=hashlib.sha256(dev.tobytes()).hexdigest(),
            loss="Multiply only negative HYP loss by a triangular weight around negative rank .9. "
            "Keep mean negative weight at one, all other labels unchanged.",
            epoch=4,
            seed=args.seed,
            scale=scale,
            decision="Advance only if source grouped HYP detections exceed the uniform control.",
        ),
    )
    weights = mining(wave, y, train, group, args.cache, args.seed, args.deadline)
    candidate_file = args.cache / "weighted.pt"
    models = {
        "uniform": restore(control_file),
        "weighted": fit(wave, y, train, weights, scale, candidate_file, args.seed, args.deadline),
    }
    z = {name: scores(model, wave, dev, scale).astype(float)[:, HYP] for name, model in models.items()}
    truth = y[dev, HYP].astype(bool)
    cut = threshold(truth[:, None], z["uniform"][:, None])[0]
    fp = int((~truth & (z["uniform"] >= cut)).sum())
    result = {name: rank_matched(truth, v, fp, np.ones(len(dev), int)) for name, v in z.items()}
    freeze(
        args.output,
        dict(
            n=len(dev),
            positives=int(truth.sum()),
            fp_cap=fp,
            detected=result,
            weighted_sha=digest(candidate_file),
            uniform_sha=digest(control_file),
            protocol_sha=digest(args.cache / "protocol.json"),
            advances=result["weighted"] > result["uniform"],
        ),
    )
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "control", "cache", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deadline", type=int, default=1797787404)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    run(args)
