"""Compare device-matched low-FPR ranking loss with matched supervision controls."""

import argparse
import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from disk_allowance import require_space
from repeat_ecg_projection import Projection, operating_selection, predict, save_weights
from scipy.special import expit
from torch.nn import functional as F
from unig_source_crossfit import FOLD_BANDS
from voltage_reliability import HYP, LABELS, MI, NORM, atomic, digest, freeze, site_split

ARMS = ("original", "plain", "group_uniform", "global_tail", "group_tail")
REFERENCE = "https://proceedings.mlr.press/v28/narasimhan13.html"


def pools(train, y, device, risk, mode):
    groups = np.ones(len(y), int) if mode == "global_tail" else device
    pair_groups = []
    for group in np.unique(groups[train]):
        ix = train[groups[train] == group]
        pos, neg = ix[y[ix]], ix[~y[ix]]
        if len(pos) < 5 or len(neg) < 25:
            continue
        if mode.endswith("tail"):
            count = int(np.ceil(len(neg) * 0.15))
            neg = neg[np.argsort(-risk[neg], kind="stable")[:count]]
        pair_groups.append((pos, neg))
    if not pair_groups:
        raise ValueError("No valid training groups for pair ranking")
    return pair_groups


def fit(x, base, label, train, groups, patient, seed, mode, deadline):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pair_rng = np.random.default_rng(seed + 171)
    net = Projection(x.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.04)
    y = label[:, HYP].bool().numpy()
    pair_groups = pools(train, y, groups, base[:, HYP].numpy(), mode) if mode != "plain" else ()
    for _ in range(20):
        if time.time() >= deadline:
            raise TimeoutError("Current usage window ended")
        for ix in np.array_split(rng.permutation(train), 16):
            z = base[ix] + net.output(net(x[ix]))
            loss = F.binary_cross_entropy_with_logits(z, label[ix])
            if pairs := pair_groups:
                terms = []
                for pos, neg in pairs:
                    positives, negatives = pair_rng.choice(pos, 32), pair_rng.choice(neg, 32)
                    keep = patient[positives] != patient[negatives]
                    a, b = positives[keep], negatives[keep]
                    if len(a):
                        pa = base[a, HYP] + net.output(net(x[a]))[:, HYP]
                        pb = base[b, HYP] + net.output(net(x[b]))[:, HYP]
                        terms.append(F.softplus((pb - pa) / 1.5).mean())
                if not terms:
                    raise ValueError("No different-patient ranking pairs")
                loss = loss + 0.20 * torch.stack(terms).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net, [tuple(map(len, source)) for source in pair_groups]


def summarize(y, z, device):
    out = {}
    for i, arm in enumerate(ARMS):
        values = {}
        for j in (HYP, MI, NORM):
            label = y[:, j]
            limit = (~label).sum() // 10
            rank = operating_selection(label, z[i, :, j], limit)
            result = dict(
                tp=int((rank & label).sum()),
                fp=int((rank & ~label).sum()),
                fn=int((~rank & label).sum()),
                positives=int(label.sum()),
                brier=float(np.mean((expit(z[i, :, j]) - label) ** 2)),
            )
            if j == HYP:
                result["within_family"] = {}
                for family in np.unique(device):
                    use = device == family
                    eligible = label[use]
                    local = operating_selection(eligible, z[i, use, j], (~eligible).sum() // 10)
                    result["within_family"][str(family)] = dict(
                        n=int(use.sum()),
                        tp=int((local & eligible).sum()),
                        fp=int((local & ~eligible).sum()),
                        positives=int(eligible.sum()),
                    )
            values[LABELS[j]] = result
        out[arm] = values
    return out


def intervals(blocks):
    totals = np.zeros((4000, len(ARMS) - 1), dtype=int)
    rng = np.random.default_rng(69)
    for y, patient, z in blocks:
        truth = y[:, HYP]
        order = np.argsort(-z[:, :, HYP], axis=1, kind="stable")
        _, groups = np.unique(patient, return_inverse=True)
        n = int(groups.max()) + 1
        for drawn in totals:
            copies = np.bincount(rng.integers(n, size=n), minlength=n)[groups]
            mult, labels = copies[order], truth[order]
            cumulative = np.cumsum(mult * ~labels, axis=1)
            tp = (mult * labels * (cumulative <= (copies * ~truth).sum() // 10)).sum(1)
            drawn[:] += tp[-1] - tp[:-1]
    tail = 0.025 / (len(ARMS) - 1)
    return dict(zip(ARMS[:-1], np.quantile(totals, [tail, 1 - tail], axis=0).T.tolist(), strict=False))


def run(args):
    require_space(args.work, 2_000_000)
    index = args.work / "ecg/index.parquet"
    frame = pd.read_parquet(index)
    source = frame.iloc[site_split(frame)["train"]]
    patients = source.patient_id.to_numpy()
    device = source.device.astype("string").str.strip().str.split().str[0].fillna("other").to_numpy()
    labels = source[LABELS].to_numpy(dtype="f")
    cache = args.work / "plan-12w/ecg"
    shards = [cache / "-".join(map(str, b)) / "features.npz" for b in FOLD_BANDS]
    protocol = args.cache / "protocol.json"
    freeze(
        protocol,
        dict(
            input_sha256=digest(index),
            encoder_provenance=digest(cache / "protocol.json"),
            features={file.parent.name: digest(file) for file in shards},
            reference=REFERENCE,
            code=digest(Path(__file__)),
            modes=ARMS,
            seed=42,
            hypothesis="Ranking HYP positives above the top 15% negative scores within each acquisition device should improve fixed-specificity transfer.",
            controls="Ordinary projection, pooled hard-tail ranking, device-matched uniform pairs and unchanged encoder.",
            test="Patient-disjoint source-only bands. Pairwise term .20, supervised five-label BCE shared. No changes to voltage processing.",
            primary="HYP true positives at 90% specificity, same quotas within each source fold band.",
            gate="2 percentage points pooled gain against plain and both ranking controls, positive direction in each band, simultaneous lower bounds above zero and no >2 point decrease in NORM or MI.",
        ),
    )
    out, blocks = {}, []
    for band, f in zip(FOLD_BANDS, shards, strict=False):
        if time.time() >= args.deadline:
            raise TimeoutError("Current usage window ended")
        key = f.parent.name
        dest = args.cache / key
        dest.mkdir(exist_ok=True)
        mask = np.isin(source.strat_fold, band)
        train, val = np.flatnonzero(~mask), np.flatnonzero(mask)
        if set(patients[train]) & set(patients[val]):
            raise ValueError("Source train and assessment patients overlap")
        with np.load(f, allow_pickle=False) as data:
            raw = data["baseline"]
            features = data["features"]
        center = features[train].mean(0)
        spread = np.maximum(features[train].std(0), 1e-4)
        standardized = torch.from_numpy((features - center) / spread)
        original = torch.from_numpy(raw)
        outcomes = [raw[val]]
        for mode in ARMS[1:]:
            scores_path = dest / f"{mode}.npy"
            saved = dest / f"{mode}.pt"
            if scores_path.exists():
                scores = np.load(scores_path)
            else:
                model, pairs = fit(
                    standardized, original, torch.from_numpy(labels), train, device, patients, 42, mode, args.deadline
                )
                scores = predict(model, standardized[val], original[val])
                save_weights(saved, model, center, spread)
                freeze(saved.with_suffix(".json"), dict(weights_sha256=digest(saved), pair_pool_sizes=pairs))
                sink = io.BytesIO()
                np.save(sink, scores)
                atomic(scores_path, sink.getvalue())
            outcomes.append(scores)
        y = labels[val].astype(bool)
        z = np.stack(outcomes)
        out[key] = summarize(y, z, device[val])
        freeze(dest / "assessment.json", out[key])
        print(key, {k: v["HYP"]["tp"] for k, v in out[key].items()}, flush=True)
        blocks.append((y, patients[val], z))
    total = {arm: sum(v[arm]["HYP"]["tp"] for v in out.values()) for arm in ARMS}
    freeze(
        args.output,
        dict(protocol_sha256=digest(protocol), bands=out, pooled_tp=total, group_tail_minus=intervals(blocks)),
    )
    print(total, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "cache", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--deadline", type=int, required=True)
    torch.set_num_threads(1)
    run(parser.parse_args())
