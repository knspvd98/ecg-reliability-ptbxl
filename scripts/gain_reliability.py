"""Source-locked gain intervention for the site-excluded common-scale ResNet."""

import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from voltage_reliability import (
    HYP,
    LABELS,
    MI,
    NORM,
    ResNet1D,
    amplitude,
    apply_calibrator,
    apply_norm_consistency_rule,
    atomic,
    digest,
    fit_head,
    freeze,
    inputs,
    paired_decisions,
    predict,
    site_split,
    threshold,
)


def batches(indices):
    return np.array_split(indices, int(np.ceil(len(indices) / 64)))


def network(seed, contract=None, checkpoint=None):
    torch.manual_seed(seed)
    net = ResNet1D(hidden_dim=32, in_channels=12)
    if contract is not None:
        initial = hashlib.sha256(b"".join(t.numpy().tobytes() for t in net.state_dict().values())).hexdigest()
        if initial != contract["initial"] or torch.__version__ != contract["torch"]:
            raise ValueError("Baseline initialization or Torch version differs")
    if checkpoint is not None:
        if contract is not None and digest(checkpoint) != checkpoint.with_suffix(".sha256").read_text():
            raise ValueError("Baseline checkpoint mismatch")
        net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return net.to("mps")


def fit(net, mode, seed, train, y, wave, scale, weights):
    order = np.random.default_rng(seed)
    perturb = np.random.default_rng(seed + 10000)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weights, device="mps"))
    for epoch in range(4):
        sequence = order.permutation(train)
        gains = np.ones(len(train), dtype="f")
        if mode == "mixed":
            changed = perturb.choice(len(train), size=len(train) // 2, replace=False)
            gains[changed] = perturb.uniform(0.8, 1.2, len(changed))
        start = 0
        for ix in batches(sequence):
            x = inputs(wave[ix].astype("f") * 0.001, scale).to("mps")
            if mode == "mixed":
                x = x * torch.tensor(gains[start : start + len(ix)], device="mps")[:, None, None]
            start += len(ix)
            logits = net(x)
            loss = criterion(logits, torch.tensor(y[ix], device="mps"))
            if mode == "consistency":
                gain = torch.tensor(perturb.uniform(0.9, 1.1, len(ix)).astype("f"), device="mps")
                # The perturbed pass must not update batch-normalization statistics.
                net.eval()
                shifted = net(x * gain[:, None, None])[:, HYP]
                net.train()
                loss = loss + 0.25 * torch.nn.functional.mse_loss(shifted, logits[:, HYP].detach())
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(mode, seed, epoch + 1, flush=True)
    return net


@torch.inference_mode()
def logits(net, wave, ix, scale, gain=1.0):
    net.eval()
    return np.concatenate(
        [net(inputs(wave[b].astype("f") * 0.001, scale).to("mps") * gain).cpu().numpy() for b in batches(ix)]
    )


def rank_matched(y, scores, fp, mult):
    order = np.argsort(-scores, kind="stable")
    negatives = np.cumsum(mult[order] * ~y[order])
    return int((mult[order] * y[order] * (negatives <= fp)).sum())


def rank_comparison(y, patient, a, b, fp, draws=4000):
    _, group = np.unique(patient, return_inverse=True)
    n = group.max() + 1
    rng = np.random.default_rng(2026)
    order = [np.argsort(-s, kind="stable") for s in (a, b)]

    def total(mult, ix):
        return int((mult[ix] * y[ix] * (np.cumsum(mult[ix] * ~y[ix]) <= fp)).sum())

    boot = []
    for _ in range(draws):
        mult = np.bincount(rng.integers(n, size=n), minlength=n)[group]
        boot.append(total(mult, order[1]) - total(mult, order[0]))
    return dict(
        false_positive_quota=fp,
        baseline_tp=rank_matched(y, a, fp, np.ones(len(y), int)),
        candidate_tp=rank_matched(y, b, fp, np.ones(len(y), int)),
        tp_delta_ci=np.quantile(boot, [0.025, 0.975]).tolist(),
    )


def run(work, out, stage):
    original = work / "reliability-v2/ecg"
    base_path = original / "site-models/resnet_common_42.pt"
    lead_path = original / "site-models/resnet_lead_42.pt"
    legacy_dir = original / "resnet_sites"
    base_spec = json.loads(base_path.with_suffix(".json").read_text())
    df = pd.read_parquet(work / "ecg/index.parquet")
    wave = np.load(work / "ecg/signals.npy", mmap_mode="r")
    parts = site_split(df)
    split = {str(k): hashlib.sha256(ix.tobytes()).hexdigest() for k, ix in parts.items()}
    y = df[LABELS].to_numpy(dtype="f")
    train, dev, cal = (parts[k] for k in ("train", 7, 9))
    weights = len(train) / y[train].sum(0) - 1
    np.testing.assert_array_equal(weights, base_spec["weights"])
    if split != base_spec["split"]:
        raise ValueError("Site partition differs from original")
    scale = base_spec["scale"]
    legacy_lock = json.loads((legacy_dir / "lock.json").read_text())
    fixed = out / "lock.json"
    protocol = dict(
        split=split,
        baseline=digest(base_path),
        legacy=digest(legacy_dir / "lock.json"),
        code=digest(Path(__file__)),
        primary="candidate minus common ResNet, clean source cutoffs",
        strategy="mixed first; consistency only if matched clean dev TP falls; seed 43 if promising",
    )
    freeze(out / "protocol.json", protocol)
    truth = y[dev, HYP].astype(bool)
    baseline = network(42, base_spec, base_path)
    ref_head = legacy_lock["heads"]["common"]
    ref_cut = legacy_lock["cuts"]["common"]

    def dev_data(net, gain=1.0):
        return logits(net, wave, dev, scale, gain)[:, HYP : HYP + 1]

    def dev_rank(ref, candidate, cut):
        fp = int((~truth & (ref >= cut)).sum())
        mult = np.ones(len(dev), int)
        return [rank_matched(truth, s, fp, mult) for s in (ref, candidate)]

    def head_for(net):
        head = fit_head(logits(net, wave, cal, scale)[:, HYP : HYP + 1], y[cal, HYP], df.patient_id.to_numpy()[cal])
        cut = threshold(y[dev, HYP : HYP + 1], predict(head, dev_data(net))[:, None])[0]
        return head, float(cut)

    def candidate(mode, seed):
        path = out / f"{mode}-{seed}.pt"
        if path.exists():
            return network(seed, checkpoint=path)
        net = fit(network(seed), mode, seed, train, y, wave, scale, weights)
        tmp = path.with_suffix(".partial")
        torch.save(net.state_dict(), tmp)
        tmp.replace(path)
        return net

    if stage == "fit":
        if fixed.exists():
            return
        ref = predict(ref_head, dev_data(baseline))
        results = {}
        for mode in ("mixed", "consistency"):
            net = candidate(mode, 42)
            head, cut = head_for(net)
            score = predict(head, dev_data(net))
            rank = dev_rank(ref, score, ref_cut)
            results[mode] = dict(
                matched_tp=rank,
                **{
                    f"gain_{g}": dev_rank(
                        predict(ref_head, dev_data(baseline, g)), predict(head, dev_data(net, g)), ref_cut
                    )
                    for g in (0.8, 1.2)
                },
            )
            if rank[1] >= rank[0]:
                break
        selected = max(results, key=lambda key: results[key]["matched_tp"][1])
        rep = {}
        if results[selected]["matched_tp"][1] > results[selected]["matched_tp"][0]:
            baseline43, net43 = candidate("clean", 43), candidate(selected, 43)
            h43, c43 = head_for(baseline43)
            hc43, _ = head_for(net43)
            rep["matched_tp"] = dev_rank(predict(h43, dev_data(baseline43)), predict(hc43, dev_data(net43)), c43)
        path = out / f"{selected}-42.pt"
        head, cut = head_for(network(42, checkpoint=path))
        freeze(
            fixed,
            dict(
                mode=selected, sha256=digest(path), head=head, cut=cut, source=results, seed43=rep, baseline_cut=ref_cut
            ),
        )
        print(fixed.read_text(), flush=True)
        return

    lock = json.loads(fixed.read_text())
    path = out / f"{lock['mode']}-42.pt"
    if digest(path) != lock["sha256"]:
        raise ValueError("Selected checkpoint changed")
    net = network(42, checkpoint=path)
    lead = network(42, json.loads(lead_path.with_suffix(".json").read_text()), lead_path)
    legacy = pickle.loads((legacy_dir / "legacy.pkl").read_bytes())
    results = {}
    for site in (1, 2):
        ix = parts[site]
        ids, patient = (df[k].to_numpy()[ix] for k in ("ecg_id", "patient_id"))
        yt = y[ix].astype(bool)
        keep = logits(lead, wave, ix, None)
        decisions = apply_calibrator(legacy, keep) >= legacy_lock["legacy_cuts"]
        for gain in (1.0, 0.8, 1.2):
            raw = logits(baseline, wave, ix, scale, gain)[:, HYP : HYP + 1]
            a = predict(ref_head, raw)
            b = predict(lock["head"], logits(net, wave, ix, scale, gain)[:, HYP : HYP + 1])
            left, right = decisions.copy(), decisions.copy()
            left[:, HYP], right[:, HYP] = a >= ref_cut, b >= lock["cut"]
            left, right = map(apply_norm_consistency_rule, (left, right))
            row = {
                LABELS[k]: paired_decisions(ids, patient, yt[:, k], left[:, k], right[:, k]) for k in (HYP, NORM, MI)
            }
            row["matched"] = rank_comparison(yt[:, HYP], patient, a, b, row["HYP"]["reference"]["fp"])
            if gain == 1.0:
                expected = {1: (317, 417), 2: (144, 283)}[site]
                if tuple(row["HYP"]["reference"][key] for key in ("fn", "fp")) != expected:
                    raise ValueError("Published local baseline did not replay")
                for name, score, cut in (
                    ("per_lead", keep[:, [HYP]], legacy_lock["cuts"]["z"]),
                    (
                        "lead_voltage_recovery",
                        np.c_[
                            keep[:, HYP],
                            np.concatenate([np.c_[r, g] for r, g, _, _ in (amplitude(wave[b]) for b in batches(ix))]),
                        ],
                        legacy_lock["cuts"]["zrg"],
                    ),
                ):
                    key = {"per_lead": "z", "lead_voltage_recovery": "zrg"}[name]
                    arm = predict(legacy_lock["heads"][key], score)
                    control = paired_decisions(ids, patient, yt[:, HYP], left[:, HYP], arm >= cut)
                    control["matched_at_common_fp"] = rank_matched(yt[:, HYP], arm, expected[1], np.ones(len(ix), int))
                    row[name] = control
            results[f"site{site}_gain{gain}"] = row
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("stage", choices=["fit", "evaluate"])
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    result = run(args.work, args.cache, args.stage)
    if args.stage == "evaluate":
        atomic(args.output, (json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
