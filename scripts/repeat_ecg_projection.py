"""Test stability supervision from dated ECG repeats on frozen source encoders."""

import argparse
import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from gain_reliability import batches
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from torch import nn
from torch.nn import functional as F
from unig_auxiliary import AuxiliaryResNet
from unig_source_crossfit import FOLD_BANDS
from voltage_reliability import HYP, LABELS, MI, NORM, atomic, digest, freeze, inputs, site_split

PAPER = "https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1009862"
MODES = ("frozen", "plain", "group_weighted", "shuffled", "pclr_style", "stable")


def pairs(frame, indices):
    rows = frame.iloc[indices].loc[:, ["patient_id", "recording_date", *LABELS]].copy()
    rows["date"] = pd.to_datetime(rows.recording_date, errors="coerce", utc=True)
    rows = rows.sort_values(["patient_id", "date"], kind="stable")
    previous = rows.groupby("patient_id", sort=False).shift()
    gap = (rows.date - previous.date).dt.total_seconds() / 86400
    following = np.flatnonzero(gap.between(1, 365))
    labels = rows[LABELS].to_numpy()
    equal = (labels[following] == labels[following - 1]).all(axis=1)
    all_pairs = np.column_stack((rows.index[following - 1], rows.index[following]))
    stable = all_pairs[equal]
    change = all_pairs[labels[following, HYP] != labels[following - 1, HYP]]
    return all_pairs, stable, change


def paired_controls(stable, labels, patients, seed):
    # One pair per patient and common label patterns admit an exact permutation.
    _, first = np.unique(patients[stable[:, 0]], return_index=True)
    stable = stable[np.sort(first)]
    _, group, n = np.unique(labels[stable[:, 0]], axis=0, return_inverse=True, return_counts=True)
    stable, group = stable[n[group] >= 2], group[n[group] >= 2]
    shuffled = stable.copy()
    rng = np.random.default_rng(seed)
    for tag in np.unique(group):
        ix = rng.permutation(np.flatnonzero(group == tag))
        shuffled[ix, 1] = stable[np.roll(ix, 1), 1]
    if not len(stable) or np.any(patients[shuffled[:, 0]] == patients[shuffled[:, 1]]):
        raise ValueError("No valid between-patient derangement")
    return stable, shuffled


@torch.inference_mode()
def represent(checkpoint, scale, wave, index):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = AuxiliaryResNet()
    if digest(checkpoint) != checkpoint.with_suffix(".sha256").read_text():
        raise ValueError("Frozen encoder checksum mismatch")
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.to(device).eval()
    features, logits = [], []
    for ix in batches(index):
        x = inputs(wave[ix].astype("f") * 0.001, scale).to(device)
        hidden = model.head[:2](model.layers(model.stem(x)))
        features.append(hidden.cpu().numpy())
        logits.append(model.head[-1](hidden).cpu().numpy())
    return np.concatenate(features), np.concatenate(logits)


class Projection(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.hidden = nn.Linear(width, 16)
        self.output = nn.Linear(16, len(LABELS))
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, features):
        return self.hidden(features).tanh()


def fit_projection(features, baseline, labels, training, stable, shuffled, sites, mode, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Projection(features.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.04)
    group_weight = np.ones(len(labels), dtype="f")
    minority = sites[training] != 0
    group_weight[training[minority]] = 2
    for _ in range(20):
        for ix in np.array_split(rng.permutation(training), 16):
            scores = baseline[ix] + net.output(net(features[ix]))
            loss = F.binary_cross_entropy_with_logits(scores, labels[ix], reduction="none")
            if mode == "group_weighted":
                loss = loss * torch.from_numpy(group_weight[ix, None])
            loss = loss.mean()
            if mode in ("stable", "shuffled", "pclr_style"):
                pool = shuffled if mode == "shuffled" else stable
                a, b = pool[rng.choice(len(pool), min(len(pool), 64), replace=False)].T
                z1, z2 = net(features[a]), net(features[b])
                if mode == "pclr_style":
                    similarity = F.normalize(z1) @ F.normalize(z2).T / 0.1
                    same = torch.arange(len(a))
                    penalty = (F.cross_entropy(similarity, same) + F.cross_entropy(similarity.T, same)) / 2
                    loss = loss + 0.02 * penalty
                else:
                    loss = loss + 0.25 * (z1 - z2).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net


def predict(net, x, base):
    with torch.no_grad():
        return (base + net.output(net(x))).numpy()


def save_weights(path, model, center, spread):
    buffer = io.BytesIO()
    torch.save(dict(state=model.state_dict(), center=torch.tensor(center), spread=torch.tensor(spread)), buffer)
    atomic(path, buffer.getvalue())


def operating_selection(truth, scores, quota, counts=None):
    order = np.argsort(-scores, kind="stable")
    if counts is None:
        counts = np.ones(len(truth), dtype=int)
    active = np.cumsum(counts[order] * ~truth[order]) <= quota
    selected = np.zeros(len(truth), dtype=bool)
    selected[order] = active
    return selected


def summarize(logits, labels, frame, valid, changes):
    y = labels[valid].astype(bool)
    folds = frame.strat_fold.iloc[valid].to_numpy()
    site0 = frame.site.iloc[valid].to_numpy() == 0
    repeats = np.searchsorted(valid, changes)
    is_increase = labels[changes[:, 1], HYP] > labels[changes[:, 0], HYP]
    out = {}
    for mode_index, mode in enumerate(MODES):
        z = logits[mode_index]
        calibration = np.empty_like(z)
        for fold in np.unique(folds):
            find = folds == fold
            for c in range(y.shape[1]):
                model = LogisticRegression().fit(z[~find, c, None], y[~find, c])
                calibration[find, c] = model.predict_proba(z[find, c, None])[:, 1]
        decisions = {}
        for c in (HYP, NORM, MI):
            truth = y[:, c]
            quota = (~truth).sum() // 10
            chosen = operating_selection(truth, z[:, c], quota)
            decisions[LABELS[c]] = dict(
                detections=int((truth & chosen).sum()),
                misses=int((truth & ~chosen).sum()),
                false_alarms=int((~truth & chosen).sum()),
                patients=int(frame.patient_id.iloc[valid[chosen]].nunique()),
            )
            if c == HYP:
                decisions[LABELS[c]]["by_site"] = {
                    key: dict(
                        tp=int((truth & chosen & mask).sum()),
                        pos=int((truth & mask).sum()),
                        fp=int((~truth & chosen & mask).sum()),
                        n=int(mask.sum()),
                    )
                    for key, mask in (("0", site0), ("other_or_unknown", ~site0))
                }
        delta = z[repeats[:, 1], HYP] - z[repeats[:, 0], HYP]
        out[mode] = dict(
            decisions=decisions,
            brier_raw=float(((expit(z[:, HYP]) - y[:, HYP]) ** 2).mean()),
            brier_calibrated=float(((calibration[:, HYP] - y[:, HYP]) ** 2).mean()),
            dated_label_changes=dict(
                pairs=len(delta), correctly_ordered=int((np.where(is_increase, delta, -delta) > 0).sum())
            ),
        )
    return out


def intervals(bands):
    rng = np.random.default_rng(819)
    # Four prespecified mechanism comparisons plus comparison with existing ranker.
    contrasts = [(MODES.index("stable"), i) for i in range(len(MODES) - 1)]
    draws = np.zeros((4000, len(contrasts)), dtype=int)
    for frame, valid, labels, logits in bands:
        _, group = np.unique(frame.patient_id.iloc[valid], return_inverse=True)
        n_group = group.max() + 1
        truth = labels[valid, HYP].astype(bool)
        order = np.argsort(-logits[:, :, HYP], axis=1, kind="stable")
        for _i, row in enumerate(draws):
            counts = np.bincount(rng.integers(n_group, size=n_group), minlength=n_group)[group]
            quota = (counts * ~truth).sum() // 10
            cumulative = np.cumsum(counts[order] * ~truth[order], axis=1)
            detections = ((cumulative <= quota) * counts[order] * truth[order]).sum(axis=1)
            row += [detections[a] - detections[b] for a, b in contrasts]
    tail = 0.025 / len(contrasts)
    return {MODES[b]: np.quantile(draws[:, i], [tail, 1 - tail]).tolist() for i, (_, b) in enumerate(contrasts)}


def run(args):
    from disk_allowance import require_space

    paths = [args.work / "ecg" / name for name in ("index.parquet", "signals.npy")]
    frame = pd.read_parquet(paths[0])
    wave = np.load(paths[1], mmap_mode="r")
    source = site_split(frame)["train"]
    labels = frame[LABELS].to_numpy(dtype="f")
    patients = frame.patient_id.to_numpy()
    sites = frame.site.to_numpy()
    scoped = args.work / "sustained-campaign/ecg/crossfit"
    freeze(
        args.cache / "protocol.json",
        dict(
            work_inputs={p.name: digest(p) for p in paths},
            code=digest(Path(__file__)),
            encoders={p.parent.name: digest(p) for p in scoped.glob("*/control.pt")},
            bands=FOLD_BANDS,
            seed=42,
            models=MODES,
            nearest_method=PAPER,
            intervention="Equal diagnostic profiles 1–365 days apart, one pair per patient, with exact profile-matched pair permutation.",
            primary="HYP true positives at at most 10% false-positive rate, separately within each patient-disjoint band.",
            gate="At least 2 percentage points more HYP positives vs frozen, plain and shuffled pooled, positive direction across all bands; no >2 percentage point loss on label changes, MI or NORM; simultaneous patient bootstrap lower bounds above zero vs frozen and shuffled.",
            unsupported="Annotator differences can mimic real changes. The small source sites are pooled and are not external. This fit does not train on site 1/2 or Georgia.",
        ),
    )
    all_pairs, stable, changes = pairs(frame, source)
    audit = dict(
        records=len(source),
        patients=int(frame.patient_id.iloc[source].nunique()),
        eligible_dated=len(all_pairs),
        stable=len(stable),
        stable_hyp=int(labels[stable[:, 0], HYP].sum()),
        stable_patients=len(set(patients[stable[:, 0]])),
        hyp_label_changes=len(changes),
    )
    freeze(args.cache / "pair-audit.json", audit)
    print("pair audit", audit, flush=True)
    folds = frame.strat_fold.to_numpy()
    sample, report = [], {}
    for band in FOLD_BANDS:
        if time.time() >= args.deadline:
            raise TimeoutError("Current usage window ended")
        require_space(args.work, 3_000_000)
        name = "-".join(map(str, band))
        dest = args.cache / name
        dest.mkdir(exist_ok=True)
        take = np.isin(folds[source], band)
        train, valid = source[~take], source[take]
        if set(patients[train]) & set(patients[valid]):
            raise ValueError("Assessment patient appeared in fitting")
        dated, stable_pairs, _ = pairs(frame, train)
        stable_pairs, shuffled = paired_controls(stable_pairs, labels, patients, 42)
        _, _, changes = pairs(frame, valid)
        shard = scoped / name
        checkpoint = shard / "control.pt"
        scale = json.loads((shard / "protocol.json").read_text())["scale"]
        inputs_path = dest / "features.npz"
        if not inputs_path.exists() and not all((dest / f"{mode}.npy").exists() for mode in MODES):
            found, base = represent(checkpoint, scale, wave, source)
            with io.BytesIO() as buffer:
                np.savez_compressed(buffer, features=found, baseline=base)
                atomic(inputs_path, buffer.getvalue())
        modes = [dest / f"{mode}.npy" for mode in MODES]
        if not all(path.exists() for path in modes):
            with np.load(inputs_path) as data:
                found, base = data["features"], data["baseline"]
            tr, dv = (np.searchsorted(source, ix) for ix in (train, valid))
            center = found[tr].mean(axis=0)
            spread = np.maximum(found[tr].std(axis=0), 1e-4)
            x = torch.from_numpy((found - center) / spread)
            base_t, y = torch.from_numpy(base), torch.from_numpy(labels[source])
            stable_ix, shuffled_ix = (np.searchsorted(source, p) for p in (stable_pairs, shuffled))
            for mode, path in zip(MODES, modes, strict=False):
                if path.exists():
                    continue
                if time.time() >= args.deadline:
                    raise TimeoutError("Current usage window ended")
                if mode == "frozen":
                    result = base[dv]
                else:
                    model = fit_projection(x, base_t, y, tr, stable_ix, shuffled_ix, sites[source], mode, seed=42)
                    result = predict(model, x[dv], base_t[dv])
                    save_weights(dest / f"{mode}.pt", model, center, spread)
                buffer = io.BytesIO()
                np.save(buffer, result)
                atomic(path, buffer.getvalue())
                print(name, mode, "saved", flush=True)
        logits = np.stack([np.load(path) for path in modes])
        sample.append((frame, valid, labels, logits))
        report[name] = dict(
            records=len(valid),
            patients=len(set(patients[valid])),
            eligible_train_pairs=len(dated),
            matched_train_pairs=len(stable_pairs),
            matched_hyp_train_pairs=int(labels[stable_pairs[:, 0], HYP].sum()),
            fit_sha256={p.name: digest(p) for p in sorted(dest.glob("*.pt"))},
            results=summarize(logits, labels, frame, valid, changes),
        )
        freeze(dest / "summary.json", report[name])
        print(name, {k: v["decisions"]["HYP"]["detections"] for k, v in report[name]["results"].items()}, flush=True)
    total = {m: sum(e["results"][m]["decisions"]["HYP"]["detections"] for e in report.values()) for m in MODES}
    freeze(
        args.output,
        dict(
            audit=audit,
            bands=report,
            hyp_detected=total,
            stable_minus=intervals(sample),
            protocol_sha256=digest(args.cache / "protocol.json"),
        ),
    )
    print("total", total, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "cache", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--deadline", type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args)
