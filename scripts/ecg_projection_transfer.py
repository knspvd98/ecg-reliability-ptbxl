"""Transfer the previously fitted ordinary ECG projection with a frozen source cutoff."""

import argparse
import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from disk_allowance import require_space
from repeat_ecg_projection import Projection, operating_selection, predict, represent
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from unig_evaluate import counts
from unig_source_crossfit import FOLD_BANDS
from voltage_reliability import HYP, LABELS, MI, NORM, atomic, digest, freeze, site_split, threshold

ARMS = ("original", "linear", "projection")
COHORTS = ("source_8", "site_1", "site_2")


def splits(frame):
    official = site_split(frame)
    outside = frame.patient_id.isin(frame.loc[frame.site.isin([1, 2]), "patient_id"])
    result = dict(
        train=official["train"],
        source_calibration=official[9],
        source_cutoff=official[7],
        source_8=np.flatnonzero(~outside & frame.strat_fold.eq(8)),
        site_1=official[1],
        site_2=official[2],
    )
    seen = set()
    for key, indices in result.items():
        patients = set(frame.patient_id.iloc[indices])
        if seen & patients:
            raise ValueError(f"Patient overlap at {key}")
        seen |= patients
    return result


def build_heads(args, frame, split, label):
    prior = args.work / "plan-12w/ecg"
    bank = args.work / "sustained-campaign/ecg/crossfit"
    patient_folds = frame.strat_fold.to_numpy()[split["train"]]
    heads = {}
    for band in FOLD_BANDS:
        key = "-".join(map(str, band))
        folder = prior / key
        prior_report = json.loads((folder / "summary.json").read_text())
        ref = bank / key
        score = folder / "plain.pt"
        if digest(score) != prior_report["fit_sha256"][score.name]:
            raise ValueError("Ordinary projection changed")
        model = torch.load(score, map_location="cpu", weights_only=True)
        middle, spread = model["center"].numpy(), model["spread"].numpy()
        path = args.cache / f"{key}-linear.json"
        if not path.exists():
            active = ~np.isin(patient_folds, band)
            with np.load(folder / "features.npz", allow_pickle=False) as cache:
                x = (cache["features"][active] - middle) / spread
            y = label[split["train"][active]]
            trained = [LogisticRegression(C=0.1, max_iter=1000).fit(x, y[:, i]) for i in range(y.shape[1])]
            freeze(
                path,
                dict(weights=[m.coef_[0].tolist() for m in trained], bias=[float(m.intercept_[0]) for m in trained]),
            )
        encoder_ref = ref / "control.pt"
        manifest = json.loads((prior / "protocol.json").read_text())
        if digest(encoder_ref) != manifest["encoders"][key]:
            raise ValueError("Frozen encoder changed")
        heads[key] = dict(
            encoder=str(encoder_ref),
            scale=json.loads((ref / "protocol.json").read_text())["scale"],
            projection=str(score),
            linear=str(path),
            fingerprints={str(f): digest(f) for f in (encoder_ref, score, path)},
        )
    return heads


def scores(wave, ix, heads):
    members = []
    for spec in heads.values():
        state = torch.load(spec["projection"], map_location="cpu", weights_only=True)
        hidden, baseline = represent(Path(spec["encoder"]), spec["scale"], wave, ix)
        x = (hidden - state["center"].numpy()) / state["spread"].numpy()
        model = Projection(x.shape[1])
        model.load_state_dict(state["state"])
        linear = json.loads(Path(spec["linear"]).read_text())
        members.append(
            np.stack(
                [
                    baseline,
                    x @ np.asarray(linear["weights"]).T + linear["bias"],
                    predict(model, torch.from_numpy(x), torch.from_numpy(baseline)),
                ]
            )
        )
    return np.mean(members, axis=0)


def cache_scores(args, wave, ix, models, suffix):
    d = args.cache / f"{suffix}.npz"
    if d.exists():
        with np.load(d, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["indices"], ix)
            return data["scores"]
    batches = np.array_split(ix, max(1, int(np.ceil(len(ix) / 1024))))
    segments = []
    for i, subset in enumerate(batches):
        if time.time() >= args.deadline:
            raise TimeoutError("Current usage window ended")
        p = args.cache / f"{suffix}-{i}.npy"
        if not p.exists():
            new = scores(wave, subset, models)
            buf = io.BytesIO()
            np.save(buf, new)
            atomic(p, buf.getvalue())
        segments.append(np.load(p))
    result = np.concatenate(segments, axis=1)
    buf = io.BytesIO()
    np.savez_compressed(buf, indices=ix, scores=result)
    atomic(d, buf.getvalue())
    return result


def aggregate(z, truth, patient, decision):
    _, group = np.unique(patient, return_inverse=True)
    n = len(set(group))
    y = truth[:, HYP].astype(bool)
    p = z[:, :, HYP]
    rank = np.argsort(-p, axis=1, kind="stable")
    quota = (~y).sum() // 10
    rng = np.random.default_rng(619)
    paired = np.zeros((4000, 2, 2), int)
    report = {}
    for name, row, rules in zip(ARMS, z, decision, strict=False):
        slopes, biases, cuts = (np.asarray(rules[k]) for k in ("slope", "bias", "cut"))
        proba = expit(row * slopes + biases)
        selected = row >= cuts
        detail = {}
        for k in (HYP, MI, NORM):
            target = truth[:, k].astype(bool)
            match = operating_selection(target, row[:, k], (~target).sum() // 10)
            detail[LABELS[k]] = dict(
                locked=counts(target, selected[:, k]),
                matched=counts(target, match),
                matched_positive_patients=len(set(patient[target & match])),
                calibrated_brier=float(np.mean((proba[:, k] - target) ** 2)),
            )
        report[name] = detail
    for draw in paired:
        weight = np.bincount(rng.integers(n, size=n), minlength=n)[group]
        m, endpoint = weight[rank], y[rank]
        good = endpoint & ((m * ~endpoint).cumsum(1) <= (weight * ~y).sum() // 10)
        found = (m * good).sum(1)
        distinct = []
        for j in range(len(ARMS)):
            keep = np.zeros(n, int)
            np.maximum.at(keep, group[rank[j]][good[j]], m[j][good[j]])
            distinct.append(keep.sum())
        draw[:, 0] = found[-1] - found[:-1]
        draw[:, 1] = distinct[-1] - np.asarray(distinct[:-1])
    a = 0.025 / (len(COHORTS) * 2 * 2)
    return dict(
        records=len(y),
        patients=n,
        positive_records=int(y.sum()),
        fixed_false_alarm_rank_quota=int(quota),
        arms=report,
        interval_outcomes=("records", "unique patients"),
        projection_minus_adjusted95=dict(
            zip(ARMS[:-1], np.quantile(paired, [a, 1 - a], axis=0).transpose(1, 2, 0).tolist(), strict=False)
        ),
    )


def run(args):
    require_space(args.work, 10_000_000)
    index = args.work / "ecg/index.parquet"
    trace = args.work / "ecg/signals.npy"
    frame = pd.read_parquet(index)
    signal = np.load(trace, mmap_mode="r")
    label = frame[LABELS].to_numpy(dtype=int)
    allocation = splits(frame)
    freeze(
        args.cache / "protocol.json",
        dict(
            index=digest(index),
            wave=digest(trace),
            code=digest(Path(__file__)),
            prior=digest(args.work / "plan-12w/ecg/protocol.json"),
            partitions={k: __import__("hashlib").sha256(v.tobytes()).hexdigest() for k, v in allocation.items()},
            models=ARMS,
            primary=COHORTS,
            mechanism="Average the existing three folds' ordinary projections and matched controls. Compare against the same original encoder and a linear readout fit on that encoder's source exposures.",
            cutoff="Patient-disjoint source fold 9 for monotonic Platt calibration, source fold 7 for a 90%-specificity cutoff independently per arm.",
            assessment="All site 1 and 2 patients excluded from training and threshold selection. Other source fold 8 records are a separate assessment band. These PTB-XL cohorts have been explored historically.",
            advancement="At least a 2-point HYP sensitivity gain at matched false alarms vs original, positive direction vs linear in both sites, and neither an FPR increase above 2 points nor a sensitivity loss above 2 points at locked cutoffs.",
        ),
    )
    models = build_heads(args, frame, allocation, label)
    v7, v9 = (allocation[key] for key in ("source_cutoff", "source_calibration"))
    decision_path = args.cache / "decision.json"
    if not decision_path.exists():
        p7 = cache_scores(args, signal, v7, models, "source_cutoff")
        p9 = cache_scores(args, signal, v9, models, "source_calibration")
        lock = []
        for j in range(len(ARMS)):
            fits = [LogisticRegression().fit(p9[j, :, k, None], label[v9, k]) for k in range(len(LABELS))]
            slope = np.array([m.coef_[0, 0] for m in fits])
            if np.any(slope <= 0):
                raise ValueError("Source score calibration unexpectedly reverses a label")
            lock.append(
                dict(
                    slope=slope.tolist(),
                    bias=[float(m.intercept_[0]) for m in fits],
                    cut=threshold(label[v7], p7[j]).tolist(),
                )
            )
        freeze(decision_path, dict(models=models, calibrated=lock))
    lock = json.loads(decision_path.read_text())
    results = {}
    for group in COHORTS:
        path = args.cache / f"{group}.json"
        if path.exists():
            results[group] = json.loads(path.read_text())
            continue
        ix = allocation[group]
        z = cache_scores(args, signal, ix, models, group)
        results[group] = aggregate(z, label[ix], frame.patient_id.to_numpy()[ix], lock["calibrated"])
        freeze(path, results[group])
        print(
            group,
            {
                k: (m["HYP"]["matched"]["tp"], m["HYP"]["locked"]["tp"], m["HYP"]["locked"]["fp"])
                for k, m in results[group]["arms"].items()
            },
            flush=True,
        )
    freeze(args.output, dict(decision_sha256=digest(decision_path), cohorts=results))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("work", "cache", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--deadline", required=True, type=int)
    torch.set_num_threads(1)
    run(p.parse_args())
