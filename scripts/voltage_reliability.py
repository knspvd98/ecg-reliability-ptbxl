"""Frozen-score voltage recovery and patient-disjoint acquisition-site transfer."""

import argparse
import ast
import hashlib
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from paired_metrics import freeze, metrics, paired_decisions, threshold
from paired_voltage import TARGET_LABELS, TCN, ResNet1D, inputs
from replay_voltage import METHODS, apply_calibrator, cross_fit, load, select_best_method
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ecg_reliability.decision.consistency import apply_norm_consistency_rule

LABELS = TARGET_LABELS
HYP, MI, NORM = map(LABELS.index, ("HYP", "MI", "NORM"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic(path, payload):
    temp = path.with_suffix(".partial")
    temp.write_bytes(payload)
    temp.replace(path)


def amplitude(signals):
    if signals.dtype != np.int16 or signals.shape[1:] != (12, 1000):
        raise ValueError("Expected 12 × 1000 int16 channels, 1000 counts/mV")
    x = signals.astype(float) * 0.001
    s = (x - x.mean(axis=-1, keepdims=True)).std(axis=-1)
    log_s = np.log(np.maximum(s, 1e-6))
    g = log_s.mean(axis=1, keepdims=True)
    return log_s - g, g, (s < 1e-6).any(axis=1), (np.abs(x) >= 32.767).any(axis=(1, 2))


def site_split(df):
    held = df.patient_id.isin(df.loc[df.site.isin([1, 2]), "patient_id"])
    fold = df.strat_fold
    parts = {
        key: np.flatnonzero(mask)
        for key, mask in {
            "train": ~held & (fold <= 6),
            7: ~held & (fold == 7),
            9: ~held & (fold == 9),
            1: df.site == 1,
            2: df.site == 2,
        }.items()
    }
    if [len(parts[k]) for k in ("train", 7, 9)] != [6513, 1077, 700]:
        raise ValueError("Unexpected source cohort")
    require_disjoint(df, parts)
    return parts


def require_disjoint(df, parts):
    seen = set()
    for indices in parts.values():
        patients = set(df.patient_id.iloc[indices])
        if seen & patients:
            raise ValueError("Patient crosses experimental partitions")
        seen.update(patients)


def fit_head(x, y, patient):
    def model():
        return make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000))

    oof = np.empty(len(y))
    for fit, val in GroupKFold(5).split(x, y, patient):
        oof[val] = model().fit(x[fit], y[fit]).predict_proba(x[val])[:, 1]
    fit = model().fit(x, y)
    scaler, clf = fit.steps[0][1], fit.steps[1][1]
    return dict(
        mean=scaler.mean_.tolist(),
        scale=scaler.scale_.tolist(),
        coef=clf.coef_[0].tolist(),
        intercept=float(clf.intercept_[0]),
        brier=float(np.mean((oof - y) ** 2)),
    )


def predict(head, x):
    return expit(((x - head["mean"]) / head["scale"]) @ head["coef"] + head["intercept"])


def legacy(cal, dev):
    fits = cross_fit(METHODS, cal["clean"], cal["y"], cal["patient"], weights=cal["weights"])
    method = select_best_method(fits)
    model = fits[method]["calibrator"]
    cuts = threshold(dev["y"], apply_calibrator(model, dev["clean"]))
    return model, cuts, method, {k: v["report"]["macro_brier"] for k, v in fits.items()}


def train_network(out, df, signal, parts, kind, scale_type, seed):
    stem = out / f"{kind}_{scale_type}_{seed}"
    scale = None
    train = parts["train"]
    y = df[LABELS].to_numpy(dtype="f")
    weights = len(train) / y[train].sum(0) - 1
    if scale_type == "common":
        scale = float(
            np.sqrt(
                sum(np.var(signal[b].astype("f") * 0.001, axis=2).sum(dtype=float) for b in np.array_split(train, 100))
                / (len(train) * 12)
            )
        )
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = (TCN if kind == "tcn" else ResNet1D)(hidden_dim=32, in_channels=12)
    initial = hashlib.sha256(b"".join(t.numpy().tobytes() for t in net.state_dict().values())).hexdigest()
    contract = stem.with_suffix(".json")
    spec = dict(
        initial=initial,
        seed=seed,
        scale=scale,
        epochs=4,
        weights=weights.tolist(),
        split={str(k): hashlib.sha256(v.tobytes()).hexdigest() for k, v in parts.items()},
        lr=0.002,
        device="mps",
        torch=torch.__version__,
        code=digest(Path(__file__)),
    )
    path = stem.with_suffix(".pt")
    lock = stem.with_suffix(".sha256")
    freeze(contract, spec)
    started = time.monotonic()
    net.to("mps")
    if lock.exists():
        if digest(path) != lock.read_text():
            raise ValueError("Checkpoint fingerprint mismatch")
        net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    else:
        opt = torch.optim.AdamW(net.parameters(), lr=0.002)
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weights, device="mps"))
        for epoch in range(4):
            for b in np.array_split(rng.permutation(train), int(np.ceil(len(train) / 64))):
                z = net(inputs(signal[b].astype("f") * 0.001, scale).to("mps"))
                loss = criterion(z, torch.tensor(y[b], device="mps"))
                opt.zero_grad()
                loss.backward()
                opt.step()
            print(stem.name, epoch + 1, round(time.monotonic() - started, 1), flush=True)
        tmp = path.with_suffix(".partial")
        torch.save(net.state_dict(), tmp)
        tmp.replace(path)
        atomic(lock, digest(path).encode())
    net.eval()
    outputs = {}
    with torch.inference_mode():
        for k, ix in parts.items():
            if k == "train":
                continue
            p = df.iloc[ix]
            z = np.concatenate(
                [
                    net(inputs(signal[b].astype("f") * 0.001, scale).to("mps")).cpu().numpy()
                    for b in np.array_split(ix, int(np.ceil(len(ix) / 64)))
                ]
            )
            outputs[k] = dict(
                clean=z, y=y[ix], ids=p.ecg_id.to_numpy(), patient=p.patient_id.to_numpy(), weights=weights
            )
    return outputs, initial, time.monotonic() - started


def classical(path, df):
    want = ["ecg_id", "R_Amp_aVL", "S_Amp_V3", "R_Amp_V5", "S_Amp_V1", "QRS_Dur_Global"]
    raw = pd.read_csv(path, usecols=want).set_index("ecg_id", verify_integrity=True).reindex(df.ecg_id)
    a, b, c, d, q = raw[want[1:]].to_numpy().T
    valid = (np.max(np.abs(raw[want[1:-1]].to_numpy()), axis=1) < 20) & (q > 0) & (q < 400)
    age = df.age.to_numpy(dtype=float)
    high = age > 89
    x = np.column_stack([a + abs(b), c + abs(d), q, np.minimum(age, 89), high, df.sex])
    return x, valid & np.isfinite(x).all(axis=1)


def run_pair(args, df, signal, name, left, right, record=None, historical=None):
    dest = args.cache / name
    dest.mkdir(exist_ok=True)
    index = pd.Series(np.arange(len(df)), index=df.ecg_id)

    def aligned(data, k):
        a = data[k]
        ix = index.loc[a["ids"]].to_numpy()
        np.testing.assert_array_equal(a["y"], df[LABELS].to_numpy()[ix])
        np.testing.assert_array_equal(a["patient"], df.patient_id.to_numpy()[ix])
        if len(set(a["ids"])) != len(ix) or not np.isfinite(a["clean"]).all():
            raise ValueError("Duplicate ids or invalid scores")
        return ix

    def block(k):
        lead, c = left[k], right[k]
        ix = aligned(left, k)
        np.testing.assert_array_equal(ix, aligned(right, k))
        if record:
            np.testing.assert_array_equal(ix, aligned(record, k))
        features = [amplitude(signal[b]) for b in np.array_split(ix, max(1, (len(ix) + 255) // 256))]
        r, g, flat, clipped = [np.concatenate(a) for a in zip(*features, strict=False)]
        z, other = lead["clean"][:, [HYP]], c["clean"][:, [HYP]]
        xs = dict(
            z=z, zr=np.c_[z, r], zg=np.c_[z, g], zrg=np.c_[z, r, g], rg=np.c_[r, g], common=other, stack=np.c_[z, other]
        )
        if record:
            xs["record"] = record[k]["clean"][:, [HYP]]
        if args.unig is not None:
            values = args.unig[0][ix]
            xs.update(classical=values, z_classical=np.c_[z, values], zrg_classical=np.c_[z, values, r, g])
        return lead, ix, xs, flat, clipped

    a, ia, xa, _, _ = block(9)
    b, ib, xb, _, _ = block(7)
    if set(a["patient"]) & set(b["patient"]):
        raise ValueError("Calibration and threshold patients overlap")
    model, locked_cuts, method, brier = legacy(a, b)
    if historical:
        for data, model_name in ((left, "lead"), (right, historical[1])):
            _, cuts, m, calibration = legacy(data[9], data[7])
            previous = historical[0][model_name]
            assert m == previous["method"]
            np.testing.assert_allclose(cuts, previous["cuts"], rtol=0, atol=1e-12)
            np.testing.assert_allclose(
                list(calibration.values()), [previous["brier"][k] for k in calibration], rtol=0, atol=1e-12
            )
    heads, cuts = {}, {}
    for key, x in xa.items():
        complete = "classical" in key
        m, n = (args.unig[1][ia], args.unig[1][ib]) if complete else (np.ones(len(ia), bool), np.ones(len(ib), bool))
        heads[key] = fit_head(x[m], a["y"][m, HYP], a["patient"][m])
        cuts[key] = float(threshold(b["y"][n, HYP : HYP + 1], predict(heads[key], xb[key][n])[:, None])[0])
    freeze(
        dest / "lock.json",
        dict(
            heads=heads,
            cuts=cuts,
            legacy_method=method,
            legacy_cuts=locked_cuts.tolist(),
            legacy_grouped_brier=brier,
            calibration_n=len(ia),
            threshold_n=len(ib),
        ),
    )
    atomic(dest / "legacy.pkl", pickle.dumps(model))

    for k in left:
        if k in (9, 7):
            continue
        t, it, xt, flat, clipped = block(k)
        if set(t["patient"]) & (set(a["patient"]) | set(b["patient"])):
            raise ValueError("Evaluation patient contributed to fitting")
        y, patient, ids = t["y"], t["patient"], t["ids"]
        p = apply_calibrator(model, t["clean"])
        sub = df.iloc[it]
        probs = {key: predict(head, xt[key]) for key, head in heads.items() if "classical" not in key}
        flags = dict(
            human=sub.validated_by_human.fillna(False).to_numpy(bool),
            noisy=sub[["baseline_drift", "static_noise", "burst_noise", "electrodes_problems"]]
            .notna()
            .any(axis=1)
            .to_numpy(),
            lvh=np.array(["LVH" in ast.literal_eval(s) for s in sub.scp_codes]),
        )
        pg = xt["zrg"].copy()
        moved = np.arange(len(y))
        rng = np.random.default_rng(2026)
        for ix in sub.reset_index(drop=True).groupby(["site", "device"], dropna=False).indices.values():
            moved[ix] = rng.permutation(ix)
        pg[:, -1] = pg[moved, -1]
        probs["permuted_g"] = predict(heads["zrg"], pg)
        sd = signal[it[flat]].astype(float).std(axis=-1) * 0.001 if flat.any() else None
        for gain in (0.8, 1.2):
            shifted = xt["zrg"].copy()
            # Positive gain leaves the standardized waveform invariant except at the SD floor.
            shifted[:, -1] += np.log(gain)
            if sd is not None:
                logs = np.log(np.maximum(sd * gain, 1e-6))
                means = logs.mean(axis=1, keepdims=True)
                shifted[flat, 1:-1] = logs - means
                shifted[flat, -1] = means[:, 0]
            probs[f"gain_{gain}"] = predict(heads["zrg"], shifted)
        payload = dict(
            y=y,
            patient=patient,
            ids=ids,
            legacy=p,
            probs=np.stack(list(probs.values())),
            names=list(probs),
            flat=flat,
            clipped=clipped,
            moved=(moved != np.arange(len(y))),
            classical_mask=args.unig[1][it] if args.unig is not None else np.zeros(len(y), bool),
            **flags,
        )
        if args.unig is not None:
            m = payload["classical_mask"]
            payload.update({key: predict(heads[key], xt[key][m]) for key in heads if "classical" in key})
        tmp = dest / f"{k}.partial.npz"
        np.savez_compressed(tmp, **payload)
        score_file = dest / f"{k}.npz"
        tmp.replace(score_file)
        atomic(score_file.with_suffix(".sha256"), digest(score_file).encode())


def evaluate(dest, output):
    result, overlap = {}, {}
    for directory in sorted(dest.iterdir()):
        if not directory.is_dir() or not (directory / "lock.json").exists():
            continue
        lock = json.loads((directory / "lock.json").read_text())
        cuts = lock["cuts"]
        legacy_cuts = np.array(lock["legacy_cuts"])
        for path in sorted(directory.glob("*.npz")):
            if digest(path) != path.with_suffix(".sha256").read_text():
                raise ValueError(f"Changed frozen score cache {path.name}")
            d = dict(np.load(path))
            y, patient, ids = d["y"], d["patient"], d["ids"]
            truth = y[:, HYP].astype(bool)
            pred = dict(zip(d["names"], d["probs"], strict=True))
            for key in pred.keys() - cuts.keys():
                cuts[key] = cuts["zrg"]
            base = d["legacy"] >= legacy_cuts
            rows = dict(
                n=len(y),
                flat=int(d["flat"].sum()),
                clipped=int(d["clipped"].sum()),
                permutable_fraction=float(d["moved"].mean()),
                scores={},
                contrasts={},
                controls={},
            )
            for key, p in pred.items():
                probabilities = d["legacy"].copy()
                probabilities[:, HYP] = p
                rows["scores"][key] = metrics(y, probabilities, LABELS)
            for key, refkey in [(key, "z") for key in pred if key != "z"] + [
                ("zrg", "zr"),
                ("zrg", "common"),
                ("zrg", "stack"),
            ]:
                p, ref = pred[key], pred[refkey]
                a, b = base.copy(), base.copy()
                a[:, HYP], b[:, HYP] = ref >= cuts[refkey], p >= cuts[key]
                aa, bb = apply_norm_consistency_rule(a), apply_norm_consistency_rule(b)
                np.testing.assert_array_equal(aa[:, MI], bb[:, MI])
                row = paired_decisions(ids, patient, truth, aa[:, HYP], bb[:, HYP], ref, p, (cuts[refkey], cuts[key]))
                row["norm"] = {
                    "before": paired_decisions(ids, patient, y[:, NORM], a[:, NORM], b[:, NORM]),
                    "after": paired_decisions(ids, patient, y[:, NORM], aa[:, NORM], bb[:, NORM]),
                    "newly_suppressed_norm_labels": int((y[:, NORM].astype(bool) & aa[:, NORM] & ~bb[:, NORM]).sum()),
                }
                if key == "zrg" and refkey == "z":
                    overlap[(directory.name, path.stem)] = (
                        set(ids[truth & ~a[:, HYP] & b[:, HYP]]),
                        set(ids[truth & a[:, HYP] & ~b[:, HYP]]),
                    )
                    for group in ("human", "noisy"):
                        m = d[group]
                        if m.any():
                            rows["controls"][group] = paired_decisions(
                                ids[m], patient[m], truth[m], aa[m, HYP], bb[m, HYP]
                            )
                    rows["controls"]["lvh"] = dict(
                        tagged=int(d["lvh"].sum()),
                        recovered=int((d["lvh"] & truth & ~a[:, HYP] & b[:, HYP]).sum()),
                        newly_missed=int((d["lvh"] & truth & a[:, HYP] & ~b[:, HYP]).sum()),
                    )
                rows["contrasts"][key + "_vs_" + refkey] = row
            m = d["classical_mask"]
            if m.any():
                control = {key: val for key, val in d.items() if key in ("classical", "z_classical", "zrg_classical")}
                control.update(
                    {
                        key: p[m]
                        for key, p in pred.items()
                        if key in ("z", "zrg", "common", "stack", "zr", "zg", "rg", "record")
                    }
                )
                ref, p = control["z_classical"], control["zrg_classical"]
                rows["classical"] = dict(
                    n=int(m.sum()),
                    scores={
                        key: metrics(y[m, HYP : HYP + 1], p[:, None], ["HYP"])["HYP"] for key, p in control.items()
                    },
                    contrast=paired_decisions(
                        ids[m], patient[m], truth[m], ref >= cuts["z_classical"], p >= cuts["zrg_classical"]
                    ),
                )
            result[f"{directory.name}/{path.stem}"] = rows
    result["architecture_overlap"] = {}
    for (a, site), (good, bad) in overlap.items():
        other = a.replace("resnet", "tcn")
        if other != a and (other, site) in overlap:
            g, b = overlap[other, site]
            result["architecture_overlap"][f"{a}/{site}"] = dict(
                recovered_both=len(g & good), newly_missed_both=len(b & bad)
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic(output, (json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("stage", choices=["e1", "e2", "classical", "replay"])
    args = parser.parse_args()
    if args.stage == "replay":
        evaluate(args.cache, args.output)
        return
    root = args.root / "ecg"
    args.cache.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(root / "index.parquet")
    if df.ecg_id.duplicated().any() or not df.strat_fold.between(1, 9).all() or df.patient_id.isna().any():
        raise ValueError("Invalid PTB-XL index")
    signal = np.load(root / "signals.npy", mmap_mode="r")
    full = {"train": np.flatnonzero(df.strat_fold <= 6)} | {k: np.flatnonzero(df.strat_fold == k) for k in (7, 8, 9)}
    require_disjoint(df, full)
    f8 = df.iloc[full[8]]
    assert (len(f8), f8.patient_id.nunique(), int(f8.HYP.sum())) == (2129, 1854, 268)
    table = args.root / "reliability-v2/inputs/unig.csv"
    args.unig = None
    if args.stage == "classical":
        if not table.exists():
            raise FileNotFoundError(table)
        if digest(table) != "f95ab01df5c9ed329485fd811578f0c39eabb0667a36ec37c7dda427d9d8f5a5":
            raise ValueError("Unexpected Uni-G digest")
        args.unig = classical(table, df)
    freeze(
        args.cache / "protocol.json",
        dict(
            seeds=[42, 43],
            folds=list(range(1, 10)),
            calibration=9,
            threshold=7,
            historical_evaluation=8,
            site_holdout=[1, 2],
            specificity=0.9,
            primary="z+r+g versus z",
            mechanism="z+r+g versus z+r",
            permutation_seed=2026,
            version=1,
            frozen_waveform_score=True,
            grouped_draws=4000,
            classical=args.unig is not None,
        ),
    )
    clock = {}
    for seed in (42, 43):
        lock = json.loads((root / f"lock_{seed}.json").read_text())

        def old(name, seed=seed):
            return {k: load(root / f"{name}_{seed}_4", k) for k in (9, 7, 8)}

        if args.stage in ("e1", "classical"):
            run_pair(args, df, signal, f"resnet_{seed}", old("lead"), old("common"), old("record"), (lock, "common"))
        else:
            common = old("tcn")
            _, cut, method, _ = legacy(common[9], common[7])
            assert method == lock["tcn"]["method"]
            np.testing.assert_allclose(cut, lock["tcn"]["cuts"], atol=1e-12, rtol=0)
            lead, _, clock[f"tcn_{seed}"] = train_network(args.cache, df, signal, full, "tcn", "lead", seed)
            run_pair(args, df, signal, f"tcn_{seed}", lead, common)
    if args.stage == "e2":
        site = args.cache / "site-models"
        site.mkdir(exist_ok=True)
        for kind in ("resnet", "tcn"):
            parts = site_split(df)
            a, ia, clock[kind + "_site_lead"] = train_network(site, df, signal, parts, kind, "lead", 42)
            b, ib, clock[kind + "_site_common"] = train_network(site, df, signal, parts, kind, "common", 42)
            assert ia == ib
            run_pair(args, df, signal, kind + "_sites", a, b)
        atomic(args.cache / "training_cost.json", json.dumps(clock, indent=2).encode())
    evaluate(args.cache, args.output)


if __name__ == "__main__":
    main()
