"""Replay calibrated decisions for a source-locked Uni-G supervision experiment."""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from gain_reliability import logits, network, rank_matched
from paired_metrics import freeze
from unig_auxiliary import AuxiliaryResNet, scores
from voltage_reliability import (
    HYP,
    LABELS,
    MI,
    NORM,
    apply_calibrator,
    apply_norm_consistency_rule,
    classical,
    digest,
    fit_head,
    predict,
    site_split,
    threshold,
)


def load_fit(path, expected):
    if digest(path) != expected:
        raise ValueError("Frozen trained checkpoint changed")
    net = AuxiliaryResNet()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.to("mps")


def counts(y, selected):
    y = y.astype(bool)
    return dict(
        n=len(y),
        positives=int(y.sum()),
        tp=int((selected & y).sum()),
        fp=int((selected & ~y).sum()),
        fn=int((~selected & y).sum()),
    )


def calibration(raw, y, patient):
    return [fit_head(raw[:, [k]], y[:, k], patient) for k in range(len(LABELS))]


def predict_all(heads, raw):
    return np.column_stack([predict(head, raw[:, [k]]) for k, head in enumerate(heads)])


def rank_summary(y, patient, prob, fp, comparisons):
    y = y.astype(bool)
    _, groups = np.unique(patient, return_inverse=True)
    n = groups.max() + 1
    order = {name: np.argsort(-p, kind="stable") for name, p in prob.items()}
    all_counts = {name: rank_matched(y, p, fp, np.ones(len(y), int)) for name, p in prob.items()}
    rng = np.random.default_rng(2026)
    contrasts = {f"{a}_vs_{b}": [] for a, b in comparisons}
    for _ in range(4000):
        weight = np.bincount(rng.integers(n, size=n), minlength=n)[groups]
        values = {
            key: int((weight[ix] * y[ix] * ((weight[ix] * ~y[ix]).cumsum() <= fp)).sum()) for key, ix in order.items()
        }
        for a, b in comparisons:
            contrasts[f"{a}_vs_{b}"].append(values[a] - values[b])
    tail = 0.025 / (len(comparisons) * 2)
    return dict(
        fp_cap=fp,
        matched_tp=all_counts,
        patients=n.item(),
        positives=int(y.sum()),
        paired_ci={key: np.quantile(values, [tail, 1 - tail]).tolist() for key, values in contrasts.items()},
    )


def run(args):
    src = args.work / "reliability-v2/ecg"
    p42 = args.cache / "select-42/fit.json"
    p43 = args.cache / "select-43/fit.json"
    for selected in (p42, p43):
        row = json.loads(selected.read_text())
        if row["joint"]["matched_tp"] <= row["control"]["matched_tp"]:
            raise ValueError("Joint auxiliary method did not pass the paired source rule")
    final = args.cache / "refit-42"
    fit = json.loads((final / "fit.json").read_text())
    spec = json.loads((final / "protocol.json").read_text())
    for path, expected in spec["files"].items():
        if digest(Path(path)) != expected:
            raise ValueError("Frozen base input changed")
    legacy_file = src / "resnet_sites/lock.json"
    legacy = json.loads(legacy_file.read_text())
    legacy_cal = pickle.loads((src / "resnet_sites/legacy.pkl").read_bytes())
    baseline_path = src / "site-models/resnet_common_42.pt"
    base_spec = json.loads(baseline_path.with_suffix(".json").read_text())
    if spec["partitions"] | base_spec["split"] != spec["partitions"]:
        raise ValueError("Archived and auxiliary cohorts differ")
    baseline = network(42, base_spec, baseline_path)
    lead_path = src / "site-models/resnet_lead_42.pt"
    lead = network(42, json.loads(lead_path.with_suffix(".json").read_text()), lead_path)
    nets = {name: load_fit(final / f"{name}.pt", fit[name]["checkpoint"]) for name in ("control", "joint")}
    df = pd.read_parquet(args.work / "ecg/index.parquet")
    wave = np.load(args.work / "ecg/signals.npy", mmap_mode="r")
    parts = site_split(df)
    y = df[LABELS].to_numpy(dtype=int)
    patient = df.patient_id.to_numpy()
    dev, cal = parts[7], parts[9]
    x, eligible = classical(args.work / "reliability-v2/inputs/unig.csv", df)
    c = cal[eligible[cal]]
    d = dev[eligible[dev]]
    controls = {name: {} for name in nets}
    voltage_heads = {}

    def predict_raw(name, ix):
        return scores(nets[name], wave, ix, spec["scale"])

    for name in nets:
        raw = predict_raw(name, cal)
        head = calibration(raw, y[cal], patient[cal])
        dev_raw = predict_raw(name, dev)
        dev_probability = predict_all(head, dev_raw)
        control = controls[name]
        control.update(
            heads=head,
            cuts=threshold(y[dev], dev_probability).tolist(),
            dev_counts={
                label: counts(y[dev, k], dev_probability[:, k] >= threshold(y[dev], dev_probability)[k])
                for k, label in enumerate(LABELS)
            },
        )
        if name == "control":
            head = fit_head(np.c_[raw[eligible[cal], HYP], x[c]], y[c, HYP], patient[c])
            voltage_heads["fusion"] = head
            voltage_heads["fusion_cut"] = float(
                threshold(y[d, HYP][:, None], predict(head, np.c_[dev_raw[eligible[dev], HYP], x[d]])[:, None])[0]
            )
    voltage_heads["classical"] = fit_head(x[c], y[c, HYP], patient[c])
    voltage_heads["classical_cut"] = float(
        threshold(y[d, HYP][:, None], predict(voltage_heads["classical"], x[d])[:, None])[0]
    )
    lock = dict(
        method="Joint R/S amplitude and QRS duration, prespecified",
        source_selection={str(k): digest(p) for k, p in ((42, p42), (43, p43))},
        full_source=spec["partitions"]["train"],
        fit=fit,
        source_calibrators=controls,
        measured_heads=voltage_heads,
        classical_source_n={"calibration": len(c), "cutoff": len(d)},
        historical=digest(legacy_file),
        code=digest(Path(__file__)),
        exploratory_site_reuse=True,
    )
    freeze(args.lock, lock)

    noise = df[["baseline_drift", "static_noise", "burst_noise", "electrodes_problems"]].notna().any(axis=1)
    result = {}
    for site in (1, 2):
        ix = parts[site]
        raw = {name: predict_raw(name, ix) for name in nets}
        prob = {name: predict_all(controls[name]["heads"], z) for name, z in raw.items()}
        hist = predict(legacy["heads"]["common"], logits(baseline, wave, ix, base_spec["scale"])[:, [HYP]])
        legacy_decisions = apply_calibrator(legacy_cal, logits(lead, wave, ix, None)) >= legacy["legacy_cuts"]
        hist_binary = hist >= legacy["cuts"]["common"]
        disease = y[ix, HYP]
        hist_count = counts(disease, hist_binary)
        if (hist_count["fn"], hist_count["fp"]) != {1: (317, 417), 2: (144, 283)}[site]:
            raise ValueError("Historical common-scale site comparator did not replay")
        row = dict(all={}, historical_hyp=hist_count, matching_policy="patient bootstrap at fixed absolute FP quota")
        for name, p in prob.items():
            full = p >= controls[name]["cuts"]
            staged = legacy_decisions.copy()
            staged[:, HYP] = full[:, HYP]
            staged = apply_norm_consistency_rule(staged)
            row["all"][name] = {
                label: dict(counts(y[ix, k], full[:, k]), brier=float(((y[ix, k] - p[:, k]) ** 2).mean()))
                for k, label in enumerate(LABELS)
            }
            row["all"][name]["staged_normal_mi"] = {LABELS[k]: counts(y[ix, k], staged[:, k]) for k in (NORM, MI)}
        ranks = {name: p[:, HYP] for name, p in prob.items()}
        ranks["historical"] = hist
        row["matching"] = rank_summary(
            disease, patient[ix], ranks, hist_count["fp"], (("joint", "control"), ("joint", "historical"))
        )
        e = eligible[ix]
        paired_ranks = {name: v[e] for name, v in ranks.items()}
        paired_ranks["classical"] = predict(voltage_heads["classical"], x[ix[e]])
        paired_ranks["fusion"] = predict(voltage_heads["fusion"], np.c_[raw["control"][e, HYP], x[ix[e]]])
        measured = e & hist_binary & ~disease.astype(bool)
        row["eligible_for_measurements"] = rank_summary(
            disease[e], patient[ix[e]], paired_ranks, int(measured.sum()), (("joint", "classical"), ("joint", "fusion"))
        )
        row["poor_quality"] = {}
        q = noise.to_numpy()[ix]
        for name, p in ranks.items():
            cut = legacy["cuts"]["common"] if name == "historical" else controls[name]["cuts"][HYP]
            row["poor_quality"][name] = counts(disease[q], p[q] >= cut)
        result[str(site)] = row
    freeze(args.output, dict(sites=result, protocol=digest(args.lock)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "cache", "lock", "output"):
        parser.add_argument(name, type=Path)
    torch.set_num_threads(1)
    run(parser.parse_args())
