"""Test waveform-derived QRS voltage indices as an addition to the frozen ECG score."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from beat_shape_reliability import templates
from hyp_hard_negatives import restore
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from unig_auxiliary import LEADS, scores, waveform_scale
from unig_evaluate import rank_summary
from voltage_reliability import HYP, LABELS, digest, fit_head, freeze, predict, site_split, threshold

PROXY_COLUMNS = ["cornell", "sokolow_v5", "peguero", "total_qrs_absolute_area", "cornell_area_duration", "age", "sex"]
UNIG = ["R_Amp_aVL", "S_Amp_V3", "S_Amp_V1", "R_Amp_V5", "QRS_Dur_Global"]


def derived(wave, markers, indices):
    matrix = []
    lead = {name: i for i, name in enumerate(LEADS)}
    for start in range(0, len(indices), 64):
        ix = indices[start : start + 64]
        traced, detected = templates(wave[ix], markers[ix], "aligned", 1.0)
        # Wide fixed localization window; amplitude extrema are proxies for named deflections.
        x = traced.numpy()[:, :, 20:41]
        positive = np.maximum(0, x.max(2))
        negative = np.maximum(0, -x.min(2))
        cornell = positive[:, lead["aVL"]] + negative[:, lead["V3"]]
        sokolow_v5 = negative[:, lead["V1"]] + positive[:, lead["V5"]]
        peguero = negative.max(1) + negative[:, lead["V4"]]
        energy = np.abs(np.diff(x, axis=2)).mean(axis=1)
        cdf = np.cumsum(energy, axis=1)
        duration = 10 * ((cdf <= 0.95 * cdf[:, -1:]) & (cdf >= 0.05 * cdf[:, -1:])).sum(axis=1)
        area = 10 * np.abs(x).mean(axis=1).sum(axis=1)
        out = np.column_stack([cornell, sokolow_v5, peguero, area, cornell * duration, duration])
        out[~detected.numpy()] = np.nan
        matrix.append(out)
    return np.vstack(matrix)


def run(args):
    beat = json.loads((args.beats / "protocol.json").read_text())
    path = args.beats / "beats.npy"
    index_path = args.work / "ecg/index.parquet"
    wave_path = args.work / "ecg/signals.npy"
    raw_table = args.work / "reliability-v2/inputs/unig.csv"
    if digest(path) != (args.beats / "beats.sha256").read_text() or any(
        digest(p) != beat["paths"][str(p)] for p in (index_path, wave_path, raw_table)
    ):
        raise ValueError("Beat marker inputs differ")
    df = pd.read_parquet(index_path)
    wave = np.load(wave_path, mmap_mode="r")
    source = site_split(df)["train"]
    fold = df.strat_fold.to_numpy()
    patient = df.patient_id.to_numpy()
    train, dev = source[fold[source] < 6], source[fold[source] == 6]
    if set(patient[train]) & set(patient[dev]):
        raise ValueError("QRS voltage development shares training patients")
    markers = np.full((len(df), 36), -1, dtype=np.int16)
    marker_cache = np.load(path, allow_pickle=False)
    if marker_cache.shape != (len(source), 36):
        raise ValueError("Beat source cache rows differ")
    markers[source] = marker_cache  # sorted source union in original marker export
    source_features = derived(wave, markers, source)
    features = np.full((len(df), source_features.shape[1]), np.nan)
    features[source] = source_features
    raw = (
        pd.read_csv(raw_table, usecols=["ecg_id", *UNIG])
        .set_index("ecg_id", verify_integrity=True)
        .reindex(df.ecg_id)[UNIG]
        .to_numpy()
    )
    cornell = raw[:, 0] + np.abs(raw[:, 1])
    sokolow = np.abs(raw[:, 2]) + raw[:, 3]
    measured = np.column_stack([cornell, sokolow, raw[:, 4], cornell * raw[:, 4]])
    age, sex = np.clip(df.age.to_numpy(float), 0, 90), df.sex.to_numpy(float)
    measured = np.column_stack([measured, age, sex])
    waveform = np.column_stack([features[:, :5], age, sex])
    use = (
        np.isfinite(waveform).all(1)
        & np.isfinite(measured).all(1)
        & ((np.abs(raw[:, :4]) < 20).all(1) & (raw[:, 4] > 0) & (raw[:, 4] < 400))
    )
    y = df[LABELS].to_numpy(dtype="f")
    oof = np.empty(len(train), dtype=float)
    for k, (fit, hold) in enumerate(GroupKFold(2).split(train, y[train, HYP], patient[train])):
        fit_ix, hold_ix = train[fit], train[hold]
        if set(patient[fit_ix]) & set(patient[hold_ix]):
            raise ValueError("OOF waveform model does not exclude its validation patients")
        model = restore(args.mining / f"mining-{k}.pt")
        oof[hold] = scores(model, wave, hold_ix, waveform_scale(wave, fit_ix))[:, HYP]
    control = args.control / "control.pt"
    raw_dev = scores(restore(control), wave, dev, waveform_scale(wave, train))[:, HYP]
    designs = {
        "control": (oof[:, None], raw_dev[:, None]),
        "qrs": (waveform[train], waveform[dev]),
        "measured": (measured[train], measured[dev]),
        "qrs_fusion": (np.c_[oof, waveform[train]], np.c_[raw_dev, waveform[dev]]),
        "measured_fusion": (np.c_[oof, measured[train]], np.c_[raw_dev, measured[dev]]),
    }
    take, positive = use[train], y[train, HYP]
    models = {name: fit_head(x[take], positive[take], patient[train[take]]) for name, (x, _) in designs.items()}
    freeze(
        args.lock,
        dict(
            code=digest(Path(__file__)),
            index=digest(index_path),
            wave=digest(wave_path),
            markers=digest(path),
            measured=digest(raw_table),
            control=digest(control),
            base=beat["train"],
            hypotheses=PROXY_COLUMNS,
            models=models,
            rule="Primary matched false alarms among eligible source patients. "
            "Outside eligible samples the waveform score remains the fallback.",
        ),
    )
    keep = use[dev]
    yp = y[dev, HYP].astype(bool)
    candidate = {name: predict(models[name], x[keep]) for name, (_, x) in designs.items()}
    cut = threshold(yp[keep, None], candidate["control"][:, None])[0]
    quota = int((~yp[keep] & (candidate["control"] >= cut)).sum())
    matched = rank_summary(
        yp[keep], patient[dev[keep]], candidate, quota, (("qrs_fusion", "control"), ("qrs_fusion", "measured_fusion"))
    )
    complete = dev[keep]
    correlations = {
        name: float(spearmanr(features[complete, a], measured[complete, b]).statistic)
        for name, a, b in (("cornell", 0, 0), ("sokolow_v5", 1, 1), ("qrs_duration", 5, 2))
    }
    freeze(
        args.output,
        dict(
            development=matched,
            source_waveform_proxy_correlation=correlations,
            development_total=len(dev),
            eligible=int(keep.sum()),
            excluded=int((~keep).sum()),
            calibration_source_n=int(take.sum()),
            protocol=digest(args.lock),
        ),
    )
    print(json.dumps(dict(detections=matched["matched_tp"], correlations=correlations)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "beats", "mining", "control", "lock", "output"):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())
