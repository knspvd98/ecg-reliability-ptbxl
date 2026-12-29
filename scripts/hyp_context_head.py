"""Test whether other waveform diagnoses can suppress false HYP alarms."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from gain_reliability import rank_matched
from hyp_hard_negatives import restore
from sklearn.model_selection import GroupKFold
from unig_auxiliary import scores, waveform_scale
from voltage_reliability import HYP, LABELS, digest, fit_head, freeze, predict, site_split, threshold

CONTEXT_COLUMNS = [HYP, *[i for i in range(len(LABELS)) if i != HYP]]


def run(args):
    index = args.work / "ecg/index.parquet"
    waveform = args.work / "ecg/signals.npy"
    old = json.loads((args.mining / "protocol.json").read_text())
    df = pd.read_parquet(index)
    wave = np.load(waveform, mmap_mode="r")
    parts = site_split(df)
    source = parts["train"]
    fold = df.strat_fold.to_numpy()
    train, valid = source[fold[source] < 6], source[fold[source] == 6]
    y = df[LABELS].to_numpy(dtype="f")
    patient = df.patient_id.to_numpy()
    if (
        old["fit"] != hashlib.sha256(train.tobytes()).hexdigest()
        or old["index"] != digest(index)
        or old["signals"] != digest(waveform)
    ):
        raise ValueError("OOF mining input differs")
    if set(patient[train]) & set(patient[valid]):
        raise ValueError("Source context development reuses training patients")
    z = np.full((len(train), len(LABELS)), np.nan)
    provenance = []
    for n, (fit, test) in enumerate(GroupKFold(2).split(train, y[train, HYP], patient[train])):
        checkpoint = args.mining / f"mining-{n}.pt"
        if set(patient[train[fit]]) & set(patient[train[test]]):
            raise ValueError("OOF context source models overlap patients")
        scale = waveform_scale(wave, train[fit])
        z[test] = scores(restore(checkpoint), wave, train[test], scale)
        provenance.append(digest(checkpoint))
    if not np.isfinite(z).all():
        raise ValueError("Missing source out-of-fold context scores")
    head = {}
    designs = {"hyp_only": [HYP], "joint_diagnoses": CONTEXT_COLUMNS}
    for name, columns in designs.items():
        head[name] = fit_head(z[:, columns], y[train, HYP], patient[train])
    control = args.control / "control.pt"
    scale = waveform_scale(wave, train)
    source_spec = json.loads((args.control / "protocol.json").read_text())
    if source_spec["partitions"]["fit"] != old["fit"] or source_spec["scale"] != scale:
        raise ValueError("Context development control fit differs from source fold")
    freeze(
        args.lock,
        dict(
            code=digest(Path(__file__)),
            data=old["index"],
            waveform=old["signals"],
            source_oof=provenance,
            source_train=old["fit"],
            waveform_model=digest(control),
            arms=head,
            arm_columns=designs,
            primary="90%-specificity HYP detection on fold 6.",
            criterion="Require more fixed-alarm HYP detections without higher HYP Brier loss.",
        ),
    )
    raw = scores(restore(control), wave, valid, scale)
    probability = {name: predict(head[name], raw[:, columns]) for name, columns in designs.items()}
    truth = y[valid, HYP].astype(bool)
    control_p = probability["hyp_only"]
    cut = threshold(truth[:, None], control_p[:, None])[0]
    fp = int((~truth & (control_p >= cut)).sum())
    observed = {
        name: dict(tp=rank_matched(truth, p, fp, np.ones(len(valid), int)), brier=float(((truth - p) ** 2).mean()))
        for name, p in probability.items()
    }
    cohort = {}
    for k in CONTEXT_COLUMNS[1:]:
        mask = y[valid, k].astype(bool)
        cohort[LABELS[k]] = {
            name: int((~truth & (p >= threshold(truth[:, None], p[:, None])[0]) & mask).sum())
            for name, p in probability.items()
        }
    new, previous = observed["joint_diagnoses"], observed["hyp_only"]
    freeze(
        args.output,
        dict(
            development=observed,
            diagnosis_counts_among_fp=cohort,
            positives=int(truth.sum()),
            n=len(truth),
            matched_fp=fp,
            lock=digest(args.lock),
            advances=new["tp"] > previous["tp"] and new["brier"] <= previous["brier"],
        ),
    )
    print(json.dumps(observed), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "mining", "control", "lock", "output"):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())
