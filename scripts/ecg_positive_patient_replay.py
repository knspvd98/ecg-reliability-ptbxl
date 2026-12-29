"""Recompute distinct HYP patient detections from the saved source projections."""

from pathlib import Path

import numpy as np
import pandas as pd
from paired_metrics import freeze
from voltage_reliability import HYP, digest, site_split

base = Path("work/plan-12w/ecg")
frame = pd.read_parquet("work/ecg/index.parquet")
source = frame.iloc[site_split(frame)["train"]]
arms = ("frozen", "plain", "shuffled", "stable")
metrics = np.zeros(4, dtype=int)
samples = np.zeros((4000, 3), int)
rng = np.random.default_rng(328)

for key, band in (("1-2", (1, 2)), ("3-4", (3, 4)), ("5-6", (5, 6))):
    val = source[source.strat_fold.isin(band)]
    truth = val.HYP.to_numpy(bool)
    _, group = np.unique(val.patient_id, return_inverse=True)
    n = int(group.max()) + 1
    ranks = [np.argsort(-np.load(base / key / f"{mode}.npy")[:, HYP], kind="stable") for mode in arms]

    def confirmed(mult, group=group, truth=truth, ranks=ranks, n=n):
        quota = (mult[group] * ~truth).sum() // 10
        found = []
        for rank in ranks:
            copies = mult[group[rank]]
            y = truth[rank]
            active = y & ((copies * ~y).cumsum() <= quota)
            patients = np.zeros(n, int)
            np.maximum.at(patients, group[rank][active], copies[active])
            found.append(patients.sum())
        return np.array(found)

    metrics += confirmed(np.ones(n, int))
    for row in samples:
        weights = np.bincount(rng.integers(n, size=n), minlength=n)
        values = confirmed(weights)
        row += (values[1] - values[0], values[3] - values[1], values[3] - values[2])

alpha = 0.025 / 3
names = ("plain_minus_frozen", "stable_minus_plain", "stable_minus_shuffled")
freeze(
    Path("outputs/plan-12w/ecg-positive-patients.json"),
    dict(
        outcome="Distinct patients with at least one detected HYP-positive ECG, fixed 90% record-level specificity per source fold band",
        status="Secondary analysis of previously exposed source folds; conditions on the fitted models",
        source_lock=digest(base / "protocol.json"),
        patients_detected={k: int(v) for k, v in zip(arms, metrics, strict=False)},
        comparisons=dict(zip(names, np.quantile(samples, [alpha, 1 - alpha], axis=0).T.tolist(), strict=False)),
    ),
)
