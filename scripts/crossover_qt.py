"""Within-subject placebo-adjusted QTcF forecasting from two public trials."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

PROTOCOLS = {
    "ecgrdvq": ("EXTRT", (0.5, 1.0, 1.5), (6.0, 7.0, 8.0)),
    "ecgdmmld": ("TRTA", (1.5, 2.0, 2.5), (6.5, 7.0, 7.5, 8.0)),
}


def run(path, protocol):
    arm, first, later = PROTOCOLS[protocol]
    d = pd.read_csv(path, encoding="latin1")
    valid = d[["RANDID", arm, "VISIT", "TPT", "RR", "QT"]].notna().all(axis=1) & (d.RR > 0) & (d.QT > 0)
    n_valid = int(valid.sum())
    d = d.loc[valid].copy()
    if d.EGREFID.duplicated().any() or not (d.BASELINE.eq("Y") == d.TPT.eq(-0.5)).all():
        raise ValueError("Unexpected trial identifiers or baseline coding")
    d["qtc"] = d.QT / (d.RR / 1000) ** (1 / 3)
    keys = ["RANDID", arm, "VISIT"]
    d = d.groupby(keys + ["TPT"], as_index=False).qtc.mean()
    baseline = d[d.TPT == -0.5].set_index(keys).qtc
    d["change"] = d.qtc - baseline.reindex(pd.MultiIndex.from_frame(d[keys])).to_numpy()
    if d[["RANDID", arm, "TPT"]].duplicated().any():
        raise ValueError("Repeated regimen at the same nominal time")
    placebo = d[d[arm] == "Placebo"].set_index(["RANDID", "TPT"]).change
    d["dd"] = d.change - placebo.reindex(pd.MultiIndex.from_frame(d[["RANDID", "TPT"]])).to_numpy()
    active = d[d[arm] != "Placebo"].dropna(subset=["dd"])
    groups = [f for _, f in active.groupby(keys) if set(first + later) <= set(f.TPT)]
    data = []
    for f in groups:
        f = f.set_index("TPT")
        early = f.loc[list(first), "dd"].mean()
        for t in later:
            data.append((f.RANDID.iloc[0], f[arm].iloc[0], t, early, f.loc[t, "dd"]))
    table = pd.DataFrame(data, columns=["subject", "arm", "time", "early", "dd"])
    table["time_only"] = np.nan
    table["population"] = np.nan
    table["early_updated"] = np.nan
    for subject in table.subject.unique():
        train = table[table.subject != subject]
        test = table[table.subject == subject]
        pop = train.groupby(["arm", "time"]).dd.mean()
        train_mean = pop.reindex(pd.MultiIndex.from_frame(train[["arm", "time"]])).to_numpy()
        test_mean = pop.reindex(pd.MultiIndex.from_frame(test[["arm", "time"]])).to_numpy()
        # Within-regimen residual update. Penalty has units of ms squared.
        early_mean = train.groupby("arm").early.mean()
        x = train.early - train.arm.map(early_mean)
        model = Ridge(alpha=100, fit_intercept=False).fit(x.to_numpy()[:, None], train.dd - train_mean)
        table.loc[test.index, "population"] = test_mean
        table.loc[test.index, "time_only"] = test.time.map(train.groupby("time").dd.mean())
        table.loc[test.index, "early_updated"] = test_mean + model.predict(
            (test.early - test.arm.map(early_mean)).to_numpy()[:, None]
        )
    cols = ["time_only", "population", "early_updated"]
    errors = table[cols].sub(table.dd, axis=0).abs()
    by = errors.groupby(table.subject).mean()
    delta = by.early_updated - by.population
    sample = np.random.default_rng(19).choice(delta.to_numpy(), (5000, len(delta)))
    return dict(
        protocol=protocol,
        valid_ecgs=n_valid,
        observed_subjects=int(d.RANDID.nunique()),
        complete_subjects=len(by),
        complete_active_periods=len(groups),
        forecast_windows=len(table),
        subjects_by_arm=table.groupby("arm").subject.nunique().to_dict(),
        early_hours=first,
        later_hours=later,
        subject_mae_ms=by.mean().to_dict(),
        early_minus_population_ci_ms=np.quantile(sample.mean(1), [0.025, 0.975]).tolist(),
        subjects_improved=int((delta < 0).sum()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps({k: run(args.directory / f"{k}.csv", k) for k in PROTOCOLS}, indent=2, allow_nan=False))
