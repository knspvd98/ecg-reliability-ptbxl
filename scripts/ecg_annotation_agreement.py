"""Falsify whether 12SL disagreement identifies unreliable unreviewed HYP labels."""

import argparse
import ast
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from disk_allowance import require_space
from repeat_ecg_projection import operating_selection
from scipy.optimize import minimize
from scipy.special import expit
from unig_source_crossfit import FOLD_BANDS
from voltage_reliability import HYP, digest, freeze, site_split

STATEMENTS = ("LVH", "LVH2", "BIVH", "RVH", "RVE+", "LAE", "RAE", "BAE")
MODES = ("frozen", "equal", "unreviewed", "shuffled", "disagreement")
VIEW = "https://physionet.org/content/ptb-xl-plus/1.0.1/"


def commercial(table, rows):
    p = pd.read_csv(table, usecols=["ecg_id", "statements_ext"]).set_index("ecg_id", verify_integrity=True)
    matched = p.reindex(rows.ecg_id).statements_ext
    if matched.isna().any():
        raise ValueError("Missing ECG-ID matched commercial statements")
    parsed = (dict(ast.literal_eval(row)) for row in matched)
    return np.array([any(row.get(code, 0.0) >= 75.0 for code in STATEMENTS) for row in parsed])


def sampling_weights(df, y, weak, seed):
    rng = np.random.default_rng(seed)
    unreviewed = ~df.validated_by_human.eq(True).to_numpy()
    disagreement = unreviewed & (y != weak)
    strata = pd.DataFrame(dict(device=df.device.to_numpy(), label=y, unreviewed=unreviewed))
    targeted = np.where(disagreement, 0.35, 1.0)
    shuffled = np.ones(len(df))
    review_only = np.ones(len(df))
    for ix in strata.groupby(["device", "label", "unreviewed"], dropna=False).indices.values():
        shuffled[ix] = rng.permutation(targeted[ix])
        review_only[ix] = targeted[ix].mean()
    return dict(equal=np.ones(len(df)), unreviewed=review_only, shuffled=shuffled, disagreement=targeted)


def offset(z, x, y, weight):
    # Retain the waveform logit as a shared offset and fit a regularized correction.
    regularization = np.full(x.shape[1], 20.0)
    regularization[0] = 0.05

    def objective(beta):
        margin = z + x @ beta
        loss = np.dot(weight, np.logaddexp(0.0, margin) - y * margin)
        return loss + 0.5 * np.dot(regularization, beta**2), (
            x.T @ (weight * (expit(margin) - y)) + regularization * beta
        )

    fit = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 300})
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x


def assess(scores, y, patient, human):
    controls = MODES[:-1]
    masks = {"all": np.ones(len(y), bool), "reviewed": human}
    observed, draws = {}, {}
    for name, mask in masks.items():
        active_y = y[mask]
        z = scores[:, mask]
        fp_cap = (~active_y).sum() // 10
        ranks = [operating_selection(active_y, arm, fp_cap) for arm in z]
        observed[name] = dict(
            n=int(mask.sum()),
            patients=len(set(patient[mask])),
            positive=int(active_y.sum()),
            models={
                key: dict(
                    tp=int((r & active_y).sum()),
                    fp=int((r & ~active_y).sum()),
                    brier=float(np.mean((expit(p) - active_y) ** 2)),
                )
                for key, r, p in zip(MODES, ranks, z, strict=False)
            },
        )
        _, g = np.unique(patient[mask], return_inverse=True)
        rng = np.random.default_rng(520)
        n = g.max() + 1
        order = np.argsort(-z, axis=1, kind="stable")
        strata = np.empty((4000, len(controls)), int)
        for _i, row in enumerate(strata):
            counts = np.bincount(rng.integers(n, size=n), minlength=n)[g]
            copies, ordered_truth = counts[order], active_y[order]
            found = (
                copies
                * ordered_truth
                * ((copies * ~ordered_truth).cumsum(axis=1) <= ((counts * ~active_y).sum() // 10))
            ).sum(axis=1)
            row[:] = found[-1] - found[:-1]
        draws[name] = strata
    return observed, draws


def run(args):
    require_space(args.work, 1_000_000)
    df_path = args.work / "ecg/index.parquet"
    df = pd.read_parquet(df_path)
    source = site_split(df)["train"]
    folds = df.strat_fold.to_numpy()[source]
    frame = df.iloc[source]
    y = frame.HYP.to_numpy(dtype=bool)
    weak = commercial(args.statements, frame)
    human = frame.validated_by_human.eq(True).to_numpy()
    prior = args.work / "plan-12w/ecg"
    features = {("-".join(map(str, band))): prior / "-".join(map(str, band)) / "features.npz" for band in FOLD_BANDS}
    freeze(
        args.cache / "protocol.json",
        dict(
            source=digest(df_path),
            source_probe=digest(prior / "protocol.json"),
            statement_sha256=digest(args.statements),
            code=digest(Path(__file__)),
            features={k: digest(p) for k, p in features.items()},
            reference=VIEW,
            statements=STATEMENTS,
            arms=MODES,
            experiment="Downweight discordance to .35 only where reference annotation was not manually validated.",
            controls="Equal weights, same mean per acquisition device and label for unreviewed, and matched shuffle within device, label and review status.",
            endpoint="HYP detections at 90% specificity on manually reviewed source ECGs; all eligible ECGs secondary.",
            advance="At least 2 percentage points more reviewed positives vs equal and shuffle, consistency over three bands, and simultaneous lower bounds above zero.",
            label_limitation="12SL includes readings such as voltage criteria. Disagreement can reflect incompatible definitions. No target labels are changed.",
        ),
    )
    report, draws = {}, {}
    for band, (key, path) in zip(FOLD_BANDS, features.items(), strict=False):
        if time.time() >= args.deadline:
            raise TimeoutError("Current usage window ended")
        keep = np.isin(folds, band)
        fitted, te = np.flatnonzero(~keep), np.flatnonzero(keep)
        if set(frame.patient_id.iloc[fitted]) & set(frame.patient_id.iloc[te]):
            raise ValueError("Cross-fold patient overlap")
        with np.load(path, allow_pickle=False) as cache:
            hidden = cache["features"]
            raw = cache["baseline"][:, HYP].astype(float)
        tr_mean = hidden[fitted].mean(0)
        tr_spread = np.maximum(hidden[fitted].std(0), 1e-4)
        x = np.column_stack([np.ones(len(y)), (hidden - tr_mean) / tr_spread])
        weights = sampling_weights(frame.iloc[fitted], y[fitted], weak[fitted], seed=244)
        payload = args.cache / f"{key}.json"
        if payload.exists():
            restored = json.loads(payload.read_text())
            models = restored["coef"]
        else:
            models = {name: offset(raw[fitted], x[fitted], y[fitted], w).tolist() for name, w in weights.items()}
            freeze(
                payload,
                dict(
                    center=tr_mean.tolist(),
                    spread=tr_spread.tolist(),
                    coef=models,
                    train=len(fitted),
                    downweighted=int((weights["disagreement"] < 1).sum()),
                ),
            )
        scores = np.stack([raw[te], *(raw[te] + x[te] @ models[k] for k in MODES[1:])])
        report[key], specific = assess(scores, y[te], frame.patient_id.to_numpy()[te], human[te])
        for cohort, samples in specific.items():
            draws[cohort] = draws.get(cohort, 0) + samples
        print(key, {m: r["tp"] for m, r in report[key]["reviewed"]["models"].items()}, flush=True)
    alpha = 0.025 / ((len(MODES) - 1) * len(draws))
    intervals = {
        key: dict(zip(MODES[:-1], np.quantile(values, [alpha, 1 - alpha], axis=0).T.tolist(), strict=False))
        for key, values in draws.items()
    }
    totals = {key: {m: sum(r[key]["models"][m]["tp"] for r in report.values()) for m in MODES} for key in draws}
    print(totals, flush=True)
    freeze(
        args.output,
        dict(
            protocol_sha256=digest(args.cache / "protocol.json"),
            development=report,
            totals=totals,
            disagreement_minus_controls=intervals,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "statements", "cache", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--deadline", type=int, required=True)
    run(parser.parse_args())
