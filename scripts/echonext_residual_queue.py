"""Patient-cross-fitted ECG waveform corrections to component-level tabular risk."""

import argparse
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from disk_allowance import require_space
from echonext_qrs_morphology import gather
from echonext_wall_thickness import METADATA_SHA, splits
from paired_metrics import freeze
from scipy.optimize import linear_sum_assignment, minimize
from scipy.special import expit, logit
from shd_offset import sha
from shd_screening import COMPONENTS, TARGET, columns, load_scores
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

PAPER = "https://www.nature.com/articles/s41586-025-09227-0"
ENDPOINTS = (TARGET, *(f"{name}_flag" for name in COMPONENTS))
ARMS = ("table", "wave_only", "direct_fusion", "residual", "shuffled_residual", "mini")
CAPACITIES = (0.05, 0.10, 0.20)
PRIVATE = Path.home() / ".local/share/mimic-mini-echo-1.0.1"


def log_odds(probability):
    return logit(probability.clip(0.0001, 0.9999))


def weight(groups):
    _, inv, size = np.unique(groups, return_inverse=True, return_counts=True)
    w = 1.0 / size[inv]
    return w / w.mean()


def shuffle_wave(signal, risk, patient, seed):
    """Derange different patients within neighboring table-risk bins."""
    rng = np.random.default_rng(seed)
    order = np.argsort(risk, kind="stable")
    permutation = np.empty(len(signal), dtype=int)
    for ix in np.array_split(order, max(1, len(order) // 24)):
        within_patient = patient[ix, None] == patient[ix][None, :]
        distance = np.abs(risk[ix, None] - risk[ix][None, :])
        rows, cols = linear_sum_assignment(within_patient * 1e6 + distance + rng.uniform(0, 0.05, distance.shape))
        permutation[ix[rows]] = ix[cols]
    if np.any(patient == patient[permutation]):
        raise ValueError("Risk-matched permutation retained a patient")
    return signal[permutation], float(np.mean(np.abs(expit(risk) - expit(risk[permutation]))))


def offset_fit(x, y, offset, groups, penalty=12.0):
    scaler = StandardScaler().fit(x)
    encoded = np.column_stack([np.ones(len(x)), scaler.transform(x)])
    weights = weight(groups)
    regularizer = np.full(encoded.shape[1], penalty)
    regularizer[0] = 0.1

    def objective(beta):
        z = offset + encoded @ beta
        value = np.dot(weights, np.logaddexp(0.0, z) - y * z) + 0.5 * np.dot(regularizer, beta**2)
        gradient = encoded.T @ (weights * (expit(z) - y)) + regularizer * beta
        return value, gradient

    opt = minimize(
        objective, np.zeros(encoded.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 300, "gtol": 1e-6}
    )
    if not opt.success:
        raise RuntimeError(opt.message)
    return dict(center=scaler.mean_.tolist(), scale=scaler.scale_.tolist(), coef=opt.x.tolist())


def correction(model, x):
    coef = np.asarray(model["coef"])
    return coef[0] + ((x - model["center"]) / model["scale"]) @ coef[1:]


def tabular_fit(x, y, groups, train):
    observed = train[np.isin(y[train], [0, 1])]
    model = HistGradientBoostingClassifier(
        max_iter=50, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=4.0, random_state=42
    )
    model.fit(x[observed], y[observed], sample_weight=weight(groups[observed]))
    return model


def table_predictions(x, y, groups, folds, source_rows, dev, model_path, deadline):
    observed = np.arange(len(y))
    oof = np.full(len(source_rows), np.nan)
    for train, val in folds:
        if time.time() >= deadline:
            raise TimeoutError("Current usage window ended")
        use = np.isin(source_rows, val, assume_unique=True)
        if use.any():
            model = tabular_fit(x, y, groups, train)
            oof[use] = log_odds(model.predict_proba(x[source_rows[use]])[:, 1])
    final = tabular_fit(x, y, groups, observed)
    if not np.isfinite(oof).all():
        raise ValueError("Missing out-of-fold baseline")
    partial = model_path.with_suffix(".partial")
    joblib.dump(final, partial, compress=3)
    os.chmod(partial, 0o600)
    partial.replace(model_path)
    return oof, log_odds(final.predict_proba(dev)[:, 1])


def queue(order, n, weights, fraction):
    slots = max(1, int(fraction * weights.sum()))
    counts = weights[order]
    selected = np.clip(slots - (counts.cumsum() - counts), 0, counts)
    membership = np.zeros(n, int)
    membership[order] = selected
    return membership, slots


def report(predictions, raw_y):
    # Broad SHD defines eligibility for the common queue, component availability is carried alongside.
    active = np.isin(raw_y[:, 0], [0, 1])
    known = np.isin(raw_y[active], [0, 1])
    positive = raw_y[active] == 1
    select = {name: value[active] for name, value in predictions.items()}
    orders = {name: np.argsort(-value[:, 0], kind="stable") for name, value in select.items()}
    n = len(positive)
    ones = np.ones(n, int)
    outcomes = {}
    for name, order in orders.items():
        point = {}
        for fraction in CAPACITIES:
            selected, slots = queue(order, n, ones, fraction)
            table, _ = queue(orders["table"], n, ones, fraction)
            gained, displaced = (np.maximum(selected - table, 0), np.maximum(table - selected, 0))
            point[str(fraction)] = dict(
                slots=slots,
                detected=(selected @ positive).tolist(),
                available=(ones @ known).tolist(),
                positives=(ones @ positive).tolist(),
                missed=((ones - selected) @ positive).tolist(),
                added_vs_table=(gained @ positive).tolist(),
                displaced_vs_table=(displaced @ positive).tolist(),
            )
        point["brier"] = np.divide(((select[name] - positive) ** 2 * known).sum(0), known.sum(0)).tolist()
        outcomes[name] = point
    controls = [name for name in select if name != "residual"]
    rng = np.random.default_rng(324)
    differences = np.empty((4000, len(controls)), int)
    for _i, draw in enumerate(differences):
        counts = np.bincount(rng.integers(n, size=n), minlength=n)
        arm = {name: queue(order, n, counts, 0.10)[0] @ positive[:, 0] for name, order in orders.items()}
        draw[:] = [arm["residual"] - arm[name] for name in controls]
    quantiles = 0.025 / len(controls)
    intervals = dict(
        zip(controls, np.quantile(differences, [quantiles, 1 - quantiles], axis=0).T.tolist(), strict=False)
    )
    return dict(cohort=n, outcomes=outcomes, residual_minus_controls=intervals)


def run(args):
    require_space(args.work, 12_000_000)
    if sha(args.metadata) != METADATA_SHA:
        raise ValueError("Unexpected EchoNext metadata")
    data = splits(pd.read_csv(args.metadata, low_memory=False))
    args.private_cache = PRIVATE / "echonext-qrs-checkpoints"
    args.protocol = args.work / "sustained-campaign/shd/qrs-morphology-v2.lock.json"
    source = gather(args, None, data["train"], "train", None)
    dev = gather(args, None, data["val"], "val", None)
    if not source["good"].all() or not dev["good"].all():
        raise ValueError("Expected complete waveform features on matched patients")
    ids, mini = load_scores(args.work / "shd-screening-v1/mini-scores", "val", len(data["val"]), 512)
    idx = np.concatenate([np.arange(a, b) for a, b in dev["ranges"]])
    match = np.searchsorted(ids, idx)
    if not np.array_equal(ids[match], idx):
        raise ValueError("Mini must cover the exact assessment patients")
    preds = {name: [] for name in ARMS[:-1]}
    mini = mini[match][:, [len(ENDPOINTS) - 1, *range(len(ENDPOINTS) - 1)]]
    base = columns(data["train"])
    dv = columns(dev["rows"])
    y = data["train"][list(ENDPOINTS)].to_numpy(dtype=float)
    ref = dev["rows"][list(ENDPOINTS)].to_numpy(dtype=float)
    patient = data["train"].patient_key.to_numpy()
    ds_patient = dev["rows"].patient_key.to_numpy()
    rows = np.concatenate([np.arange(a, b) for a, b in source["ranges"]])
    folds = list(GroupKFold(4).split(base, groups=patient))
    private = PRIVATE / "plan-12w-residual"
    private.mkdir(mode=0o700, exist_ok=True)
    protocol = args.cache / "protocol.json"
    freeze(
        protocol,
        dict(
            metadata=METADATA_SHA,
            source_lock=sha(args.protocol),
            wave_source=source["blocks"],
            wave_val=dev["blocks"],
            source_n=len(rows),
            source_unique_patients=len(set(patient[rows])),
            val_n=len(dv),
            code=sha(Path(__file__)),
            reference=PAPER,
            endpoints=ENDPOINTS,
            arms=ARMS,
            development="Official val, previously exposed. Full-trace lead amplitudes only, with no echo values in covariates.",
            primary="Broad SHD true positives at 10% referrals. 5% and 20% and component drops are secondary.",
            minimum="Two additional cases vs Mini, table and direct fusion, positive simultaneous bounds vs table and shuffle, and at most one loss per component.",
            fixed_combination="Broad composite model ranks the queue; all component heads use separate offsets. A descriptive trade-off curve cannot select the model.",
            shuffle="One independent between-patient waveform assignment within sorted blocks of 24+ neighboring broad table risks. Performed separately in fit and development.",
            regularization=12.0,
            bootstrap_draws=4000,
            paired_controls=len(ARMS) - 1,
        ),
    )
    for k, endpoint in enumerate(ENDPOINTS):
        if time.time() >= args.deadline:
            raise TimeoutError("Current usage window ended")
        model_path = private / f"{k}-table.joblib"
        score_path = private / f"{k}-scores.npz"
        endpoint_path = private / f"{k}-model.json"
        signals, dev_signals = source["amp"], dev["amp"]
        fill = np.nanmedian(base, axis=0)
        fit_tab = np.column_stack([np.where(np.isfinite(base[rows]), base[rows], fill), ~np.isfinite(base[rows])])
        dev_tab = np.column_stack([np.where(np.isfinite(dv), dv, fill), ~np.isfinite(dv)])
        if score_path.exists() and endpoint_path.exists():
            model = json.loads(endpoint_path.read_text())
            if model["protocol"] != sha(protocol) or model["table_sha256"] != sha(model_path):
                raise ValueError("Structural checkpoint provenance changed")
            with np.load(score_path, allow_pickle=False) as cached:
                local = {name: cached[name] for name in ARMS[:-1]}
                if k == 0:
                    shuffled, train_gap = shuffle_wave(signals, cached["oof"], patient[rows], 711)
                    shuffled_dev, val_gap = shuffle_wave(dev_signals, cached["tab"], ds_patient, 712)
        else:
            tab_oof, tab_dev = table_predictions(base, y[:, k], patient, folds, rows, dv, model_path, args.deadline)
            if k == 0:
                shuffled, train_gap = shuffle_wave(signals, tab_oof, patient[rows], 711)
                shuffled_dev, val_gap = shuffle_wave(dev_signals, tab_dev, ds_patient, 712)
            eligible = np.isin(y[rows, k], [0, 1])
            raw = y[rows, k][eligible]
            groups = patient[rows][eligible]
            zeros = np.zeros(len(raw))
            model = dict(
                protocol=sha(protocol),
                table_sha256=sha(model_path),
                endpoint=endpoint,
                positives=int(raw.sum()),
                known=len(raw),
                table_impute=fill.tolist(),
            )
            specs = dict(
                wave_only=(signals, dev_signals, zeros, 0.0),
                direct_fusion=(
                    np.column_stack([fit_tab, signals]),
                    np.column_stack([dev_tab, dev_signals]),
                    zeros,
                    0.0,
                ),
                residual=(signals, dev_signals, tab_oof[eligible], tab_dev),
                shuffled_residual=(shuffled, shuffled_dev, tab_oof[eligible], tab_dev),
            )
            local = {"table": expit(tab_dev)}
            for name, (x_train, x_dev, baseline, out_base) in specs.items():
                coef = offset_fit(x_train[eligible], raw, baseline, groups)
                model[name] = coef
                local[name] = expit(out_base + correction(coef, x_dev))
            freeze(endpoint_path, model)
            partial = score_path.with_suffix(".partial")
            with os.fdopen(os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as stream:
                np.savez_compressed(stream, oof=tab_oof, tab=tab_dev, **local)
            partial.replace(score_path)
        for name, score in local.items():
            preds[name].append(score)
        print(endpoint, "fit saved", flush=True)
    preds = {name: np.column_stack(scores) for name, scores in preds.items()}
    preds["mini"] = mini
    final = report(preds, ref)
    primary = final["outcomes"]["residual"]["0.1"]
    print("10% confirmed cases", {k: v["0.1"]["detected"][0] for k, v in final["outcomes"].items()}, flush=True)
    from scipy.stats import rankdata

    main = preds["residual"][:, 0]
    comp = preds["residual"][:, 1:]
    macro = rankdata(comp, axis=0).mean(axis=1)
    curve = []
    for w in (0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0):
        ranked = (1 - w) * rankdata(main) + w * macro
        selected = np.argsort(-ranked, kind="stable")[: len(ranked) // 10]
        curve.append(dict(component_weight=w, detected=(ref[selected] == 1).sum(axis=0).tolist()))
    freeze(
        args.output,
        dict(
            protocol_sha256=sha(protocol),
            endpoints=ENDPOINTS,
            **final,
            risk_match=dict(mean_absolute_probability_difference_train=train_gap, development=val_gap),
            descriptive_tradeoffs=curve,
            fit_hashes={p.name: sha(p) for p in sorted(private.glob("*-model.json"))},
            measured_positives_in_waveform_train={k: int((y[rows, i] == 1).sum()) for i, k in enumerate(ENDPOINTS)},
            component_positives_in_assessment=primary["positives"],
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "metadata", "cache", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--deadline", required=True, type=int)
    with threadpool_limits(limits=1):
        run(parser.parse_args())
