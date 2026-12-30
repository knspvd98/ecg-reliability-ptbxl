"""Patient-level, fixed-quota EchoNext-Mini comparison on preselected blocks."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from echonext_wall_thickness import METADATA_SHA, splits
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["age_at_ecg", "sex", "atrial_rate", "ventricular_rate", "pr_interval", "qrs_duration", "qt_corrected"]
COMPONENTS = [
    "lvef_lte_45",
    "lvwt_gte_13",
    *[
        f"{valve}_{condition}_moderate_or_greater"
        for valve, condition in [
            ("aortic", "stenosis"),
            ("aortic", "regurgitation"),
            ("mitral", "regurgitation"),
            ("tricuspid", "regurgitation"),
            ("pulmonary", "regurgitation"),
        ]
    ],
    "rv_systolic_dysfunction_moderate_or_greater",
    "pericardial_effusion_moderate_large",
    "pasp_gte_45",
    "tr_max_gte_32",
]
TARGET = "shd_moderate_or_greater_flag"


def pilot_rows(n, count):
    edges = np.linspace(0, n, count // 16 + 1, dtype=int)
    return np.concatenate([np.arange(start, start + 16) for start in (edges[:-1] + edges[1:] - 16) // 2])


def columns(frame):
    x = frame[FEATURES].copy()
    x["sex"] = x.sex.astype("string").str.lower().map({"male": 1.0, "female": 0.0})
    return x.to_numpy(dtype=float, na_value=np.nan)


def diagnostics(y, score):
    return dict(
        n=len(y),
        positives=int(y.sum()),
        auroc=roc_auc_score(y, score),
        ap=average_precision_score(y, score),
        brier=float(np.mean((y - score) ** 2)),
    )


def load_scores(path, split, n, count):
    files = sorted(path.glob(f"{split}-*.npz"))
    if not files:
        raise ValueError(f"Incomplete {split} Mini score cache")
    blocks = []
    for f in files:
        with np.load(f, allow_pickle=False) as data:
            blocks.append((data["rows"], data["scores"]))
    rows = np.concatenate([row for row, _ in blocks])
    edges = np.linspace(0, n, count // 64 + 1, dtype=int)
    expected = np.concatenate([np.arange(start, start + 64) for start in (edges[:-1] + edges[1:] - 64) // 2])
    score = np.concatenate([s for _, s in blocks])
    order = np.argsort(rows)
    if not np.array_equal(rows[order], expected) or score.shape != (count, 12):
        raise ValueError("Mismatched row selection or shape")
    if not np.isfinite(score).all() or np.any((score < 0) | (score > 1)):
        raise ValueError("Invalid probabilities")
    return rows[order], score[order]


def evaluate(labels, scores, quota, multiplicity=None):
    n = len(labels)
    if multiplicity is None:
        multiplicity = np.ones(n, dtype=int)
    k = int(quota * multiplicity.sum())
    order = np.argsort(-scores, kind="stable")
    counts = multiplicity[order]
    selected = np.clip(k - np.r_[0, counts.cumsum()[:-1]], 0, counts)
    positive = labels == 1
    available = multiplicity @ positive
    detected = selected @ positive[order]
    coverage = np.divide(detected, available, out=np.full(len(available), np.nan), where=available > 0)
    macro = coverage[1:].mean() if len(coverage) >= 3 else np.nan
    return np.array([100 * detected[0] / k, macro * 100]), dict(
        slots=k,
        detected=detected.tolist(),
        available=available.tolist(),
        coverage=[float(v) if np.isfinite(v) else None for v in coverage],
    )


def mix(score, prevalence, weight):
    main = rankdata(score[:, -1])
    if len(prevalence) < 2:
        return main
    component = rankdata((score[:, :-1] / prevalence).sum(axis=1))
    return (1 - weight) * main + weight * component


def run(args):
    if hashlib.sha256(args.metadata.read_bytes()).hexdigest() != METADATA_SHA:
        raise ValueError("Metadata fingerprint mismatch")
    data = splits(pd.read_csv(args.metadata, low_memory=False))
    train = data["train"].dropna(subset=[TARGET])
    weights = 1 / train.groupby("patient_key").patient_key.transform("size")
    weights = weights.to_numpy() / weights.mean()
    x, y = columns(train), train[TARGET].to_numpy(dtype=int)
    models = {
        "logistic": make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression()),
        "boosting": HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, random_state=42),
    }
    models["logistic"].fit(x, y, logisticregression__sample_weight=weights)
    models["boosting"].fit(x, y, sample_weight=weights)
    val = data["val"].dropna(subset=[TARGET])
    output = {
        "scope": "retrospective cohort with echocardiograms",
        "validation": {
            name: diagnostics(val[TARGET].to_numpy(dtype=int), m.predict_proba(columns(val))[:, 1])
            for name, m in models.items()
        },
    }
    if args.table_test:
        best = max(models, key=lambda name: output["validation"][name]["ap"])
        test = data["test"]
        rows = np.arange(len(test))
        # Reserve the independently selected waveform block for the Mini comparison.
        edges = np.linspace(0, len(test), 1024 // 64 + 1, dtype=int)
        reserved = np.concatenate([np.arange(a, a + 64) for a in (edges[1:] + edges[:-1] - 64) // 2])
        keep = ~np.isin(rows, np.r_[reserved, pilot_rows(len(test), 256)])
        test = test.loc[keep].dropna(subset=[TARGET])
        target = test[TARGET].to_numpy(dtype=int)
        output["tabular_only_test"] = {"selected_on_validation": best, "results": {}}
        for name, model in models.items():
            prob = model.predict_proba(columns(test))[:, 1]
            counts = {str(quota): evaluate(target[:, None], prob, quota)[1] for quota in (0.05, 0.10, 0.20)}
            output["tabular_only_test"]["results"][name] = dict(diagnostics(target, prob), quotas=counts)
    if args.scores is None and not args.tabular_frontier:
        return output
    columns_y = [TARGET, *[f"{name}_flag" for name in COMPONENTS]]
    if args.tabular_frontier:
        component_models = []
        for name in columns_y[1:]:
            known = train[name].isin([0, 1]).to_numpy()
            model = make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression())
            model.fit(
                x[known], train[name].to_numpy(dtype=float)[known], logisticregression__sample_weight=weights[known]
            )
            component_models.append(model)

        def probabilities(frame):
            features = columns(frame)
            return np.column_stack([m.predict_proba(features)[:, 1] for m in [*component_models, models["boosting"]]])

        val_rows = np.arange(len(data["val"]))
        val_score = probabilities(data["val"])
    else:
        val_rows, val_score = load_scores(args.scores, "val", len(data["val"]), 512)
    val_labels = data["val"].iloc[val_rows][columns_y].to_numpy(dtype=float)
    keep = np.isin(val_labels[:, 0], [0, 1])
    val_labels, val_score = val_labels[keep], val_score[keep]
    patient_positive = train.groupby("patient_key")[columns_y[1:]].mean()
    prevalence = patient_positive.mean().to_numpy()
    component = np.flatnonzero(((val_labels[:, 1:] == 1).sum(axis=0) >= 50) & (prevalence > 0))
    risks = prevalence[component]
    vol = val_score[:, [*component, 11]]
    labs = val_labels[:, [0, *(component + 1)]]
    grid = np.linspace(0, 1, 11) if len(component) >= 2 else np.array([0.0])
    values = np.array([evaluate(labs, mix(vol, risks, w), 0.10)[0] for w in grid])
    picked = [0]
    if len(grid) > 1:
        picked.append(len(grid) - 1)
        span = np.abs(values[-1] - values[0])
        # An endpoint tie can hide an interior weight that improves both objectives.
        span = np.where(span > 0, span, np.ptp(values, axis=0))
        varying = span > 0
        nondominated = [
            i for i, v in enumerate(values) if not np.any(np.all(values >= v, axis=1) & np.any(values > v, axis=1))
        ]
        internal = [i for i in nondominated if 0 < i < len(grid) - 1]
        if internal and varying.any():
            minimum = np.minimum(values[0], values[-1])
            picked.append(max(internal, key=lambda i: ((values[i, varying] - minimum[varying]) / span[varying]).min()))
    names = [COMPONENTS[i] for i in component]
    correction = None
    correction_report = None
    if not args.tabular_frontier:

        def transform(prob):
            prob = np.clip(prob, 1e-6, 1 - 1e-6)
            return np.log(prob / (1 - prob))

        y_dev = labs[:, 0].astype(int)
        heldout = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        correction = make_pipeline(StandardScaler(), LogisticRegression(C=1.0))
        features = transform(val_score)
        prediction = cross_val_predict(correction, features, y_dev, cv=heldout, method="predict_proba")[:, 1]
        correction_report = {
            "original": diagnostics(y_dev, val_score[:, -1]),
            "out_of_fold": diagnostics(y_dev, prediction),
        }
        correction.fit(features, y_dev)
    protocol = {
        "kind": "tabular_only" if args.tabular_frontier else "echonext_mini",
        "val_scores_sha256": hashlib.sha256(val_score.tobytes()).hexdigest(),
        "components": names,
        "prevalence": risks.tolist(),
        "weights": grid[picked].tolist(),
        "quotas": [0.05, 0.10, 0.20],
        "draws": 4000,
        "val_grid": [
            [float(w), *[float(v) if np.isfinite(v) else None for v in pair]]
            for w, pair in zip(grid, values, strict=False)
        ],
    }
    if correction_report is not None:
        protocol["composite_correction"] = correction_report
    lock = args.output.with_suffix(".lock.json")
    serialized = json.dumps(protocol, indent=2)
    if lock.exists() and lock.read_text() != serialized:
        raise ValueError("Changed validation protocol")
    if not lock.exists():
        with lock.open("x") as f:
            f.write(serialized)
    if args.lock_only:
        return None
    test = data["test"]
    if args.tabular_frontier:
        # This complement has already been examined for the composite tabular baseline.
        # Keep the Mini comparison cohort separate.
        edges = np.linspace(0, len(test), 1024 // 64 + 1, dtype=int)
        reserved = np.concatenate([np.arange(a, a + 64) for a in (edges[1:] + edges[:-1] - 64) // 2])
        rows = np.setdiff1d(np.arange(len(test)), reserved)
        score = probabilities(test.iloc[rows])
    else:
        rows, score = load_scores(args.scores, "test", len(test), 1024)
    keep = ~np.isin(rows, pilot_rows(len(test), 256))
    subset = test.iloc[rows[keep]]
    full_score = score[keep]
    score = full_score[:, [*component, 11]]
    labs = subset[columns_y].to_numpy(dtype=float)[:, [0, *(component + 1)]]
    known = np.isin(labs[:, 0], [0, 1])
    subset, score, labs = subset.iloc[known], score[known], labs[known]
    best = max(models, key=lambda name: output["validation"][name]["ap"])
    arms = {f"w_{grid[i]:.1f}": mix(score, risks, grid[i]) for i in picked}
    if not args.tabular_frontier:
        arms[best] = models[best].predict_proba(columns(subset))[:, 1]
        arms["component_correction"] = correction.predict_proba(transform(full_score[known]))[:, 1]
    baseline = "boosting" if args.tabular_frontier else "Mini"
    output["test"] = {
        "patient_count": len(labs),
        "scores_sha256": hashlib.sha256(score.tobytes()).hexdigest(),
        "ranking": {
            baseline: diagnostics(labs[:, 0], score[:, -1]),
            **{name: diagnostics(labs[:, 0], m.predict_proba(columns(subset))[:, 1]) for name, m in models.items()},
        },
    }
    rng = np.random.default_rng(42)
    boot = rng.multinomial(len(labs), np.full(len(labs), 1 / len(labs)), size=4000)
    for quota in protocol["quotas"]:
        summary = {}
        ref = np.array([evaluate(labs, arms["w_0.0"], quota, mult)[0] for mult in boot]) if quota == 0.10 else None
        for arm, prediction in arms.items():
            value, counts = evaluate(labs, prediction, quota)
            entry = dict(
                counts, cases_per_100=value[0], macro_recall_pct=float(value[1]) if np.isfinite(value[1]) else None
            )
            if ref is not None and arm != "w_0.0":
                delta = np.array([evaluate(labs, prediction, quota, mult)[0] for mult in boot]) - ref
                alpha = 0.05 / (2 * (len(arms) - 1))
                entry["delta_ci_simultaneous"] = [
                    np.quantile(s[np.isfinite(s)], [alpha / 2, 1 - alpha / 2]).tolist()
                    if np.isfinite(s).any()
                    else None
                    for s in delta.T
                ]
            summary[arm] = entry
        output["test"][str(quota)] = summary
    output["protocol"] = protocol
    return output


def digest_set(folder, split):
    digest = hashlib.sha256()
    for path in sorted(folder.glob(f"{split}-*.npz")):
        digest.update(path.read_bytes())
    return digest.hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("metadata", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--table-test", action="store_true")
    parser.add_argument("--tabular-frontier", action="store_true")
    parser.add_argument(
        "--lock-only", action="store_true", help="Write the validation protocol before reading test scores"
    )
    options = parser.parse_args()
    if options.lock_only and (options.scores is None or options.table_test or options.tabular_frontier):
        parser.error("--lock-only requires the Mini score cache")
    if options.output.exists():
        raise FileExistsError(options.output)
    result = run(options)
    if result is not None:
        with options.output.open("x") as file:
            file.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
