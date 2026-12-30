"""Replay the paired 100 Hz protocol without training neural networks."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from paired_metrics import compare, freeze, interval, metrics, threshold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ecg_reliability.calibration.apply import apply_calibrator, cross_fit, select_best_method
from ecg_reliability.calibration.evidence import held_out_rows, read_bundle, validate
from ecg_reliability.data.labels import TARGET_LABELS
from ecg_reliability.evaluation.calibration_metrics import compute_calibration_report
from ecg_reliability.evaluation.thresholding import sigmoid

METHODS = ["scalar_temperature", "vector_temperature", "platt", "isotonic"]
SHIFTS = ["clean", "limb", "single", "chest", "electrode"]


def external(root):
    data = pd.read_csv(root / "external/resnet1d/external_binary_predictions.csv")
    out = {}
    for site, g in data.groupby("source"):
        y = g.binary_abnormal_label.to_numpy()[:, None]
        out[site] = {
            k: metrics(y, g[[k]].to_numpy(), ["abnormal"])["abnormal"]
            for k in ["p_abnormal_max", "p_abnormal_not_norm", "p_abnormal_mean_abnormal"]
        }
        out[site]["prevalence"] = float(y.mean())
        out[site]["constant_brier"] = float(y.var())
    return out


def historical_table(root, index):
    """Reconstruct legacy Table 3 from paired predictions without changing its selection."""
    rows = []
    for row in pd.read_csv(root / "tables/table_3_calibration_comparison.csv").itertuples():
        pred = root / "predictions" / row.model
        raw = read_bundle(pred / "raw/test")
        paired = read_bundle(pred / "calibrated" / row.method / "test")
        for key in ("ecg_ids", "labels", "logits"):
            np.testing.assert_array_equal(raw[key], paired[key])
        labels = index.set_index("ecg_id").loc[paired["ecg_ids"]]
        np.testing.assert_array_equal(labels[TARGET_LABELS].values, paired["labels"])
        if not labels.strat_fold.eq(10).all() or len(set(paired["ecg_ids"])) != int((index.strat_fold == 10).sum()):
            raise ValueError("Legacy cohort mismatch")
        val = json.loads((root / "calibration" / row.model / "reports.json").read_text())
        if not np.isclose(val[row.method]["macro_brier"], row.macro_brier, atol=1e-12, rtol=0):
            raise ValueError("Unknown historical score provenance")
        report = compute_calibration_report(paired["labels"], paired["probabilities"])
        rows.append(
            dict(
                model=row.model,
                method=row.method,
                legacy_selected=bool(row.selected_best_method),
                archived_fit_brier=row.macro_brier,
                split="test",
                **{k: v for k, v in report.items() if k.startswith("macro_")},
            )
        )
    return pd.DataFrame(rows)


def legacy(root, replay):
    index = pd.read_parquet(root / "index/ptbxl_index.parquet")
    historical_table(root, index).to_csv(replay / "historical_table_3.csv", index=False)
    pred = replay / "predictions/resnet1d"
    dest = replay / "calibration/resnet1d"
    rows = held_out_rows(dest, pred)
    raw = read_bundle(pred / "raw/test")
    patient = validate(raw, index, "test")
    y = raw["labels"]
    methods = {}
    for row in rows:
        k = row["method"]
        p = np.load(pred / "calibrated" / k / "test/probabilities.npy")
        delta = ((p - y) ** 2 - (raw["probabilities"] - y) ** 2).mean(1)
        methods[k] = dict(scores=metrics(y, p, TARGET_LABELS), brier_delta_ci=interval(patient, delta, np.ones(len(y))))
    return dict(test=rows, methods=methods, external=external(root))


def load(path, fold, ref=None):
    with np.load(f"{path}_{fold}.npz") as f:
        data = dict(f)
    if data["labels"].tolist() != TARGET_LABELS or len(np.unique(data["ids"])) != len(data["y"]):
        raise ValueError("Invalid record identifiers or label order")
    if ref is not None:
        for k in ("ids", "y", "patient", "noisy", "weights"):
            np.testing.assert_array_equal(data[k], ref[k])
    return data


def discover(data, cuts):
    # Every rule uses the same four paired runs. No additional model calls for either search.
    y = data["y"].astype(bool)
    ref = data["clean"] >= cuts
    trials = []
    for k in SHIFTS[1:]:
        for j in range(1, 5):
            if min(len(set(data["patient"][m])) for m in (y[:, j], ~y[:, j])) < 20:
                continue
            delta = ref[:, j].astype(int) - (data[k][:, j] >= cuts[j])
            trials.append(dict(condition=k, label=TARGET_LABELS[j], excess=float(100 * delta[y[:, j]].mean())))
    if not trials:
        raise ValueError("No supported endpoint")
    rng = np.random.default_rng(42)
    random = [trials[i] for i in rng.choice(len(trials), len(trials) // 2, replace=False)]
    return dict(
        grid=max(trials, key=lambda r: r["excess"]),
        random=max(random, key=lambda r: r["excess"]),
        targeted=max((r for r in trials if r["condition"] in ("single", "limb")), key=lambda r: r["excess"]),
        trials=trials,
    )


def paired_ap(groups, y, baseline, candidate):
    """Cluster resampling with ranking fixed and equal logits tied."""
    _, ix = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(2026)

    def ranking(score):
        order = np.argsort(-score)
        ends = np.r_[np.flatnonzero(np.diff(score[order])), len(y) - 1]

        def evaluate(weights):
            positive = (weights * y)[:, order].cumsum(1)[:, ends]
            total = weights[:, order].cumsum(1)[:, ends]
            precision = positive / np.maximum(total, 1)
            return (np.diff(positive, axis=1, prepend=0) * precision).sum(1) / positive[:, -1]

        return evaluate

    ref, new = ranking(baseline), ranking(candidate)
    n = ix.max() + 1
    deltas = []
    for _ in range(40):
        weights = rng.multinomial(n, np.full(n, 1 / n), size=100)[:, ix]
        deltas.extend(new(weights) - ref(weights))
    return np.quantile(deltas, [0.005, 0.025, 0.975, 0.995]).tolist()


def replay(root, seed, epochs):
    names = ["common", "lead", "tcn", "drop", "mask"]
    paths = {m: root / f"{m}_{seed}_{epochs}" for m in names}
    cache = root / f"calibrated_{seed}.npz"
    manifest = root / f"hashes_{seed}.json"

    def evidence():
        files = [cache, root / f"lock_{seed}.json"] + [
            Path(f"{p}_{fold}.npz") for p in paths.values() for fold in (7, 8, 9)
        ]
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}

    cached = manifest.exists()
    if cached:
        freeze(manifest, evidence())
        plan = json.loads((root / f"lock_{seed}.json").read_text())
        probabilities = dict(np.load(cache))
        cal_ref, dev_ref = load(paths["common"], 9), load(paths["common"], 7)
    else:
        plan, models, cal_ref, dev_ref = develop(root, seed, paths)
        probabilities = {}
    rules, control = plan["rules"], plan["control"]
    result, test = {}, {}
    for m, path in paths.items():
        a = load(path, 8, test.get("common"))
        if set(a["patient"]) & (set(cal_ref["patient"]) | set(dev_ref["patient"])):
            raise ValueError("Confirmation overlaps development")
        test[m] = a
        result[m] = {"raw_clean": metrics(a["y"], sigmoid(a["clean"]), TARGET_LABELS)}
        for k in SHIFTS + [k + "_fix" for k in SHIFTS]:
            if k in a:
                if not cached:
                    probabilities[f"{m}_{k}"] = apply_calibrator(models[m], a[k])
                a[k] = probabilities[f"{m}_{k}"]
                result[m][k] = metrics(a["y"], a[k], TARGET_LABELS)
        for name, mask in [("noisy", a["noisy"]), ("unflagged", ~a["noisy"])]:
            result[m][name] = metrics(a["y"][mask], a["clean"][mask], TARGET_LABELS)
    common = test["common"]
    hyp = TARGET_LABELS.index("HYP")
    result["hyp_ap_delta_ci"] = paired_ap(
        common["patient"],
        common["y"][:, hyp],
        load(paths["lead"], 8)["clean"][:, hyp],
        load(paths["common"], 8)["clean"][:, hyp],
    )
    for m in ("common", "tcn"):
        a = test[m]
        for rule in ("grid", "targeted", "random"):
            chosen = rules[rule]
            k = chosen["condition"]
            j = TARGET_LABELS.index(chosen["label"])
            cut = plan[m]["cuts"][j]
            changed = a[k + "_changed"]
            quality = changed.astype(float) - 0.01 * abs(a[k][:, j] - cut)

            def paired(p, q, t, a=a, j=j, quality=quality, cut=cut):
                return compare(a["patient"], a["y"][:, j], p[:, j], q[:, j], t, np.ones(len(p), bool), quality, cut)

            result[m][rule] = dict(
                failure=paired(a["clean"], a[k], cut),
                fix=paired(a[k], a[k + "_fix"], cut),
                recovery_fraction=float(changed.mean()),
                clean=paired(a["clean"], a["clean_fix"], cut),
            )
            if m == "common" and rule == "targeted":
                result[m][rule]["against_control"] = paired(test[control][k], a[k + "_fix"], plan[control]["cuts"][j])
                for alternative in ["drop", "mask"]:
                    other = test[alternative]
                    result[m][rule][alternative] = compare(
                        a["patient"],
                        a["y"][:, j],
                        a[k][:, j],
                        other[k][:, j],
                        cut,
                        np.ones(len(a["y"]), bool),
                        quality,
                        plan[alternative]["cuts"][j],
                    )
                result[m][rule]["clean_control"] = paired(
                    test[control]["clean"], a["clean_fix"], plan[control]["cuts"][j]
                )
    if not cached:
        np.savez(cache, **probabilities)
        freeze(manifest, evidence())
    return result


def develop(root, seed, paths):
    plan, models, dev = {}, {}, {}
    cal_ref, dev_ref = None, None
    for m, path in paths.items():
        cal = load(path, 9, cal_ref)
        data = load(path, 7, dev_ref)
        cal_ref, dev_ref = cal, data
        if set(cal["patient"]) & set(data["patient"]):
            raise ValueError("Discovery overlaps calibration")
        results = cross_fit(METHODS, cal["clean"], cal["y"], cal["patient"], weights=cal["weights"])
        best = select_best_method(results)
        models[m] = results[best]["calibrator"]
        for key in SHIFTS:
            if key in data:
                data[key] = apply_calibrator(models[m], data[key])
        dev[m] = data
        plan[m] = dict(
            method=best,
            brier={k: v["report"]["macro_brier"] for k, v in results.items()},
            cuts=threshold(data["y"], data["clean"]).tolist(),
            development=metrics(data["y"], data["clean"], TARGET_LABELS),
        )
    rules = discover(dev["common"], plan["common"]["cuts"])
    # The second seed checks stability of the original rules, without a second search.
    if seed != 42:
        rules = json.loads((root / "lock_42.json").read_text())["rules"]
    target = rules["targeted"]
    j = TARGET_LABELS.index(target["label"])

    def harm(m):
        a = dev[m]
        pred = a[target["condition"]][:, j] >= plan[m]["cuts"][j]
        return int((pred != a["y"][:, j]).sum())

    control = min(["common", "drop", "mask"], key=harm)
    if seed != 42:
        control = json.loads((root / "lock_42.json").read_text())["control"]
    plan.update(
        rules=rules,
        control=control,
        fix="recover flat redundant channels",
        specificity=0.9,
        reference="same clean record",
        direction="increased FN",
        review=0.10,
        version=1,
    )
    freeze(root / f"lock_{seed}.json", plan)
    return plan, models, cal_ref, dev_ref


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    output = legacy(args.archive, args.root) if args.archive else replay(args.root, args.seed, args.epochs)
    path = args.root / ("legacy.json" if args.archive else f"results_{args.seed}.json")
    path.write_text(json.dumps(output, indent=2, allow_nan=False))
