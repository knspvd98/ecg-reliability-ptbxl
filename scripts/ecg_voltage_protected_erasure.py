"""Test removal of acquisition-device directions while preserving voltage predictors."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from disk_allowance import require_space
from repeat_ecg_projection import operating_selection
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from unig_source_crossfit import FOLD_BANDS
from voltage_reliability import HYP, LABELS, MI, NORM, digest, freeze, site_split

ARMS = ("plain", "random", "leace", "unprotected_orthogonal", "voltage_protected")
REFERENCE = "https://arxiv.org/abs/2306.03819"
RELATED = (
    "https://proceedings.neurips.cc/paper_files/paper/2025/file/26dbc8565974cffe8a44731aa09b2aa8-Paper-Conference.pdf"
)


def basis(matrix, dimension):
    u, s, _ = np.linalg.svd(matrix, full_matrices=False)
    rank = int(np.sum(s > max(1e-7, 1e-6 * s[0])))
    return u[:, : min(rank, dimension)]


def projection_map(x, y, voltage, device, train, seed):
    fit = x[train]
    v = voltage[train] - voltage[train].mean(0)
    # Ridge voltage readouts define covariates that the map must preserve exactly.
    anchors = np.linalg.solve(fit.T @ fit + np.eye(fit.shape[1]) * 20.0, fit.T @ v)
    anchor_basis = basis(anchors, anchors.shape[1])
    safe = np.eye(fit.shape[1]) - anchor_basis @ anchor_basis.T
    domain = (device[train, None] == np.unique(device[train])[None, :]).astype(float)
    domain -= domain.mean(0)
    covariance = fit.T @ fit / len(fit)
    eig, vec = np.linalg.eigh(covariance)
    eig = eig.clip(1e-5)
    whiten = (vec * eig**-0.5) @ vec.T
    unwhiten = (vec * eig**0.5) @ vec.T
    n_directions = domain.shape[1] - 1
    shared = basis(whiten @ (fit.T @ domain), n_directions)
    unprotected = basis(fit.T @ domain, n_directions)

    # Estimate a device contrast after adjusting for obvious diagnostic case mix.
    labels = np.column_stack([np.ones(len(fit)), y[train], v])
    domain_error = domain - labels @ np.linalg.lstsq(labels, domain, rcond=None)[0]
    protected = basis(safe @ (fit.T @ domain_error), n_directions)
    random = basis(safe @ np.random.default_rng(seed).normal(size=protected.shape), protected.shape[1])
    p = {
        "plain": np.eye(fit.shape[1]),
        "leace": np.eye(fit.shape[1]) - whiten @ shared @ shared.T @ unwhiten,
        "unprotected_orthogonal": np.eye(fit.shape[1]) - unprotected @ unprotected.T,
        "voltage_protected": np.eye(fit.shape[1]) - protected @ protected.T,
        "random": np.eye(fit.shape[1]) - random @ random.T,
    }
    if protected.shape[1] != n_directions or not np.allclose(p["voltage_protected"] @ anchors, anchors, atol=1e-9):
        raise ValueError("Protected device map changed voltage readouts or lost rank")
    return p, anchors


def fit_head(x, y):
    fits = [LogisticRegression(C=0.1, max_iter=1000).fit(x, y[:, i]) for i in range(y.shape[1])]
    return dict(
        coef=np.stack([model.coef_[0] for model in fits]).tolist(),
        intercept=[float(model.intercept_[0]) for model in fits],
    )


def infer(model, feature):
    return feature @ np.asarray(model["coef"]).T + model["intercept"]


def group_result(scores, truth, device):
    result = {}
    for k in (HYP, MI, NORM):
        yy = truth[:, k]
        chosen = operating_selection(yy, scores[:, k], (~yy).sum() // 10)
        result[LABELS[k]] = dict(
            tp=int((chosen & yy).sum()),
            fp=int((chosen & ~yy).sum()),
            fn=int((~chosen & yy).sum()),
            positives=int(yy.sum()),
        )
        if k == HYP:
            specific = {}
            for src in np.unique(device):
                mask = device == src
                local_y = yy[mask]
                local = operating_selection(local_y, scores[mask, k], (~local_y).sum() // 10)
                specific[str(src)] = dict(
                    tp=int((local & local_y).sum()),
                    fp=int((local & ~local_y).sum()),
                    positives=int(local_y.sum()),
                    n=int(mask.sum()),
                )
            result[LABELS[k]]["family_workload"] = specific
    return result


def sampling(blocks):
    rng = np.random.default_rng(30)
    draws = np.zeros((4000, len(ARMS) - 1), dtype=int)
    for truth, z, patient in blocks:
        y = truth[:, HYP]
        order = np.argsort(-z[:, :, HYP], axis=1, kind="stable")
        _, groups = np.unique(patient, return_inverse=True)
        n = groups.max() + 1
        for row in draws:
            w = np.bincount(rng.integers(n, size=n), minlength=n)[groups]
            given = w[order]
            risk = y[order]
            false = (given * ~risk).cumsum(1)
            t = (given * risk * (false <= (w * ~y).sum() // 10)).sum(1)
            row[:] += t[-1] - t[:-1]
    a = 0.025 / (len(ARMS) - 1)
    return dict(zip(ARMS[:-1], np.quantile(draws, [a, 1 - a], axis=0).T.tolist(), strict=False))


def run(args):
    require_space(args.work, 3_000_000)
    original = args.work / "ecg/index.parquet"
    voltage_cache = args.work / "plan-12w/ecg-vcg/features.npz"
    embeddings = args.work / "plan-12w/ecg"
    df = pd.read_parquet(original)
    source = df.iloc[site_split(df)["train"]]
    labels = source[LABELS].to_numpy(dtype=int)
    patient = source.patient_id.to_numpy()
    devices = source.device.astype("string").str.strip().str.split().str[0].fillna("other").to_numpy()
    with np.load(voltage_cache, allow_pickle=False) as v:
        x = v["voltage"]
    if x.shape != (len(source), 13):
        raise ValueError("Voltage values do not match source split")
    v = np.c_[x[:, -1], 0.5 * (x[:, 10] + x[:, 11]) - x[:, 6]]
    protocol = args.cache / "protocol.json"
    freeze(
        protocol,
        dict(
            code=digest(Path(__file__)),
            index=digest(original),
            voltage_input=digest(voltage_cache),
            embedding_source=digest(embeddings / "protocol.json"),
            reference=REFERENCE,
            related=RELATED,
            arms=ARMS,
            hypothesis="Remove only device contrasts attributable beyond diagnosis case mix and measured voltage. Preserve two linear waveform voltage predictors exactly.",
            controls="LEACE, orthogonal unprotected removal, same-rank random protected removal, and the same plain linear head.",
            samples="Three patient-disjoint PTB-XL source fold bands, no external targets or sites 1/2.",
            primary="HYP detections at 90% specificity, with device probe balanced accuracy and exact voltage preservation as mechanistic checks.",
            gate="Positive across bands, total +2 percentage points of HYP positives vs plain and random, simultaneous lower bounds above zero and lower device readout accuracy.",
        ),
    )
    rows, blocks = {}, []
    for band in FOLD_BANDS:
        if time.time() >= args.deadline:
            raise TimeoutError("Current usage window ended")
        name = "-".join(map(str, band))
        valid = source.strat_fold.isin(band).to_numpy()
        fit, test = np.flatnonzero(~valid), np.flatnonzero(valid)
        if set(patient[fit]) & set(patient[test]):
            raise ValueError("Erasure validation includes training patients")
        cache = embeddings / name / "features.npz"
        with np.load(cache, allow_pickle=False) as data:
            original_features = data["features"].astype(float)
        center = original_features[fit].mean(0)
        scale = original_features[fit].std(0).clip(1e-6)
        features = (original_features - center) / scale
        linear, anchors = projection_map(features, labels, v, devices, fit, seed=818)
        path = args.cache / f"{name}-fit.json"
        if path.exists():
            saved = json.loads(path.read_text())
            if saved["encoder_input"] != digest(cache):
                raise ValueError("Saved erasure representation differs")
        else:
            compact = {k: fit_head((features @ p)[fit], labels[fit]) for k, p in linear.items()}
            saved = dict(
                encoder_input=digest(cache),
                center=center.tolist(),
                scale=scale.tolist(),
                map={k: e.tolist() for k, e in linear.items()},
                heads=compact,
            )
            freeze(path, saved)
        predictions, results = [], {}
        for arm in ARMS:
            z = features @ saved["map"][arm]
            head = saved["heads"][arm]
            scores = infer(head, z[test])
            probe = LogisticRegression(max_iter=1000, class_weight="balanced").fit(z[fit], devices[fit])
            predicted_device = probe.predict(z[test])
            delta_voltage = (z[test] - features[test]) @ anchors
            results[arm] = dict(
                outcomes=group_result(scores, labels[test].astype(bool), devices[test]),
                device_balanced_accuracy=float(balanced_accuracy_score(devices[test], predicted_device)),
                voltage_prediction_rms_error=np.sqrt(np.mean(delta_voltage**2, axis=0)).tolist(),
            )
            predictions.append(scores)
        rows[name] = results
        blocks.append((labels[test].astype(bool), np.stack(predictions), patient[test]))
        freeze(args.cache / f"{name}-result.json", results)
        print(name, {k: r["outcomes"]["HYP"]["tp"] for k, r in results.items()}, flush=True)
    total = {arm: sum(r[arm]["outcomes"]["HYP"]["tp"] for r in rows.values()) for arm in ARMS}
    freeze(
        args.output,
        dict(protocol_sha256=digest(protocol), bands=rows, pooled_tp=total, voltage_protected_minus=sampling(blocks)),
    )
    print(total, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "cache", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--deadline", type=int, required=True)
    run(parser.parse_args())
