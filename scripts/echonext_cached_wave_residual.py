"""Separate the released Mini waveform contribution and test cross-fitted structural offsets."""

import argparse
import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from disk_allowance import require_space
from echonext_qrs_morphology import BoundedRanges
from echonext_residual_queue import ENDPOINTS, PRIVATE, correction, offset_fit, report, shuffle_wave
from echonext_wall_thickness import METADATA_SHA, splits
from paired_metrics import freeze
from scipy.special import expit, logit
from shd_atrial_distribution import Mini
from shd_offset import sha
from shd_screening import columns, load_scores
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

REFERENCE = "https://www.nature.com/articles/s41586-025-09227-0"
MODELS = ("table", "wave_only", "direct_fusion", "residual", "shuffled_residual", "mini")


def official_tables(part, n, deadline):
    from physionet.auth import SavedLoginAuth, load_saved_login

    domain = "https://physionet.org"
    login = load_saved_login(domain)
    if login is None:
        raise ValueError("Saved PhysioNet login is unavailable")
    reader = BoundedRanges(SavedLoginAuth(domain, login), deadline)
    try:
        raw, _ = reader.read(f"EchoNext_{part}_tabular_features.npy")
    finally:
        reader.session.close()
    matrix = np.load(io.BytesIO(raw), allow_pickle=False)
    if matrix.shape != (n, 7) or not np.isfinite(matrix).all():
        raise ValueError("Official Mini input geometry mismatch")
    import hashlib

    return matrix, hashlib.sha256(raw).hexdigest()


def prepare(args, data, part, n, spec, table_models):
    root = args.work / "shd-screening-v1/mini-scores"
    ix, p = load_scores(root, part, len(data), n)
    keep = ((p > 0) & (p < 1)).all(1)
    rows = data.iloc[ix[keep]]
    selected = p[keep]
    table, identity = official_tables(part, len(data), args.deadline)
    layer = spec.model.output
    weight = layer.weight.detach().numpy()[:, -7:]
    chunk = table[ix[keep]]
    native = logit(selected.astype(float))
    wave = native - chunk @ weight.T
    np.testing.assert_allclose(expit(wave + chunk @ weight.T), selected, rtol=1e-6, atol=1e-7)
    risks = np.column_stack([logit(m.predict_proba(columns(rows))[:, 1].clip(1e-5, 1 - 1e-5)) for m in table_models])
    return dict(
        patient=rows.patient_key.to_numpy(),
        truth=rows[list(ENDPOINTS)].to_numpy(float),
        tab=chunk,
        wave=wave,
        offset=risks,
        mini=selected[:, [11, *range(11)]],
        n=int(keep.sum()),
        saturated=int((~keep).sum()),
        official_tabular_sha256=identity,
    )


def crossfit(source):
    n = source["n"]
    patient, y = source["patient"], source["truth"]
    cv = list(StratifiedGroupKFold(4, shuffle=True, random_state=216).split(np.zeros(n), y[:, 0], patient))
    estimates = {"table": expit(source["offset"]), "mini": source["mini"]}
    estimates.update({k: np.empty_like(y) for k in MODELS if k not in estimates})

    def specs(part, shuffled):
        a, b = part["wave"], part["tab"]
        return dict(wave_only=a, direct_fusion=np.column_stack([b, a]), residual=a, shuffled_residual=shuffled)

    fitted = []
    rough = []
    for tr, dv in [*cv, (np.arange(n), np.array([], int))]:
        if set(patient[tr]) & set(patient[dv]):
            raise ValueError("Patient crosses waveform-readout groups")
        fit = {key: source[key][tr] for key in ("truth", "patient", "offset", "wave", "tab")}
        wf, dist = shuffle_wave(fit["wave"], fit["offset"][:, 0], fit["patient"], 41)
        rough.append(dist)
        features = specs(fit, wf)
        evaluated = {}
        if len(dv):
            val = {key: source[key][dv] for key in ("truth", "patient", "offset", "wave", "tab")}
            sw, _ = shuffle_wave(val["wave"], val["offset"][:, 0], val["patient"], 42)
            evaluated = specs(val, sw)
        models = {}
        for mode, xx in features.items():
            adjustments = mode in ("residual", "shuffled_residual")
            for k, name in enumerate(ENDPOINTS):
                z = fit["truth"][:, k]
                known = np.isin(z, [0, 1])
                adequate = (z[known] == 1).sum() >= 6 and (z[known] == 0).sum() >= 6
                spec = (
                    offset_fit(
                        xx[known],
                        z[known],
                        fit["offset"][known, k] if adjustments else np.zeros(known.sum()),
                        fit["patient"][known],
                        penalty=24.0,
                    )
                    if adequate
                    else None
                )
                models.setdefault(mode, {})[name] = spec
                if len(dv):
                    pred = (
                        (val["offset"][:, k] if adjustments else 0.0) + correction(spec, evaluated[mode])
                        if spec is not None
                        else val["offset"][:, k]
                    )
                    estimates[mode][dv, k] = expit(pred)
        fitted.append(models)
    return estimates, fitted[-1], rough


def run(args):
    require_space(args.work, 2_000_000)
    if sha(args.metadata) != METADATA_SHA:
        raise ValueError("EchoNext metadata release differs")
    source = splits(pd.read_csv(args.metadata, low_memory=False))
    mini = Mini(args.work / "shd-screening-v1/mini", args.work / "mimic-mini-public/upstream/code")
    tables = PRIVATE / "plan-12w-residual"
    frozen = [tables / f"{k}-table.joblib" for k in range(len(ENDPOINTS))]
    for k, p in enumerate(frozen):
        meta = json.loads((tables / f"{k}-model.json").read_text())
        if sha(p) != meta["table_sha256"]:
            raise ValueError("Existing component model changed")
    protocol = args.cache / "protocol.json"
    freeze(
        protocol,
        dict(
            reference=REFERENCE,
            metadata=METADATA_SHA,
            code=sha(Path(__file__)),
            released_model=mini.contract,
            table_models=[sha(p) for p in frozen],
            endpoints=ENDPOINTS,
            mechanism="Subtract the exact released tabular contribution from Mini logits. Learn a component-specific correction to independently trained table risk using the remaining waveform evidence.",
            control="Full Mini, table alone, direct fusion, waveform-only, and signal shuffled within nearby tabular risk.",
            selection="Patient-grouped EchoNext official val subset. Required two extra cases at the same 10% slots vs Mini, table and shuffled controls with positive simultaneous lower bounds.",
        ),
    )
    fit_path = args.cache / "fit.json"
    if fit_path.exists():
        fit = json.loads(fit_path.read_text())
    else:
        part = prepare(args, source["val"], "val", 512, mini, [joblib.load(p) for p in frozen])
        pred, model, dist = crossfit(part)
        evidence = report(pred, part["truth"])
        p = evidence["outcomes"]
        observed = {k: v["0.1"]["detected"][0] for k, v in p.items()}
        advance = all(
            observed["residual"] >= observed[k] + 2 and evidence["residual_minus_controls"][k][0] > 0
            for k in ("table", "mini", "shuffled_residual")
        )
        fit = dict(
            protocol_sha256=sha(protocol),
            assessment=evidence,
            models=model,
            advance=advance,
            matched=part["n"],
            saturated_exclusions=part["saturated"],
            released_tabular_sha256=part["official_tabular_sha256"],
            shuffle_risk_distance=dist,
        )
        freeze(fit_path, fit)
    freeze(args.output, dict({k: v for k, v in fit.items() if k != "models"}, model_sha256=sha(fit_path)))
    print({k: v["0.1"]["detected"][0] for k, v in fit["assessment"]["outcomes"].items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("work", "metadata", "cache", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--deadline", required=True, type=int)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(p.parse_args())
