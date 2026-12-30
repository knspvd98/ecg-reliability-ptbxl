"""Validate patient membership and bind published scores to saved predictions."""

import hashlib
import json
from pathlib import Path

import numpy as np

from ecg_reliability.data.labels import TARGET_LABELS
from ecg_reliability.evaluation.calibration_metrics import compute_calibration_report
from ecg_reliability.evaluation.thresholding import sigmoid


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_bundle(folder):
    return {key: np.load(folder / f"{key}.npy") for key in ("ecg_ids", "logits", "labels", "probabilities")}


def validate(bundle, index, split, *, partial=False):
    ids = bundle["ecg_ids"]
    rows = index[index.split == split].set_index("ecg_id", verify_integrity=True)
    if ids.ndim != 1 or not len(ids) or len(np.unique(ids)) != len(ids):
        raise ValueError("Invalid ECG identifiers")
    if not partial and len(ids) != len(rows):
        raise ValueError("Incomplete prediction cohort")
    rows = rows.loc[ids]
    patients = rows.patient_id
    if patients.isna().any() or patients.isin(index.loc[index.split != split, "patient_id"]).any():
        raise ValueError("Missing or overlapping patient groups")
    if "strat_fold" in rows and not rows.strat_fold.eq({"val": 9, "test": 10}[split]).all():
        raise ValueError("Wrong PTB-XL fold")
    y, z, p = (bundle[k] for k in ("labels", "logits", "probabilities"))
    if not np.array_equal(y, rows[TARGET_LABELS].values) or not np.isin(y, [0, 1]).all():
        raise ValueError("Index label mismatch")
    if z.shape != y.shape or p.shape != z.shape or not np.isfinite(z).all():
        raise ValueError("Invalid raw predictions")
    if not np.allclose(sigmoid(z), p, atol=2e-6):
        # Older AMP runs evaluated the whole sigmoid in half precision.
        with np.errstate(over="ignore"):
            half = z.astype(np.float16)
            if not np.array_equal(z, half) or not np.array_equal(p, 1 / (1 + np.exp(-half))):
                raise ValueError("Probability/logit mismatch")
    return patients.to_numpy()


def held_out_rows(folder, predictions):
    contract = json.loads((folder / "lock.json").read_text())
    evidence = json.loads((folder / "test_evidence.json").read_text())
    if evidence["lock"] != digest(folder / "lock.json"):
        raise ValueError("Held-out evidence belongs to another fit")
    reports = json.loads((folder / "reports.json").read_text())
    held = json.loads((folder / "test_reports.json").read_text())
    best = reports.pop("best_method")
    if (
        held.pop("selected_method_from_val") != best
        or set(held) != set(reports)
        or best not in held
        or contract["reports"] != digest(folder / "reports.json")
    ):
        raise ValueError("Calibration selection mismatch")
    raw = read_bundle(predictions / "raw/test")
    for key in raw:
        if digest(predictions / "raw/test" / f"{key}.npy") != evidence["raw"][key]:
            raise ValueError("Raw test evidence changed")
        if digest(predictions / "raw/val" / f"{key}.npy") != contract["inputs"][key]:
            raise ValueError("Development evidence changed")
    rows = []
    for method, report in held.items():
        bundle = read_bundle(predictions / "calibrated" / method / "test")
        if digest(predictions / "calibrated" / method / "test/probabilities.npy") != evidence["methods"][method]:
            raise ValueError("Held-out predictions changed")
        for key in ("ecg_ids", "labels", "logits"):
            if not np.array_equal(raw[key], bundle[key]):
                raise ValueError(f"Unpaired {method} {key}")
        p = bundle["probabilities"]
        if (
            p.shape != raw["labels"].shape
            or not ((p >= 0) & (p <= 1)).all()
            or (method == "raw" and not np.array_equal(p, raw["probabilities"]))
        ):
            raise ValueError("Invalid probabilities")
        measured = compute_calibration_report(raw["labels"], p, contract["bins"])
        if measured != report:
            raise ValueError(f"Stale held-out scores for {method}")
        rows.append(
            dict(
                model=folder.name,
                split="test",
                method=method,
                selected_best_method=method == best,
                **{k: v for k, v in measured.items() if k.startswith("macro_")},
            )
        )
    return rows
