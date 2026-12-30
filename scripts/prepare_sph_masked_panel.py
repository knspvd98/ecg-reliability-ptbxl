"""Prepare the previously locked patient-disjoint SPH sample at 100 Hz."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--signals", type=Path, required=True)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    raw = np.load(a.signals, mmap_mode="r")
    index = np.load(a.index, allow_pickle=False)
    if raw.shape != (2001, 12, 5000) or raw.dtype != np.float32 or len(index["label"]) != len(raw):
        raise ValueError(f"SPH frozen input shape/type mismatch: {raw.shape} {raw.dtype}")
    if int(index["label"].sum()) != 201 or len(np.unique(index["patient_group"])) != len(raw):
        raise ValueError("SPH patient/label lock does not match the prespecified sample")
    # HDF5 samples are physical mV; resample without per-record gain normalization.
    signal_uv = np.rint(resample_poly(np.asarray(raw), 1, 5, axis=2) * 1000)
    signal_uv = signal_uv.clip(-32768, 32767).astype(np.int16)
    np.savez_compressed(
        a.output,
        signals=signal_uv,
        labels=index["label"].astype(np.uint8),
        patient=index["patient_group"].astype(np.int32),
        ids=index["ecg_id"],
    )
    report = {
        "records": len(raw),
        "unique_patients": int(len(np.unique(index["patient_group"]))),
        "positive_records": int(index["label"].sum()),
        "input_hz": 500,
        "output_hz": 100,
        "input_unit": "mV",
        "stored_unit": "μV int16",
        "source": "SPH Figshare article 17912444 CC0",
        "index_sha256": hashlib.sha256(a.index.read_bytes()).hexdigest(),
        "raw_sha256": hashlib.sha256(a.signals.read_bytes()).hexdigest(),
        "panel_sha256": hashlib.sha256(a.output.read_bytes()).hexdigest(),
        "scope": "previously evaluated SPH sample; exploratory transfer only",
    }
    a.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if "sha256" not in k}, indent=2))


if __name__ == "__main__":
    main()
