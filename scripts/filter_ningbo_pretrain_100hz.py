"""Select the Ningbo-only part of the combined public ECG Arrhythmia release."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--wave", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    source = np.load(a.wave, mmap_mode="r")
    manifest = json.loads(a.manifest.read_text())
    if source.dtype != np.int16 or source.shape != (45152, 12, 1000):
        raise ValueError(f"unexpected source shape/dtype: {source.shape}, {source.dtype}")
    eligible: list[int] = []
    for item in manifest["manifest"]:
        match = re.search(r"JS(\d{5})$", Path(item["record"]).name)
        if match and 10647 <= int(match.group(1)) <= 45551:
            eligible.append(int(item["row"]))
    if not eligible or len(set(eligible)) != len(eligible):
        raise ValueError("Ningbo-only source index is empty or duplicated")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    arr_path = a.output.with_suffix(".npy")
    out = np.lib.format.open_memmap(arr_path, mode="w+", dtype=np.int16, shape=(len(eligible), 12, 1000))
    for start in range(0, len(eligible), 256):
        rows = eligible[start : start + 256]
        out[start : start + len(rows)] = source[rows]
        out.flush()
    del out
    keep = np.arange(len(eligible), dtype=np.int32)
    keep_path = a.output.with_name(a.output.stem + "-keep.npy")
    np.save(keep_path, keep)
    record_ids = [
        Path(item["record"]).name
        for item in manifest["manifest"]
        if re.search(r"JS(\d{5})$", Path(item["record"]).name)
        and 10647 <= int(re.search(r"JS(\d{5})$", Path(item["record"]).name)[1]) <= 45551
    ]
    summary = {
        "source": "PhysioNet ecg-arrhythmia v1.0.0 Ningbo First Hospital cohort only",
        "source_record_range": "JS10647-JS45551",
        "published_source_records": 34905,
        "records_kept_after_prior_signal_and_header_screen": len(eligible),
        "unique_patients_added_reported": len(eligible),
        "records_excluded_from_Shaoxing_cohort": sum(
            bool(re.search(r"JS\d{5}$", Path(item["record"]).name))
            and int(re.search(r"JS(\d{5})$", Path(item["record"]).name)[1]) <= 10646
            for item in manifest["manifest"]
        ),
        "input_hz": 500,
        "stored_hz": 100,
        "units": "μV int16",
        "lead_order": manifest["lead_order"],
        "wave_sha256": hashlib.sha256(arr_path.read_bytes()).hexdigest(),
        "keep_sha256": hashlib.sha256(keep_path.read_bytes()).hexdigest(),
        "record_id_sha256": hashlib.sha256("\n".join(record_ids).encode()).hexdigest(),
        "scope": "Ningbo records only; Chapman-Shaoxing/SPH records are excluded",
    }
    a.output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if not k.endswith("sha256")}, indent=2))


if __name__ == "__main__":
    main()
