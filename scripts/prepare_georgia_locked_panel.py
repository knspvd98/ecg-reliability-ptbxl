"""Rebuild the already exposed Georgia 1000-attempt ECG-LVH panel for model scoring."""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import io
import json
import re
import time
from pathlib import Path

import numpy as np
import requests
from scipy.io import loadmat
from scipy.signal import resample_poly

BASE = "https://physionet.org/files/challenge-2021/1.0.3/training/georgia"
ORDER = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")


def fetch(url: str, limit: int) -> bytes:
    for attempt in range(5):
        try:
            response = requests.get(url, headers={"User-Agent": "ECG-reliability-research/1.0"}, timeout=(8, 20))
            if response.status_code in (408, 429) or response.status_code >= 500:
                response.raise_for_status()
            response.raise_for_status()
            if len(response.content) > limit:
                raise ValueError("record exceeds the locked per-file bound")
            return response.content
        except (requests.Timeout, requests.ConnectionError, requests.HTTPError):
            if attempt == 4:
                raise
            time.sleep(min(2**attempt, 8))
    raise RuntimeError("unreachable retry state")


def canonical(name: str) -> str:
    value = name.strip().upper().replace(" ", "")
    if value in {"AVR", "A-VR"}:
        return "aVR"
    if value in {"AVL", "A-VL"}:
        return "aVL"
    if value in {"AVF", "A-VF"}:
        return "aVF"
    if value.startswith("V") and value[1:].isdigit():
        return value
    if value in {"I", "II", "III"}:
        return value
    raise ValueError(f"unexpected lead name: {name}")


def load_one(item: tuple[str, str, bool]) -> tuple[str, bool, np.ndarray, str]:
    group, record, truth = item
    hea = fetch(f"{BASE}/{group}/{record}.hea", 16000).decode("ascii", errors="replace").splitlines()
    head = hea[0].split()
    nlead, fs, count = int(head[1]), int(head[2]), int(head[3])
    if nlead != 12 or fs != 500 or count < 5000 or count > 15000:
        raise ValueError(f"locked Georgia record no longer matches supported 500 Hz format: {record}")
    scale, offset, names = [], [], []
    for line in hea[1:13]:
        fields = line.split()
        match = re.fullmatch(r"([\d.]+)(?:\((-?\d+)\))?/mV", fields[2])
        if match is None or float(match[1]) <= 0:
            raise ValueError(f"unsupported Georgia gain/unit: {record}")
        scale.append(float(match[1]))
        offset.append(float(match[2] if match[2] is not None else fields[4]))
        names.append(canonical(fields[-1]))
    if set(names) != set(ORDER):
        raise ValueError(f"unexpected Georgia lead set: {record}")
    mat_bytes = fetch(f"{BASE}/{group}/{record}.mat", 600000)
    data = loadmat(io.BytesIO(mat_bytes), variable_names=["val"])["val"]
    if data.shape != (12, count) or not np.isfinite(data).all():
        raise ValueError(f"Georgia signal/header mismatch: {record}")
    lead_order = [names.index(name) for name in ORDER]
    physical_mV = (data.astype(np.float32) - np.asarray(offset, np.float32)[:, None]) / np.asarray(scale, np.float32)[
        :, None
    ]
    start = (count - 5000) // 2
    signal_uv = np.rint(resample_poly(physical_mV[lead_order, start : start + 5000], 1, 5, axis=1) * 1000)
    signal_uv = signal_uv.clip(-32768, 32767).astype(np.int16)
    digest = hashlib.sha256(hea[0].encode() + mat_bytes).hexdigest()
    return record, bool(truth), signal_uv, digest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads((args.cache / "prior-protocol.json").read_text())
    truth_by_id: dict[tuple[str, str], bool] = {}
    for group in protocol["groups"]:
        for path in sorted(args.cache.glob(f"{group}-*.json")):
            if path.name == f"{group}-RECORDS":
                continue
            try:
                rows = json.loads(path.read_text())
            except (json.JSONDecodeError, OSError):
                continue
            for row in rows:
                if "truth" in row:
                    truth_by_id[(group, row["record"])] = bool(row["truth"])
    expected: list[tuple[str, str, bool]] = []
    for group, data in protocol["groups"].items():
        for record in data["selected"]:
            if (group, record) in truth_by_id:
                expected.append((group, record, truth_by_id[(group, record)]))
    if len(expected) != 994 or len({(g, r) for g, r, _ in expected}) != 994:
        raise ValueError(f"locked Georgia panel mismatch: {len(expected)} supported records")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        result = list(pool.map(load_one, expected))
    result.sort(key=lambda item: item[0])
    ids = np.asarray([row[0] for row in result], dtype="U8")
    signals = np.stack([row[2] for row in result])
    labels = np.asarray([row[1] for row in result], dtype=np.uint8)
    source_hashes = [row[3] for row in result]
    np.savez_compressed(
        args.output, signals=signals, labels=labels, ids=ids, patient=ids, patient_linkage=np.asarray(False)
    )
    summary = {
        "records": len(ids),
        "positive_records": int(labels.sum()),
        "patient_linkage_available": False,
        "comparison_unit": "record; no patient ID is published in the used challenge-2021 Georgia headers",
        "source": BASE,
        "input_rate_hz": 500,
        "output_rate_hz": 100,
        "lead_order": list(ORDER),
        "amplitude_unit": "μV",
        "sha256_of_signal_sources": hashlib.sha256("".join(source_hashes).encode()).hexdigest(),
        "bundle_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "scope": "Previously exposed exploratory Georgia cohort; not independent confirmation",
    }
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k not in {"sha256_of_signal_sources", "bundle_sha256"}}, indent=2
        )
    )


if __name__ == "__main__":
    main()
