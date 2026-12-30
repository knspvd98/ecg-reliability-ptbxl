"""Convert open PhysioNet ECG Arrhythmia v1.0.0 into chunked 100 Hz int16 μV rows."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly

BASE = "https://physionet.org/files/ecg-arrhythmia/1.0.0/"
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")


def get(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "ECG-research/1.0"})
    with urllib.request.urlopen(request, timeout=90) as response, path.open("wb") as out:
        shutil.copyfileobj(response, out, length=8 << 20)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--ptb", type=Path, required=True)
    parser.add_argument("--chunk", type=int, default=2048)
    args = parser.parse_args()
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "ecg-arrhythmia-1.0.0.zip"
    if not archive.exists():
        get("https://physionet-open.s3.amazonaws.com/ecg-arrhythmia/ecg-arrhythmia-1.0.0.zip", archive)
    raw = root / "raw"
    raw.mkdir(exist_ok=True)
    record_candidates = list((raw / "WFDBRecords").rglob("RECORDS"))
    if not record_candidates:
        with zipfile.ZipFile(archive) as zf:
            first = next(name for name in zf.namelist() if name and not name.endswith("/"))
            archive_root = first.split("/", 1)[0] + "/"
            for name in zf.namelist():
                if name.endswith("/"):
                    continue
                target_rel = name[len(archive_root) :] if name.startswith(archive_root) else name
                if ".." in Path(target_rel).parts:
                    raise ValueError(f"unsafe zip member {name}")
                target = raw / target_rel
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() and target.stat().st_size:
                    continue
                with zf.open(name) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output, length=8 << 20)
        record_candidates = list((raw / "WFDBRecords").rglob("RECORDS"))
    if not record_candidates:
        raise FileNotFoundError("WFDBRecords shard RECORDS files not found in the v1.0.0 archive")
    records = []
    for record_list in sorted(record_candidates):
        parent = record_list.parent.relative_to(raw)
        records.extend(str(parent / line.strip()) for line in record_list.read_text().splitlines() if line.strip())
    if len(records) != 45152:
        raise ValueError(f"PhysioNet v1.0.0 RECORDS has {len(records)} rows, expected 45152")
    out = np.lib.format.open_memmap(root / "chapman100.npy", mode="w+", dtype=np.int16, shape=(len(records), 12, 1000))
    manifests: list[dict[str, object]] = []
    hashes: set[str] = set()
    ptb = np.load(args.ptb, mmap_mode="r")
    ptb_hashes = {hashlib.sha256(np.asarray(row, dtype=np.int16).tobytes()).hexdigest() for row in ptb}
    duplicate_ptb = 0
    duplicate_source = 0
    rejected: list[str] = []
    for start in range(0, len(records), args.chunk):
        for i in range(start, min(start + args.chunk, len(records))):
            rel = records[i]
            directory = raw / Path(rel).parent
            stem = Path(rel).name
            hea = (directory / f"{stem}.hea").read_text(errors="replace").splitlines()
            first = hea[0].split()
            try:
                n_leads, rate, samples = int(first[1]), int(first[2]), int(first[3])
            except (IndexError, ValueError):
                rejected.append(f"{rel}: malformed record dimensions/rate")
                continue
            if n_leads != 12 or rate != 500 or samples != 5000:
                rejected.append(f"{rel}: unexpected record dimensions/rate")
                continue
            channel = [line.split() for line in hea[1:13]]
            if tuple(x[-1] for x in channel) != LEADS:
                rejected.append(f"{rel}: unexpected lead order")
                continue
            gains: list[float] = []
            zeros: list[float] = []
            unit_to_uv: list[float] = []
            for row in channel:
                match = re.match(r"([0-9.]+)(?:\((-?[0-9.]+)\))?/(mV|uV)", row[2])
                if not match:
                    raise ValueError(f"unparsed gain/unit in {rel}: {row[2]}")
                gain = float(match.group(1))
                gains.append(gain)
                zeros.append(float(match.group(2) if match.group(2) is not None else row[4]))
                unit_to_uv.append(1000.0 if match.group(3) == "mV" else 1.0)
            mat = loadmat(directory / f"{stem}.mat", variable_names=["val"])["val"]
            if mat.shape != (12, 5000):
                if mat.shape == (5000, 12):
                    mat = mat.T
                else:
                    rejected.append(f"{rel}: unexpected MAT shape {mat.shape}")
                    continue
            digital = np.asarray(mat, dtype=np.float32)
            physical = (
                (digital - np.asarray(zeros, dtype=np.float32)[:, None])
                / np.asarray(gains, dtype=np.float32)[:, None]
                * np.asarray(unit_to_uv, dtype=np.float32)[:, None]
            )
            sampled = np.rint(resample_poly(physical, 1, 5, axis=1)).clip(-32768, 32767).astype(np.int16)
            digest = hashlib.sha256(sampled.tobytes()).hexdigest()
            if digest in ptb_hashes:
                duplicate_ptb += 1
                continue
            if digest in hashes:
                duplicate_source += 1
                continue
            hashes.add(digest)
            out[i] = sampled
            manifests.append({"row": i, "record": rel, "sha256_100hz_uv": digest})
        out.flush()
        (root / "prepare-progress.json").write_text(
            json.dumps(
                {
                    "processed": min(start + args.chunk, len(records)),
                    "kept": len(manifests),
                    "duplicate_ptb": duplicate_ptb,
                    "duplicate_source": duplicate_source,
                    "rejected": len(rejected),
                },
                indent=2,
            )
            + "\n"
        )
    keep_ix = np.asarray([int(x["row"]) for x in manifests], dtype=np.int32)
    np.save(root / "chapman-keep-index.npy", keep_ix)
    (root / "chapman-manifest.json").write_text(
        json.dumps(
            {
                "source": "PhysioNet ecg-arrhythmia v1.0.0",
                "source_records": len(records),
                "source_patients_reported": 45152,
                "rows_kept_after_exact_waveform_dedup": len(keep_ix),
                "unique_patients_added_reported": len(keep_ix),
                "duplicate_ptb": duplicate_ptb,
                "duplicate_source": duplicate_source,
                "rejected": rejected,
                "lead_order": list(LEADS),
                "input_hz": 500,
                "output_hz": 100,
                "units": "μV",
                "manifest": manifests,
            },
            indent=2,
        )
        + "\n"
    )
    out.flush()
    del out
    if len(keep_ix) != 45152:
        print(f"NOTE kept {len(keep_ix)} of 45152; examine duplicate/rejected counts")
    print(
        json.dumps(
            {
                "records": len(records),
                "kept": len(keep_ix),
                "duplicate_ptb": duplicate_ptb,
                "duplicate_source": duplicate_source,
                "rejected": len(rejected),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
