"""Stream a fixed patient-level sample from SPH to test frozen PTB-XL heads."""

import argparse
import hashlib
import io
import json
import tarfile
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import requests
import torch
from disk_allowance import require_space
from ecg_projection_transfer import ARMS, scores
from repeat_ecg_projection import operating_selection
from scipy.signal import resample_poly
from unig_evaluate import counts
from voltage_reliability import HYP, atomic, digest, freeze

METADATA = "https://api.figshare.com/v2/file/download/34793152"
ARCHIVE = "https://ndownloader.figshare.com/files/32630684"
ARCHIVE_N = 2_281_799_680
ARCHIVE_ETAG = '"e391910fbfcc8e8ba15f0c1a59f43aac-3"'
SOURCE = "https://www.nature.com/articles/s41597-022-01403-5"


def request(session, url, start, end=None):
    if start is None:
        return session.get(url, timeout=(12, 35), stream=True)
    request_range = f"bytes={start}-" + (str(end) if end is not None else "")
    return session.get(
        url, headers={"Range": request_range, "Accept-Encoding": "identity"}, timeout=(15, 55), stream=True
    )


def sample(session, count):
    with request(session, METADATA, None) as r:
        r.raise_for_status()
        raw = r.raw.read(1_200_001)
    if len(raw) > 1_200_000:
        raise ValueError("SPH metadata exceeded its byte limit")
    table = pd.read_csv(io.BytesIO(raw), dtype={"ECG_ID": str, "Patient_ID": str, "AHA_Code": str})
    if (len(table), table.Patient_ID.nunique()) != (25770, 24666) or not table.ECG_ID.is_unique:
        raise ValueError("SPH public metadata differs")
    if not table.ECG_ID.str.fullmatch(r"A\d{5}").all():
        raise ValueError("Unexpected public record key format")
    table = table.sort_values("ECG_ID", kind="stable").drop_duplicates("Patient_ID")
    target = table.AHA_Code.fillna("").map(lambda s: "142" in [a.split("+")[0].strip() for a in s.split(";")])
    rng = np.random.default_rng(104744)
    negatives = rng.choice(np.flatnonzero(~target.to_numpy()), count, replace=False)
    positives = np.flatnonzero(target.to_numpy())
    chosen = table.iloc[np.r_[positives, negatives]].copy()
    chosen["y"] = target.loc[chosen.index].to_numpy()
    return chosen.set_index("ECG_ID"), hashlib.sha256(raw).hexdigest()


def decode(content, expected):
    with h5py.File(io.BytesIO(content), "r") as f:
        trace = f["ecg"]
        if trace.ndim != 2 or trace.shape[0] != 12 or trace.shape[1] != expected:
            raise ValueError("SPH HDF5 geometry does not match the published metadata")
        n = trace.shape[1]
        if n < 5000:
            return None
        first = (n - 5000) // 2
        x = trace[:, first : first + 5000].astype(np.float32)
    if not np.isfinite(x).all() or np.abs(x).max() >= 32.767:
        return None
    x = resample_poly(x, 1, 5, axis=1)
    if x.shape != (12, 1000):
        raise ValueError("Unexpected ECG resampling geometry")
    return np.rint(x * 1000).astype(np.int16)


def visit(args, session, roster, model, state, path):
    seen = set(state["rows"])
    buffer = []
    next_offset = state["offset"]

    def commit(offset):
        if buffer:
            wave = np.stack([x for _, x in buffer])
            pred = scores(wave, np.arange(len(wave)), model)[:, :, HYP].T
            for (key, _), row in zip(buffer, pred, strict=True):
                state["rows"][key] = row.tolist()
            buffer.clear()
        state["offset"] = offset
        atomic(path, json.dumps(state, separators=(",", ":"), allow_nan=False).encode())
        print(
            len(state["rows"]),
            "/",
            len(roster),
            "checkpoints",
            round(offset / ARCHIVE_N * 100, 1),
            "percent archive",
            flush=True,
        )

    start = next_offset
    with request(session, ARCHIVE, start) as response:
        response.raise_for_status()
        expected = f"bytes {start}-{ARCHIVE_N - 1}/{ARCHIVE_N}"
        if (
            response.status_code != 206
            or response.headers.get("Content-Range") != expected
            or response.headers.get("ETag") != ARCHIVE_ETAG
        ):
            raise ValueError("SPH archive byte range or release identity changed")
        with tarfile.open(fileobj=response.raw, mode="r|", bufsize=1024 * 1024) as tar:
            for member in tar:
                if time.time() >= args.deadline:
                    commit(next_offset)
                    raise TimeoutError("Current usage window ended")
                key = Path(member.name).stem
                if member.isfile() and key in roster.index and key not in seen and member.name.endswith(".h5"):
                    if member.size > 2_000_000:
                        raise ValueError("Unexpected SPH record size")
                    with tar.extractfile(member) as part:
                        x = decode(part.read(), int(roster.loc[key, "N"]))
                    if x is None:
                        state["rows"][key] = None
                    else:
                        buffer.append((key, x))
                    seen.add(key)
                next_offset = start + tar.offset
                if len(buffer) >= 48 or next_offset - state["offset"] >= 96_000_000 or len(seen) == len(roster):
                    commit(next_offset)
                if len(seen) == len(roster):
                    return
    commit(next_offset)
    if len(seen) != len(roster):
        raise ValueError("Pinned archive ended before the entire sample was accounted for")


def assess(roster, values, cutoffs):
    has = np.array([values[key] is not None for key in roster.index])
    truth = roster.y.to_numpy(dtype=bool)[has]
    z = np.array([values[key] for key in roster.index[has]]).T
    result = {}
    quota = int((~truth).sum() // 10)
    for j, name in enumerate(ARMS):
        result[name] = dict(
            fixed_cutoff=counts(truth, z[j] >= cutoffs[j]["cut"][HYP]),
            matched_90_specificity=counts(truth, operating_selection(truth, z[j], quota)),
        )
    order = np.argsort(-z, axis=1, kind="stable")
    rng = np.random.default_rng(517)
    boot = np.empty((5000, 2), int)
    contrasts = (1, 2)
    positives = np.flatnonzero(truth)
    negatives = np.flatnonzero(~truth)
    for row in boot:
        w = np.bincount(
            np.r_[rng.choice(positives, len(positives)), rng.choice(negatives, len(negatives))], minlength=len(truth)
        )
        m = w[order]
        y = truth[order]
        detected = (m * ~y).cumsum(1) <= quota
        tp = (detected * m * y).sum(1)
        row[:] = [tp[k] - tp[0] for k in contrasts]
    return dict(
        n=len(truth),
        positives=int(truth.sum()),
        excluded=int((~has).sum()),
        quota=quota,
        arms=result,
        contrasts_vs_original=dict(
            zip([ARMS[k] for k in contrasts], np.quantile(boot, [0.0125, 0.9875], axis=0).T.tolist(), strict=False)
        ),
    )


def run(args):
    require_space(args.work, 8_000_000)
    decision = args.work / "plan-12w/window3/ecg-transfer/decision.json"
    lock = json.loads(decision.read_text())
    for spec in lock["models"].values():
        if any(digest(Path(p)) != signature for p, signature in spec["fingerprints"].items()):
            raise ValueError("A frozen PTB-XL fit changed")
    session = requests.Session()
    try:
        roster, metadata = sample(session, 1600)
        protocol = args.cache / "protocol.json"
        freeze(
            protocol,
            dict(
                code=digest(Path(__file__)),
                archive_etag=ARCHIVE_ETAG,
                paper=SOURCE,
                metadata_sha256=metadata,
                model_lock=digest(decision),
                records=len(roster),
                positive=int(roster.y.sum()),
                cohort_key_sha256=hashlib.sha256("\n".join(roster.index).encode()).hexdigest(),
                endpoint="AHA code 142 ECG-annotated LVH on one lexicographically first recorded ECG per Shandong patient.",
                sampling="Include all index ECGs with LVH and an outcome-stratified fixed sample of 1600 negative patients. Rank estimates at 90% specificity are class-conditional.",
                threshold="PTB-XL locked score threshold and distinct 90%-specificity comparison in SPH, with two adjusted intervals.",
                scope="Independent health system and disjoint collection era. The SPH LVH annotation is narrower than PTB-XL HYP and does not measure wall thickness.",
                minimum="At least four additional confirmed LVH patients and adjusted lower bound above zero at fixed false positives. Reject exchange for more than two points of additional frozen-cutoff FPR.",
            ),
        )
        checkpoint = args.cache / "stream.json"
        state = (
            json.loads(checkpoint.read_text())
            if checkpoint.exists()
            else dict(protocol_sha256=digest(protocol), offset=0, rows={})
        )
        if state["protocol_sha256"] != digest(protocol):
            raise ValueError("Checkpoint belongs to a different frozen SPH sample")
        for attempt in range(3):
            if len(state["rows"]) == len(roster):
                break
            try:
                visit(args, session, roster, lock["models"], state, checkpoint)
            except (requests.RequestException, tarfile.ReadError, OSError) as err:
                if isinstance(err, TimeoutError) or attempt == 2:
                    raise
                print("Retrying stream from last saved checkpoint", flush=True)
                state = (
                    json.loads(checkpoint.read_text())
                    if checkpoint.exists()
                    else dict(protocol_sha256=digest(protocol), offset=0, rows={})
                )
        if len(state["rows"]) == len(roster):
            result = assess(roster, state["rows"], lock["calibrated"])
            freeze(args.output, dict(protocol_sha256=digest(protocol), **result))
            print(result, flush=True)
    finally:
        session.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("work", "cache", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--deadline", type=int, required=True)
    torch.set_num_threads(1)
    run(p.parse_args())
