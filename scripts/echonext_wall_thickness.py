"""Local, bounded validation of ECG amplitude features against EchoNext wall thickness."""

import argparse
import getpass
import hashlib
import io
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from paired_metrics import interval
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT = "https://physionet.org/files/echonext/1.1.1/"
METADATA = "echonext_metadata_100k.csv"
METADATA_SHA = "a1fb9f1a4d5fa2ea7238fe70247a2b8ad8a13d7b3ed9ee3685dd40871fac3c1f"
PARAM_SHA = "f3fc58aa37984bb58c7d47aa73f7a623c40fe0fd13f4c1ba4e1de050a53c2b1c"
COLUMNS = ["patient_key", "split", "age_at_ecg", "sex", "qrs_duration", "ivs_measurement", "lvpw_measurement"]
SHAPE = (1, 2500, 12)
DOWNLOAD_LIMIT = 4_000_000_000


class AuthorizedRanges:
    """Use only authorized byte ranges, discarding each waveform batch after extraction."""

    def __init__(self, auth=None):
        import requests

        self.session = requests.Session()
        self.session.headers["Accept-Encoding"] = "identity"
        self.received = 0
        token = os.getenv("PHYSIONET_TOKEN")
        if auth is not None:
            self.session.auth = auth
        elif token:
            self.session.headers["Authorization"] = f"Bearer {token}"
        elif sys.stdin.isatty():
            user = input("PhysioNet username: ").strip()
            self.session.auth = (user, getpass.getpass("PhysioNet password: "))
        else:
            raise ValueError("Run in a local terminal or use a scoped PHYSIONET_TOKEN")

    def read(self, name, start=None, end=None):
        headers = {} if start is None else {"Range": f"bytes={start}-{end}"}
        expected = 200 if start is None else 206
        with self.session.get(
            ROOT + name, headers=headers, stream=True, allow_redirects=False, timeout=(15, 100)
        ) as reply:
            if reply.status_code != expected:
                raise ValueError(f"Expected HTTP {expected} for {name}, got {reply.status_code}")
            length = int(reply.headers.get("Content-Length", "0"))
            if start is None:
                if not 0 < length <= 64_000_000 or "text/html" in reply.headers.get("Content-Type", ""):
                    raise ValueError("Unexpected metadata response")
                size = length
            else:
                size = end - start + 1
                content_range = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", reply.headers.get("Content-Range", ""))
                if not content_range or tuple(map(int, content_range.groups()[:2])) != (start, end) or length != size:
                    raise ValueError("Server returned an unexpected range")
            if self.received + size > DOWNLOAD_LIMIT:
                raise ValueError("EchoNext download budget exceeded")
            values = reply.raw.read(size + 1)
            self.received += len(values)
            if len(values) != size:
                raise ValueError("Incomplete EchoNext download")
            return values, None if start is None else int(content_range[3])

    def waveforms(self, name, n, starts):
        header, total = self.read(name, 0, 4095)
        stream = io.BytesIO(header)
        version = np.lib.format.read_magic(stream)
        readers = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}
        if version not in readers:
            raise ValueError(f"Unsupported NumPy format {version}")
        shape, fortran, dtype = readers[version](stream)
        require_waveform(shape, dtype, n, fortran)
        offset = stream.tell()
        row_bytes = dtype.itemsize * int(np.prod(SHAPE))
        if total != offset + n * row_bytes:
            raise ValueError("EchoNext array length does not match its header")
        for a, b in starts:
            raw, size = self.read(name, offset + a * row_bytes, offset + b * row_bytes - 1)
            if size != total:
                raise ValueError("EchoNext remote size changed during reading")
            yield np.frombuffer(raw, dtype).reshape(b - a, *SHAPE)


def require_waveform(shape, dtype, n, fortran=False):
    if shape != (n, *SHAPE) or dtype.kind != "f" or dtype.itemsize not in (4, 8) or fortran:
        raise ValueError("EchoNext waveform header and metadata do not match the published row layout")


def splits(metadata):
    if metadata.patient_key.isna().any() or not metadata.split.isin(["train", "val", "test", "no_split"]).all():
        raise ValueError("Invalid EchoNext patient identifiers or official splits")
    parts = {key: metadata.loc[metadata.split.eq(key)].reset_index(drop=True) for key in ("train", "val", "test")}
    seen = set()
    for label, rows in parts.items():
        patients = set(rows.patient_key)
        if rows.empty or seen.intersection(patients) or (label != "train" and len(patients) != len(rows)):
            raise ValueError("EchoNext patients overlap official evaluation splits")
        seen.update(patients)
    return parts


def batch_ranges(n, split):
    if split == "train" and n > 4096:
        edges = np.linspace(0, n, 9, dtype=int)
        windows = [
            (a + (b - a - 512) // 2, a + (b - a - 512) // 2 + 512) for a, b in zip(edges[:-1], edges[1:], strict=False)
        ]
    else:
        windows = [(0, n)]
    return [(start, min(start + 128, b)) for a, b in windows for start in range(a, b, 128)]


def amplitude(wave, params):
    x = np.asarray(wave[:, 0], dtype=float)
    scale = np.array(params["std"])
    center = np.array(params["mean"])
    bounds = np.asarray([params["lowerbound"], params["upperbound"]])
    restored = x * scale + center
    close = np.isclose(restored[..., None], bounds.T, rtol=0, atol=3e-4)
    outside = (restored < bounds[0] - 3e-4) | (restored > bounds[1] + 3e-4)
    sd = restored.std(axis=1)
    logs = np.log(np.maximum(sd, 1e-6))
    g = logs.mean(axis=1, keepdims=True)
    return dict(
        relative=logs - g,
        global_scale=g,
        boundary_hits=close.sum(axis=(0, 1)),
        clipped=close.any(axis=(1, 2, 3)),
        flat=(sd < 1e-6).any(axis=1),
        finite=np.isfinite(restored).all(axis=(1, 2)),
        outside=int(outside.sum()),
    )


def extract(meta, waves, ranges, params):
    columns = {}
    for batch in waves:
        for k, v in amplitude(batch, params).items():
            columns.setdefault(k, []).append(v)
    result = {k: np.concatenate(v) for k, v in columns.items() if k not in ("boundary_hits", "outside")}
    result["boundary_hits"] = np.sum(columns["boundary_hits"], axis=0)
    result["outside"] = int(sum(columns["outside"]))
    ix = np.concatenate([np.arange(a, b) for a, b in ranges])
    rows = meta.iloc[ix]
    sex = rows.sex.astype("string").str.lower().map({"male": 1, "female": 0})
    base = np.c_[rows.age_at_ecg, sex.to_numpy(dtype=float, na_value=np.nan), rows.qrs_duration].astype(float)
    echo = rows[["ivs_measurement", "lvpw_measurement"]].to_numpy(dtype=float)
    clinically_plausible = ((echo > 0) & (echo <= 6)).all(axis=1)
    target = 10 * echo.max(axis=1)
    ok = result["finite"] & ~result["flat"] & np.isfinite(base).all(axis=1) & clinically_plausible
    rg = result["relative"]
    x = dict(tabular=base, relative=np.c_[base, rg], full=np.c_[base, rg, result["global_scale"]])
    counts = dict(
        sampled=len(ix),
        usable=int(ok.sum()),
        flat=int(result["flat"].sum()),
        malformed_waveform=int((~result["finite"]).sum()),
        tabular_missing=int((~np.isfinite(base).all(axis=1)).sum()),
        invalid_wall_measurements=int((~clinically_plausible).sum()),
        clipped=int(result["clipped"].sum()),
        outside=result["outside"],
        boundary_hits=result["boundary_hits"].tolist(),
    )
    return dict(
        x={key: v[ok] for key, v in x.items()},
        y=target[ok],
        patient=rows.patient_key.to_numpy()[ok],
        clipped=result["clipped"][ok],
        counts=counts,
    )


def fit(train):
    _, inv, count = np.unique(train["patient"], return_inverse=True, return_counts=True)
    weight = 1 / count[inv]
    result = {}
    for k, x in train["x"].items():
        scaler = StandardScaler().fit(x, sample_weight=weight)
        model = Ridge(alpha=10).fit(scaler.transform(x), train["y"], sample_weight=weight)
        result[k] = dict(
            mean=scaler.mean_.tolist(),
            scale=scaler.scale_.tolist(),
            coef=model.coef_.tolist(),
            intercept=float(model.intercept_),
        )
    return result


def evaluate(data, models):
    error = {
        key: abs(
            data["y"]
            - (((x - models[key]["mean"]) / models[key]["scale"]) @ models[key]["coef"] + models[key]["intercept"])
        )
        for key, x in data["x"].items()
    }
    result = {}
    for label, m in (("all", np.ones(len(data["y"]), bool)), ("no_detected_clipping", ~data["clipped"])):
        if not m.any():
            continue
        patient = data["patient"][m]
        row = dict(
            n=int(m.sum()),
            patients=len(np.unique(patient)),
            mae_mm={k: float(v[m].mean()) for k, v in error.items()},
            paired={},
        )
        for other in ("tabular", "relative"):
            delta = (error["full"] - error[other])[m]
            row["paired"][f"full_vs_{other}"] = dict(
                difference_mm=float(delta.mean()),
                ci95=interval(patient, delta, np.ones(len(delta)), quantiles=(0.025, 0.975)),
            )
        result[label] = row
    return result


def run(metadata, waveform_batches, params, lock_path, select_ranges=batch_ranges):
    parts = splits(metadata)
    report = {}
    for split, rows in parts.items():
        ranges = select_ranges(len(rows), split)
        name = f"EchoNext_{split}_waveforms.npy"
        data = extract(rows, waveform_batches(name, len(rows), ranges), ranges, params)
        bounds = np.asarray(data["counts"]["boundary_hits"])
        if data["counts"]["outside"] or (split == "train" and not (bounds.sum(axis=1) > 0).all()):
            raise ValueError("Published clipping/scale parameters do not match waveform support")
        if split == "train":
            models = fit(data)
            locked = dict(
                params_sha256=PARAM_SHA,
                alpha=10,
                endpoint="max(IVS,LVPW) mm",
                features=["age", "sex", "QRS", "relative_log_sd", "overall_log_sd"],
                train_rows=len(rows),
                train_ranges=ranges,
                train_counts=data["counts"],
                models=models,
                scope="post-filter, post-clipping amplitude in release units",
            )
            write_once(lock_path, locked)
        else:
            report[split] = dict(input_rows=len(rows), qc=data["counts"], results=evaluate(data, models))
    return report


def write_once(path, result):
    payload = json.dumps(result, allow_nan=False, sort_keys=True, indent=2) + "\n"
    if path.exists():
        if path.read_text() != payload:
            raise ValueError(f"Frozen EchoNext artifact changed: {path.name}")
        return
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(path.with_suffix(".partial"), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as stream:
        stream.write(payload)
    path.with_suffix(".partial").replace(path)


def main(remote_auth=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("normalization_json", type=Path)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--local", type=Path)
    mode.add_argument("--remote", action="store_true")
    args = parser.parse_args()
    blob = args.normalization_json.read_bytes()
    if hashlib.sha256(blob).hexdigest() != PARAM_SHA:
        raise ValueError("Published EchoNext scale fingerprint mismatch")
    params = json.loads(blob)
    if args.local:
        paths = [p for p in args.local.iterdir() if p.name.lower() == METADATA.lower()]
        if len(paths) != 1:
            raise ValueError(f"Expected exactly one {METADATA} in the local directory")
        csv = paths[0].read_bytes()

        def batches(name, n, ranges):
            x = np.load(args.local / name, mmap_mode="r", allow_pickle=False)
            require_waveform(x.shape, x.dtype, n, x.flags.f_contiguous and not x.flags.c_contiguous)
            for a, b in ranges:
                yield x[a:b]

        remote = None
    else:
        remote = AuthorizedRanges(remote_auth)
        csv, _ = remote.read(METADATA)
        batches = remote.waveforms
    try:
        if hashlib.sha256(csv).hexdigest() != METADATA_SHA:
            raise ValueError("EchoNext 1.1.1 metadata fingerprint mismatch")
        metadata = pd.read_csv(io.BytesIO(csv), usecols=COLUMNS, dtype={"patient_key": str})
        if len(metadata) != 100_000:
            raise ValueError("Expected the released 100,000-row EchoNext metadata")
        report = run(metadata, batches, params, args.output.with_suffix(".lock.json"))
        write_once(
            args.output,
            dict(
                reference=ROOT,
                metadata_sha256=hashlib.sha256(csv).hexdigest(),
                waveform_bytes_received=remote.received if remote else None,
                report=report,
            ),
        )
    finally:
        if remote:
            remote.session.close()
    print("EchoNext aggregate written. Patient rows and waveforms were not exported.")


if __name__ == "__main__":
    main()
