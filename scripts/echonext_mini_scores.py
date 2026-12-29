"""Stream the published, preprocessed EchoNext arrays through frozen Mini weights."""

import argparse
import hashlib
import io
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
from echonext_wall_thickness import AuthorizedRanges, require_waveform


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("vendor", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--local-dir", type=Path)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--workers", type=int, default=4, help="Maximum number of concurrent waveform reads")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    vendor, destination = args.vendor, args.destination
    sys.path.insert(0, str(vendor))
    from resnet1d_tabular import ResNet1dWithTabular

    if args.local_dir is None:
        from physionet.auth import SavedLoginAuth, load_saved_login

        origin = "https://physionet.org"
        login = load_saved_login(origin)
        if login is None:
            raise SystemExit("PhysioNet sign-in required")
        auth = SavedLoginAuth(origin, login)
    torch.set_num_threads(3)
    model = ResNet1dWithTabular(7, filter_size=16, num_classes=12)
    model.load_state_dict(torch.load(vendor / "weights.pt", weights_only=True, map_location="cpu")["model"])
    model.eval()
    if args.probe:
        destination = destination / "probe"
    destination.mkdir(parents=True, exist_ok=True)

    def fetch(name, start=None, end=None):
        reader = AuthorizedRanges(auth)
        try:
            return reader.read(name, start, end)
        finally:
            reader.session.close()

    for split, limit in [("val", 512), ("test", 1024)]:
        prefix = f"EchoNext_{split}_"
        if args.local_dir is not None:
            tab = np.load(args.local_dir / (prefix + "tabular_features.npy"), mmap_mode="r", allow_pickle=False)
        else:
            tab = np.load(io.BytesIO(fetch(prefix + "tabular_features.npy")[0]), allow_pickle=False)
        n = len(tab)
        if tab.shape != (n, 7):
            raise ValueError("Unexpected tabular shape")
        name = prefix + "waveforms.npy"
        if args.local_dir is not None:
            waveform = np.load(args.local_dir / name, mmap_mode="r", allow_pickle=False)
            require_waveform(waveform.shape, waveform.dtype, n)
        else:
            header, total = fetch(name, 0, 4095)
            stream = io.BytesIO(header)
            if np.lib.format.read_magic(stream) != (1, 0):
                raise ValueError("Unsupported array header")
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
            require_waveform(shape, dtype, n, fortran)
            offset, stride = stream.tell(), dtype.itemsize * 30_000
            if total != offset + n * stride:
                raise ValueError("Inconsistent object size")
        edges = np.linspace(0, n, limit // 64 + 1, dtype=int)
        starts = (edges[1:] + edges[:-1] - 64) // 2
        width = 16
        if args.probe:
            starts, width = starts[:1], 4
        else:
            starts = (starts[:, None] + np.arange(0, 64, width)).ravel()

        remote = None if args.local_dir is not None else (name, offset, stride, total, dtype, shape)
        local = waveform if remote is None else None

        def block(start, width, tab, waveform, remote):
            if remote is None:
                wave = waveform[start : start + width]
            else:
                name, offset, stride, total, dtype, shape = remote
                parts = []
                for position in range(start, start + width, 16):
                    end = min(position + 16, start + width)
                    body, size = fetch(name, offset + position * stride, offset + end * stride - 1)
                    if size != total:
                        raise ValueError("Changed waveform object")
                    parts.append(body)
                wave = np.frombuffer(b"".join(parts), dtype).reshape(width, *shape[1:])
            if not np.isfinite(wave).all() or not np.isfinite(tab[start : start + width]).all():
                raise ValueError("Non-finite model inputs")
            return wave

        fingerprint = hashlib.sha256((vendor / "weights.pt").read_bytes()).hexdigest()
        pending = [
            int(start) for start in starts if not (destination / f"{split}-{start}-{fingerprint[:12]}.npz").exists()
        ]
        failures = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool, torch.inference_mode():
            for first in range(0, len(pending), args.workers):
                futures = {
                    pool.submit(block, start, width, tab, local, remote): start
                    for start in pending[first : first + args.workers]
                }
                for future in as_completed(futures):
                    start = futures[future]
                    try:
                        wave = future.result()
                    except (OSError, ValueError) as exc:
                        reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
                        failure = f"{split} rows {start}–{start + width - 1}: {reason}"
                        failures.append(failure)
                        print(failure, file=sys.stderr, flush=True)
                        continue
                    scores = []
                    for j in range(0, width, 16):
                        logits = model(
                            (
                                torch.tensor(wave[j : j + 16], dtype=torch.float32),
                                torch.tensor(tab[start + j : start + min(j + 16, width)], dtype=torch.float32),
                            )
                        )
                        scores.append(logits.sigmoid().numpy())
                    target = destination / f"{split}-{start}-{fingerprint[:12]}.npz"
                    temp = target.with_suffix(".partial.npz")
                    np.savez(temp, rows=np.arange(start, start + width), scores=np.concatenate(scores))
                    temp.replace(target)
                    print(f"{split} rows {start}–{start + width - 1}, saved {width} scores", flush=True)
        if failures:
            raise RuntimeError(f"{len(failures)} {split} ranges failed. Completed ranges were saved.")


if __name__ == "__main__":
    main()
