"""100 Hz PTB-XL comparison with patient-disjoint discovery and replication."""

import argparse
import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ecg_reliability.data.labels import TARGET_LABELS
from ecg_reliability.data.preprocessing import STANDARD_12_LEAD_ORDER
from ecg_reliability.models.resnet1d import ResNet1D
from ecg_reliability.models.tcn import TCN


def prepare(index, archive, out):
    df = pd.read_parquet(index).sort_values("ecg_id")
    df = df[df.strat_fold != 10].reset_index(drop=True)
    if df.patient_id.isna().any() or df.groupby("patient_id").strat_fold.nunique().max() != 1:
        raise ValueError("Patient crosses folds")
    with zipfile.ZipFile(archive) as z:
        prefix = z.namelist()[0].split("/")[0] + "/"
        ref = pd.read_csv(z.open(prefix + "ptbxl_database.csv"), index_col="ecg_id").loc[df.ecg_id]
        for k in ["patient_id", "strat_fold", "filename_lr"]:
            if not np.array_equal(ref[k].values, df[k].values):
                raise ValueError(f"Index mismatch: {k}")
        data = np.lib.format.open_memmap(out / "signals.tmp", mode="w+", dtype="<i2", shape=(len(df), 12, 1000))
        for i, path in enumerate(df.filename_lr):
            h = z.read(prefix + path + ".hea").decode().splitlines()
            if (
                h[0].split()[1:4] != ["12", "100", "1000"]
                or [line.split()[-1].upper() for line in h[1:13]] != STANDARD_12_LEAD_ORDER
                or any(line.split()[1:3] != ["16", "1000.0(0)/mV"] for line in h[1:13])
            ):
                raise ValueError(f"Unsupported units or channels: {path}")
            data[i] = np.frombuffer(z.read(prefix + path + ".dat"), "<i2").reshape(1000, 12).T
        data.flush()
        (out / "signals.tmp").replace(out / "signals.npy")
    df.to_parquet(out / "index.parquet")


def perturb(x, kind):
    a = x.copy()
    if kind == "electrode":
        # A left-arm voltage error changes the Wilson terminal by one third.
        noise = 0.25 * np.sin(2 * np.pi * 0.7 * np.arange(x.shape[-1]) / 100)
        a += np.array([1, 0, -1, -0.5, 1, -0.5] + [-1 / 3] * 6)[None, :, None] * noise
    elif kind != "clean":
        a[:, list(kind)] = 0
    return a


def recover(x):
    # Only infer missing redundant channels from intact, non-flat I and II.
    a = x.copy()
    flat = np.ptp(x, axis=-1) < 1e-6
    i, ii = x[:, 0], x[:, 1]
    trustworthy = ~flat[:, :2].any(1) & (flat.sum(1) <= 4)
    estimates = np.stack([ii - i, -(i + ii) / 2, i - ii / 2, ii - i / 2], axis=1)
    # Reject inconsistent remaining limb observations.
    errors = np.sqrt(((estimates - x[:, 2:6]) ** 2).mean(2))
    trustworthy &= ((errors < 0.025) | flat[:, 2:6]).all(1)
    mask = flat[:, 2:6] & trustworthy[:, None]
    a[:, 2:6][mask] = estimates[mask]
    return a


def inputs(x, scale, masks=False, *, record_scale=False):
    x = x - x.mean(2, keepdims=True)
    if record_scale:
        scale = np.maximum(np.sqrt(np.mean(x**2, axis=(1, 2), keepdims=True)), 1e-6)
    elif scale is None:
        scale = np.maximum(x.std(2, keepdims=True), 1e-6)
    x = x / scale
    if masks:
        x = np.concatenate([x, np.broadcast_to(np.ptp(x, axis=2, keepdims=True) < 1e-6, x.shape)], 1)
    return torch.from_numpy(x.astype("f"))


def run(out, device, name, seed, epochs):
    start = time.monotonic()
    path = out / f"{name}_{seed}_{epochs}.pt"
    if path.exists() and all((out / f"{path.stem}_{fold}.npz").exists() for fold in (7, 8, 9)):
        return
    df = pd.read_parquet(out / "index.parquet")
    x = np.load(out / "signals.npy", mmap_mode="r")
    folds = df.strat_fold.to_numpy()
    train = np.flatnonzero(folds <= 6)
    y = df[TARGET_LABELS].values.astype("f")
    weights = len(train) / y[train].sum(0) - 1
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    scale = None
    if name not in ("lead", "record"):
        scale = float(
            np.sqrt(
                sum(np.var(x[b].astype("f") * 0.001, axis=2).sum(dtype=float) for b in np.array_split(train, 100))
                / (len(train) * 12)
            )
        )
    masks = name == "mask"
    net = (TCN if name == "tcn" else ResNet1D)(hidden_dim=32, in_channels=24 if masks else 12).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.from_numpy(weights).to(device))
    if path.exists():
        net.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    else:
        for epoch in range(epochs):
            order = rng.permutation(train)
            for batch in np.array_split(order, int(np.ceil(len(train) / 64))):
                signals = x[batch].astype("f") * 0.001
                if name in ("drop", "mask"):
                    aug = np.random.default_rng(seed + int(batch[0]) + epoch * len(x))
                    signals[aug.random(len(batch)) < 0.25, 2:6] = 0
                logits = net(inputs(signals, scale, masks, record_scale=name == "record").to(device))
                loss = criterion(logits, torch.from_numpy(y[batch]).to(device))
                opt.zero_grad()
                loss.backward()
                opt.step()
            print(name, seed, epoch, round(time.monotonic() - start, 1), float(loss.detach().cpu()), flush=True)
        torch.save(net.state_dict(), path)
    net.eval()

    @torch.no_grad()
    def infer(a):
        return np.concatenate(
            [net(b.to(device)).cpu().numpy() for b in inputs(a, scale, masks, record_scale=name == "record").split(64)]
        )

    for fold in (9, 7, 8):
        sel = folds == fold
        part = df.loc[sel]
        a = x[sel].astype("f") * 0.001
        noisy = part[["baseline_drift", "static_noise", "burst_noise", "electrodes_problems"]].notna().any(axis=1)
        result = dict(
            y=y[sel],
            patient=part.patient_id.to_numpy(),
            ids=part.ecg_id.to_numpy(),
            labels=TARGET_LABELS,
            noisy=noisy.to_numpy(),
            weights=weights,
            scale=scale or 0.0,
        )
        scenarios = {"clean": "clean"}
        if fold != 9 and name not in ("lead", "record"):
            scenarios.update(limb=(2, 3, 4, 5), single=(2,), chest=(7,), electrode="electrode")
        for key, kind in scenarios.items():
            b = perturb(a, kind)
            result[key] = infer(b)
            if fold != 9 and name in ("common", "tcn"):
                fixed = recover(b)
                changed = np.any(fixed != b, axis=(1, 2))
                p = result[key].copy()
                if changed.any():
                    p[changed] = infer(fixed[changed])
                result[key + "_fix"] = p
                result[key + "_changed"] = changed
        np.savez(out / f"{path.stem}_{fold}.npz", **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("index", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models", nargs="*", default=["lead", "common", "tcn", "drop", "mask"])
    args = parser.parse_args()
    if not set(args.models) <= {"lead", "record", "common", "tcn", "drop", "mask"}:
        parser.error("Unknown model")
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(3)
    contract = args.out / "inputs.json"
    with zipfile.ZipFile(args.archive) as z:
        entries = [
            (i.filename, i.CRC)
            for i in z.infolist()
            if "/records100/" in i.filename or i.filename.endswith("ptbxl_database.csv")
        ]
        archive_hash = hashlib.sha256(json.dumps(entries).encode()).hexdigest()
    spec = dict(
        archive_entries=archive_hash,
        index=hashlib.sha256(args.index.read_bytes()).hexdigest(),
        signal_version=1,
        hidden=32,
        lr=0.002,
        train_folds=list(range(1, 7)),
        device=args.device,
    )
    if contract.exists() and json.loads(contract.read_text()) != spec:
        raise ValueError("Changed training inputs require a separate run directory")
    if not (args.out / "index.parquet").exists():
        prepare(args.index, args.archive, args.out)
    contract.write_text(json.dumps(spec, indent=2))
    for model in args.models:
        run(args.out, args.device, model, args.seed, args.epochs)
