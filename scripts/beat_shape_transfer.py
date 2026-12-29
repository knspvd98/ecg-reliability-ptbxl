"""Patient-disjoint, voltage-preserving full-trace and QRS-template HYP comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import train_ptbxl_100hz_longrun as tr
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt
from torch import nn

HYP = 4
MAX_PEAKS = 36
OFFSETS = np.arange(-30, 50)
QRS_BAND = butter(2, (5, 20), btype="bandpass", fs=100, output="sos")
MODES = ("full_only", "aligned", "misaligned")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def atomic_save(path: Path, value: object) -> None:
    temp = path.with_suffix(path.suffix + ".partial")
    torch.save(value, temp)
    temp.replace(path)


def extract_one(wave: np.ndarray) -> np.ndarray:
    """Find QRS-like centres without using any diagnosis labels."""
    raw = np.asarray(wave, dtype=np.float32) * 0.001
    filtered = sosfiltfilt(QRS_BAND, raw, axis=-1)
    energy = np.square(filtered)
    trace = uniform_filter1d(np.sqrt(np.median(energy, axis=0)), size=9)
    background = float(np.median(trace))
    amplitude = float(np.quantile(trace, 0.9) - background)
    out = np.full(MAX_PEAKS, -1, dtype=np.int16)
    if not np.isfinite(amplitude) or amplitude <= 0.001:
        return out
    peaks, _ = find_peaks(
        trace, height=background + 0.65 * amplitude, distance=27, prominence=max(0.004, 0.7 * amplitude)
    )
    peaks = peaks[(peaks >= 50) & (peaks < 925)]
    if not 3 <= len(peaks) <= MAX_PEAKS:
        return out
    rr = np.diff(peaks)
    if not 29 <= np.median(rr) <= 180:
        return out
    out[: len(peaks)] = peaks
    return out


def load_or_extract_peaks(wave: np.ndarray, path: Path, input_hash: str, device: torch.device) -> np.ndarray:
    marker = path.with_suffix(".json")
    if path.exists() and marker.exists():
        spec = json.loads(marker.read_text())
        if spec.get("input_hash") != input_hash or spec.get("array_sha256") != digest(path):
            raise ValueError(f"QRS cache fingerprint mismatch: {path}")
        peaks = np.load(path, mmap_mode="r", allow_pickle=False)
        if peaks.shape != (len(wave), MAX_PEAKS):
            raise ValueError("QRS cache shape differs from source waveform array")
        return peaks
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.stem + ".partial.npy")
    peaks = np.lib.format.open_memmap(temp, mode="w+", dtype=np.int16, shape=(len(wave), MAX_PEAKS))
    start = time.monotonic()
    for i in range(len(wave)):
        peaks[i] = extract_one(wave[i])
        if (i + 1) % 512 == 0:
            peaks.flush()
            print(
                json.dumps({"beat_extract_records": i + 1, "seconds": round(time.monotonic() - start, 1)}), flush=True
            )
    peaks.flush()
    del peaks
    temp.replace(path)
    atomic_json(
        marker, {"input_hash": input_hash, "array_sha256": digest(path), "records": len(wave), "max_peaks": MAX_PEAKS}
    )
    return np.load(path, mmap_mode="r", allow_pickle=False)


def beat_templates(wave: np.ndarray, peaks: np.ndarray, mode: str, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    result = np.zeros((len(wave), 12, len(OFFSETS)), dtype=np.float32)
    good = np.zeros(len(wave), dtype=bool)
    if mode == "full_only":
        return torch.from_numpy(result), torch.from_numpy(good)
    for i, marker in enumerate(peaks):
        centers = marker[marker >= 0]
        if len(centers) < 3:
            continue
        if mode == "misaligned":
            shift = np.resize(np.array([21, -19, 27, -23]), len(centers))
            centers = np.clip(centers + shift, 30, wave.shape[-1] - 51)
        beats = np.asarray(wave[i])[:, centers[:, None] + OFFSETS].astype(np.float32) * 0.001
        beats -= np.median(beats[:, :, :10], axis=-1, keepdims=True)
        result[i] = np.median(beats, axis=1) / scale
        good[i] = True
    return torch.from_numpy(result), torch.from_numpy(good)


class BeatResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.full = tr.ResNet1D(in_channels=12, num_classes=5, hidden_dim=32, dropout=0.2)
        self.beat = nn.Sequential(
            nn.Conv1d(12, 16, kernel_size=9, padding=4),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv1d(16, 16, kernel_size=7, stride=2, padding=3),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(4),
            nn.Flatten(),
        )
        self.fusion = nn.Linear(64, 5, bias=False)
        nn.init.zeros_(self.fusion.weight)

    def forward(self, x: torch.Tensor, template: torch.Tensor, good: torch.Tensor) -> torch.Tensor:
        return self.full(x) + self.fusion(self.beat(template)) * good[:, None]


def head_hash(net: BeatResNet) -> str:
    return tr.tensor_state_sha256(net.full.head.state_dict())


def batched_logits(
    net: BeatResNet,
    wave: np.ndarray,
    peaks: np.ndarray,
    indices: np.ndarray,
    mode: str,
    scale: float,
    device: torch.device,
) -> np.ndarray:
    net.eval()
    result = []
    with torch.inference_mode():
        for start in range(0, len(indices), 64):
            ix = indices[start : start + 64]
            x = tr.prepare_input(wave, ix, scale).to(device)
            template, good = beat_templates(wave[ix], peaks[ix], mode, scale)
            result.append(net(x, template.to(device), good.to(device)).float().cpu().numpy())
    return np.concatenate(result)


def train_one(
    mode: str,
    seed: int,
    wave: np.ndarray,
    labels: np.ndarray,
    train: np.ndarray,
    valid: np.ndarray,
    scale: float,
    pos_weight: torch.Tensor,
    peaks: np.ndarray,
    root: Path,
    device: torch.device,
    max_epochs: int,
    data_hash: str,
) -> tuple[dict, BeatResNet]:
    run = root / f"seed{seed}" / mode
    run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = BeatResNet().to(device)
    init_head = head_hash(net)
    init_model = tr.tensor_state_sha256(net.state_dict())
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    resume_path, best_path = run / "resume.pt", run / "best.pt"
    history = []
    best_ap = float("-inf")
    best_epoch = 0
    start_epoch = 0
    if resume_path.exists():
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        if (
            ck.get("seed") != seed
            or ck.get("mode") != mode
            or ck.get("data_hash") != data_hash
            or ck.get("initial_model_hash") != init_model
            or ck.get("initial_head_hash") != init_head
        ):
            raise ValueError(f"Resume fingerprint mismatch: {resume_path}")
        net.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        rng.bit_generator.state = ck["order_rng"]
        torch.set_rng_state(ck["torch_rng"])
        if device.type == "cuda" and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in ck["cuda_rng"]])
        start_epoch = int(ck["next_epoch"])
        history = list(ck["history"])
        best_ap = float(ck["best_ap"])
        best_epoch = int(ck["best_epoch"])
    labels[train].astype(np.float32)
    for epoch in range(start_epoch, max_epochs):
        net.train()
        order = rng.permutation(train)
        losses = []
        t = time.monotonic()
        for s in range(0, len(order), 64):
            ix = order[s : s + 64]
            x = tr.prepare_input(wave, ix, scale).to(device)
            template, good = beat_templates(wave[ix], peaks[ix], mode, scale)
            z = net(x, template.to(device), good.to(device))
            y = torch.as_tensor(labels[ix], dtype=torch.float32, device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(z, y)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        val_logits = batched_logits(net, wave, peaks, valid, mode, scale, device)
        truth = labels[valid, HYP].astype(bool)
        scores = val_logits[:, HYP]
        ap = tr.average_precision(truth, scores)
        quota = round(0.10 * int((~truth).sum()))
        tp, fp = tr.quota_metrics(truth, scores, quota)
        row = {
            "epoch": epoch + 1,
            "train_loss": float(np.mean(losses)),
            "fold7_hyp_ap": ap,
            "fold7_tp_at_10pct_negative_budget": tp,
            "fold7_fp_budget": quota,
            "seconds": time.monotonic() - t,
        }
        history.append(row)
        if ap > best_ap + 1e-4:
            best_ap = ap
            best_epoch = epoch + 1
            atomic_save(
                best_path,
                {
                    "model": net.state_dict(),
                    "epoch": epoch + 1,
                    "best_ap": best_ap,
                    "seed": seed,
                    "mode": mode,
                    "data_hash": data_hash,
                    "initial_model_hash": init_model,
                    "initial_head_hash": init_head,
                    "criterion": "fold-7 HYP average precision",
                },
            )
        atomic_save(
            resume_path,
            {
                "model": net.state_dict(),
                "optimizer": optimizer.state_dict(),
                "next_epoch": epoch + 1,
                "best_ap": best_ap,
                "best_epoch": best_epoch,
                "history": history,
                "order_rng": rng.bit_generator.state,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                "seed": seed,
                "mode": mode,
                "data_hash": data_hash,
                "initial_model_hash": init_model,
                "initial_head_hash": init_head,
            },
        )
        atomic_json(run / "history.json", history)
        print(json.dumps({"seed": seed, "mode": mode, **row, "best_epoch": best_epoch, "best_ap": best_ap}), flush=True)
    best = torch.load(best_path, map_location=device, weights_only=False)
    net.load_state_dict(best["model"])
    return {
        "seed": seed,
        "mode": mode,
        "best_epoch": best_epoch,
        "best_fold7_hyp_ap": best_ap,
        "checkpoint": str(best_path),
        "checkpoint_sha256": digest(best_path),
        "resume": str(resume_path),
        "resume_sha256": digest(resume_path),
        "initial_head_sha256": init_head,
        "initial_model_sha256": init_model,
        "history": history,
    }, net


def threshold_at_ten(scores: np.ndarray, labels: np.ndarray) -> float:
    negative = scores[~np.asarray(labels, dtype=bool)]
    return float(np.quantile(negative, 0.90, method="higher"))


def fixed_result(scores: np.ndarray, labels: np.ndarray, cut: float) -> dict:
    y = np.asarray(labels, dtype=bool)
    p = np.asarray(scores) >= cut
    tp = int((p & y).sum())
    fp = int((p & ~y).sum())
    return {
        "records": len(y),
        "hyp": int(y.sum()),
        "threshold": cut,
        "tp": tp,
        "fp": fp,
        "fpr": fp / max(1, int((~y).sum())),
        "sensitivity": tp / max(1, int(y.sum())),
        "average_precision": tr.average_precision(y, scores),
    }


def paired_bootstrap(
    y: np.ndarray, a: np.ndarray, b: np.ndarray, patient: np.ndarray, ids: np.ndarray, seed: int
) -> list[float]:
    y = np.asarray(y, dtype=bool)
    unique, group = np.unique(patient, return_inverse=True)
    rng = np.random.default_rng(seed)
    draws = np.empty(4000, dtype=np.int16)
    for j in range(len(draws)):
        mult = np.bincount(rng.integers(len(unique), size=len(unique)), minlength=len(unique))[group]
        quota = round(0.10 * int((mult * (~y)).sum()))
        ta, _ = tr.quota_metrics(y, a, quota, ids=ids, multiplicity=mult)
        tb, _ = tr.quota_metrics(y, b, quota, ids=ids, multiplicity=mult)
        draws[j] = tb - ta
    return [float(x) for x in np.quantile(draws, [0.025, 0.5, 0.975])]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--fold8", type=Path, required=True)
    p.add_argument("--sph", type=Path, required=True)
    p.add_argument("--georgia", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--smoke-only", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(4)
    device = torch.device(a.device)
    meta = np.load(a.data_dir / "ptb500_metadata.npz", allow_pickle=False)
    wave = np.load(a.data_dir / "ptb100_signals.npy", mmap_mode="r")
    fold, patient, labels, _ids = meta["fold"], meta["patient"], meta["labels"], meta["ecg_id"]
    if wave.shape != (8290, 12, 1000) or wave.dtype != np.int16 or labels.shape != (8290, 5):
        raise ValueError("PTB source array differs from locked 100-Hz bundle")
    train = np.flatnonzero(np.isin(fold, [1, 2, 3, 4, 5, 6]))
    valid = np.flatnonzero(fold == 7)
    cal = np.flatnonzero(fold == 9)
    if (len(train), len(valid), len(cal), int(labels[train, HYP].sum()), int(labels[valid, HYP].sum())) != (
        6513,
        1077,
        700,
        816,
        121,
    ):
        raise ValueError("PTB train, selection, or threshold cohort differs from locked split")
    fold8 = np.load(a.fold8, allow_pickle=False)
    group_sets = [set(patient[ix]) for ix in (train, valid, cal)] + [set(fold8["patient"])]
    if tuple(map(len, group_sets)) != (5415, 890, 634, 1854) or any(
        group_sets[i] & group_sets[j] for i in range(4) for j in range(i + 1, 4)
    ):
        raise ValueError("patient leakage or changed source fold sizes")
    scale = float(
        np.sqrt(np.var(wave[train].astype(np.float32) * 0.001, axis=2).sum(dtype=np.float64) / (len(train) * 12))
    )
    pos = torch.as_tensor(
        len(train) / np.maximum(labels[train].astype(np.float32).sum(0), 1) - 1, dtype=torch.float32, device=device
    )
    source_hash = hashlib.sha256(
        (
            digest(a.data_dir / "ptb500_metadata.npz") + digest(a.data_dir / "ptb100_signals.npy") + digest(a.fold8)
        ).encode()
    ).hexdigest()
    cache = a.output / "cache"
    peaks = load_or_extract_peaks(wave, cache / "ptb100-beats.npy", source_hash, device)
    beat_count = (peaks >= 0).sum(axis=1)
    aligned = beat_count >= 3
    protocol = {
        "hypothesis": "A full-trace ResNet plus aligned median QRS template improves HYP ranking; shifted beat centres are the matched placebo.",
        "modes": list(MODES),
        "seeds": a.seeds,
        "train_folds": [1, 2, 3, 4, 5, 6],
        "selection_fold": 7,
        "threshold_fold": 9,
        "source": {
            "records": len(train),
            "patients": len(group_sets[0]),
            "hyp": int(labels[train, HYP].sum()),
            "fold7_records": len(valid),
            "fold7_patients": len(group_sets[1]),
            "fold7_hyp": int(labels[valid, HYP].sum()),
            "fold9_records": len(cal),
            "fold9_patients": len(group_sets[2]),
        },
        "training": "batch 64, same per-seed order, weighted five-label BCE, AdamW 0.002, four epochs; choose best fold-7 HYP AP",
        "fallback": "missing or poor beat coverage disables beat residual, preserving full-trace prediction",
        "beat_coverage": {
            "records": int(len(aligned)),
            "aligned": int(aligned.sum()),
            "fallback": int((~aligned).sum()),
            "median_centres": float(np.median(beat_count[aligned])) if aligned.any() else None,
        },
        "limitation": "source metadata has no institution column; use the previously locked, patient-disjoint fold-8 cohort and report site results as exploratory",
        "input_sha256": {
            "metadata": digest(a.data_dir / "ptb500_metadata.npz"),
            "signals": digest(a.data_dir / "ptb100_signals.npy"),
            "fold8": digest(a.fold8),
        },
        "common_scale": scale,
        "code_sha256": digest(Path(__file__)),
    }
    atomic_json(a.output / "protocol.json", protocol)
    if a.smoke_only:
        net = BeatResNet().to(device)
        idx = train[:2]
        x = tr.prepare_input(wave, idx, scale).to(device)
        temp, good = beat_templates(wave[idx], peaks[idx], "aligned", scale)
        z = net(x, temp.to(device), good.to(device))
        loss = nn.BCEWithLogitsLoss(pos_weight=pos)(z, torch.as_tensor(labels[idx], dtype=torch.float32, device=device))
        loss.backward()
        print(
            json.dumps({"shape": list(z.shape), "beat_coverage": protocol["beat_coverage"], "full_cycle": "passed"}),
            flush=True,
        )
        return
    panel_specs = {
        "fold8": (fold8["signals"], fold8["labels"][:, HYP], fold8["patient"], fold8["ecg_id"]),
        "sph": None,
        "georgia": None,
    }
    for name, path in (("sph", a.sph), ("georgia", a.georgia)):
        d = np.load(path, allow_pickle=False)
        panel_specs[name] = (d["signals"], d["labels"], d["patient"], d["ids"])
    reports = []
    fixed = []
    effects = []
    for seed in a.seeds:
        logits = {}
        summaries = {}
        for mode in MODES:
            summary, net = train_one(
                mode, seed, wave, labels, train, valid, scale, pos, peaks, a.output, device, a.epochs, source_hash
            )
            summaries[mode] = summary
            logits[mode] = {
                "fold7": batched_logits(net, wave, peaks, valid, mode, scale, device)[:, HYP],
                "fold9": batched_logits(net, wave, peaks, cal, mode, scale, device)[:, HYP],
            }
            for panel, (pw, _py, _pp, _pid) in panel_specs.items():
                ppeaks = load_or_extract_peaks(
                    pw,
                    cache / f"{panel}-beats.npy",
                    hashlib.sha256(digest(path).encode()).hexdigest() if False else source_hash + panel,
                    device,
                )
                logits[mode][panel] = batched_logits(net, pw, ppeaks, np.arange(len(pw)), mode, scale, device)[:, HYP]
            np.savez_compressed(a.output / f"seed{seed}-{mode}-scores.npz", **logits[mode])
            reports.append(
                {
                    **summary,
                    "fold7_average_precision": tr.average_precision(
                        labels[valid, HYP].astype(bool), logits[mode]["fold7"]
                    ),
                }
            )
            del net
            if device.type == "cuda":
                torch.cuda.empty_cache()
        cuts = {mode: threshold_at_ten(logits[mode]["fold9"], labels[cal, HYP]) for mode in MODES}
        for mode in MODES:
            for panel, (_pw, py, _pp, _pid) in panel_specs.items():
                row = {
                    "seed": seed,
                    "mode": mode,
                    "source": panel,
                    "kind": "fold9_frozen_threshold",
                    **fixed_result(logits[mode][panel], py, cuts[mode]),
                }
                fixed.append(row)
        for panel, (_pw, py, pp, pid) in panel_specs.items():
            for mode, reference in (("aligned", "full_only"), ("misaligned", "full_only"), ("aligned", "misaligned")):
                units = np.arange(len(py)) if panel == "georgia" else pp
                quota = round(0.1 * int((~np.asarray(py, dtype=bool)).sum()))
                tp_mode = tr.quota_metrics(py, logits[mode][panel], quota, ids=pid)[0]
                tp_reference = tr.quota_metrics(py, logits[reference][panel], quota, ids=pid)[0]
                effects.append(
                    {
                        "seed": seed,
                        "contrast": f"{mode}-{reference}",
                        "source": panel,
                        "resampling_unit": "record" if panel == "georgia" else "patient",
                        "delta_tp_at_10pct_negative_budget": int(tp_mode - tp_reference),
                        "paired_bootstrap_95pct_delta": paired_bootstrap(
                            py, logits[reference][panel], logits[mode][panel], units, pid, seed + 1000
                        ),
                    }
                )
    atomic_json(a.output / "initialization-effects.json", {"runs": reports, "paired_effects": effects})
    # CSV is convenient for all three frozen thresholds and all sources.
    import csv

    with (a.output / "threshold-transfer.csv").open("w", newline="") as f:
        fields = list(fixed[0])
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(fixed)
    print(
        json.dumps(
            {
                "completed_runs": len(reports),
                "threshold_rows": len(fixed),
                "paired_effects": len(effects),
                "output": str(a.output),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
