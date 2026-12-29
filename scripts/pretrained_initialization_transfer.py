"""Matched HYP fine-tuning of random and two frozen-source SSL initializations."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import train_ptbxl_100hz_longrun as tr
from torch import nn


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def model() -> nn.Module:
    return tr.ResNet1D(in_channels=12, num_classes=5, hidden_dim=32, dropout=0.2)


def threshold(scores: np.ndarray, labels: np.ndarray, fpr: float = 0.10) -> float:
    neg = np.asarray(scores)[~np.asarray(labels, dtype=bool)]
    if len(neg) < 10:
        raise ValueError("too few negatives to set threshold")
    return float(np.quantile(neg, 1 - fpr, method="higher"))


def fixed_metrics(scores: np.ndarray, labels: np.ndarray, cut: float) -> dict[str, object]:
    y = np.asarray(labels, dtype=bool)
    pred = np.asarray(scores) >= cut
    tp = int((pred & y).sum())
    fp = int((pred & ~y).sum())
    return {
        "records": len(y),
        "positives": int(y.sum()),
        "threshold": float(cut),
        "tp": tp,
        "fp": fp,
        "fpr": fp / max(1, int((~y).sum())),
        "sensitivity": tp / max(1, int(y.sum())),
        "average_precision": tr.average_precision(y, scores),
    }


def patient_bootstrap(labels: np.ndarray, a: np.ndarray, b: np.ndarray, groups: np.ndarray, seed: int) -> list[float]:
    labels = np.asarray(labels, bool)
    groups = np.asarray(groups)
    unique, inv = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    deltas = np.empty(4000, np.float32)
    for j in range(len(deltas)):
        mult = np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))[inv]
        nneg = int((mult * ~labels).sum())
        quota = round(0.10 * nneg)
        ta, _ = tr.quota_metrics(labels, a, quota, multiplicity=mult)
        tb, _ = tr.quota_metrics(labels, b, quota, multiplicity=mult)
        deltas[j] = ta - tb
    return [float(x) for x in np.quantile(deltas, [0.025, 0.5, 0.975])]


def smoke(pre: dict[str, Path], device: torch.device) -> dict[str, object]:
    hashes = {}
    states = {}
    for name, path in [("A", None), ("B", pre["B"]), ("C", pre["C"])]:
        torch.manual_seed(90210)
        net = model().to(device)
        before = tr.tensor_state_sha256(net.head.state_dict())
        if path:
            ck = torch.load(path, map_location="cpu", weights_only=False)
            src = ck.get("model", ck.get("state_dict", ck))
            for stem, module in (("encoder.stem.", net.stem), ("encoder.layers.", net.layers)):
                d = {k[len(stem) :]: v for k, v in src.items() if k.startswith(stem)}
                if not d:
                    raise ValueError(f"missing {stem} in {path}")
                module.load_state_dict(d, strict=True)
            if tr.tensor_state_sha256(net.head.state_dict()) != before:
                raise RuntimeError("pretraining changed classifier head")
        states[name] = {k: v.detach().cpu().clone() for k, v in net.head.state_dict().items()}
        hashes[name] = before
        out = net(torch.randn(2, 12, 1000, device=device))
        loss = nn.BCEWithLogitsLoss()(out, torch.zeros_like(out))
        loss.backward()
        opt = torch.optim.AdamW(net.parameters(), lr=0.002)
        opt.step()
        if out.shape != (2, 5):
            raise RuntimeError("five-label forward failed")
        del net
    if len(set(hashes.values())) != 1:
        raise RuntimeError(f"classifier head differs across initializations: {hashes}")
    return {
        "head_sha256_by_initialization": hashes,
        "identical_head": True,
        "full_cycle": "forward, five-label BCE, backward, AdamW step passed",
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--fold8", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--ssl-ptb", type=Path, required=True)
    p.add_argument("--ssl-mixed", type=Path, required=True)
    p.add_argument("--sph", type=Path, required=True)
    p.add_argument("--georgia", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--smoke-only", action="store_true")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    out = a.output
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device(a.device)
    pre = {"B": a.ssl_ptb, "C": a.ssl_mixed}
    check = smoke(pre, device)
    atomic_json(out / "preflight.json", check)
    if a.smoke_only:
        print(json.dumps(check))
        return

    d = np.load(a.root / "ptb500_metadata.npz", allow_pickle=False)
    wave = np.load(a.root / "ptb100_signals.npy", mmap_mode="r")
    fold, patient, labels, ids = d["fold"], d["patient"], d["labels"], d["ecg_id"]
    train = np.flatnonzero(np.isin(fold, [1, 2, 3, 4, 5, 6]))
    val = np.flatnonzero(fold == 7)
    cal = np.flatnonzero(fold == 9)
    if (len(train), len(val), len(cal), int(labels[train, 4].sum())) != (6513, 1077, 700, 816):
        raise ValueError("PTB cohort differs from locked protocol")
    fold8_meta = np.load(a.fold8, allow_pickle=False)
    groups = [set(patient[ix]) for ix in (train, val, cal)] + [set(fold8_meta["patient"])]
    if tuple(map(len, groups)) != (5415, 890, 634, 1854):
        raise ValueError("patient counts differ from locked folds 1-7, 9 and 8")
    if any(groups[i] & groups[j] for i in range(len(groups)) for j in range(i + 1, len(groups))):
        raise ValueError("patient overlap across training, selection, threshold, and fold 8")
    if "site" in d and np.isin(d["site"], [1, 2]).any():
        raise ValueError("held-out institution records remain in source metadata")
    scale = float(
        np.sqrt(np.var(wave[train].astype(np.float32) * 0.001, axis=2).sum(dtype=np.float64) / (len(train) * 12))
    )
    pos = torch.as_tensor(
        len(train) / np.maximum(labels[train].astype(np.float32).sum(0), 1) - 1, dtype=torch.float32, device=device
    )
    protocol = {
        "initializations": {"A": "random", "B": str(a.ssl_ptb), "C": str(a.ssl_mixed)},
        "seed_list": [42, 43, 44],
        "train_folds": [1, 2, 3, 4, 5, 6],
        "selection_fold": 7,
        "threshold_fold": 9,
        "training": "same control trainer: batch 64, five-label weighted BCE, AdamW 0.002, ReduceLROnPlateau, max 20, patience 4, min_delta 1e-4; best fold-7 HYP AP",
        "evaluation": "fold8/SPH/Georgia after all checkpoints fixed; exploratory transfer; no architecture/seed selection",
        "patient_group_integrity": "train, fold 7, fold 9, fold 8 are disjoint (5,415, 890, 634, 1,854 patients); source metadata has no institution field, so the institutional holdout is inherited from its locked preprocessed fold assignment",
        "threshold": "fold9 negatives 90th percentile; unchanged external; local 50% calibration split, fixed per source",
        "cohorts": {
            "train_records": len(train),
            "train_patients": len(np.unique(patient[train])),
            "train_hyp": int(labels[train, 4].sum()),
            "validation_records": len(val),
            "validation_patients": len(np.unique(patient[val])),
            "validation_hyp": int(labels[val, 4].sum()),
            "calibration_records": len(cal),
        },
    }
    atomic_json(out / "protocol.json", protocol)
    run_rows = []
    scores = {}
    for seed in (42, 43, 44):
        for variant, init in (("A", None), ("B", a.ssl_ptb), ("C", a.ssl_mixed)):
            key = f"seed{seed}/{variant}"
            dest = out / "runs" / f"seed{seed}"
            summary, _ = tr.train_variant(variant, wave, d, train, val, scale, pos, device, dest, seed, init)
            net = summary.pop("model")
            logits = {"fold9": tr.predict(net, wave, cal, scale, device)}
            logits["fold7"] = tr.predict(net, wave, val, scale, device)
            for nm, path in (("fold8", a.fold8), ("sph", a.sph), ("georgia", a.georgia)):
                q = np.load(path, allow_pickle=False)
                w = q["signals"]
                ix = np.arange(len(w))
                logits[nm] = tr.predict(net, w, ix, scale, device)[:, 4]
            logits["fold9"] = logits["fold9"][:, 4]
            np.savez_compressed(out / "runs" / f"seed{seed}" / f"{variant}-scores.npz", **logits)
            row = {
                "key": key,
                "seed": seed,
                "initialization": variant,
                "checkpoint": summary["checkpoint_path"],
                "best_epoch": summary["best_epoch"],
                "best_fold7_hyp_ap": summary["best_validation_hyp_ap"],
                "history": summary["history"],
                "head_initialization_sha256": summary["head_initialization_sha256"],
                "encoder_initialization_sha256": summary["encoder_initialization_sha256"],
            }
            atomic_json(out / "runs" / f"seed{seed}" / f"{variant}-result.json", row)
            run_rows.append(row)
            scores[key] = logits
            atomic_json(out / "campaign-state.json", {"completed_runs": [r["key"] for r in run_rows], "last": row})
            del net
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # External reference is scored once, after the nine fold-7-selected runs.
    ref = model().to(device)
    tr.load_state(ref, a.baseline, device)
    ext = {}
    for nm, path in (("fold9", None), ("fold8", a.fold8), ("sph", a.sph), ("georgia", a.georgia)):
        if nm == "fold9":
            ext[nm] = tr.predict(ref, wave, cal, scale, device)[:, 4]
        else:
            q = np.load(path, allow_pickle=False)
            ext[nm] = tr.predict(ref, q["signals"], np.arange(len(q["signals"])), scale, device)[:, 4]
    np.savez_compressed(out / "external-longrun-scores.npz", **ext)
    # Deterministic, disjoint local threshold/evaluation halves fixed before use.
    panels = {}
    for name, path in (("sph", a.sph), ("georgia", a.georgia)):
        q = np.load(path, allow_pickle=False)
        y = np.asarray(q["labels"], bool)
        ids = q["ids"]
        rng = np.random.default_rng(9471 if name == "sph" else 9472)
        if name == "sph":
            groups = np.asarray(q["patient"])
            unique = np.unique(groups)
            rng.shuffle(unique)
            cutgroups = set(unique[: len(unique) // 2])
            ci = np.flatnonzero(np.isin(groups, list(cutgroups)))
            ei = np.flatnonzero(~np.isin(groups, list(cutgroups)))
        else:
            ci = []
            ei = []
            for label in (0, 1):
                g = np.flatnonzero(y == bool(label))
                rng.shuffle(g)
                ci.extend(g[: len(g) // 2])
                ei.extend(g[len(g) // 2 :])
            ci = np.array(sorted(ci))
            ei = np.array(sorted(ei))
            groups = np.asarray(q["ids"])
        panels[name] = {
            "labels": y,
            "ids": ids,
            "cal": np.asarray(ci),
            "eval": np.asarray(ei),
            "groups": groups,
            "linkage": "patient" if name == "sph" else "record",
        }
    # assemble stable paired results and threshold-transfer tables
    threshold_rows = []
    effect_rows = []
    all_scores = {"longrun": ext, **scores}
    {"fold8": np.load(a.fold8)["labels"], "sph": panels["sph"]["labels"], "georgia": panels["georgia"]["labels"]}
    fold8 = np.load(a.fold8, allow_pickle=False)
    cal_y = labels[cal, 4]
    ys = {
        "fold9": cal_y,
        "fold8": fold8["labels"][:, 4],
        "sph": panels["sph"]["labels"],
        "georgia": panels["georgia"]["labels"],
    }
    for name, sc in all_scores.items():
        c = threshold(sc["fold9"], cal_y)
        for panel in ("fold8", "sph", "georgia"):
            threshold_rows.append(
                {"model": name, "source": panel, "kind": "fold9_frozen", **fixed_metrics(sc[panel], ys[panel], c)}
            )
        for panel in ("sph", "georgia"):
            z = panels[panel]
            local = threshold(sc[panel][z["cal"]], z["labels"][z["cal"]])
            e = z["eval"]
            threshold_rows.append(
                {
                    "model": name,
                    "source": panel,
                    "kind": "threshold_comparison_eval_half_fold9",
                    **fixed_metrics(sc[panel][e], z["labels"][e], c),
                }
            )
            threshold_rows.append(
                {
                    "model": name,
                    "source": panel,
                    "kind": "threshold_comparison_eval_half_local",
                    **fixed_metrics(sc[panel][e], z["labels"][e], local),
                }
            )
    with (out / "threshold-transfer.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(threshold_rows[0]))
        wr.writeheader()
        wr.writerows(threshold_rows)
    for seed in (42, 43, 44):
        for pair, x, z in (("B-A", "B", "A"), ("C-B", "C", "B")):
            sa = scores[f"seed{seed}/{x}"]
            sb = scores[f"seed{seed}/{z}"]
            for panel, y, groups in (
                ("fold8", fold8["labels"][:, 4], fold8["patient"]),
                ("sph", panels["sph"]["labels"], panels["sph"]["groups"]),
                ("georgia", panels["georgia"]["labels"], panels["georgia"]["groups"]),
            ):
                quota = round(0.10 * int((~y.astype(bool)).sum()))
                ta, _ = tr.quota_metrics(y, sa[panel], quota)
                tb, _ = tr.quota_metrics(y, sb[panel], quota)
                effect_rows.append(
                    {
                        "seed": seed,
                        "contrast": pair,
                        "source": panel,
                        "delta_tp_at_same_10pct_negative_budget": ta - tb,
                        "paired_bootstrap_95pct_tp_delta": patient_bootstrap(
                            y, sa[panel], sb[panel], groups, seed + 911
                        ),
                    }
                )
    atomic_json(
        out / "initialization-effects.json",
        {
            "runs": run_rows,
            "paired_effects": effect_rows,
            "pretraining_claim": "conditional on these two saved pretrained weight sets; fine-tuning seeds are not pretraining replications",
        },
    )
    # training curves as lightweight SVG, no extra plotting dependency
    from subprocess import run

    run(
        [
            sys.executable,
            str(Path(__file__).with_name("render_pretraining_transfer_curves.py")),
            "--runs",
            str(out / "runs"),
            "--output",
            str(out / "training-curves.svg"),
        ],
        check=True,
    )
    print(
        json.dumps(
            {
                "complete_runs": len(run_rows),
                "output": str(out),
                "effects": len(effect_rows),
                "threshold_rows": len(threshold_rows),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
