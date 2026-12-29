"""Explore whether gain sensitivity detects frozen HYP errors on held-out sites."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from ecg_reliability.data.labels import TARGET_LABELS


def main():
    cache, output = map(Path, sys.argv[1:3])
    report = {
        "scope": "exploratory reanalysis of existing held-out-site predictions",
        "endpoint": "HYP interpretation errors, within original fixed operating point",
        "models": {},
    }
    for model in ("resnet", "tcn"):
        folder = cache / f"{model}_sites"
        cut = json.loads((folder / "lock.json").read_text())["cuts"]["zrg"]
        report["models"][model] = {}
        for site in (1, 2):
            path = folder / f"{site}.npz"
            expected = path.with_suffix(".sha256").read_text().strip()
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError("Changed held-out predictions")
            with np.load(path, allow_pickle=False) as data:
                y = data["y"][:, TARGET_LABELS.index("HYP")].astype(bool)
                scores = dict(zip(data["names"], data["probs"], strict=False))
                error = (scores["zrg"] >= cut) != y
                k = len(y) // 10
                orderings = {
                    "margin": -abs(scores["zrg"] - cut),
                    "gain_span": abs(scores["gain_1.2"] - scores["gain_0.8"]),
                    "model_disagreement": abs(scores["common"] - scores["zrg"]),
                }
                result = {}
                for name, values in orderings.items():
                    order = np.argsort(-values, kind="stable")[:k]
                    corrected = error[order]
                    result[name] = dict(
                        ap=average_precision_score(error, values),
                        errors=int(corrected.sum()),
                        misses=int((corrected & y[order]).sum()),
                    )
                report["models"][model][str(site)] = dict(
                    n=len(y),
                    target_positive=int(y.sum()),
                    slots=k,
                    total_errors=int(error.sum()),
                    random_expected=float(k * error.mean()),
                    methods=result,
                )
    with output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
