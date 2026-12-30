"""Test ordinal echo wall-thickness supervision against a matched binary head."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from paired_metrics import freeze
from scipy.special import expit
from shd_atrial_distribution import diagnostic_rows
from shd_multitask import covariates, design
from shd_offset import sha
from shd_screening import METADATA_SHA, splits
from sklearn.ensemble import HistGradientBoostingClassifier
from torch import nn

THRESHOLDS = np.array([10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0])
PRIMARY = int(np.flatnonzero(THRESHOLDS == 13)[0])


def target(frame):
    mm = 10 * frame[["ivs_measurement", "lvpw_measurement"]].to_numpy(float)
    known = (np.isfinite(mm) & (mm > 0) & (mm <= 60)).all(1)
    return known, mm[known].max(1)


class WallModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(12, 48), nn.SiLU(), nn.Dropout(0.1), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 1)
        )
        self.center = nn.Parameter(torch.zeros(()))
        self.spacing = nn.Parameter(torch.full((len(THRESHOLDS) - 1,), -0.4))

    def forward(self, x):
        increase = nn.functional.softplus(self.spacing).cumsum(dim=0)
        cut = torch.cat([self.center.view(1), self.center + increase])
        return self.trunk(x) + cut[PRIMARY] - cut


def fit(args, x, target, weight, mode):
    path = args.cache / f"{mode}.pt"
    check = path.with_suffix(".sha256")
    torch.manual_seed(args.seed)
    model = WallModel()
    if path.exists():
        if sha(path) != check.read_text():
            raise ValueError("Changed wall-thickness checkpoint")
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return model.eval()
    y = (target[:, None] >= THRESHOLDS).astype("f")
    data, label, weights = map(torch.as_tensor, (x, y, weight))
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    rng = np.random.default_rng(args.seed)
    for epoch in range(12):
        for batch in np.array_split(rng.permutation(len(x)), max(1, len(x) // 512)):
            error = nn.functional.binary_cross_entropy_with_logits(model(data[batch]), label[batch], reduction="none")
            loss = error[:, PRIMARY] if mode == "binary" else 0.5 * (error[:, PRIMARY] + error.mean(dim=1))
            opt.zero_grad()
            (loss * weights[batch]).mean().backward()
            opt.step()
        if (epoch + 1) % 4 == 0:
            print(mode, epoch + 1, flush=True)
    tmp = path.with_suffix(".partial")
    torch.save(model.state_dict(), tmp)
    tmp.replace(path)
    check.write_text(sha(path))
    return model.eval()


@torch.inference_mode()
def predict(model, x):
    z = model(torch.as_tensor(x)).numpy()
    if (np.diff(z, axis=1) > 1e-6).any():
        raise ValueError("Ordinal probabilities must be monotonic in the thickness threshold")
    return expit(z[:, PRIMARY])


def run(args):
    if sha(args.metadata) != METADATA_SHA:
        raise ValueError("EchoNext metadata differs")
    source = splits(pd.read_csv(args.metadata, low_memory=False))
    train, dev = source["train"], source["val"]
    train_keep, yy = target(train)
    dev_keep, yd = target(dev)
    x = covariates(train)[train_keep]
    eval_x = covariates(dev)[dev_keep]
    center = np.nanmedian(x, axis=0)
    scale = np.nanstd(x, axis=0)
    if not np.all(scale > 0):
        raise ValueError("Source features lack variance")
    weight = 1 / train.loc[train_keep].groupby("patient_key").patient_key.transform("size").to_numpy()
    weight = (weight / weight.mean()).astype("f")
    official = dev.lvwt_gte_13_flag.to_numpy()[dev_keep]
    known = np.isin(official, [0, 1])
    # Round only for a provenance sensitivity count. Training uses source measurement values as released.
    mismatch = np.count_nonzero(official[known] != (yd[known] >= 13))
    freeze(
        args.cache / "protocol.json",
        dict(
            code=sha(Path(__file__)),
            metadata=sha(args.metadata),
            center=center.tolist(),
            scale=scale.tolist(),
            thresholds=THRESHOLDS.tolist(),
            seed=args.seed,
            patients=train.loc[train_keep, "patient_key"].nunique(),
            records=len(x),
            label="13 mm maximum of reported interventricular septum and posterior-wall echo measurements",
            policy="Both arms fit the same ECG covariates on identical patients. Use the official development "
            "split and do not proceed if ordinal fails to exceed both binary and boosting case yield at 10%.",
        ),
    )
    probabilities = {}
    for mode in ("binary", "ordinal"):
        model = fit(args, design(x, center, scale), yy, weight, mode)
        probabilities[mode] = predict(model, design(eval_x, center, scale))
    boost = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, random_state=args.seed)
    boost.fit(x, yy >= 13, sample_weight=weight)
    probabilities["boosting"] = boost.predict_proba(eval_x)[:, 1]
    positive = (yd >= 13)[:, None].astype(int)
    compare = {str(cap): diagnostic_rows(positive, probabilities, cap) for cap in (0.05, 0.1, 0.2)}
    primary = compare["0.1"]
    gate = primary["ordinal"]["queue"]["detected"][0] > max(
        primary[name]["queue"]["detected"][0] for name in ("binary", "boosting")
    )
    freeze(
        args.output,
        dict(
            official_label_disagreement=int(mismatch),
            both_wall_measures=len(yd),
            known_official_label=int(known.sum()),
            positive_13mm=int(positive.sum()),
            development=compare,
            advances=gate,
            protocol=sha(args.cache / "protocol.json"),
            models={mode: sha(args.cache / f"{mode}.pt") for mode in ("binary", "ordinal")},
        ),
    )
    print(
        json.dumps({key: {k: v["queue"]["detected"][0] for k, v in row.items()} for key, row in compare.items()}),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("metadata", "cache", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    run(args)
