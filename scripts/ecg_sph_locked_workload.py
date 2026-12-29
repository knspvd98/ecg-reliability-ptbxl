"""Match the original model's realized SPH false alarms without new scoring."""

import json
from pathlib import Path

import numpy as np
import requests
from ecg_sph_transfer import ARMS, HYP, sample
from voltage_reliability import digest, freeze

root = Path("work/plan-12w/window3")
cache = root / "ecg-sph"
raw = json.loads((cache / "stream.json").read_text())
with requests.Session() as session:
    roster, meta = sample(session, 1600)
protocol = json.loads((cache / "protocol.json").read_text())
if (
    raw["protocol_sha256"] != digest(cache / "protocol.json")
    or protocol["metadata_sha256"] != meta
    or set(roster.index) != set(raw["rows"])
):
    raise ValueError("Archived comparison does not match the SPH protocol")
idx = [k for k in roster.index if raw["rows"][k] is not None]
y = roster.loc[idx, "y"].to_numpy(bool)
z = np.asarray([raw["rows"][k] for k in idx]).T
cut = json.loads((root / "ecg-transfer/decision.json").read_text())["calibrated"][0]["cut"][HYP]
locked = (z[0] >= cut) & ~y
order = np.argsort(-z, axis=1, kind="stable")


def tallies(w):
    rank_y = y[order]
    m = w[order]
    return (m * rank_y * ((m * ~rank_y).cumsum(1) <= int(w @ locked))).sum(1)


quota = int(locked.sum())
observed = tallies(np.ones(len(y), int))
rng = np.random.default_rng(776)
samples = np.empty((5000, 2), int)
positive = np.flatnonzero(y)
negative = np.flatnonzero(~y)
for row in samples:
    w = np.bincount(np.r_[rng.choice(positive, len(positive)), rng.choice(negative, len(negative))], minlength=len(y))
    value = tallies(w)
    row[:] = value[1:] - value[0]
artifact = dict(
    false_alarms=quota,
    positive=int(y.sum()),
    detected=dict(zip(ARMS, map(int, observed), strict=False)),
    contrasts_vs_original=dict(zip(ARMS[1:], np.quantile(samples, [0.0125, 0.9875], axis=0).T.tolist(), strict=False)),
    interpretation="Secondary SPH operating point. Patient resamples estimate the frozen original cutoff's false-alarm count and rebuild each matched queue.",
    protocol_sha256=raw["protocol_sha256"],
)
freeze(Path("outputs/plan-12w/window3/ecg-sph-locked-workload.json"), artifact)
print(artifact)
