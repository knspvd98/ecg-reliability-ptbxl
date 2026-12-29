"""Stream a prespecified Georgia sample for a locked PTB-XL model comparison."""

import argparse
import hashlib
import io
import json
import re
import time
from pathlib import Path

import numpy as np
import requests
import torch
from gain_reliability import rank_comparison, rank_matched
from scipy.io import loadmat
from scipy.signal import resample_poly
from unig_evaluate import load_fit
from voltage_reliability import HYP, digest, freeze, inputs, predict

from ecg_reliability.external.challenge2021 import (
    STANDARD_12_LEAD_ORDER,
    _extract_metadata_from_comments,
    canonical_lead_name,
)
from ecg_reliability.external.label_mapping import parse_snomed_dx_codes

BASE = "https://physionet.org/files/challenge-2021/1.0.3/training/georgia"
LVH = "164873001"
COUNTS_PER_GROUP = 40
TARGET = "ECG-annotated LVH versus no recorded LVH"


def fetch(session, path, limit, deadline):
    for attempt in range(5):
        if time.time() >= deadline:
            raise TimeoutError("Campaign data cutoff")
        try:
            with session.get(f"{BASE}/{path}", timeout=(7, 15), stream=True) as response:
                if response.status_code in (408, 429) or response.status_code >= 500:
                    response.raise_for_status()
                response.raise_for_status()
                expected = int(response.headers.get("Content-Length", 0))
                if expected > limit:
                    raise ValueError("Data object exceeds per-record stream bound")
                buf = io.BytesIO()
                for chunk in response.iter_content(65536):
                    buf.write(chunk)
                    if buf.tell() > limit:
                        raise ValueError("Data object exceeded per-record stream bound")
                return buf.getvalue()
        except (requests.Timeout, requests.ConnectionError) as error:
            retryable = error
        except requests.HTTPError as error:
            status = error.response.status_code if error.response is not None else 0
            if status not in (408, 429) and status < 500:
                raise
            retryable = error
        if attempt == 4:
            raise retryable
        time.sleep(min(2**attempt, 8))


def roster(session, cache, deadline, addition=0, prior_protocol=None):
    groups = {}
    rng = np.random.default_rng(20261221)
    previous = json.loads(prior_protocol.read_text()) if prior_protocol else None
    for group in (f"g{i}" for i in range(2, 12)):
        path = cache / f"{group}-RECORDS"
        if not path.exists():
            path.write_bytes(fetch(session, f"{group}/RECORDS", 100000, deadline))
        ids = sorted(path.read_text().split())
        if len(set(ids)) != len(ids) or not all(re.fullmatch(r"E\d{5}", key) for key in ids):
            raise ValueError("Unexpected release record list")
        if (
            previous
            and previous.get("groups", {}).get(group)
            and (
                previous.get("addition_per_group") == addition
                or (addition == 0 and len(previous["groups"][group]["selected"]) > COUNTS_PER_GROUP)
            )
        ):
            selected = previous["groups"][group]["selected"]
        elif previous and addition:
            original = previous["groups"][group]["selected"]
            remaining = sorted(set(ids) - set(original))
            extra = rng.choice(remaining, size=min(addition, len(remaining)), replace=False)
            selected = original + sorted(extra.tolist())
        else:
            chosen = rng.choice(ids, size=min(COUNTS_PER_GROUP, len(ids)), replace=False)
            selected = sorted(chosen.tolist())
        groups[group] = dict(total=len(ids), sha=digest(path), selected=selected)
    return groups


def parse_header(content):
    rows = content.decode("ascii").splitlines()
    first = rows[0].split()
    leads, fs, count = int(first[1]), int(first[2]), int(first[3])
    if leads != 12 or fs != 500 or count < 5000 or count > 15000:
        return None
    scales, offsets, names = [], [], []
    for lead in rows[1:13]:
        fields = lead.split()
        gain = re.fullmatch(r"([\d.]+)(?:\((-?\d+)\))?/mV", fields[2])
        if gain is None or float(gain[1]) <= 0:
            return None
        scales.append(float(gain[1]))
        offsets.append(float(gain[2] if gain[2] is not None else fields[4]))
        names.append(canonical_lead_name(fields[-1]))
    if set(names) != set(STANDARD_12_LEAD_ORDER):
        return None
    labels = parse_snomed_dx_codes(rows[13:])
    if not labels:
        return None
    patient = _extract_metadata_from_comments(rows[13:])["patient_id"]
    ordering = [names.index(key) for key in STANDARD_12_LEAD_ORDER]
    return count, scales, offsets, ordering, LVH in {str(v) for v in labels}, patient


def waveform(content, count, scale, offset, order):
    data = loadmat(io.BytesIO(content), variable_names=["val"])["val"]
    if data.shape != (12, count) or not np.isfinite(data).all():
        raise ValueError("Georgia signal does not match its header")
    mm = (data.astype("f") - np.asarray(offset, dtype="f")[:, None]) / np.asarray(scale, dtype="f")[:, None]
    start = (count - 5000) // 2
    x = resample_poly(mm[order, start : start + 5000], 1, 5, axis=-1)
    if x.shape != (12, 1000) or not np.isfinite(x).all():
        raise ValueError("Unexpected Georgia waveform grid after resampling")
    return x


@torch.inference_mode()
def scored(wave, models, heads, scale):
    x = inputs(np.stack(wave), scale).to("mps")
    return {
        name: predict(heads[name]["heads"][HYP], model(x).cpu().numpy()[:, [HYP]]) for name, model in models.items()
    }


def summarize(rows, protocol, output, complete):
    keep = [row for row in rows if "truth" in row]
    if not keep or len({row["truth"] for row in keep}) < 2:
        return
    y = np.array([row["truth"] for row in keep], dtype=bool)
    patients = [row["patient"] for row in keep]
    unique = all(value is not None for value in patients)
    groups = patients if unique else np.arange(len(y))
    arm_rows, arm_prob = {}, {}
    for arm in ("control", "joint"):
        p = np.array([row[arm] for row in keep])
        decision = p >= protocol["cutoffs"][arm]
        arm_prob[arm] = p
        arm_rows[arm] = dict(
            tp=int((decision & y).sum()),
            fn=int((~decision & y).sum()),
            fp=int((decision & ~y).sum()),
            brier=float(((p - y) ** 2).mean()),
        )
    fixed = rank_comparison(y, groups, arm_prob["control"], arm_prob["joint"], arm_rows["control"]["fp"])
    common = int((~y).sum() // 10)
    ranking_90 = {key: rank_matched(y, p, common, np.ones(len(y), dtype=int)) for key, p in arm_prob.items()}
    summary = dict(
        source=BASE,
        endpoint=TARGET,
        complete=complete,
        attempted=len(rows),
        records=len(y),
        positives=int(y.sum()),
        exclusions={
            key: sum(row.get("exclusion") == key for row in rows)
            for key in sorted({row["exclusion"] for row in rows if "exclusion" in row})
        },
        patient_linkage_available=unique,
        comparison_unit="patient" if unique else "record",
        frozen_cutoff=arm_rows,
        matched_at_control_fp=fixed,
        at_local_90pct_specificity={"cap": common, "tp": ranking_90},
        limitations="Independent archive, ECG annotation endpoint. Patient-level linkage may not be published. "
        "Record-level intervals can be too narrow when a patient contributes repeat exams.",
    )
    if complete:
        freeze(output, summary)
    else:
        output.with_suffix(".progress.json").write_text(json.dumps(summary, indent=2, allow_nan=False))


def run(args):
    spec = json.loads((args.fit / "protocol.json").read_text())
    rule = json.loads(args.decision.read_text())
    arms = rule["source_calibrators"]
    models = {name: load_fit(args.fit / f"{name}.pt", rule["fit"][name]["checkpoint"]) for name in ("control", "joint")}
    for model in models.values():
        model.eval()
    cutoffs = {name: arms[name]["cuts"][HYP] for name in arms}
    with requests.Session() as session:
        session.headers["User-Agent"] = "ECG-reliability-research/1.0 (bounded public cohort evaluation)"
        groups = roster(session, args.cache, args.deadline, args.add_per_group, args.prior_protocol)
        protocol = dict(
            code=digest(Path(__file__)),
            model_lock=digest(args.decision),
            groups=groups,
            addition_per_group=args.add_per_group,
            endpoint=TARGET,
            source=BASE,
            cutoffs=cutoffs,
            preprocessing="12 leads, header ADC gain and baseline -> mV, middle ten seconds, "
            "polyphase antialiasing at 100 Hz, frozen common scale.",
            g1_excluded="Avoid records from the first Georgia shard used in prior binary smoke work.",
        )
        freeze(args.cache / "protocol.json", protocol)
        completed = []
        for group, data in groups.items():
            ids = data["selected"]
            for i in range(0, len(ids), 8):
                batch = args.cache / f"{group}-{i:02d}.json"
                if batch.exists():
                    cached = json.loads(batch.read_text())
                    if sorted(row["record"] for row in cached) != sorted(ids[i : i + 8]):
                        raise ValueError("Unexpected previously streamed ECG record IDs")
                    completed.extend(cached)
                    continue
                result, queued, wave = [], [], []
                for key in ids[i : i + 8]:
                    path = f"{group}/{key}"
                    try:
                        header = fetch(session, f"{path}.hea", 16000, args.deadline)
                        fields = parse_header(header)
                        if fields is None:
                            result.append(dict(record=key, exclusion="unsupported or shorter than ten seconds"))
                            continue
                        content = fetch(session, f"{path}.mat", 600000, args.deadline)
                    except requests.HTTPError as error:
                        if error.response.status_code != 404:
                            raise
                        result.append(dict(record=key, exclusion="published record object unavailable"))
                        continue
                    count, gain, offset, order, label, patient = fields
                    wave.append(waveform(content, count, gain, offset, order))
                    queued.append(
                        dict(
                            record=key,
                            truth=label,
                            patient=patient,
                            source=hashlib.sha256(header + content).hexdigest(),
                        )
                    )
                if queued:
                    p = scored(wave, models, arms, spec["scale"])
                    for j, row in enumerate(queued):
                        row.update({name: float(values[j]) for name, values in p.items()})
                    result.extend(queued)
                freeze(batch, result)
                completed.extend(result)
            summarize(completed, protocol, args.output, complete=False)
            print(group, len(completed), sum("truth" in row for row in completed), flush=True)
        summarize(completed, protocol, args.output, complete=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "decision", "cache", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--deadline", type=int, default=1797787404)
    parser.add_argument(
        "--add-per-group",
        type=int,
        default=0,
        help="Append new random records to the cached roster without repeating prior records",
    )
    parser.add_argument("--prior-protocol", type=Path, help="Read the previous locked roster from a separate cache")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    run(args)
