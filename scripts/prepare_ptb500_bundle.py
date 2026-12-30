"""Build a 500 Hz PTB-XL bundle with 12 leads and integer microvolt values."""

from __future__ import annotations

import argparse
import ast
import concurrent.futures as cf
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    with zipfile.ZipFile(args.zip) as zf:
        root_prefix = next(n.split("/")[0] for n in zf.namelist() if n.endswith("ptbxl_database.csv"))
        db = pd.read_csv(io.BytesIO(zf.read(f"{root_prefix}/ptbxl_database.csv")))
        scp = pd.read_csv(io.BytesIO(zf.read(f"{root_prefix}/scp_statements.csv")), index_col=0)
        diag_scp = scp[scp["diagnostic"] == 1]

        def map_superclasses(code_str: str) -> set[str]:
            codes = ast.literal_eval(code_str)
            out = set()
            for k in codes:
                if k in diag_scp.index:
                    out.add(str(diag_scp.loc[k, "diagnostic_class"]))
            return out

        supers = [map_superclasses(s) for s in db["scp_codes"]]
        # 3 clinical endpoints: ABNORMAL (not NORM or has pathology), URGENT (MI | STTC | CD), HYP
        y = np.zeros((len(db), 3), dtype=np.uint8)
        for i, sc in enumerate(supers):
            is_norm = sc == {"NORM"}
            y[i, 0] = 0 if is_norm else 1
            y[i, 1] = 1 if (sc & {"MI", "STTC", "CD"}) else 0
            y[i, 2] = 1 if "HYP" in sc else 0

        # Extract all records500 files to a temp dir or read via wfdb after unzipping records500
        extract_dir = args.output.parent / "ptbxl_extracted"
        if not (extract_dir / root_prefix / "records500").exists():
            members = [m for m in zf.namelist() if "/records500/" in m]
            zf.extractall(extract_dir, members=members)

    base_dir = extract_dir / root_prefix
    n = len(db)
    signals = np.empty((n, 12, 5000), dtype=np.int16)

    def read_one(idx_row: tuple[int, str]) -> tuple[int, np.ndarray]:
        idx, rel = idx_row
        rec = wfdb.rdrecord(str(base_dir / rel))
        # Physical mV -> uV int16
        arr = np.rint(rec.p_signal.T * 1000.0).clip(-32768, 32767).astype(np.int16)
        if arr.shape != (12, 5000):
            raise ValueError(f"Unexpected shape {arr.shape} for {rel}")
        return idx, arr

    items = list(enumerate(db["filename_hr"].tolist()))
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        for idx, arr in pool.map(read_one, items):
            signals[idx] = arr
            if (idx + 1) % 5000 == 0:
                print(f"Loaded {idx + 1}/{n} 500Hz records", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output,
        signals=signals,
        fold=db["strat_fold"].to_numpy(dtype=np.int16),
        site=db["site"].fillna(-1).to_numpy(dtype=np.int32),
        patient_id=db["patient_id"].to_numpy(dtype=np.int64),
        ecg_id=db["ecg_id"].to_numpy(dtype=np.int64),
        y=y,
    )
    print(f"Saved {args.output} ({n} records, HYP={int(y[:, 2].sum())})", flush=True)


if __name__ == "__main__":
    main()
