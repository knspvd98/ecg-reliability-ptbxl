"""Validate PTB-XL record alignment and patient separation before training."""

import zipfile

import numpy as np
import pandas as pd


def check_ptbxl(bundle, archive):
    with zipfile.ZipFile(archive) as zf:
        name = next(n for n in zf.namelist() if n.endswith("/ptbxl_database.csv"))
        with zf.open(name) as stream:
            table = pd.read_csv(stream, usecols=["ecg_id", "patient_id", "strat_fold", "site"])
    if table.ecg_id.duplicated().any() or table.patient_id.isna().any():
        raise ValueError("Invalid PTB-XL identifiers")
    for key, column in (("ecg_id", "ecg_id"), ("patient_id", "patient_id"), ("fold", "strat_fold"), ("site", "site")):
        if key not in bundle or not np.array_equal(bundle[key], table[column].fillna(-1).to_numpy()):
            raise ValueError(f"PTB-XL bundle and archive disagree on {key}")


def check_splits(patient, train, validation, *evaluation):
    train_ids = set(patient[train])
    val_ids = set(patient[validation])
    if train_ids & val_ids:
        raise ValueError("Patients shared by training and validation")
    development = train_ids | val_ids
    if any(development.intersection(patient[ix]) for ix in evaluation):
        raise ValueError("Patients shared by development and evaluation")
