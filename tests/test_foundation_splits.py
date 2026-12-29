import zipfile

import numpy as np
import pytest

from ecg_reliability.data.foundation_splits import check_ptbxl, check_splits


def test_ptbxl_rejects_reordered_rows(tmp_path):
    archive = tmp_path / "ptbxl.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("ptbxl/ptbxl_database.csv", "ecg_id,patient_id,strat_fold,site\n1,8,1,\n2,9,7,2\n")
    bundle = {"ecg_id": [1, 2], "patient_id": [8, 9], "fold": [1, 7], "site": [-1, 2]}
    check_ptbxl(bundle, archive)
    with pytest.raises(ValueError, match="ecg_id"):
        check_ptbxl({**bundle, "ecg_id": [2, 1]}, archive)


def test_patient_overlap_checks_allow_overlapping_evaluation_cohorts():
    ids = np.array([10, 11, 12, 10])
    check_splits(ids, [0], [1], [2], [2])
    with pytest.raises(ValueError, match="development and evaluation"):
        check_splits(ids, [0], [1], [2, 3])
    with pytest.raises(ValueError, match="training and validation"):
        check_splits(ids, [0], [3], [2])
