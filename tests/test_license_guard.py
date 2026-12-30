from __future__ import annotations

import pytest

from ecg_reliability.governance.license_guard import LicenseComplianceError, assert_commercial_clean


def test_commercial_clean_allows_ptbxl_code15_ecgfounder():
    assert_commercial_clean(["ptb-xl", "code-15%", "ningbo", "sph", "georgia", "ecgfounder", "ecg-fm"], commercial=True)


@pytest.mark.parametrize(
    "blocked", ["echonext", "introecg", "echonext-mini", "mimic-iv", "mimic-iv-ecg", "hubert-ecg", "unregistered"]
)
def test_commercial_clean_blocks_quarantined_assets(blocked: str):
    with pytest.raises(LicenseComplianceError):
        assert_commercial_clean(["ptb-xl", blocked], commercial=True)


def test_research_mode_allows_quarantined_assets():
    assert_commercial_clean(["echonext", "echonext-mini", "mimic-iv"], commercial=False)
