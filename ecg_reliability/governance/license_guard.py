"""Local asset policy for research and commercial configurations."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass


class LicenseComplianceError(RuntimeError):
    """Raised when a commercial build attempts to use research-only data or weights."""


@dataclass(frozen=True)
class AssetLicense:
    asset_id: str
    license_name: str
    commercial_allowed: bool
    reason: str


ASSET_REGISTRY: dict[str, AssetLicense] = {
    # ECG datasets
    "ptb-xl": AssetLicense("ptb-xl", "CC BY 4.0", True, "Permits commercial use with attribution."),
    "ptb-xl-plus": AssetLicense("ptb-xl-plus", "CC BY 4.0", True, "Permits commercial use with attribution."),
    "code-15%": AssetLicense("code-15%", "CC BY 4.0", True, "Permits commercial use with attribution."),
    "ecg-arrhythmia": AssetLicense("ecg-arrhythmia", "CC BY 4.0", True, "PhysioNet v1.0.0 Ningbo/Chapman CC BY 4.0."),
    "ningbo": AssetLicense("ningbo", "CC BY 4.0", True, "Subset JS10647-JS45551 of ecg-arrhythmia CC BY 4.0."),
    "sph": AssetLicense("sph", "CC0 1.0", True, "Public domain dedication."),
    "georgia": AssetLicense("georgia", "CC BY 4.0", True, "Challenge 2021 Georgia cohort."),
    # ECG foundation weights
    "ecgfounder": AssetLicense("ecgfounder", "MIT", True, "PKUDigitalHealth/ECGFounder MIT License."),
    "ecg-fm": AssetLicense("ecg-fm", "MIT", True, "bowang-lab/ECG-FM MIT License."),
    # Research-only assets
    "echonext": AssetLicense(
        "echonext",
        "PhysioNet Restricted Health Data License 1.5.0",
        False,
        "Scientific research and educational use only; commercial deployment prohibited.",
    ),
    "introecg": AssetLicense(
        "introecg",
        "Non-Commercial + Pending Institutional Patents",
        False,
        "PierreElias/IntroECG & EchoNext Minimodel are non-commercial only.",
    ),
    "echonext-mini": AssetLicense(
        "echonext-mini",
        "Non-Commercial + Pending Institutional Patents",
        False,
        "EchoNext Minimodel weights are non-commercial only.",
    ),
    "mimic-iv": AssetLicense(
        "mimic-iv",
        "PhysioNet Credentialed Health Data License 1.5.0",
        False,
        "Research-only quarantine; do not ship weights trained on MIMIC-IV in commercial builds.",
    ),
    "mimic-iv-ecg": AssetLicense(
        "mimic-iv-ecg",
        "PhysioNet Credentialed Health Data License 1.5.0",
        False,
        "Research-only quarantine.",
    ),
    "hubert-ecg": AssetLicense(
        "hubert-ecg",
        "CC BY-NC 4.0",
        False,
        "Non-commercial license.",
    ),
}


def normalize_asset_id(name: str) -> str:
    return name.strip().lower().replace("_", "-")


def assert_commercial_clean(assets: Iterable[str], *, commercial: bool = True) -> None:
    """Verify every referenced dataset or model weight is cleared for commercial builds."""
    if not commercial:
        return
    violations: list[str] = []
    for raw_name in assets:
        key = normalize_asset_id(raw_name)
        entry = ASSET_REGISTRY.get(key)
        if entry is None:
            violations.append(
                f"{raw_name!r}: unknown asset (must be registered in ASSET_REGISTRY before commercial use)"
            )
        elif not entry.commercial_allowed:
            violations.append(f"{raw_name!r} ({entry.license_name}): {entry.reason}")
    if violations:
        raise LicenseComplianceError(
            "Commercial IP firewall blocked build due to non-commercial or unregistered assets:\n- "
            + "\n- ".join(violations)
        )
