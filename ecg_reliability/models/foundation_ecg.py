"""Condition ECGFounder embeddings on measurements from the original millivolt signals."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.signal import butter, find_peaks, sosfiltfilt

from ecg_reliability.governance.license_guard import assert_commercial_clean
from ecg_reliability.models.net1d_ecgfounder import Net1D

PHYS_DIM = 28  # v1: g (1) + r_j (12) + log_ptp_mv (12) + log_cornell (1) + log_sokolow (1) + einthoven_res (1)
PHYS_DIM_V2 = 40  # v2: v1 (28) + Kors 3D VCG / Wilson VG / median-beat mV / HR (12)
ECGFOUNDER_EMBED_DIM = 1024

# Official Kors quasi-orthogonal transformation matrix (Kors et al., Eur Heart J 1990)
# Maps the 8 independent standard leads [I, II, V1, V2, V3, V4, V5, V6] (in mV) -> [X, Y, Z] (in mV).
KORS_MATRIX = np.array(
    [
        [0.38, -0.07, -0.13, 0.05, -0.01, 0.14, 0.06, 0.54],  # X (right -> left)
        [-0.07, 0.93, 0.06, -0.02, -0.05, 0.06, -0.17, 0.13],  # Y (head -> foot)
        [0.11, -0.23, -0.43, -0.06, -0.14, -0.20, -0.11, 0.31],  # Z (anterior -> posterior)
    ],
    dtype=np.float64,
)
INDEP_LEAD_INDICES = [0, 1, 6, 7, 8, 9, 10, 11]  # I, II, V1..V6


def extract_kors_vcg_3d(signals_mv: np.ndarray) -> np.ndarray:
    """Project 12-lead ECG (in mV) onto 3D Kors Vectorcardiogram (X, Y, Z in mV).

    Canonical 12-lead order: I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6.
    """
    arr = np.asarray(signals_mv, dtype=np.float64)
    squeeze = arr.ndim == 2
    if squeeze:
        arr = arr[None, ...]
    if arr.ndim != 3 or arr.shape[1] != 12:
        raise ValueError(f"Expected (N, 12, samples) in mV, got {arr.shape}")
    centered = arr - arr.mean(axis=2, keepdims=True)
    indep = centered[:, INDEP_LEAD_INDICES, :]  # (N, 8, T)
    vcg = np.einsum("ij,njt->nit", KORS_MATRIX, indep)
    return vcg[0] if squeeze else vcg


def _compute_median_beat_and_hr(
    centered_12xT: np.ndarray,
    vcg_3xT: np.ndarray,
    fs: float = 500.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Detect R-peaks on 3D VCG magnitude and build robust median beat (-200ms..+450ms)."""
    n_samples = centered_12xT.shape[1]
    mag = np.linalg.norm(vcg_3xT, axis=0)
    pre = int(round(0.20 * fs))
    post = int(round(0.45 * fs))
    beat_len = pre + post

    # Bandpass 5-15 Hz for QRS energy
    try:
        sos = butter(2, [5.0, 15.0], btype="bandpass", fs=fs, output="sos")
        qrs_band = sosfiltfilt(sos, mag) if n_samples > 32 else mag
    except Exception:
        qrs_band = mag

    energy = np.abs(qrs_band)
    height_thr = max(float(np.percentile(energy, 85)) * 0.65, 1e-4)
    min_dist = max(int(round(0.28 * fs)), 1)
    peaks, _ = find_peaks(energy, height=height_thr, distance=min_dist)

    valid_peaks = [int(p) for p in peaks if pre <= p < n_samples - post]
    if len(peaks) >= 2:
        rr_s = np.diff(peaks) / fs
        rr_s = rr_s[(rr_s >= 0.30) & (rr_s <= 2.2)]
        hr_bpm = float(60.0 / np.median(rr_s)) if len(rr_s) > 0 else 70.0
    else:
        hr_bpm = 70.0

    if len(valid_peaks) >= 2:
        beats_12 = np.stack([centered_12xT[:, p - pre : p + post] for p in valid_peaks], axis=0)
        beats_vcg = np.stack([vcg_3xT[:, p - pre : p + post] for p in valid_peaks], axis=0)
        med_12 = np.median(beats_12, axis=0)
        med_vcg = np.median(beats_vcg, axis=0)
        # Baseline-correct using first 50 ms (PR segment approximation)
        b_len = max(int(round(0.05 * fs)), 1)
        med_12 = med_12 - np.median(med_12[:, :b_len], axis=1, keepdims=True)
        med_vcg = med_vcg - np.median(med_vcg[:, :b_len], axis=1, keepdims=True)
    else:
        # Fallback: center around global VCG magnitude peak
        p = int(np.argmax(mag))
        start = max(0, min(p - pre, n_samples - beat_len))
        if n_samples >= beat_len:
            med_12 = centered_12xT[:, start : start + beat_len]
            med_vcg = vcg_3xT[:, start : start + beat_len]
        else:
            med_12 = np.pad(centered_12xT, ((0, 0), (0, max(0, beat_len - n_samples))))
            med_vcg = np.pad(vcg_3xT, ((0, 0), (0, max(0, beat_len - n_samples))))
    return med_12, med_vcg, hr_bpm


def extract_ecg_physics_vector_v2(signals_mv: np.ndarray, fs: float = 500.0) -> np.ndarray:
    """Extract 40-dim electrophysiology vector in mV: v1 (28) + Kors 3D VCG / Wilson VG / Median-Beat (12)."""
    arr = np.asarray(signals_mv, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, ...]
    if arr.ndim != 3 or arr.shape[1] != 12:
        raise ValueError(f"Expected (N, 12, samples) in mV, got {arr.shape}")

    v1 = extract_ecg_physics_vector(arr).astype(np.float64)
    centered = arr - arr.mean(axis=2, keepdims=True)
    vcg_all = extract_kors_vcg_3d(centered)

    n = arr.shape[0]
    vcg_feats = np.zeros((n, 12), dtype=np.float64)
    pre = int(round(0.20 * fs))
    qrs_s = max(0, pre - int(round(0.06 * fs)))
    qrs_e = pre + int(round(0.08 * fs))
    t_s = pre + int(round(0.10 * fs))
    t_e = pre + int(round(0.42 * fs))
    dt = 1.0 / fs

    for i in range(n):
        med_12, med_vcg, hr_bpm = _compute_median_beat_and_hr(centered[i], vcg_all[i], fs=fs)
        mag = np.linalg.norm(med_vcg, axis=0)
        qrs_seg = med_vcg[:, qrs_s:qrs_e]
        qrs_mag = mag[qrs_s:qrs_e]
        t_seg = med_vcg[:, t_s : min(t_e, med_vcg.shape[1])]
        t_mag = mag[t_s : min(t_e, med_vcg.shape[1])]

        qrs_idx = int(np.argmax(qrs_mag)) if len(qrs_mag) else 0
        qrs_vec = qrs_seg[:, qrs_idx] if qrs_seg.shape[1] else np.zeros(3)
        qrs_max = float(np.linalg.norm(qrs_vec))

        t_idx = int(np.argmax(t_mag)) if len(t_mag) else 0
        t_vec = t_seg[:, t_idx] if t_seg.shape[1] else np.zeros(3)
        t_max = float(np.linalg.norm(t_vec))

        denom = max(qrs_max * t_max, 1e-8)
        cos_ang = float(np.clip(np.dot(qrs_vec, t_vec) / denom, -1.0, 1.0))
        sin_ang = float(np.sqrt(max(0.0, 1.0 - cos_ang * cos_ang)))

        qrs_area_3d = float(np.sum(qrs_mag) * dt)
        qrst_seg = med_vcg[:, qrs_s : min(t_e, med_vcg.shape[1])]
        vg_vec = np.sum(qrst_seg, axis=1) * dt
        vg_mag = float(np.linalg.norm(vg_vec))
        vg_dir = vg_vec / max(vg_mag, 1e-8)

        r_avl = max(float(med_12[4].max()), 0.0)
        s_v3 = max(float(-med_12[8].min()), 0.0)
        med_cornell = float(np.log(r_avl + s_v3 + 1e-4))

        s_v1 = max(float(-med_12[6].min()), 0.0)
        r_v5 = max(float(med_12[10].max()), 0.0)
        r_v6 = max(float(med_12[11].max()), 0.0)
        med_sokolow = float(np.log(s_v1 + max(r_v5, r_v6) + 1e-4))

        vcg_feats[i] = [
            np.log(qrs_max + 1e-4),
            np.log(t_max + 1e-4),
            cos_ang,
            sin_ang,
            np.log(qrs_area_3d + 1e-4),
            np.log(vg_mag + 1e-4),
            vg_dir[0],
            vg_dir[1],
            vg_dir[2],
            med_cornell,
            med_sokolow,
            np.clip((hr_bpm - 70.0) / 30.0, -2.0, 3.5),
        ]

    vec = np.concatenate([v1, vcg_feats], axis=1)
    return np.nan_to_num(vec, nan=0.0, posinf=3.5, neginf=-3.5).astype(np.float32)


def ecgfounder_z_normalize(signals_mv: np.ndarray | torch.Tensor) -> np.ndarray:
    """Apply ECGFounder's native per-record z-score normalization without altering raw mV inputs."""
    arr = np.asarray(signals_mv, dtype=np.float32)
    mean = arr.mean(axis=(-2, -1), keepdims=True)
    std = arr.std(axis=(-2, -1), keepdims=True)
    return (arr - mean) / (std + 1e-8)


def extract_ecg_physics_vector(signals_mv: np.ndarray) -> np.ndarray:
    """Extract 28-dim electrophysiology vector in mV before z-score erasure.

    Canonical 12-lead order: I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6.
    """
    arr = np.asarray(signals_mv, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, ...]
    if arr.ndim != 3 or arr.shape[1] != 12:
        raise ValueError(f"Expected (N, 12, samples) in mV, got {arr.shape}")

    centered = arr - arr.mean(axis=2, keepdims=True)
    sd = np.maximum(centered.std(axis=2), 1e-6)
    log_s = np.log(sd)
    g = log_s.mean(axis=1, keepdims=True)
    r = log_s - g

    ptp = np.maximum(centered.max(axis=2) - centered.min(axis=2), 1e-4)
    log_ptp = np.log(ptp)

    # Approximate continuous Cornell (R_aVL + |S_V3|) & Sokolow-Lyon (|S_V1| + max(R_V5, R_V6)) in mV
    r_avl = np.maximum(centered[:, 4].max(axis=1), 0.0)
    s_v3 = np.maximum(-centered[:, 8].min(axis=1), 0.0)
    cornell = np.log(r_avl + s_v3 + 1e-4)[:, None]

    s_v1 = np.maximum(-centered[:, 6].min(axis=1), 0.0)
    r_v5 = np.maximum(centered[:, 10].max(axis=1), 0.0)
    r_v6 = np.maximum(centered[:, 11].max(axis=1), 0.0)
    sokolow = np.log(s_v1 + np.maximum(r_v5, r_v6) + 1e-4)[:, None]

    ii_norm = np.linalg.norm(centered[:, 1], axis=1) + 1e-6
    einthoven = (np.linalg.norm(centered[:, 0] + centered[:, 2] - centered[:, 1], axis=1) / ii_norm)[:, None]
    einthoven = np.clip(einthoven, 0.0, 2.0)

    vec = np.concatenate([g, r, log_ptp, cornell, sokolow, einthoven], axis=1)
    return np.nan_to_num(vec, nan=0.0, posinf=2.0, neginf=-2.0).astype(np.float32)


class VoltageFiLMHead(nn.Module):
    """Zero-initialized FiLM modulation + linear classifier on foundation embeddings."""

    def __init__(
        self,
        embed_dim: int = ECGFOUNDER_EMBED_DIM,
        phys_dim: int = PHYS_DIM,
        num_classes: int = 3,
        hidden: int = 64,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.phys_norm = nn.LayerNorm(phys_dim)
        self.film = nn.Sequential(
            nn.Linear(phys_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(hidden, embed_dim * 2),
        )
        # Zero-init final projection => exact identity at initialization: h_out == h_fm.
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, h_fm: torch.Tensor, u_phys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gamma_beta = self.film(self.phys_norm(u_phys))
        d_gamma, beta = gamma_beta.chunk(2, dim=-1)
        h_out = (1.0 + d_gamma) * h_fm + beta
        return self.classifier(self.drop(h_out)), h_out


def build_ecgfounder_backbone(num_classes: int = 150) -> Net1D:
    return Net1D(
        in_channels=12,
        base_filters=64,
        ratio=1,
        filter_list=[64, 160, 160, 400, 400, 1024, 1024],
        m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
        kernel_size=16,
        stride=2,
        groups_width=16,
        verbose=False,
        use_bn=False,
        use_do=False,
        n_classes=num_classes,
    )


class VoltageFiLMECGFounder(nn.Module):
    """ECGFounder (MIT) paired with mV Voltage-FiLM head."""

    def __init__(self, num_classes: int = 3, checkpoint_path: str | Path | None = None, commercial: bool = True):
        super().__init__()
        assert_commercial_clean(["ecgfounder"], commercial=commercial)
        self.backbone = build_ecgfounder_backbone(num_classes=num_classes)
        if checkpoint_path is not None:
            ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            state = ckpt.get("state_dict", ckpt)
            state = {k: v for k, v in state.items() if not k.startswith("dense.")}
            missing, unexpected = self.backbone.load_state_dict(state, strict=False)
            if unexpected or any(not k.startswith("dense.") for k in missing):
                raise ValueError("Incomplete or incompatible ECGFounder backbone")
        self.head = VoltageFiLMHead(embed_dim=ECGFOUNDER_EMBED_DIM, phys_dim=PHYS_DIM, num_classes=num_classes)

    def extract_embedding(self, x_znorm: torch.Tensor) -> torch.Tensor:
        out = self.backbone.first_conv(x_znorm)
        if self.backbone.use_bn:
            out = self.backbone.first_bn(out)
        out = self.backbone.first_activation(out)
        for stage in self.backbone.stage_list:
            out = stage(out)
        return out.mean(-1)

    def set_trainable_stages(self, n_top_stages: int = 0) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = False
        if n_top_stages > 0:
            for stage in list(self.backbone.stage_list)[-n_top_stages:]:
                for p in stage.parameters():
                    p.requires_grad = True
        for p in self.head.parameters():
            p.requires_grad = True

    def forward(self, x_znorm: torch.Tensor, u_phys: torch.Tensor) -> dict[str, torch.Tensor]:
        h_fm = self.extract_embedding(x_znorm)
        logits, h_out = self.head(h_fm, u_phys)
        return {"logits": logits, "embedding_fm": h_fm, "embedding_fused": h_out}
