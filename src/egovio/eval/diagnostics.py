"""Level-3 egocentric failure diagnostics: angular-velocity spikes & exposure jumps."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import pearsonr, spearmanr

from egovio.eval.metrics import RPEReport


@dataclass(frozen=True)
class SpikeInterval:
    """One RPE interval paired with its IMU angular velocity summary."""

    start_ts: float
    end_ts: float
    trans_rpe_m: float
    rot_rpe_deg: float
    peak_omega_deg_s: float
    mean_omega_deg_s: float


@dataclass(frozen=True)
class GyroCorrelationReport:
    """Correlation between RPE errors and IMU angular velocity ||omega||."""

    peak_omega_deg_s: np.ndarray
    mean_omega_deg_s: np.ndarray
    pearson_rot_r: float
    spearman_rot_rho: float
    pearson_trans_r: float
    spearman_trans_rho: float
    top_rot_spikes: list[SpikeInterval]


@dataclass(frozen=True)
class ExposureJump:
    """A sudden auto-exposure transition (e.g. doorway indoor-to-outdoor)."""

    timestamp_sec: float
    prev_exposure_ms: float
    curr_exposure_ms: float
    ratio: float


def _safe_corr(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Return (pearson_r, spearman_rho), falling back to 0.0 for constant inputs."""
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0, 0.0
    p_r = float(pearsonr(x, y).statistic)
    s_rho = float(spearmanr(x, y).statistic)
    return (0.0 if np.isnan(p_r) else p_r), (0.0 if np.isnan(s_rho) else s_rho)


def correlate_rpe_with_gyro(
    rpe: RPEReport,
    imu_timestamps_sec: np.ndarray,
    gyro_rad_s: np.ndarray,
    top_k: int = 5,
) -> GyroCorrelationReport:
    """Align each RPE interval with peak & mean IMU angular velocity ||omega|| (deg/s)."""
    imu_ts = np.asarray(imu_timestamps_sec, dtype=np.float64).reshape(-1)
    omega_deg_s = np.degrees(np.linalg.norm(np.asarray(gyro_rad_s, dtype=np.float64), axis=1))
    if len(imu_ts) != len(omega_deg_s):
        raise ValueError("imu_timestamps_sec and gyro_rad_s length mismatch.")

    n_intervals = len(rpe.interval_start_ts)
    peak_omega = np.zeros(n_intervals, dtype=np.float64)
    mean_omega = np.zeros(n_intervals, dtype=np.float64)

    for i, (t0, t1) in enumerate(zip(rpe.interval_start_ts, rpe.interval_end_ts)):
        lo = int(np.searchsorted(imu_ts, t0, side="left"))
        hi = int(np.searchsorted(imu_ts, t1, side="right"))
        if hi > lo:
            seg = omega_deg_s[lo:hi]
            peak_omega[i] = float(np.max(seg))
            mean_omega[i] = float(np.mean(seg))

    p_rot, s_rot = _safe_corr(peak_omega, rpe.rot_errors_deg)
    p_trans, s_trans = _safe_corr(peak_omega, rpe.trans_errors_m)

    worst_idx = np.argsort(rpe.rot_errors_deg)[::-1][:top_k]
    spikes = [
        SpikeInterval(
            start_ts=float(rpe.interval_start_ts[k]),
            end_ts=float(rpe.interval_end_ts[k]),
            trans_rpe_m=float(rpe.trans_errors_m[k]),
            rot_rpe_deg=float(rpe.rot_errors_deg[k]),
            peak_omega_deg_s=float(peak_omega[k]),
            mean_omega_deg_s=float(mean_omega[k]),
        )
        for k in worst_idx
    ]

    return GyroCorrelationReport(
        peak_omega_deg_s=peak_omega,
        mean_omega_deg_s=mean_omega,
        pearson_rot_r=p_rot,
        spearman_rot_rho=s_rot,
        pearson_trans_r=p_trans,
        spearman_trans_rho=s_trans,
        top_rot_spikes=spikes,
    )


def detect_exposure_jumps(
    cam_timestamps_sec: np.ndarray,
    exposure_ns: np.ndarray,
    ratio_threshold: float = 1.5,
) -> list[ExposureJump]:
    """Flag frames where consecutive exposure time changes by >= `ratio_threshold`."""
    ts = np.asarray(cam_timestamps_sec, dtype=np.float64).reshape(-1)
    exp = np.asarray(exposure_ns, dtype=np.float64).reshape(-1)
    if len(ts) != len(exp):
        raise ValueError("cam_timestamps_sec and exposure_ns length mismatch.")
    if len(ts) < 2:
        return []

    jumps: list[ExposureJump] = []
    for i in range(1, len(ts)):
        prev_e = exp[i - 1]
        curr_e = exp[i]
        if prev_e <= 0.0 or curr_e <= 0.0:
            continue
        ratio = max(curr_e / prev_e, prev_e / curr_e)
        if ratio >= ratio_threshold:
            jumps.append(
                ExposureJump(
                    timestamp_sec=float(ts[i]),
                    prev_exposure_ms=float(prev_e * 1e-6),
                    curr_exposure_ms=float(curr_e * 1e-6),
                    ratio=float(ratio),
                )
            )
    return jumps
