"""Trajectory accuracy metrics: strict SE(3) vs Sim(3) ATE, RPE, and loop-closure drift."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from egovio.eval.alignment import AlignmentResult, umeyama_alignment
from egovio.io.trajectory import Trajectory, associate_timestamps
from egovio.io.transforms import invert_se3, rotation_angle_deg


@dataclass(frozen=True)
class ErrorStats:
    """Summary statistics over a 1-D error series."""

    rmse: float
    mean: float
    median: float
    std: float
    max: float
    min: float
    count: int

    @classmethod
    def from_errors(cls, errors: np.ndarray) -> ErrorStats:
        arr = np.asarray(errors, dtype=np.float64).reshape(-1)
        if len(arr) == 0:
            raise ValueError("Cannot compute ErrorStats on an empty error array.")
        return cls(
            rmse=float(np.sqrt(np.mean(arr * arr))),
            mean=float(np.mean(arr)),
            median=float(np.median(arr)),
            std=float(np.std(arr)),
            max=float(np.max(arr)),
            min=float(np.min(arr)),
            count=len(arr),
        )


@dataclass(frozen=True)
class ATEReport:
    """Always reports strict SE(3) ATE alongside Sim(3) ATE to expose scale drift."""

    se3_stats: ErrorStats
    sim3_stats: ErrorStats
    se3_alignment: AlignmentResult
    sim3_alignment: AlignmentResult
    scale_factor: float
    scale_error_pct: float
    timestamps: np.ndarray
    per_timestamp_se3_err_m: np.ndarray
    per_timestamp_sim3_err_m: np.ndarray
    matched_count: int
    est_count: int
    gt_count: int


@dataclass(frozen=True)
class RPEReport:
    """Relative Pose Error over a fixed time delta."""

    delta_sec: float
    trans_stats_m: ErrorStats
    rot_stats_deg: ErrorStats
    interval_start_ts: np.ndarray
    interval_end_ts: np.ndarray
    trans_errors_m: np.ndarray
    rot_errors_deg: np.ndarray


@dataclass(frozen=True)
class LoopClosureReport:
    """Start-aligned end-window drift for partial-GT sequences (e.g. TUM VI outdoors)."""

    start_window_sec: float
    end_window_sec: float
    start_se3_rmse_m: float
    end_trans_stats_m: ErrorStats
    end_rot_stats_deg: ErrorStats
    path_length_m: float
    drift_pct_of_path: float
    start_matched_count: int
    end_matched_count: int


def compute_ate(
    traj_est: Trajectory,
    traj_gt: Trajectory,
    max_diff_sec: float = 0.02,
) -> ATEReport:
    """Compute both strict SE(3) ATE (no scale forgiveness) and Sim(3) ATE."""
    idx_est, idx_gt = associate_timestamps(
        traj_est.timestamps, traj_gt.timestamps, max_diff_sec=max_diff_sec
    )
    if len(idx_est) < 3:
        raise ValueError(
            f"Too few matched poses ({len(idx_est)}) within {max_diff_sec}s for ATE alignment."
        )

    est_m = traj_est.subset(idx_est)
    gt_m = traj_gt.subset(idx_gt)

    align_se3 = umeyama_alignment(est_m.positions, gt_m.positions, with_scale=False)
    align_sim3 = umeyama_alignment(est_m.positions, gt_m.positions, with_scale=True)

    err_se3 = np.linalg.norm(align_se3.apply_points(est_m.positions) - gt_m.positions, axis=1)
    err_sim3 = np.linalg.norm(align_sim3.apply_points(est_m.positions) - gt_m.positions, axis=1)

    return ATEReport(
        se3_stats=ErrorStats.from_errors(err_se3),
        sim3_stats=ErrorStats.from_errors(err_sim3),
        se3_alignment=align_se3,
        sim3_alignment=align_sim3,
        scale_factor=align_sim3.scale,
        scale_error_pct=(align_sim3.scale - 1.0) * 100.0,
        timestamps=gt_m.timestamps.copy(),
        per_timestamp_se3_err_m=err_se3,
        per_timestamp_sim3_err_m=err_sim3,
        matched_count=len(idx_est),
        est_count=len(traj_est),
        gt_count=len(traj_gt),
    )


def compute_rpe(
    traj_est: Trajectory,
    traj_gt: Trajectory,
    delta_sec: float = 1.0,
    max_diff_sec: float = 0.02,
    delta_tol_sec: float = 0.1,
) -> RPEReport:
    """Compute translation (m) and rotation (deg) RPE over time interval `delta_sec`."""
    idx_est, idx_gt = associate_timestamps(
        traj_est.timestamps, traj_gt.timestamps, max_diff_sec=max_diff_sec
    )
    if len(idx_est) < 2:
        raise ValueError(f"Too few matched poses ({len(idx_est)}) for RPE.")

    est_m = traj_est.subset(idx_est)
    gt_m = traj_gt.subset(idx_gt)
    ts = gt_m.timestamps
    mats_est = est_m.as_matrices()
    mats_gt = gt_m.as_matrices()

    starts: list[float] = []
    ends: list[float] = []
    trans_errs: list[float] = []
    rot_errs: list[float] = []

    for i in range(len(ts) - 1):
        target_t = ts[i] + delta_sec
        j = int(np.searchsorted(ts, target_t, side="left"))
        best_j = -1
        best_dt = float("inf")
        for cand in (j - 1, j):
            if i < cand < len(ts):
                dt = abs((ts[cand] - ts[i]) - delta_sec)
                if dt < best_dt:
                    best_dt = dt
                    best_j = cand
        if best_j < 0 or best_dt > delta_tol_sec:
            continue

        rel_est = invert_se3(mats_est[i]) @ mats_est[best_j]
        rel_gt = invert_se3(mats_gt[i]) @ mats_gt[best_j]
        err_mat = invert_se3(rel_gt) @ rel_est

        starts.append(float(ts[i]))
        ends.append(float(ts[best_j]))
        trans_errs.append(float(np.linalg.norm(err_mat[:3, 3])))
        rot_errs.append(float(rotation_angle_deg(err_mat[:3, :3])))

    if not trans_errs:
        raise ValueError(
            f"No pose pairs found with spacing {delta_sec}s ± {delta_tol_sec}s for RPE."
        )

    t_arr = np.asarray(trans_errs, dtype=np.float64)
    r_arr = np.asarray(rot_errs, dtype=np.float64)
    return RPEReport(
        delta_sec=delta_sec,
        trans_stats_m=ErrorStats.from_errors(t_arr),
        rot_stats_deg=ErrorStats.from_errors(r_arr),
        interval_start_ts=np.asarray(starts, dtype=np.float64),
        interval_end_ts=np.asarray(ends, dtype=np.float64),
        trans_errors_m=t_arr,
        rot_errors_deg=r_arr,
    )


def compute_loop_closure_error(
    traj_est: Trajectory,
    traj_gt: Trajectory,
    start_window_sec: float = 5.0,
    end_window_sec: float = 5.0,
    max_diff_sec: float = 0.02,
) -> LoopClosureReport:
    """Align strictly on the start GT window (SE(3)) and measure drift on the end GT window."""
    idx_est, idx_gt = associate_timestamps(
        traj_est.timestamps, traj_gt.timestamps, max_diff_sec=max_diff_sec
    )
    if len(idx_est) < 6:
        raise ValueError(f"Too few matched poses ({len(idx_est)}) for loop-closure evaluation.")

    est_m = traj_est.subset(idx_est)
    gt_m = traj_gt.subset(idx_gt)
    ts = gt_m.timestamps

    start_mask = ts <= (ts[0] + start_window_sec)
    end_mask = ts >= (ts[-1] - end_window_sec)

    if int(np.sum(start_mask)) < 3 or int(np.sum(end_mask)) < 3:
        raise ValueError(
            "Need at least 3 matched poses in both start and end windows for loop-closure error."
        )

    align_start = umeyama_alignment(
        est_m.positions[start_mask], gt_m.positions[start_mask], with_scale=False
    )
    est_aligned = align_start.apply_trajectory(est_m, target_world_frame=gt_m.world_frame)

    start_err = np.linalg.norm(
        est_aligned.positions[start_mask] - gt_m.positions[start_mask], axis=1
    )
    end_trans_err = np.linalg.norm(
        est_aligned.positions[end_mask] - gt_m.positions[end_mask], axis=1
    )

    mats_est_end = est_aligned.as_matrices()[end_mask]
    mats_gt_end = gt_m.as_matrices()[end_mask]
    rot_err_mats = np.swapaxes(mats_gt_end[:, :3, :3], -1, -2) @ mats_est_end[:, :3, :3]
    end_rot_err = np.asarray(rotation_angle_deg(rot_err_mats), dtype=np.float64)

    path_len = traj_est.path_length_m
    end_trans_stats = ErrorStats.from_errors(end_trans_err)
    drift_pct = (end_trans_stats.rmse / path_len * 100.0) if path_len > 1e-6 else 0.0

    return LoopClosureReport(
        start_window_sec=start_window_sec,
        end_window_sec=end_window_sec,
        start_se3_rmse_m=float(np.sqrt(np.mean(start_err * start_err))),
        end_trans_stats_m=end_trans_stats,
        end_rot_stats_deg=ErrorStats.from_errors(end_rot_err),
        path_length_m=path_len,
        drift_pct_of_path=drift_pct,
        start_matched_count=int(np.sum(start_mask)),
        end_matched_count=int(np.sum(end_mask)),
    )
