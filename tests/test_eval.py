"""Unit tests for egovio.eval (SE(3)/Sim(3) Umeyama, ATE, RPE, loop closure, diagnostics)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from egovio.eval import (
    compute_ate,
    compute_loop_closure_error,
    compute_rpe,
    correlate_rpe_with_gyro,
    detect_exposure_jumps,
    umeyama_alignment,
)
from egovio.io import Trajectory


def _make_spiral_trajectory(n: int = 200, dt: float = 0.1) -> Trajectory:
    """Create a smooth 3D helical trajectory with non-trivial rotation and translation."""
    t = np.arange(n, dtype=np.float64) * dt
    theta = 0.5 * t
    pos = np.column_stack([2.0 * np.cos(theta), 2.0 * np.sin(theta), 0.15 * t])
    # Heading follows the tangent of the spiral.
    yaws = theta + np.pi / 2.0
    quats = Rotation.from_euler("z", yaws[:, None], degrees=False).as_quat()
    return Trajectory(timestamps=t, positions=pos, quaternions_xyzw=quats)


def test_umeyama_se3_exposes_scale_error_while_sim3_recovers_it() -> None:
    gt = _make_spiral_trajectory(n=150, dt=0.1)

    # Apply known rigid transform + 10% scale inflation to simulate monocular/VIO scale drift.
    R_true = Rotation.from_euler("xyz", [15.0, -20.0, 55.0], degrees=True).as_matrix()
    t_true = np.array([3.0, -1.5, 0.8])
    true_scale_inflation = 1.10

    est_pos = true_scale_inflation * (gt.positions @ R_true.T) + t_true
    est_rots = R_true[None, :, :] @ gt.as_matrices()[:, :3, :3]
    est_quats = Rotation.from_matrix(est_rots).as_quat()
    est = Trajectory(timestamps=gt.timestamps.copy(), positions=est_pos, quaternions_xyzw=est_quats)

    report = compute_ate(est, gt)

    # Sim(3) recovers exact inverse scale (1 / 1.10) and near-zero ATE.
    assert report.scale_factor == pytest.approx(1.0 / true_scale_inflation, abs=1e-9)
    assert report.sim3_stats.rmse == pytest.approx(0.0, abs=1e-9)

    # Strict SE(3) refuses to forgive the 10% scale error -> large honest RMSE!
    assert report.se3_stats.rmse > 0.15
    assert report.matched_count == len(gt)


def test_umeyama_reflection_guard_always_proper_rotation() -> None:
    gt = _make_spiral_trajectory(n=50, dt=0.1)
    # Mirror X axis (det = -1); Umeyama must still return det(R) = +1.
    mirrored = gt.positions.copy()
    mirrored[:, 0] *= -1.0
    align = umeyama_alignment(mirrored, gt.positions, with_scale=False)
    assert np.linalg.det(align.rotation) == pytest.approx(1.0, abs=1e-9)


def test_rpe_zero_on_rigid_transform_and_detects_local_drift() -> None:
    gt = _make_spiral_trajectory(n=100, dt=0.1)

    # Pure world-frame SE(3) transform leaves relative motions invariant -> zero RPE.
    R_w = Rotation.from_euler("xyz", [30.0, 10.0, -45.0], degrees=True).as_matrix()
    mats = gt.as_matrices().copy()
    mats[:, :3, :3] = R_w[None, :, :] @ mats[:, :3, :3]
    mats[:, :3, 3] = (mats[:, :3, 3] @ R_w.T) + np.array([5.0, -2.0, 1.0])
    est_clean = Trajectory.from_matrices(gt.timestamps.copy(), mats)

    rpe_clean = compute_rpe(est_clean, gt, delta_sec=1.0)
    assert rpe_clean.trans_stats_m.rmse == pytest.approx(0.0, abs=1e-9)
    assert rpe_clean.rot_stats_deg.rmse == pytest.approx(0.0, abs=1e-9)

    # Add constant linear drift of 0.05 m/s along X -> 1.0 s RPE should be ~0.05 m.
    drifted_pos = gt.positions.copy()
    drifted_pos[:, 0] += 0.05 * gt.timestamps
    est_drifted = Trajectory(
        timestamps=gt.timestamps.copy(),
        positions=drifted_pos,
        quaternions_xyzw=gt.quaternions_xyzw.copy(),
    )
    rpe_drifted = compute_rpe(est_drifted, gt, delta_sec=1.0)
    assert rpe_drifted.trans_stats_m.rmse == pytest.approx(0.05, abs=1e-3)


def test_loop_closure_error_measures_end_window_drift() -> None:
    gt = _make_spiral_trajectory(n=200, dt=0.1)  # 0.0s .. 19.9s
    est_pos = gt.positions.copy()
    # Clean during first 5s, then 0.50 m step drift at the end window.
    est_pos[gt.timestamps > 10.0, 0] += 0.50
    est = Trajectory(
        timestamps=gt.timestamps.copy(),
        positions=est_pos,
        quaternions_xyzw=gt.quaternions_xyzw.copy(),
    )

    lc = compute_loop_closure_error(est, gt, start_window_sec=5.0, end_window_sec=5.0)
    assert lc.start_se3_rmse_m == pytest.approx(0.0, abs=1e-9)
    assert lc.end_trans_stats_m.rmse == pytest.approx(0.50, abs=1e-6)
    assert lc.end_rot_stats_deg.rmse == pytest.approx(0.0, abs=1e-6)


def test_gyro_correlation_and_exposure_jump_diagnostics() -> None:
    gt = _make_spiral_trajectory(n=100, dt=0.1)  # 0..9.9s
    # Inject rotational RPE error specifically during t in [4.0, 6.0]s.
    est_mats = gt.as_matrices().copy()
    spike_mask = (gt.timestamps >= 4.0) & (gt.timestamps <= 6.0)
    R_err = Rotation.from_euler("y", 10.0, degrees=True).as_matrix()
    est_mats[spike_mask, :3, :3] = est_mats[spike_mask, :3, :3] @ R_err
    est = Trajectory.from_matrices(gt.timestamps.copy(), est_mats)
    rpe = compute_rpe(est, gt, delta_sec=0.5)

    # Synthetic 100 Hz IMU with a matching angular-velocity spike around t in [4.0, 6.0]s.
    imu_ts = np.linspace(0.0, 10.0, 1001)
    gyro = np.full((len(imu_ts), 3), 0.05)
    imu_spike = (imu_ts >= 3.8) & (imu_ts <= 6.2)
    gyro[imu_spike, 2] = 4.0  # ~229 deg/s head turn

    corr = correlate_rpe_with_gyro(rpe, imu_ts, gyro, top_k=3)
    assert corr.pearson_rot_r > 0.3
    assert len(corr.top_rot_spikes) == 3
    assert corr.top_rot_spikes[0].peak_omega_deg_s > 200.0

    # Synthetic doorway auto-exposure jump (2 ms -> 20 ms -> 2 ms).
    cam_ts = np.array([0.0, 0.05, 0.10, 0.15, 0.20])
    exposures = np.array([2.0e6, 2.1e6, 20.0e6, 19.5e6, 2.0e6])
    jumps = detect_exposure_jumps(cam_ts, exposures, ratio_threshold=1.5)
    assert len(jumps) == 2
    assert jumps[0].timestamp_sec == pytest.approx(0.10)
    assert jumps[0].ratio == pytest.approx(20.0 / 2.1, rel=1e-6)
    assert jumps[1].timestamp_sec == pytest.approx(0.20)
