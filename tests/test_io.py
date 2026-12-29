"""Unit tests for egovio.io (transforms, TUM trajectories, metadata, EuRoC loaders)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from egovio.io import (
    RunMetadata,
    Trajectory,
    associate_timestamps,
    invert_se3,
    load_euroc_camera_index,
    load_euroc_gt,
    load_euroc_imu,
    load_metadata,
    load_tum,
    matrix_to_pose,
    pose_to_matrix,
    rotation_angle_deg,
    save_metadata,
    save_tum,
)


def test_se3_pose_roundtrip_and_inverse() -> None:
    pos = np.array([1.2, -0.5, 3.4])
    quat = Rotation.from_euler("xyz", [25.0, -40.0, 110.0], degrees=True).as_quat()
    T = pose_to_matrix(pos, quat)
    pos_out, quat_out = matrix_to_pose(T)

    np.testing.assert_allclose(pos_out, pos, atol=1e-12)
    # Canonical hemisphere qw >= 0
    assert quat_out[3] >= 0.0
    np.testing.assert_allclose(pose_to_matrix(pos_out, quat_out), T, atol=1e-12)
    np.testing.assert_allclose(T @ invert_se3(T), np.eye(4), atol=1e-12)


def test_change_tracked_frame_lever_arm() -> None:
    # Body A sits at origin, rotated +90 deg about Z (so A's +X points along W's +Y).
    q_90z = Rotation.from_euler("z", 90.0, degrees=True).as_quat()
    traj_a = Trajectory(
        timestamps=np.array([0.0]),
        positions=np.array([[0.0, 0.0, 0.0]]),
        quaternions_xyzw=np.array([q_90z]),
        tracked_frame="imu",
    )
    # Frame B is 0.1 m ahead along A's +X axis.
    T_a_b = np.eye(4)
    T_a_b[:3, 3] = [0.1, 0.0, 0.0]

    traj_b = traj_a.change_tracked_frame(T_a_b, new_tracked_frame="cam0_optical")
    assert traj_b.tracked_frame == "cam0_optical"
    np.testing.assert_allclose(traj_b.positions[0], [0.0, 0.1, 0.0], atol=1e-12)


def test_tum_roundtrip_and_sorting(tmp_path: Path) -> None:
    ts = np.array([10.0, 10.5, 11.0])
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 2.0, 0.0]])
    quats = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (3, 1))
    traj = Trajectory(timestamps=ts, positions=pos, quaternions_xyzw=quats)

    tum_path = save_tum(traj, tmp_path / "trajectory.tum", header="synthetic test")
    loaded = load_tum(tum_path)

    assert len(loaded) == 3
    assert loaded.duration_sec == pytest.approx(1.0)
    assert loaded.path_length_m == pytest.approx(3.0)
    np.testing.assert_allclose(loaded.positions, pos, atol=1e-8)
    np.testing.assert_allclose(loaded.quaternions_xyzw, quats, atol=1e-8)


def test_associate_timestamps_one_to_one() -> None:
    ts_gt = np.array([0.0, 1.0, 2.0])
    # Two estimated poses near t=1.0; only the closer one (1.005) should match.
    ts_est = np.array([0.002, 0.99, 1.005, 2.5])
    idx_est, idx_gt = associate_timestamps(ts_est, ts_gt, max_diff_sec=0.02)

    np.testing.assert_array_equal(idx_est, np.array([0, 2]))
    np.testing.assert_array_equal(idx_gt, np.array([0, 1]))


def test_metadata_roundtrip_and_validation(tmp_path: Path) -> None:
    meta = RunMetadata(
        backend="openvins",
        dataset="tum_vi",
        sequence="room1_512_16",
        config_path="configs/tum_vi/openvins.yaml",
        T_cam0_imu=np.eye(4).tolist(),
        diagnostics={"frames": 2800},
    )
    path = save_metadata(meta, tmp_path / "metadata.json")
    loaded = load_metadata(path)
    assert loaded.backend == "openvins"
    assert loaded.diagnostics["frames"] == 2800

    with pytest.raises(ValueError, match="Unsupported backend"):
        RunMetadata(backend="unknown_vio", dataset="tum_vi", sequence="room1", config_path="x.yaml")


def test_euroc_loaders_and_quat_order_conversion(tmp_path: Path) -> None:
    mav0 = tmp_path / "mav0"
    (mav0 / "imu0").mkdir(parents=True)
    (mav0 / "mocap0").mkdir(parents=True)
    (mav0 / "cam0" / "data").mkdir(parents=True)

    (mav0 / "imu0" / "data.csv").write_text(
        "#timestamp [ns],w_RS_S_x,w_RS_S_y,w_RS_S_z,a_RS_S_x,a_RS_S_y,a_RS_S_z\n"
        "1000000000,0.1,0.2,0.3,0.0,0.0,9.81\n"
        "1005000000,0.4,0.5,0.6,0.0,0.0,9.80\n",
        encoding="utf-8",
    )

    # 90 deg rotation around X: q_xyzw = (sin(45), 0, 0, cos(45))
    q_expected_xyzw = Rotation.from_euler("x", 90.0, degrees=True).as_quat()
    qw, qx, qy, qz = q_expected_xyzw[3], q_expected_xyzw[0], q_expected_xyzw[1], q_expected_xyzw[2]
    (mav0 / "mocap0" / "data.csv").write_text(
        "#timestamp [ns],p_RS_R_x,p_RS_R_y,p_RS_R_z,q_RS_w,q_RS_x,q_RS_y,q_RS_z\n"
        f"1000000000,1.0,2.0,3.0,{qw:.12f},{qx:.12f},{qy:.12f},{qz:.12f}\n",
        encoding="utf-8",
    )

    (mav0 / "cam0" / "data.csv").write_text(
        "#timestamp [ns],filename,exposure_time [ns]\n"
        "1000000000,1000000000.png,2000000\n"
        "1050000000,1050000000.png,8000000\n",
        encoding="utf-8",
    )

    imu = load_euroc_imu(mav0)
    assert len(imu.timestamps_sec) == 2
    assert imu.timestamps_sec[0] == pytest.approx(1.0)
    np.testing.assert_allclose(imu.gyro_rad_s[0], [0.1, 0.2, 0.3])

    gt = load_euroc_gt(mav0)
    assert len(gt) == 1
    np.testing.assert_allclose(gt.positions[0], [1.0, 2.0, 3.0])
    R_gt = gt.as_matrices()[0, :3, :3]
    R_exp = Rotation.from_euler("x", 90.0, degrees=True).as_matrix()
    assert rotation_angle_deg(R_exp.T @ R_gt) == pytest.approx(0.0, abs=1e-9)

    cam = load_euroc_camera_index(mav0, cam="cam0")
    assert len(cam.timestamps_sec) == 2
    assert cam.exposure_ns is not None
    np.testing.assert_allclose(cam.exposure_ns, [2e6, 8e6])
