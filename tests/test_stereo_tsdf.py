"""Unit and synthetic integration tests for egovio.stereo and egovio.tsdf."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from egovio.stereo import (
    SGBMConfig,
    SGBMDepthEstimator,
    StereoRigCalibration,
    build_stereo_rectifier,
    disparity_to_depth,
    load_kalibr_stereo_yaml,
    rectify_pair,
)
from egovio.tsdf import (
    TSDFConfig,
    TSDFFuser,
    compare_meshes_surface_distance,
    compare_point_sets,
)


def _synthetic_fisheye_calib() -> StereoRigCalibration:
    """Create a realistic TUM-VI-like 512x512 equidistant stereo rig (10 cm baseline)."""
    K = np.array([[190.0, 0.0, 256.0], [0.0, 190.0, 256.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    D = np.array([0.003, 0.001, -0.0005, 0.0001], dtype=np.float64)
    # cam1 is 0.10 m to the right of cam0 -> T_cam1_cam0 shifts points by -0.10 along X.
    T_cam1_cam0 = np.eye(4, dtype=np.float64)
    T_cam1_cam0[0, 3] = -0.10
    return StereoRigCalibration(
        width=512,
        height=512,
        K0=K,
        D0=D,
        K1=K.copy(),
        D1=D.copy(),
        distortion_model="equidistant",
        T_cam1_cam0=T_cam1_cam0,
        T_cam0_imu=np.eye(4, dtype=np.float64),
    )


def test_load_kalibr_stereo_yaml(tmp_path: Path) -> None:
    yaml_text = """%YAML:1.0
cam0:
  camera_model: pinhole
  distortion_model: equidistant
  distortion_coeffs: [0.003, 0.001, -0.0005, 0.0001]
  intrinsics: [190.0, 190.0, 256.0, 256.0]
  resolution: [512, 512]
  T_cam_imu:
    - [1.0, 0.0, 0.0, 0.01]
    - [0.0, 1.0, 0.0, 0.02]
    - [0.0, 0.0, 1.0, 0.03]
    - [0.0, 0.0, 0.0, 1.0]
cam1:
  camera_model: pinhole
  distortion_model: equidistant
  distortion_coeffs: [0.003, 0.001, -0.0005, 0.0001]
  intrinsics: [190.0, 190.0, 256.0, 256.0]
  resolution: [512, 512]
  T_cn_cnm1:
    - [1.0, 0.0, 0.0, -0.10]
    - [0.0, 1.0, 0.0, 0.0]
    - [0.0, 0.0, 1.0, 0.0]
    - [0.0, 0.0, 0.0, 1.0]
"""
    cfg = tmp_path / "camchain.yaml"
    cfg.write_text(yaml_text, encoding="utf-8")

    calib = load_kalibr_stereo_yaml(cfg)
    assert calib.image_size == (512, 512)
    assert calib.distortion_model == "equidistant"
    assert calib.baseline_m == pytest.approx(0.10)
    assert calib.T_cam0_imu is not None
    np.testing.assert_allclose(calib.T_cam0_imu[:3, 3], [0.01, 0.02, 0.03])


def test_disparity_to_depth_exact_and_masking() -> None:
    disp = np.array([[0.0, -1.0, 10.0, 100.0, 0.5]], dtype=np.float32)
    # fx=200, B=0.10 -> fx*B = 20.0 -> d=10 => Z=2.0 m; d=100 => 0.2 m (masked); d=0.5 => 40 m (masked)
    depth = disparity_to_depth(disp, fx=200.0, baseline_m=0.10, min_depth_m=0.25, max_depth_m=6.0)
    np.testing.assert_allclose(depth[0], [0.0, 0.0, 2.0, 0.0, 0.0], atol=1e-6)


def test_compare_point_sets_exact_shift() -> None:
    rng = np.random.default_rng(0)
    gt_pts = rng.uniform(-1.0, 1.0, size=(500, 3))
    # Uniformly shift Z by 0.04 m (4 cm) -> accuracy & completeness should be <= 0.04 m and > 0.02 m.
    est_pts = gt_pts + np.array([0.0, 0.0, 0.04])
    report = compare_point_sets(est_pts, gt_pts)
    assert report.chamfer_m == pytest.approx(0.04, abs=0.015)
    assert report.accuracy_within_5cm_pct == pytest.approx(100.0)


def test_fisheye_rectification_and_sgbm_synthetic_plane() -> None:
    pytest.importorskip("cv2")
    calib = _synthetic_fisheye_calib()
    geom = build_stereo_rectifier(calib, balance=0.0, fov_scale=1.0)
    assert geom.baseline_m == pytest.approx(0.10, rel=1e-2)
    assert np.linalg.det(geom.T_cam0_rect0[:3, :3]) == pytest.approx(1.0, abs=1e-6)

    # Synthetic textured plane at constant positive disparity = +20 px (u_L - u_R = +20) -> Z = fx * B / 20.
    import cv2

    rng = np.random.default_rng(7)
    shift_px = 20
    raw_tex = rng.integers(30, 225, size=(geom.height, geom.width + shift_px), dtype=np.uint8)
    base = cv2.GaussianBlur(raw_tex, (5, 5), 1.0)
    rect0 = base[:, :-shift_px]
    rect1 = base[:, shift_px:]

    # Smoke-test rectify_pair on uint16 inputs as well.
    r0_16, r1_16 = rectify_pair(geom, rect0.astype(np.uint16) << 8, rect1.astype(np.uint16) << 8)
    assert r0_16.shape == (512, 512) and r1_16.dtype == np.uint16

    estimator = SGBMDepthEstimator(SGBMConfig(num_disparities=64, block_size=5))
    depth = estimator.compute_depth(rect0, rect1, geom)
    expected_z = geom.fx * geom.baseline_m / float(shift_px)
    center = depth[100:-100, 100:-100]
    valid = center[center > 0.0]
    assert len(valid) > 10_000
    assert float(np.median(valid)) == pytest.approx(expected_z, rel=0.05)


def test_tsdf_fuser_reconstructs_metric_wall_and_detects_pose_drift() -> None:
    pytest.importorskip("open3d")
    w, h = 160, 120
    fx = fy = 120.0
    cx, cy = w / 2.0, h / 2.0
    wall_z = 2.0

    img = np.full((h, w), 180, dtype=np.uint8)
    depth = np.full((h, w), wall_z, dtype=np.float32)

    # Integrate 5 slightly shifted camera poses looking at a plane at Z = 2.0 m in world frame.
    fuser_gt = TSDFFuser(TSDFConfig(voxel_length_m=0.02, sdf_trunc_m=0.08, depth_trunc_m=4.0))
    fuser_drifted = TSDFFuser(TSDFConfig(voxel_length_m=0.02, sdf_trunc_m=0.08, depth_trunc_m=4.0))

    for i, dx in enumerate([-0.2, -0.1, 0.0, 0.1, 0.2]):
        T_w_c = np.eye(4, dtype=np.float64)
        T_w_c[0, 3] = dx
        fuser_gt.integrate_frame(img, depth, T_w_c, fx, fy, cx, cy)

        # Inject 0.06 m Z-drift on the last two frames (simulating VIO drift / double wall).
        T_w_c_drift = T_w_c.copy()
        if i >= 3:
            T_w_c_drift[2, 3] += 0.06
        fuser_drifted.integrate_frame(img, depth, T_w_c_drift, fx, fy, cx, cy)

    mesh_gt = fuser_gt.extract_mesh()
    verts_gt = np.asarray(mesh_gt.vertices)
    assert len(verts_gt) > 100
    assert float(np.median(verts_gt[:, 2])) == pytest.approx(wall_z, abs=0.02)

    mesh_drifted = fuser_drifted.extract_mesh()
    cmp_self = compare_meshes_surface_distance(mesh_gt, mesh_gt, n_samples=2000, seed=42)
    cmp_drift = compare_meshes_surface_distance(mesh_drifted, mesh_gt, n_samples=2000, seed=42)
    assert cmp_self.chamfer_m < 0.015
    assert cmp_drift.chamfer_m > cmp_self.chamfer_m
