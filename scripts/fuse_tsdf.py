#!/usr/bin/env python3
"""Fuse stereo depth + VIO (or GT) trajectory into a metric Open3D TSDF mesh."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from egovio.io import (
    associate_timestamps,
    invert_se3,
    load_euroc_camera_index,
    load_euroc_gt,
    load_tum,
)
from egovio.stereo import (
    SGBMConfig,
    SGBMDepthEstimator,
    build_stereo_rectifier,
    load_kalibr_stereo_yaml,
    rectify_pair,
)
from egovio.tsdf import TSDFConfig, TSDFFuser


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rectify EuRoC stereo frames, compute StereoSGBM depth, and fuse into a TSDF mesh."
    )
    parser.add_argument("--mav0", type=Path, required=True, help="Path to EuRoC `mav0/` directory.")
    parser.add_argument("--calib", type=Path, required=True, help="Kalibr `camchain-imucam.yaml`.")
    traj_group = parser.add_mutually_exclusive_group(required=True)
    traj_group.add_argument("--traj", type=Path, help="Estimated trajectory in TUM format (`T_W_imu`).")
    traj_group.add_argument("--use-gt", action="store_true", help="Fuse using EuRoC GT poses.")
    parser.add_argument("--out-mesh", type=Path, required=True, help="Output `.ply` mesh path.")
    parser.add_argument("--stride", type=int, default=5, help="Integrate every Nth stereo frame.")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional cap on integrated frames.")
    parser.add_argument("--voxel-size", type=float, default=0.02, help="TSDF voxel length in meters.")
    parser.add_argument("--depth-trunc", type=float, default=4.0, help="Max depth in meters.")
    parser.add_argument("--max-diff", type=float, default=0.02, help="Pose-to-image match tolerance (s).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    calib = load_kalibr_stereo_yaml(args.calib)
    if calib.T_cam0_imu is None:
        raise ValueError(f"T_cam_imu missing in {args.calib}; cannot convert IMU trajectory to cam0.")

    geom = build_stereo_rectifier(calib)
    estimator = SGBMDepthEstimator(SGBMConfig(max_depth_m=args.depth_trunc))
    fuser = TSDFFuser(
        TSDFConfig(
            voxel_length_m=args.voxel_size,
            sdf_trunc_m=args.voxel_size * 4.0,
            depth_trunc_m=args.depth_trunc,
        )
    )

    traj_imu = load_euroc_gt(args.mav0) if args.use_gt else load_tum(args.traj)
    # T_world_rect0 = T_world_imu @ T_imu_cam0 @ T_cam0_rect0
    T_imu_cam0 = invert_se3(calib.T_cam0_imu)
    T_imu_rect0 = T_imu_cam0 @ geom.T_cam0_rect0
    traj_rect0 = traj_imu.change_tracked_frame(T_imu_rect0, new_tracked_frame="cam0_rect")
    poses_rect0 = traj_rect0.as_matrices()

    cam0 = load_euroc_camera_index(args.mav0, cam="cam0")
    cam1 = load_euroc_camera_index(args.mav0, cam="cam1")

    idx_c0, idx_c1 = associate_timestamps(cam0.timestamps_sec, cam1.timestamps_sec, max_diff_sec=0.005)
    stereo_ts = cam0.timestamps_sec[idx_c0]
    idx_stereo, idx_pose = associate_timestamps(stereo_ts, traj_rect0.timestamps, max_diff_sec=args.max_diff)

    selected = list(zip(idx_stereo[:: args.stride], idx_pose[:: args.stride]))
    if args.max_frames is not None:
        selected = selected[: args.max_frames]

    print(
        f"[fuse_tsdf] Matched {len(idx_stereo)} stereo frames to poses; "
        f"integrating {len(selected)} frames (stride={args.stride}, voxel={args.voxel_size}m)..."
    )

    for step, (i_s, i_p) in enumerate(selected, start=1):
        p0 = cam0.image_paths[idx_c0[i_s]]
        p1 = cam1.image_paths[idx_c1[i_s]]
        img0 = cv2.imread(str(p0), cv2.IMREAD_UNCHANGED)
        img1 = cv2.imread(str(p1), cv2.IMREAD_UNCHANGED)
        if img0 is None or img1 is None:
            continue
        rect0, rect1 = rectify_pair(geom, img0, img1)
        depth_m = estimator.compute_depth(rect0, rect1, geom)
        if np.count_nonzero(depth_m) == 0:
            continue
        fuser.integrate_frame(
            image=rect0,
            depth_m=depth_m,
            T_world_cam=poses_rect0[i_p],
            fx=geom.fx,
            fy=geom.fy,
            cx=geom.cx,
            cy=geom.cy,
        )
        if step % 25 == 0 or step == len(selected):
            print(f"[fuse_tsdf] Integrated {fuser.frames_integrated}/{len(selected)} frames")

    out_path = fuser.save_mesh(args.out_mesh)
    mesh = fuser.extract_mesh()
    print(
        f"[fuse_tsdf] Saved mesh -> {out_path} "
        f"(vertices={len(mesh.vertices)}, triangles={len(mesh.triangles)})"
    )


if __name__ == "__main__":
    main()
