#!/usr/bin/env python3
"""Evaluate a VIO trajectory against ground truth (strict SE(3) vs Sim(3) ATE & RPE)."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from egovio.eval import (
    compute_ate,
    compute_loop_closure_error,
    compute_rpe,
    correlate_rpe_with_gyro,
    detect_exposure_jumps,
)
from egovio.io import (
    load_euroc_camera_index,
    load_euroc_gt,
    load_euroc_imu,
    load_tum,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate TUM-format VIO trajectory (strict SE(3) vs Sim(3) ATE, RPE, diagnostics)."
    )
    parser.add_argument("--est", type=Path, required=True, help="Estimated trajectory (.tum).")
    gt_group = parser.add_mutually_exclusive_group(required=True)
    gt_group.add_argument("--gt", type=Path, help="Ground-truth trajectory (.tum).")
    gt_group.add_argument(
        "--euroc-dir",
        type=Path,
        help="Path to EuRoC/ASL `mav0/` directory (loads GT, IMU, and camera exposure).",
    )
    parser.add_argument("--max-diff", type=float, default=0.02, help="Timestamp match tolerance (s).")
    parser.add_argument("--rpe-delta", type=float, default=1.0, help="RPE time delta (s).")
    parser.add_argument(
        "--loop-closure",
        action="store_true",
        help="Also compute start-aligned end-window loop-closure drift (for partial-GT sequences).",
    )
    parser.add_argument("--out-json", type=Path, default=None, help="Optional JSON summary output.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    traj_est = load_tum(args.est)
    traj_gt = load_euroc_gt(args.euroc_dir) if args.euroc_dir else load_tum(args.gt)

    ate = compute_ate(traj_est, traj_gt, max_diff_sec=args.max_diff)
    rpe = compute_rpe(traj_est, traj_gt, delta_sec=args.rpe_delta, max_diff_sec=args.max_diff)

    summary: dict[str, Any] = {
        "est_path": str(args.est),
        "matched_poses": ate.matched_count,
        "est_poses": ate.est_count,
        "gt_poses": ate.gt_count,
        "est_path_length_m": traj_est.path_length_m,
        "se3_ate_m": asdict(ate.se3_stats),
        "sim3_ate_m": asdict(ate.sim3_stats),
        "sim3_scale_factor": ate.scale_factor,
        "scale_error_pct": ate.scale_error_pct,
        "rpe_delta_sec": rpe.delta_sec,
        "rpe_trans_m": asdict(rpe.trans_stats_m),
        "rpe_rot_deg": asdict(rpe.rot_stats_deg),
    }

    print(f"Matched poses : {ate.matched_count} (est={ate.est_count}, gt={ate.gt_count})")
    print(f"SE(3) ATE RMSE: {ate.se3_stats.rmse:.4f} m  (median={ate.se3_stats.median:.4f} m, max={ate.se3_stats.max:.4f} m)")
    print(
        f"Sim(3) ATE RMSE: {ate.sim3_stats.rmse:.4f} m  "
        f"(scale={ate.scale_factor:.5f}, scale_err={ate.scale_error_pct:+.2f}%)"
    )
    print(
        f"RPE ({rpe.delta_sec:.1f}s)     : "
        f"trans RMSE={rpe.trans_stats_m.rmse:.4f} m | rot RMSE={rpe.rot_stats_deg.rmse:.3f} deg"
    )

    if args.loop_closure:
        lc = compute_loop_closure_error(traj_est, traj_gt, max_diff_sec=args.max_diff)
        summary["loop_closure"] = {
            "start_se3_rmse_m": lc.start_se3_rmse_m,
            "end_trans_m": asdict(lc.end_trans_stats_m),
            "end_rot_deg": asdict(lc.end_rot_stats_deg),
            "drift_pct_of_path": lc.drift_pct_of_path,
        }
        print(
            f"Loop closure  : start RMSE={lc.start_se3_rmse_m:.4f} m | "
            f"end RMSE={lc.end_trans_stats_m.rmse:.4f} m ({lc.drift_pct_of_path:.2f}% of {lc.path_length_m:.1f} m)"
        )

    if args.euroc_dir:
        imu_csv = args.euroc_dir / "imu0" / "data.csv"
        if imu_csv.is_file():
            imu = load_euroc_imu(args.euroc_dir)
            gyro_corr = correlate_rpe_with_gyro(rpe, imu.timestamps_sec, imu.gyro_rad_s)
            summary["gyro_correlation"] = {
                "pearson_rot_r": gyro_corr.pearson_rot_r,
                "spearman_rot_rho": gyro_corr.spearman_rot_rho,
                "pearson_trans_r": gyro_corr.pearson_trans_r,
                "spearman_trans_rho": gyro_corr.spearman_trans_rho,
            }
            print(
                f"RPE vs ||w||  : rot Pearson r={gyro_corr.pearson_rot_r:+.3f} "
                f"(Spearman rho={gyro_corr.spearman_rot_rho:+.3f})"
            )
        cam_csv = args.euroc_dir / "cam0" / "data.csv"
        if cam_csv.is_file():
            cam = load_euroc_camera_index(args.euroc_dir, cam="cam0")
            if cam.exposure_ns is not None:
                jumps = detect_exposure_jumps(cam.timestamps_sec, cam.exposure_ns)
                summary["exposure_jumps_count"] = len(jumps)
                print(f"Exposure jumps: {len(jumps)} (ratio >= 1.5x)")

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"Saved summary -> {args.out_json}")


if __name__ == "__main__":
    main()
