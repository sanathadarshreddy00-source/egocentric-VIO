"""ROS-free readers for EuRoC/ASL dataset directories (TUM VI & Monado SLAM)."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from egovio.io.trajectory import Trajectory

NS_TO_SEC = 1e-9


@dataclass
class ImuData:
    """IMU measurement streams in SI units."""

    timestamps_sec: np.ndarray  # (N,) float64
    gyro_rad_s: np.ndarray  # (N, 3) float64 [wx, wy, wz]
    accel_m_s2: np.ndarray  # (N, 3) float64 [ax, ay, az]


@dataclass
class CameraIndex:
    """Indexed camera frames from EuRoC/ASL `camX/data.csv`."""

    timestamps_sec: np.ndarray  # (N,) float64
    image_paths: list[Path]
    exposure_ns: np.ndarray | None = None  # Present in TUM VI (third column)


def load_euroc_imu(mav0_dir: str | Path) -> ImuData:
    """Load `mav0/imu0/data.csv` (timestamp_ns, wx, wy, wz, ax, ay, az)."""
    csv_path = Path(mav0_dir) / "imu0" / "data.csv"
    rows: list[list[float]] = []
    with csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        for row in reader:
            if not row or row[0].strip().startswith("#"):
                continue
            rows.append([float(v) for v in row[:7]])
    if not rows:
        raise ValueError(f"No IMU samples found in {csv_path}.")
    arr = np.asarray(rows, dtype=np.float64)
    return ImuData(
        timestamps_sec=arr[:, 0] * NS_TO_SEC,
        gyro_rad_s=arr[:, 1:4],
        accel_m_s2=arr[:, 4:7],
    )


def load_euroc_gt(
    mav0_dir: str | Path,
    world_frame: str = "world_z_up",
    tracked_frame: str = "imu",
) -> Trajectory:
    """Load ground-truth poses from `mocap0/data.csv` (TUM VI) or
    `state_groundtruth_estimate0/data.csv` (EuRoC/MSD).

    Explicitly converts EuRoC's `(qw, qx, qy, qz)` quaternion column order
    into TUM's `(qx, qy, qz, qw)` order.
    """
    base = Path(mav0_dir)
    candidates = [
        base / "mocap0" / "data.csv",
        base / "state_groundtruth_estimate0" / "data.csv",
    ]
    csv_path = next((p for p in candidates if p.is_file()), None)
    if csv_path is None:
        raise FileNotFoundError(
            f"No ground-truth CSV found under {base} (checked mocap0 and state_groundtruth_estimate0)."
        )

    rows: list[list[float]] = []
    with csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        for row in reader:
            if not row or row[0].strip().startswith("#"):
                continue
            if len(row) < 8:
                continue
            # EuRoC format: timestamp_ns, px, py, pz, qw, qx, qy, qz [, ...]
            vals = [float(v) for v in row[:8]]
            rows.append(vals)

    if not rows:
        raise ValueError(f"No ground-truth poses found in {csv_path}.")

    arr = np.asarray(rows, dtype=np.float64)
    ts = arr[:, 0] * NS_TO_SEC
    positions = arr[:, 1:4]
    # Reorder (qw, qx, qy, qz) -> (qx, qy, qz, qw)
    quats_xyzw = np.column_stack([arr[:, 5], arr[:, 6], arr[:, 7], arr[:, 4]])
    order = np.argsort(ts, kind="mergesort")
    return Trajectory(
        timestamps=ts[order],
        positions=positions[order],
        quaternions_xyzw=quats_xyzw[order],
        world_frame=world_frame,
        tracked_frame=tracked_frame,
    )


def load_euroc_camera_index(mav0_dir: str | Path, cam: str = "cam0") -> CameraIndex:
    """Load camera frame index from `mav0/<cam>/data.csv` (and optional exposure_ns)."""
    cam_dir = Path(mav0_dir) / cam
    csv_path = cam_dir / "data.csv"
    data_dir = cam_dir / "data"

    timestamps: list[float] = []
    paths: list[Path] = []
    exposures: list[float] = []
    has_exposure = True

    with csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        for row in reader:
            if not row or row[0].strip().startswith("#"):
                continue
            ts_ns = float(row[0].strip())
            filename = row[1].strip()
            timestamps.append(ts_ns * NS_TO_SEC)
            paths.append(data_dir / filename)
            if len(row) >= 3 and row[2].strip():
                exposures.append(float(row[2].strip()))
            else:
                has_exposure = False

    if not timestamps:
        raise ValueError(f"No camera entries found in {csv_path}.")

    return CameraIndex(
        timestamps_sec=np.asarray(timestamps, dtype=np.float64),
        image_paths=paths,
        exposure_ns=np.asarray(exposures, dtype=np.float64) if has_exposure else None,
    )
