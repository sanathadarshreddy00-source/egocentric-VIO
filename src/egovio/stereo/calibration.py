"""Stereo camera + IMU calibration representation and Kalibr YAML loader."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml


@dataclass(frozen=True)
class StereoRigCalibration:
    """Calibrated stereo camera rig with optional IMU-to-cam0 extrinsics.

    Coordinate convention:
      - `T_cam1_cam0`: maps points from `cam0_optical` into `cam1_optical`.
      - `T_cam0_imu`: maps points from `imu` into `cam0_optical`.
    """

    width: int
    height: int
    K0: np.ndarray  # (3, 3) float64
    D0: np.ndarray  # (4,) float64
    K1: np.ndarray  # (3, 3) float64
    D1: np.ndarray  # (4,) float64
    distortion_model: str  # "equidistant" (Kannala-Brandt) or "radtan"
    T_cam1_cam0: np.ndarray  # (4, 4) SE(3)
    T_cam0_imu: np.ndarray | None = None  # (4, 4) SE(3)

    @property
    def baseline_m(self) -> float:
        return float(np.linalg.norm(self.T_cam1_cam0[:3, 3]))

    @property
    def image_size(self) -> tuple[int, int]:
        return (self.width, self.height)


def _intrinsics_matrix(intrinsics: list[float]) -> np.ndarray:
    fx, fy, cx, cy = (float(v) for v in intrinsics[:4])
    return np.array(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def load_kalibr_stereo_yaml(path: str | Path) -> StereoRigCalibration:
    """Load a Kalibr `camchain-imucam.yaml` (used by TUM VI, OpenVINS, and Monado SLAM)."""
    with Path(path).open("r", encoding="utf-8") as fh:
        # Strip OpenCV `%YAML:1.0` directive if present so PyYAML parses cleanly.
        lines = [line for line in fh if not line.lstrip().startswith("%YAML")]
    data = yaml.safe_load("".join(lines))

    if "cam0" not in data or "cam1" not in data:
        raise ValueError(f"Expected 'cam0' and 'cam1' sections in {path}.")

    c0 = data["cam0"]
    c1 = data["cam1"]
    width, height = int(c0["resolution"][0]), int(c0["resolution"][1])
    dist_model = str(c0.get("distortion_model", "equidistant")).lower()
    if dist_model not in {"equidistant", "radtan"}:
        raise ValueError(f"Unsupported distortion_model {dist_model!r} in {path}.")

    K0 = _intrinsics_matrix(c0["intrinsics"])
    K1 = _intrinsics_matrix(c1["intrinsics"])
    D0 = np.asarray(c0["distortion_coeffs"], dtype=np.float64).reshape(-1)
    D1 = np.asarray(c1["distortion_coeffs"], dtype=np.float64).reshape(-1)

    T_cam0_imu = (
        np.asarray(c0["T_cam_imu"], dtype=np.float64).reshape(4, 4)
        if "T_cam_imu" in c0
        else None
    )

    if "T_cn_cnm1" in c1:
        T_cam1_cam0 = np.asarray(c1["T_cn_cnm1"], dtype=np.float64).reshape(4, 4)
    elif T_cam0_imu is not None and "T_cam_imu" in c1:
        T_cam1_imu = np.asarray(c1["T_cam_imu"], dtype=np.float64).reshape(4, 4)
        # T_cam1_cam0 = T_cam1_imu @ inv(T_cam0_imu)
        R0 = T_cam0_imu[:3, :3]
        t0 = T_cam0_imu[:3, 3:4]
        T_imu_cam0 = np.eye(4, dtype=np.float64)
        T_imu_cam0[:3, :3] = R0.T
        T_imu_cam0[:3, 3:4] = -(R0.T @ t0)
        T_cam1_cam0 = T_cam1_imu @ T_imu_cam0
    else:
        raise ValueError(f"Could not determine T_cam1_cam0 from {path}.")

    return StereoRigCalibration(
        width=width,
        height=height,
        K0=K0,
        D0=D0,
        K1=K1,
        D1=D1,
        distortion_model=dist_model,
        T_cam1_cam0=T_cam1_cam0,
        T_cam0_imu=T_cam0_imu,
    )
