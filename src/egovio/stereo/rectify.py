"""Stereo rectification for Kannala-Brandt fisheye (`equidistant`) and pinhole (`radtan`) rigs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from egovio.stereo.calibration import StereoRigCalibration


@dataclass(frozen=True)
class RectifiedStereoGeometry:
    """Precomputed stereo rectification maps and rectified pinhole intrinsics.

    `T_cam0_rect0` maps points from the rectified cam0 frame back into raw `cam0_optical`:
        T_world_rect0 = T_world_cam0 @ T_cam0_rect0
    """

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    baseline_m: float
    R0: np.ndarray  # (3, 3) R_rect0_cam0
    R1: np.ndarray  # (3, 3) R_rect1_cam1
    P0: np.ndarray  # (3, 4)
    P1: np.ndarray  # (3, 4)
    map0_x: np.ndarray
    map0_y: np.ndarray
    map1_x: np.ndarray
    map1_y: np.ndarray

    @property
    def T_cam0_rect0(self) -> np.ndarray:
        """4x4 SE(3) transform mapping points from rectified cam0 -> raw cam0_optical."""
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = self.R0.T
        return T

    @property
    def K_rect(self) -> np.ndarray:
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )


def build_stereo_rectifier(
    calib: StereoRigCalibration,
    balance: float = 0.0,
    fov_scale: float = 1.0,
) -> RectifiedStereoGeometry:
    """Build OpenCV rectification lookup tables for fisheye (`equidistant`) or `radtan` stereo."""
    import cv2

    size = calib.image_size
    R = np.ascontiguousarray(calib.T_cam1_cam0[:3, :3], dtype=np.float64)
    t = np.ascontiguousarray(calib.T_cam1_cam0[:3, 3].reshape(3, 1), dtype=np.float64)

    if calib.distortion_model == "equidistant":
        R0, R1, P0, P1, _Q = cv2.fisheye.stereoRectify(
            calib.K0,
            calib.D0[:4].reshape(4, 1),
            calib.K1,
            calib.D1[:4].reshape(4, 1),
            size,
            R,
            t,
            flags=cv2.CALIB_ZERO_DISPARITY,
            newImageSize=size,
            balance=balance,
            fov_scale=fov_scale,
        )
        map0_x, map0_y = cv2.fisheye.initUndistortRectifyMap(
            calib.K0, calib.D0[:4].reshape(4, 1), R0, P0, size, cv2.CV_32FC1
        )
        map1_x, map1_y = cv2.fisheye.initUndistortRectifyMap(
            calib.K1, calib.D1[:4].reshape(4, 1), R1, P1, size, cv2.CV_32FC1
        )
    elif calib.distortion_model == "radtan":
        R0, R1, P0, P1, _Q, _roi0, _roi1 = cv2.stereoRectify(
            calib.K0,
            calib.D0,
            calib.K1,
            calib.D1,
            size,
            R,
            t,
            flags=cv2.CALIB_ZERO_DISPARITY,
            alpha=balance,
            newImageSize=size,
        )
        map0_x, map0_y = cv2.initUndistortRectifyMap(
            calib.K0, calib.D0, R0, P0, size, cv2.CV_32FC1
        )
        map1_x, map1_y = cv2.initUndistortRectifyMap(
            calib.K1, calib.D1, R1, P1, size, cv2.CV_32FC1
        )
    else:
        raise ValueError(f"Unsupported distortion_model: {calib.distortion_model!r}")

    fx = float(P0[0, 0])
    fy = float(P0[1, 1])
    cx = float(P0[0, 2])
    cy = float(P0[1, 2])
    # P1[0, 3] = -fx * baseline_m for horizontal stereo rectification.
    baseline_m = abs(float(P1[0, 3]) / fx) if fx > 1e-9 else calib.baseline_m

    return RectifiedStereoGeometry(
        width=calib.width,
        height=calib.height,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        baseline_m=baseline_m,
        R0=R0,
        R1=R1,
        P0=P0,
        P1=P1,
        map0_x=map0_x,
        map0_y=map0_y,
        map1_x=map1_x,
        map1_y=map1_y,
    )


def rectify_pair(
    geom: RectifiedStereoGeometry,
    img0: np.ndarray,
    img1: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Warp raw stereo images into the rectified pinhole stereo frame."""
    import cv2

    rect0 = cv2.remap(img0, geom.map0_x, geom.map0_y, interpolation=cv2.INTER_LINEAR)
    rect1 = cv2.remap(img1, geom.map1_x, geom.map1_y, interpolation=cv2.INTER_LINEAR)
    return rect0, rect1
