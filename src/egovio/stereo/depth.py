"""Stereo disparity-to-metric-depth estimation (StereoSGBM baseline + pluggable interface)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from egovio.stereo.rectify import RectifiedStereoGeometry


class StereoDepthEstimator(Protocol):
    """Protocol allowing StereoSGBM or GPU learned-stereo matchers to swap cleanly."""

    def compute_depth(
        self,
        rect0: np.ndarray,
        rect1: np.ndarray,
        geom: RectifiedStereoGeometry,
    ) -> np.ndarray:
        """Return (H, W) float32 metric depth map in meters (0.0 for invalid pixels)."""
        ...


@dataclass(frozen=True)
class SGBMConfig:
    """Parameters for OpenCV StereoSGBM."""

    min_disparity: int = 0
    num_disparities: int = 96  # Must be divisible by 16
    block_size: int = 5  # Odd integer >= 3
    uniqueness_ratio: int = 10
    speckle_window_size: int = 50
    speckle_range: int = 2
    disp12_max_diff: int = 1
    min_depth_m: float = 0.25
    max_depth_m: float = 6.0


def _to_uint8_gray(img: np.ndarray) -> np.ndarray:
    """Convert uint8/uint16 grayscale (or BGR) image to uint8 for StereoSGBM."""
    arr = img
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr)
    if arr.dtype == np.uint16:
        # TUM VI 16-bit images store 16-bit linear intensity; right-shift 8 bits preserves dynamic range cleanly.
        return np.ascontiguousarray((arr >> 8).astype(np.uint8))
    raise ValueError(f"Unsupported image dtype {arr.dtype} for StereoSGBM.")


def disparity_to_depth(
    disparity_px: np.ndarray,
    fx: float,
    baseline_m: float,
    min_depth_m: float = 0.25,
    max_depth_m: float = 6.0,
) -> np.ndarray:
    """Convert positive disparity (pixels) to metric depth Z = fx * B / d (float32 meters)."""
    disp = np.asarray(disparity_px, dtype=np.float32)
    depth = np.zeros_like(disp, dtype=np.float32)
    valid = disp > 1e-3
    depth[valid] = (float(fx) * float(baseline_m)) / disp[valid]
    in_range = (depth >= min_depth_m) & (depth <= max_depth_m)
    depth[~in_range] = 0.0
    return depth


class SGBMDepthEstimator:
    """Classical OpenCV StereoSGBM depth baseline."""

    def __init__(self, config: SGBMConfig | None = None) -> None:
        import cv2

        self.config = config or SGBMConfig()
        c = self.config
        if c.num_disparities <= 0 or c.num_disparities % 16 != 0:
            raise ValueError("num_disparities must be a positive multiple of 16.")
        if c.block_size < 3 or c.block_size % 2 == 0:
            raise ValueError("block_size must be an odd integer >= 3.")

        p1 = 8 * c.block_size * c.block_size
        p2 = 32 * c.block_size * c.block_size
        self._matcher = cv2.StereoSGBM_create(
            minDisparity=c.min_disparity,
            numDisparities=c.num_disparities,
            blockSize=c.block_size,
            P1=p1,
            P2=p2,
            disp12MaxDiff=c.disp12_max_diff,
            uniquenessRatio=c.uniqueness_ratio,
            speckleWindowSize=c.speckle_window_size,
            speckleRange=c.speckle_range,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )

    def compute_disparity(self, rect0: np.ndarray, rect1: np.ndarray) -> np.ndarray:
        """Compute sub-pixel disparity in float32 pixels."""
        g0 = _to_uint8_gray(rect0)
        g1 = _to_uint8_gray(rect1)
        disp_fixed = self._matcher.compute(g0, g1)
        return disp_fixed.astype(np.float32) / 16.0

    def compute_depth(
        self,
        rect0: np.ndarray,
        rect1: np.ndarray,
        geom: RectifiedStereoGeometry,
    ) -> np.ndarray:
        disp = self.compute_disparity(rect0, rect1)
        return disparity_to_depth(
            disp,
            fx=geom.fx,
            baseline_m=geom.baseline_m,
            min_depth_m=self.config.min_depth_m,
            max_depth_m=self.config.max_depth_m,
        )
