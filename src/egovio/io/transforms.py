"""Explicit SE(3) rigid-transform utilities.

All transforms follow the `T_target_source` naming convention:
    p_target = T_target_source @ p_source
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def normalize_quat_xyzw(q: np.ndarray) -> np.ndarray:
    """Normalize quaternion(s) in (qx, qy, qz, qw) order with canonical qw >= 0."""
    q_arr = np.asarray(q, dtype=np.float64)
    norms = np.linalg.norm(q_arr, axis=-1, keepdims=True)
    if np.any(norms < 1e-12):
        raise ValueError("Cannot normalize near-zero quaternion.")
    q_unit = q_arr / norms
    # Canonical hemisphere (qw >= 0) avoids double-cover sign flips in logs/diffs.
    sign = np.where(q_unit[..., 3:4] < 0.0, -1.0, 1.0)
    return q_unit * sign


def quat_xyzw_to_rotmat(q_xyzw: np.ndarray) -> np.ndarray:
    """Convert unit quaternion(s) (qx, qy, qz, qw) to 3x3 rotation matrix/matrices."""
    q_unit = normalize_quat_xyzw(q_xyzw)
    return Rotation.from_quat(q_unit).as_matrix()


def rotmat_to_quat_xyzw(rot: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix/matrices to canonical unit quaternion(s) (qx, qy, qz, qw)."""
    q = Rotation.from_matrix(np.asarray(rot, dtype=np.float64)).as_quat()
    return normalize_quat_xyzw(q)


def pose_to_matrix(position: np.ndarray, quat_xyzw: np.ndarray) -> np.ndarray:
    """Build 4x4 SE(3) transform matrix from position (3,) and quaternion (qx, qy, qz, qw)."""
    t = np.asarray(position, dtype=np.float64)
    if t.shape != (3,):
        raise ValueError(f"Expected position shape (3,), got {t.shape}.")
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_xyzw_to_rotmat(quat_xyzw)
    T[:3, 3] = t
    return T


def matrix_to_pose(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract (position (3,), quat_xyzw (4,)) from a 4x4 SE(3) matrix."""
    T_arr = np.asarray(T, dtype=np.float64)
    if T_arr.shape != (4, 4):
        raise ValueError(f"Expected 4x4 matrix, got {T_arr.shape}.")
    return T_arr[:3, 3].copy(), rotmat_to_quat_xyzw(T_arr[:3, :3])


def invert_se3(T: np.ndarray) -> np.ndarray:
    """Exact rigid inverse of a 4x4 SE(3) matrix (or batch (N, 4, 4))."""
    T_arr = np.asarray(T, dtype=np.float64)
    if T_arr.shape[-2:] != (4, 4):
        raise ValueError(f"Expected (..., 4, 4) SE(3) matrix, got {T_arr.shape}.")
    R = T_arr[..., :3, :3]
    t = T_arr[..., :3, 3:4]
    R_t = np.swapaxes(R, -1, -2)
    T_inv = np.zeros_like(T_arr)
    T_inv[..., :3, :3] = R_t
    T_inv[..., :3, 3:4] = -(R_t @ t)
    T_inv[..., 3, 3] = 1.0
    return T_inv


def rotation_angle_deg(R_err: np.ndarray) -> np.ndarray | float:
    """Geodesic angle in degrees of a 3x3 rotation matrix (or batch (N, 3, 3)).

    Uses SciPy's quaternion-based `magnitude()` (2 * atan2) rather than
    `arccos((trace - 1) / 2)` to preserve full float64 precision near 0 deg.
    """
    R_arr = np.asarray(R_err, dtype=np.float64)
    angles = np.degrees(Rotation.from_matrix(R_arr).magnitude())
    return float(angles) if R_arr.ndim == 2 else angles
