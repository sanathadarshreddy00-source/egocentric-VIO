"""Closed-form Umeyama SE(3) and Sim(3) trajectory alignment."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from egovio.io.trajectory import Trajectory
from egovio.io.transforms import quat_xyzw_to_rotmat, rotmat_to_quat_xyzw


@dataclass(frozen=True)
class AlignmentResult:
    """Result of Umeyama alignment: dst ≈ scale * (R @ src) + t."""

    scale: float
    rotation: np.ndarray  # (3, 3) proper rotation, det(R) = +1
    translation: np.ndarray  # (3,)
    with_scale: bool

    def apply_points(self, pts: np.ndarray) -> np.ndarray:
        """Transform (N, 3) points from source frame into destination frame."""
        p = np.asarray(pts, dtype=np.float64)
        return self.scale * (p @ self.rotation.T) + self.translation

    def apply_trajectory(self, traj: Trajectory, target_world_frame: str | None = None) -> Trajectory:
        """Apply alignment (s, R, t) to a Trajectory's positions and orientations."""
        new_pos = self.apply_points(traj.positions)
        rot_orig = quat_xyzw_to_rotmat(traj.quaternions_xyzw)
        rot_aligned = self.rotation[None, :, :] @ rot_orig
        new_quats = rotmat_to_quat_xyzw(rot_aligned)
        return Trajectory(
            timestamps=traj.timestamps.copy(),
            positions=new_pos,
            quaternions_xyzw=new_quats,
            world_frame=target_world_frame or traj.world_frame,
            tracked_frame=traj.tracked_frame,
        )


def umeyama_alignment(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    with_scale: bool = False,
) -> AlignmentResult:
    """Compute optimal SE(3) (`with_scale=False`) or Sim(3) (`with_scale=True`) alignment.

    Minimizes sum_i || dst_i - (s * R @ src_i + t) ||^2 subject to R in SO(3).
    """
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    if src.ndim != 2 or src.shape[1] != 3 or src.shape != dst.shape:
        raise ValueError(f"Expected matching (N, 3) arrays, got {src.shape} and {dst.shape}.")
    n = src.shape[0]
    if n < 3:
        raise ValueError(f"Umeyama alignment requires at least 3 points, got {n}.")

    mu_src = np.mean(src, axis=0)
    mu_dst = np.mean(dst, axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst

    cov = (dst_c.T @ src_c) / float(n)
    u, d, vt = np.linalg.svd(cov)

    s_diag = np.ones(3, dtype=np.float64)
    if np.linalg.det(u) * np.linalg.det(vt) < 0.0:
        s_diag[2] = -1.0

    rot = u @ np.diag(s_diag) @ vt

    if with_scale:
        var_src = float(np.sum(src_c * src_c) / float(n))
        if var_src < 1e-12:
            raise ValueError("Degenerate source trajectory (zero variance) for Sim(3) scale.")
        scale = float(np.sum(d * s_diag) / var_src)
    else:
        scale = 1.0

    trans = mu_dst - scale * (rot @ mu_src)
    return AlignmentResult(
        scale=scale,
        rotation=rot,
        translation=trans,
        with_scale=with_scale,
    )
