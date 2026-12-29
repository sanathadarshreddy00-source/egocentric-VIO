"""TUM-format trajectory representation, I/O, and timestamp association."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from egovio.io.transforms import (
    normalize_quat_xyzw,
    quat_xyzw_to_rotmat,
    rotmat_to_quat_xyzw,
)


@dataclass
class Trajectory:
    """6-DoF trajectory representing T_world_tracked(t) over time.

    Attributes:
        timestamps: (N,) float64 timestamps in seconds, strictly increasing.
        positions: (N, 3) float64 positions in meters (expressed in `world_frame`).
        quaternions_xyzw: (N, 4) float64 unit quaternions (qx, qy, qz, qw).
        world_frame: Name of the reference world frame (e.g. "world_z_up").
        tracked_frame: Name of the tracked body/camera frame (e.g. "imu", "cam0_optical").
    """

    timestamps: np.ndarray
    positions: np.ndarray
    quaternions_xyzw: np.ndarray
    world_frame: str = "world_z_up"
    tracked_frame: str = "imu"

    def __post_init__(self) -> None:
        self.timestamps = np.asarray(self.timestamps, dtype=np.float64).reshape(-1)
        self.positions = np.asarray(self.positions, dtype=np.float64)
        self.quaternions_xyzw = normalize_quat_xyzw(
            np.asarray(self.quaternions_xyzw, dtype=np.float64)
        )
        n = len(self.timestamps)
        if self.positions.shape != (n, 3):
            raise ValueError(f"positions shape {self.positions.shape} != ({n}, 3)")
        if self.quaternions_xyzw.shape != (n, 4):
            raise ValueError(f"quaternions_xyzw shape {self.quaternions_xyzw.shape} != ({n}, 4)")
        if n > 1 and np.any(np.diff(self.timestamps) < 0.0):
            raise ValueError("Trajectory timestamps must be non-decreasing.")

    def __len__(self) -> int:
        return len(self.timestamps)

    @property
    def duration_sec(self) -> float:
        if len(self) < 2:
            return 0.0
        return float(self.timestamps[-1] - self.timestamps[0])

    @property
    def path_length_m(self) -> float:
        if len(self) < 2:
            return 0.0
        return float(np.sum(np.linalg.norm(np.diff(self.positions, axis=0), axis=1)))

    def as_matrices(self) -> np.ndarray:
        """Return (N, 4, 4) array of SE(3) poses T_world_tracked."""
        n = len(self)
        mats = np.zeros((n, 4, 4), dtype=np.float64)
        mats[:, 3, 3] = 1.0
        if n > 0:
            mats[:, :3, :3] = quat_xyzw_to_rotmat(self.quaternions_xyzw)
            mats[:, :3, 3] = self.positions
        return mats

    @classmethod
    def from_matrices(
        cls,
        timestamps: np.ndarray,
        matrices: np.ndarray,
        world_frame: str = "world_z_up",
        tracked_frame: str = "imu",
    ) -> Trajectory:
        mats = np.asarray(matrices, dtype=np.float64)
        if mats.ndim != 3 or mats.shape[1:] != (4, 4):
            raise ValueError(f"Expected (N, 4, 4) matrices, got {mats.shape}.")
        positions = mats[:, :3, 3].copy()
        quats = rotmat_to_quat_xyzw(mats[:, :3, :3])
        return cls(
            timestamps=timestamps,
            positions=positions,
            quaternions_xyzw=quats,
            world_frame=world_frame,
            tracked_frame=tracked_frame,
        )

    def subset(self, indices: np.ndarray) -> Trajectory:
        """Return a new Trajectory containing only the selected indices."""
        idx = np.asarray(indices, dtype=np.int64)
        return Trajectory(
            timestamps=self.timestamps[idx].copy(),
            positions=self.positions[idx].copy(),
            quaternions_xyzw=self.quaternions_xyzw[idx].copy(),
            world_frame=self.world_frame,
            tracked_frame=self.tracked_frame,
        )

    def change_tracked_frame(self, T_old_new: np.ndarray, new_tracked_frame: str) -> Trajectory:
        """Convert trajectory from tracking frame A to frame B via T_W_B = T_W_A @ T_A_B."""
        T_ab = np.asarray(T_old_new, dtype=np.float64)
        if T_ab.shape != (4, 4):
            raise ValueError(f"Expected 4x4 T_old_new, got {T_ab.shape}.")
        mats_new = self.as_matrices() @ T_ab
        return Trajectory.from_matrices(
            timestamps=self.timestamps.copy(),
            matrices=mats_new,
            world_frame=self.world_frame,
            tracked_frame=new_tracked_frame,
        )


def load_tum(
    path: str | Path,
    world_frame: str = "world_z_up",
    tracked_frame: str = "imu",
) -> Trajectory:
    """Load a whitespace-separated TUM trajectory: `t tx ty tz qx qy qz qw`."""
    rows: list[list[float]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) != 8:
                raise ValueError(f"{path}:{line_no}: expected 8 columns, got {len(parts)}")
            rows.append([float(x) for x in parts])

    if not rows:
        raise ValueError(f"No trajectory poses found in {path}.")

    data = np.asarray(rows, dtype=np.float64)
    if not np.all(np.isfinite(data)):
        raise ValueError(f"Non-finite values detected in {path}.")

    order = np.argsort(data[:, 0], kind="mergesort")
    data = data[order]
    return Trajectory(
        timestamps=data[:, 0],
        positions=data[:, 1:4],
        quaternions_xyzw=data[:, 4:8],
        world_frame=world_frame,
        tracked_frame=tracked_frame,
    )


def save_tum(traj: Trajectory, path: str | Path, header: str | None = None) -> Path:
    """Save a Trajectory in standard TUM format (`t tx ty tz qx qy qz qw`)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(
            f"# timestamp tx ty tz qx qy qz qw "
            f"(world={traj.world_frame}, tracked={traj.tracked_frame})\n"
        )
        if header:
            for line in header.splitlines():
                fh.write(f"# {line}\n")
        for t, p, q in zip(traj.timestamps, traj.positions, traj.quaternions_xyzw):
            fh.write(
                f"{t:.9f} {p[0]:.9f} {p[1]:.9f} {p[2]:.9f} "
                f"{q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}\n"
            )
    return out


def associate_timestamps(
    ts_est: np.ndarray,
    ts_gt: np.ndarray,
    max_diff_sec: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    """Match each estimated timestamp to its nearest unique GT timestamp within `max_diff_sec`.

    Uses sorted binary search so association is O(N log M). If multiple estimated poses
    map to the same GT timestamp, only the closest pair is retained (strict 1-to-1).
    """
    est = np.asarray(ts_est, dtype=np.float64).reshape(-1)
    gt = np.asarray(ts_gt, dtype=np.float64).reshape(-1)
    if len(est) == 0 or len(gt) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    idx_right = np.searchsorted(gt, est, side="left")
    idx_left = np.clip(idx_right - 1, 0, len(gt) - 1)
    idx_right_clamped = np.clip(idx_right, 0, len(gt) - 1)

    diff_left = np.abs(est - gt[idx_left])
    diff_right = np.abs(est - gt[idx_right_clamped])
    choose_right = diff_right < diff_left
    best_gt_idx = np.where(choose_right, idx_right_clamped, idx_left)
    best_diff = np.where(choose_right, diff_right, diff_left)

    # Keep only pairs within tolerance and enforce 1-to-1 mapping per GT index.
    best_for_gt: dict[int, tuple[int, float]] = {}
    for i_est, (i_gt, dt) in enumerate(zip(best_gt_idx, best_diff)):
        if dt > max_diff_sec:
            continue
        i_gt_int = int(i_gt)
        prev = best_for_gt.get(i_gt_int)
        if prev is None or dt < prev[1]:
            best_for_gt[i_gt_int] = (i_est, float(dt))

    if not best_for_gt:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    pairs = sorted((i_est, i_gt) for i_gt, (i_est, _) in best_for_gt.items())
    est_indices = np.array([p[0] for p in pairs], dtype=np.int64)
    gt_indices = np.array([p[1] for p in pairs], dtype=np.int64)
    return est_indices, gt_indices
