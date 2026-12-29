"""VIO-pose vs GT-pose mesh surface distance comparison (accuracy, completeness, Chamfer)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class MeshComparisonReport:
    """Bidirectional surface distance metrics between an estimated mesh and reference mesh."""

    accuracy_mean_m: float  # est -> gt mean distance
    accuracy_median_m: float
    accuracy_rmse_m: float
    accuracy_p95_m: float
    completeness_mean_m: float  # gt -> est mean distance
    completeness_median_m: float
    completeness_rmse_m: float
    completeness_p95_m: float
    chamfer_m: float  # 0.5 * (accuracy_mean + completeness_mean)
    accuracy_within_2cm_pct: float
    accuracy_within_5cm_pct: float
    completeness_within_2cm_pct: float
    completeness_within_5cm_pct: float
    n_samples: int


def compare_point_sets(est_pts: np.ndarray, gt_pts: np.ndarray) -> MeshComparisonReport:
    """Compute bidirectional surface distances between two (N, 3) sampled surface point sets."""
    p_est = np.asarray(est_pts, dtype=np.float64)
    p_gt = np.asarray(gt_pts, dtype=np.float64)
    if p_est.ndim != 2 or p_est.shape[1] != 3 or len(p_est) == 0:
        raise ValueError(f"Expected non-empty (N, 3) est_pts, got {p_est.shape}.")
    if p_gt.ndim != 2 or p_gt.shape[1] != 3 or len(p_gt) == 0:
        raise ValueError(f"Expected non-empty (N, 3) gt_pts, got {p_gt.shape}.")

    tree_gt = cKDTree(p_gt)
    tree_est = cKDTree(p_est)

    d_acc, _ = tree_gt.query(p_est, k=1)  # est -> gt
    d_comp, _ = tree_est.query(p_gt, k=1)  # gt -> est

    acc_mean = float(np.mean(d_acc))
    comp_mean = float(np.mean(d_comp))

    return MeshComparisonReport(
        accuracy_mean_m=acc_mean,
        accuracy_median_m=float(np.median(d_acc)),
        accuracy_rmse_m=float(np.sqrt(np.mean(d_acc * d_acc))),
        accuracy_p95_m=float(np.percentile(d_acc, 95)),
        completeness_mean_m=comp_mean,
        completeness_median_m=float(np.median(d_comp)),
        completeness_rmse_m=float(np.sqrt(np.mean(d_comp * d_comp))),
        completeness_p95_m=float(np.percentile(d_comp, 95)),
        chamfer_m=0.5 * (acc_mean + comp_mean),
        accuracy_within_2cm_pct=float(np.mean(d_acc <= 0.02) * 100.0),
        accuracy_within_5cm_pct=float(np.mean(d_acc <= 0.05) * 100.0),
        completeness_within_2cm_pct=float(np.mean(d_comp <= 0.02) * 100.0),
        completeness_within_5cm_pct=float(np.mean(d_comp <= 0.05) * 100.0),
        n_samples=min(len(p_est), len(p_gt)),
    )


def compare_meshes_surface_distance(
    est_mesh: Any,
    gt_mesh: Any,
    n_samples: int = 50_000,
    seed: int = 42,
) -> MeshComparisonReport:
    """Uniformly sample both Open3D meshes (fixed seed) and compute bidirectional surface metrics."""
    import open3d as o3d

    o3d.utility.random.seed(seed)
    pcd_est = est_mesh.sample_points_uniformly(number_of_points=n_samples)
    o3d.utility.random.seed(seed)
    pcd_gt = gt_mesh.sample_points_uniformly(number_of_points=n_samples)
    return compare_point_sets(np.asarray(pcd_est.points), np.asarray(pcd_gt.points))
