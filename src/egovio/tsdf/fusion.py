"""Metric sparse-hashed TSDF fusion using Open3D's `t.geometry.VoxelBlockGrid`."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from egovio.io.transforms import invert_se3


@dataclass(frozen=True)
class TSDFConfig:
    """Parameters for Open3D VoxelBlockGrid sparse TSDF integration."""

    voxel_length_m: float = 0.02
    sdf_trunc_m: float = 0.08
    depth_trunc_m: float = 4.0
    block_resolution: int = 16
    block_count: int = 20_000
    weight_threshold: float = 1.0
    device: str = "CPU:0"  # "CPU:0" or "CUDA:0"


class TSDFFuser:
    """Integrates metric depth maps + camera-to-world poses into a sparse VoxelBlockGrid.

    Frame convention:
      - `integrate_frame` accepts `T_world_cam` (camera-to-world SE(3) matrix).
      - Internally converts to `extrinsic = invert_se3(T_world_cam)` (`T_cam_world`)
        as required by Open3D's `VoxelBlockGrid.integrate`.
    """

    def __init__(self, config: TSDFConfig | None = None) -> None:
        import open3d as o3d

        self.config = config or TSDFConfig()
        c = self.config
        self._device = o3d.core.Device(c.device)
        self._vbg = o3d.t.geometry.VoxelBlockGrid(
            attr_names=("tsdf", "weight", "color"),
            attr_dtypes=(o3d.core.float32, o3d.core.float32, o3d.core.float32),
            attr_channels=((1), (1), (3)),
            voxel_size=c.voxel_length_m,
            block_resolution=c.block_resolution,
            block_count=c.block_count,
            device=self._device,
        )
        self.frames_integrated = 0

    def integrate_frame(
        self,
        image: np.ndarray,
        depth_m: np.ndarray,
        T_world_cam: np.ndarray,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
    ) -> None:
        """Integrate one frame (image + float32 metric depth in meters) into the TSDF."""
        import open3d as o3d

        depth_f32 = np.ascontiguousarray(depth_m, dtype=np.float32)

        img = image
        if img.dtype == np.uint16:
            img_f32 = (img.astype(np.float32) / 256.0)
        else:
            img_f32 = img.astype(np.float32)
        if img_f32.ndim == 2:
            img_f32 = np.repeat(img_f32[:, :, None], 3, axis=2)
        img_f32 = np.ascontiguousarray(img_f32, dtype=np.float32)

        depth_t = o3d.t.geometry.Image(o3d.core.Tensor(depth_f32, device=self._device))
        color_t = o3d.t.geometry.Image(o3d.core.Tensor(img_f32, device=self._device))

        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        intrinsic_t = o3d.core.Tensor(K, dtype=o3d.core.float64)
        extrinsic_T_cam_world = invert_se3(np.asarray(T_world_cam, dtype=np.float64))
        extrinsic_t = o3d.core.Tensor(extrinsic_T_cam_world, dtype=o3d.core.float64)

        frustum_coords = self._vbg.compute_unique_block_coordinates(
            depth_t,
            intrinsic_t,
            extrinsic_t,
            depth_scale=1.0,
            depth_max=self.config.depth_trunc_m,
            trunc_voxel_multiplier=self.config.sdf_trunc_m / self.config.voxel_length_m,
        )
        self._vbg.integrate(
            frustum_coords,
            depth_t,
            color_t,
            intrinsic_t,
            intrinsic_t,
            extrinsic_t,
            depth_scale=1.0,
            depth_max=self.config.depth_trunc_m,
            trunc_voxel_multiplier=self.config.sdf_trunc_m / self.config.voxel_length_m,
        )
        self.frames_integrated += 1

    def extract_mesh(self, weight_threshold: float | None = None) -> Any:
        """Extract legacy Open3D TriangleMesh via Marching Cubes with vertex normals."""
        wt = self.config.weight_threshold if weight_threshold is None else weight_threshold
        mesh = self._vbg.extract_triangle_mesh(weight_threshold=wt).to_legacy()
        mesh.compute_vertex_normals()
        return mesh

    def extract_point_cloud(self, weight_threshold: float | None = None) -> Any:
        """Extract legacy Open3D PointCloud from the TSDF volume."""
        wt = self.config.weight_threshold if weight_threshold is None else weight_threshold
        return self._vbg.extract_point_cloud(weight_threshold=wt).to_legacy()

    def save_mesh(self, path: str | Path, weight_threshold: float | None = None) -> Path:
        """Extract and write the TSDF mesh to `.ply`."""
        import open3d as o3d

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        mesh = self.extract_mesh(weight_threshold=weight_threshold)
        o3d.io.write_triangle_mesh(str(out), mesh)
        return out
