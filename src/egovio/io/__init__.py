"""I/O utilities: EuRoC/ASL loaders, TUM trajectories, transforms, and run metadata."""

from egovio.io.euroc import (
    CameraIndex,
    ImuData,
    load_euroc_camera_index,
    load_euroc_gt,
    load_euroc_imu,
)
from egovio.io.metadata import RunMetadata, load_metadata, save_metadata
from egovio.io.trajectory import Trajectory, associate_timestamps, load_tum, save_tum
from egovio.io.transforms import (
    invert_se3,
    matrix_to_pose,
    normalize_quat_xyzw,
    pose_to_matrix,
    quat_xyzw_to_rotmat,
    rotation_angle_deg,
    rotmat_to_quat_xyzw,
)

__all__ = [
    "CameraIndex",
    "ImuData",
    "RunMetadata",
    "Trajectory",
    "associate_timestamps",
    "invert_se3",
    "load_euroc_camera_index",
    "load_euroc_gt",
    "load_euroc_imu",
    "load_metadata",
    "load_tum",
    "matrix_to_pose",
    "normalize_quat_xyzw",
    "pose_to_matrix",
    "quat_xyzw_to_rotmat",
    "rotation_angle_deg",
    "rotmat_to_quat_xyzw",
    "save_metadata",
    "save_tum",
]
