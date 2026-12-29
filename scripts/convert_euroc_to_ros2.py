#!/usr/bin/env python3
"""Convert a EuRoC/ASL (`mav0/`) sequence into a timestamp-sorted ROS 2 bag.

Designed to run inside the `egovio/openvins:humble` Docker container (uses `rosbags`
and OpenCV/Pillow; requires no ROS 1 installation).

Topics emitted match OpenVINS's TUM VI & EuRoC configs:
  - /imu0           (sensor_msgs/msg/Imu)
  - /cam0/image_raw (sensor_msgs/msg/Image)
  - /cam1/image_raw (sensor_msgs/msg/Image)
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from rosbags.rosbag2 import Writer
from rosbags.typesys import Stores, get_typestore


def _load_image_gray(path: Path) -> tuple[np.ndarray, str]:
    """Load grayscale image preserving uint8 (`mono8`) or uint16 (`mono16`)."""
    try:
        import cv2

        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"Failed to read image: {path}")
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    except ImportError:
        from PIL import Image

        with Image.open(path) as pil_img:
            img = np.asarray(pil_img)
            if img.ndim == 3:
                img = img[..., 0]

    if img.dtype == np.uint8:
        return np.ascontiguousarray(img), "mono8"
    if img.dtype == np.uint16:
        return np.ascontiguousarray(img), "mono16"
    raise ValueError(f"Unsupported image dtype {img.dtype} in {path}")


def _parse_imu_csv(csv_path: Path) -> list[tuple[int, str, tuple[float, ...]]]:
    events: list[tuple[int, str, tuple[float, ...]]] = []
    with csv_path.open("r", encoding="utf-8") as fh:
        for row in csv.reader(fh):
            if not row or row[0].strip().startswith("#"):
                continue
            ts_ns = int(row[0].strip())
            vals = tuple(float(x) for x in row[1:7])
            events.append((ts_ns, "imu", vals))
    return events


def _parse_cam_csv(cam_dir: Path, tag: str) -> list[tuple[int, str, Path]]:
    csv_path = cam_dir / "data.csv"
    data_dir = cam_dir / "data"
    events: list[tuple[int, str, Path]] = []
    with csv_path.open("r", encoding="utf-8") as fh:
        for row in csv.reader(fh):
            if not row or row[0].strip().startswith("#"):
                continue
            ts_ns = int(row[0].strip())
            img_path = data_dir / row[1].strip()
            events.append((ts_ns, tag, img_path))
    return events


def convert_euroc_to_ros2(
    mav0_dir: Path,
    out_bag_dir: Path,
    imu_topic: str = "/imu0",
    cam0_topic: str = "/cam0/image_raw",
    cam1_topic: str = "/cam1/image_raw",
    max_frames: int | None = None,
) -> dict[str, int]:
    """Interleave IMU + stereo camera streams into a ROS 2 Humble bag."""
    imu_events = _parse_imu_csv(mav0_dir / "imu0" / "data.csv")
    cam0_events = _parse_cam_csv(mav0_dir / "cam0", "cam0")
    cam1_dir = mav0_dir / "cam1"
    cam1_events = _parse_cam_csv(cam1_dir, "cam1") if (cam1_dir / "data.csv").is_file() else []

    if max_frames is not None:
        cam0_events = cam0_events[:max_frames]
        cam1_events = cam1_events[:max_frames]
        if cam0_events:
            last_ts = cam0_events[-1][0]
            imu_events = [e for e in imu_events if e[0] <= last_ts]

    all_events: list[tuple[int, str, object]] = [*imu_events, *cam0_events, *cam1_events]
    all_events.sort(key=lambda item: item[0])

    typestore = get_typestore(Stores.ROS2_HUMBLE)
    Time = typestore.types["builtin_interfaces/msg/Time"]
    Header = typestore.types["std_msgs/msg/Header"]
    Vector3 = typestore.types["geometry_msgs/msg/Vector3"]
    Quaternion = typestore.types["geometry_msgs/msg/Quaternion"]
    Imu = typestore.types["sensor_msgs/msg/Imu"]
    ImageMsg = typestore.types["sensor_msgs/msg/Image"]

    zero_cov = np.zeros(9, dtype=np.float64)
    identity_q = Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)
    counts = {"imu": 0, "cam0": 0, "cam1": 0}

    with Writer(out_bag_dir, version=8) as writer:
        conn_imu = writer.add_connection(imu_topic, Imu.__msgtype__, typestore=typestore)
        conn_cam0 = writer.add_connection(cam0_topic, ImageMsg.__msgtype__, typestore=typestore)
        conn_cam1 = (
            writer.add_connection(cam1_topic, ImageMsg.__msgtype__, typestore=typestore)
            if cam1_events
            else None
        )

        for ts_ns, kind, payload in all_events:
            stamp = Time(sec=int(ts_ns // 1_000_000_000), nanosec=int(ts_ns % 1_000_000_000))
            if kind == "imu":
                wx, wy, wz, ax, ay, az = payload  # type: ignore[misc]
                msg = Imu(
                    header=Header(stamp=stamp, frame_id="imu0"),
                    orientation=identity_q,
                    orientation_covariance=zero_cov,
                    angular_velocity=Vector3(x=wx, y=wy, z=wz),
                    angular_velocity_covariance=zero_cov,
                    linear_acceleration=Vector3(x=ax, y=ay, z=az),
                    linear_acceleration_covariance=zero_cov,
                )
                writer.write(conn_imu, ts_ns, typestore.serialize_cdr(msg, Imu.__msgtype__))
                counts["imu"] += 1
            else:
                img, encoding = _load_image_gray(payload)  # type: ignore[arg-type]
                height, width = img.shape
                step = width * img.dtype.itemsize
                msg = ImageMsg(
                    header=Header(stamp=stamp, frame_id=kind),
                    height=height,
                    width=width,
                    encoding=encoding,
                    is_bigendian=0,
                    step=step,
                    data=img.view(np.uint8).reshape(-1),
                )
                conn = conn_cam0 if kind == "cam0" else conn_cam1
                assert conn is not None
                writer.write(conn, ts_ns, typestore.serialize_cdr(msg, ImageMsg.__msgtype__))
                counts[kind] += 1

    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert EuRoC/ASL mav0/ directory to ROS 2 bag.")
    parser.add_argument("--mav0", type=Path, required=True, help="Path to EuRoC `mav0/` folder.")
    parser.add_argument("--out", type=Path, required=True, help="Output ROS 2 bag directory.")
    parser.add_argument("--imu-topic", default="/imu0")
    parser.add_argument("--cam0-topic", default="/cam0/image_raw")
    parser.add_argument("--cam1-topic", default="/cam1/image_raw")
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional cap on camera frames (useful for smoke tests).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    counts = convert_euroc_to_ros2(
        mav0_dir=args.mav0,
        out_bag_dir=args.out,
        imu_topic=args.imu_topic,
        cam0_topic=args.cam0_topic,
        cam1_topic=args.cam1_topic,
        max_frames=args.max_frames,
    )
    print(
        f"Wrote ROS 2 bag -> {args.out} "
        f"(imu={counts['imu']}, cam0={counts['cam0']}, cam1={counts['cam1']})"
    )


if __name__ == "__main__":
    main()
