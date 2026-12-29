#!/usr/bin/env python3
"""ROS 2 node that records OpenVINS poses into our shared `trajectory.tum` + `metadata.json` contract.

Runs inside `egovio/openvins:humble` alongside `ov_msckf/run_subscribe_msckf`.
"""

from __future__ import annotations

import argparse
import json
import signal
from datetime import datetime, timezone
from pathlib import Path

import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from rclpy.node import Node


class TumTrajectoryRecorder(Node):
    """Subscribe to `/ov_msckf/poseimu` and buffer TUM poses for clean export."""

    def __init__(self, topic: str) -> None:
        super().__init__("egovio_tum_recorder")
        self.poses: list[tuple[float, float, float, float, float, float, float, float]] = []
        self.create_subscription(PoseWithCovarianceStamped, topic, self._callback, 50)
        self.get_logger().info(f"Recording TUM trajectory from topic: {topic}")

    def _callback(self, msg: PoseWithCovarianceStamped) -> None:
        stamp = msg.header.stamp
        t_sec = float(stamp.sec) + float(stamp.nanosec) * 1e-9
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.poses.append((t_sec, p.x, p.y, p.z, q.x, q.y, q.z, q.w))


def _read_openvins_commit() -> str:
    commit_file = Path("/opt/openvins_commit.txt")
    if commit_file.is_file():
        return commit_file.read_text(encoding="utf-8").strip()
    return "unknown"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record OpenVINS poses to TUM + metadata.json.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for run artifacts.")
    parser.add_argument("--topic", default="/ov_msckf/poseimu", help="PoseWithCovarianceStamped topic.")
    parser.add_argument("--dataset", default="tum_vi", help="Dataset name for metadata.json.")
    parser.add_argument("--sequence", default="unknown", help="Sequence name for metadata.json.")
    parser.add_argument("--config-path", default="tum_vi", help="Config name or path used.")
    parser.add_argument("--git-commit", default="unknown", help="Host repo git commit SHA.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rclpy.init()
    node = TumTrajectoryRecorder(args.topic)

    def _handle_signal(_signum: int, _frame: object) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        out_dir: Path = args.out_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        tum_path = out_dir / "trajectory.tum"
        with tum_path.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write("# timestamp tx ty tz qx qy qz qw (world=world_z_up, tracked=imu)\n")
            for row in node.poses:
                fh.write(
                    f"{row[0]:.9f} {row[1]:.9f} {row[2]:.9f} {row[3]:.9f} "
                    f"{row[4]:.9f} {row[5]:.9f} {row[6]:.9f} {row[7]:.9f}\n"
                )

        duration = (node.poses[-1][0] - node.poses[0][0]) if len(node.poses) >= 2 else 0.0
        meta = {
            "backend": "openvins",
            "dataset": args.dataset,
            "sequence": args.sequence,
            "config_path": args.config_path,
            "world_frame": "world_z_up",
            "tracked_frame": "imu",
            "git_commit": args.git_commit,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "T_cam0_imu": None,
            "status": "ok" if len(node.poses) > 0 else "no_poses_recorded",
            "diagnostics": {
                "pose_count": len(node.poses),
                "duration_sec": round(duration, 3),
                "pose_topic": args.topic,
                "openvins_commit": _read_openvins_commit(),
            },
        }
        meta_path = out_dir / "metadata.json"
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        node.get_logger().info(
            f"Saved {len(node.poses)} poses -> {tum_path} and metadata -> {meta_path}"
        )
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
