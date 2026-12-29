#!/usr/bin/env bash
# Reproducible OpenVINS runner (intended to execute inside `egovio/openvins:humble`).
#
# Usage:
#   ./scripts/run_openvins.sh <ros2_bag_dir> <out_dir> [config_name_or_yaml] [dataset] [sequence] [rate]
#
# Example (inside container):
#   ./scripts/run_openvins.sh /datasets/tum_vi/room1_ros2 /workspace/results/trajectories/openvins_room1 tum_vi tum_vi room1_512_16 1.0
set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "Usage: $0 <ros2_bag_dir> <out_dir> [config_name_or_yaml] [dataset] [sequence] [rate]" >&2
    exit 1
fi

BAG_DIR="$1"
OUT_DIR="$2"
CONFIG_ARG="${3:-tum_vi}"
DATASET="${4:-tum_vi}"
SEQUENCE="${5:-unknown}"
PLAY_RATE="${6:-1.0}"

mkdir -p "${OUT_DIR}"

LAUNCH_ARGS=("rviz_enable:=false")
if [ -f "${CONFIG_ARG}" ]; then
    LAUNCH_ARGS+=("config_path:=${CONFIG_ARG}")
else
    LAUNCH_ARGS+=("config:=${CONFIG_ARG}")
fi

echo "[run_openvins] Starting OpenVINS (${LAUNCH_ARGS[*]})..."
ros2 launch ov_msckf subscribe.launch.py "${LAUNCH_ARGS[@]}" > "${OUT_DIR}/openvins.log" 2>&1 &
OV_PID=$!

echo "[run_openvins] Starting TUM trajectory recorder -> ${OUT_DIR}"
python3 /workspace/scripts/record_tum_trajectory.py \
    --out-dir "${OUT_DIR}" \
    --dataset "${DATASET}" \
    --sequence "${SEQUENCE}" \
    --config-path "${CONFIG_ARG}" \
    > "${OUT_DIR}/recorder.log" 2>&1 &
REC_PID=$!

cleanup() {
    echo "[run_openvins] Stopping recorder and OpenVINS..."
    kill -INT "${REC_PID}" 2>/dev/null || true
    wait "${REC_PID}" 2>/dev/null || true
    kill -INT "${OV_PID}" 2>/dev/null || true
    wait "${OV_PID}" 2>/dev/null || true
}
trap cleanup EXIT

# Allow nodes to initialize subscriptions before playback starts.
sleep 3

echo "[run_openvins] Playing ROS 2 bag: ${BAG_DIR} (rate=${PLAY_RATE})"
ros2 bag play "${BAG_DIR}" --rate "${PLAY_RATE}"

# Give OpenVINS a brief window to flush final frames before teardown.
sleep 2
echo "[run_openvins] Playback finished."
