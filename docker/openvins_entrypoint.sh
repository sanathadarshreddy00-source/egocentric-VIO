#!/usr/bin/env bash
set -e

: "${ROS_DISTRO:=humble}"
: "${OV_WS:=/opt/ov_ws}"

# shellcheck disable=SC1090,SC1091
source "/opt/ros/${ROS_DISTRO}/setup.bash"
if [ -f "${OV_WS}/install/setup.bash" ]; then
    # shellcheck disable=SC1090,SC1091
    source "${OV_WS}/install/setup.bash"
fi

exec "$@"

