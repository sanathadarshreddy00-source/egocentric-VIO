#!/usr/bin/env bash
set -e

# shellcheck disable=SC1091
source "/opt/ros/${ROS_DISTRO}/setup.bash"
if [ -f "${OV_WS}/install/setup.bash" ]; then
    # shellcheck disable=SC1091
    source "${OV_WS}/install/setup.bash"
fi

exec "$@"

