# OpenVINS (ROS 2 Humble / Ubuntu 22.04)
# Reproducible VIO container for Levels 1-3 (ADR-001, ADR-002).
FROM osrf/ros:humble-desktop

ENV ROS_DISTRO=humble
ENV DEBIAN_FRONTEND=noninteractive
ENV OV_WS=/opt/ov_ws

# Build sequentially (1 C++ job by default) to keep peak RAM low on laptops.
ARG BUILD_JOBS=1
ARG OPENVINS_REF=master

SHELL ["/bin/bash", "-c"]

# Core build tools, Eigen, Boost, Ceres, ROS 2 tooling, and rosbag2 MCAP support
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    ca-certificates \
    python3-pip \
    python3-colcon-common-extensions \
    python3-rosdep \
    libeigen3-dev \
    libboost-all-dev \
    libceres-dev \
    libgoogle-glog-dev \
    libgflags-dev \
    libsuitesparse-dev \
    ros-humble-cv-bridge \
    ros-humble-rosbag2-storage-mcap \
    && rm -rf /var/lib/apt/lists/*

# Python helpers for EuRoC/ASL -> ROS 2 bag conversion and trajectory metadata export
RUN pip3 install --no-cache-dir \
    rosbags \
    pyyaml \
    numpy

# Clone OpenVINS and record exact commit for run metadata reproducibility
RUN mkdir -p "${OV_WS}/src" \
    && git clone --depth 1 --branch "${OPENVINS_REF}" https://github.com/rpng/open_vins.git "${OV_WS}/src/open_vins" \
    && git -C "${OV_WS}/src/open_vins" rev-parse HEAD > /opt/openvins_commit.txt

# Build OpenVINS sequentially in Release mode to avoid RAM spikes on laptops
WORKDIR ${OV_WS}
RUN source "/opt/ros/${ROS_DISTRO}/setup.bash" \
    && MAKEFLAGS="-j${BUILD_JOBS}" colcon build \
        --executor sequential \
        --event-handlers console_direct+ \
        --cmake-args -DCMAKE_BUILD_TYPE=Release

COPY docker/openvins_entrypoint.sh /usr/local/bin/openvins_entrypoint.sh
RUN sed -i 's/\r$//' /usr/local/bin/openvins_entrypoint.sh \
    && chmod +x /usr/local/bin/openvins_entrypoint.sh

WORKDIR /workspace
ENTRYPOINT ["/usr/local/bin/openvins_entrypoint.sh"]
CMD ["/bin/bash"]
