# Architecture Decision Records (DECISIONS.md)

Short log of settled design decisions for this project and *why* they were made. Update this file whenever a major architectural choice is made or revised.

---

## ADR-001: Docker (on WSL2) for VIO Runtime + WSL2 for GUI, Visualization & Debugging
- **Date:** 2026-12-28
- **Status:** Accepted
- **Decision:** Run C++ / ROS 2 VIO stacks inside isolated Docker containers on WSL2. Use WSL2 directly for interactive GUI/visualizations, debugging, and storing datasets on Linux ext4.
- **Reason:** OpenVINS (ROS 2 Humble / Ubuntu 22.04) and ORB-SLAM3 (strict OpenCV/Eigen/Pangolin versions) have conflicting C++ dependencies. Docker keeps both reproducible for the portfolio, while WSL2 gives frictionless visualization/debugging and fast disk I/O (avoiding slow `/mnt/...` Windows-to-WSL2 reads).

## ADR-002: OpenVINS First, Then ORB-SLAM3, Behind a Shared Trajectory Contract
- **Date:** 2026-12-28
- **Status:** Accepted
- **Decision:** Implement and verify the pipeline with **OpenVINS** (MSCKF, ROS 2) first for Levels 1–3, then add **ORB-SLAM3** (keyframe BA + loop closure) in a separate Dockerfile for Level 4 and comparison. Both backends write a standardized `trajectory.tum` + `metadata.json`.
- **Reason:** OpenVINS provides clean ROS 2 integration and explicit online extrinsic/time-offset estimation (Levels 1–3), while ORB-SLAM3 provides loop closure needed to trigger and study the Level 4 monolithic TSDF double-wall artifact. A shared output contract keeps stereo depth, TSDF fusion, and evaluation completely backend-agnostic.

## ADR-003: Build on TUM VI First, Validate on Monado SLAM Second
- **Date:** 2026-12-28
- **Status:** Accepted
- **Decision:** Develop and verify the end-to-end pipeline on **TUM VI** (`dataset-room1_512_16` for full-GT baseline & GT-vs-VIO TSDF, then `outdoors1_512_16` / `corridor1_512_16` for indoor–outdoor and loop drift). Download and run **Monado SLAM (MSD)** afterwards as an unseen validation benchmark for true head-mounted rapid rotations and motion blur.
- **Reason:** Isolates pipeline bring-up bugs on a well-understood calibrated rig with full indoor MoCap GT, then tests true generalization on an unseen head-mounted rig without overfitting configs or assumptions.

## ADR-004: EuRoC/ASL as the Canonical Dataset Input Format
- **Date:** 2026-12-28
- **Status:** Accepted
- **Decision:** Use **EuRoC/ASL** directory format (`.tar` / `mav0/` layout) as the canonical on-disk dataset format rather than ROS 1 `.bag` files. Convert EuRoC → ROS 2 bag inside Docker when feeding OpenVINS.
- **Reason:** Both TUM VI and Monado SLAM ship in EuRoC/ASL format. ORB-SLAM3 reads EuRoC directly, and downstream Python stereo/TSDF/eval code can read images, IMU CSVs, and GT CSVs directly without ROS dependencies.

## ADR-005: Tailored Pose-to-Reconstruction Evaluation (No Thesis Methodology Port)
- **Date:** 2026-12-28
- **Status:** Accepted
- **Decision:** Evaluate how pose quality degrades 3D reconstruction using metrics directly suited to stereo-VIO + TSDF: comparing VIO-pose TSDF meshes against GT-pose TSDF meshes (surface-to-surface distance) alongside visual side-by-side failure diagnostics (smearing, double walls), plus GT-free checks (loop-closure error, floor/gravity tilt, track-length drops vs. $\|\boldsymbol{\omega}\|$) where continuous GT is unavailable.
- **Reason:** Keeps the evaluation focused, transparent, and directly tied to the 5-level VIO-to-3D failure ladder.

## ADR-006: Full Pipeline Implementation Owned by Agent with Synthetic Verification
- **Date:** 2026-12-28
- **Status:** Accepted
- **Decision:** The agent implements and unit-tests all Python pipeline modules (`src/egovio/`: I/O, $SE(3)$/$Sim(3)$ alignment & ATE/RPE, Kannala-Brandt stereo rectification/depth, Open3D `ScalableTSDFVolume` fusion) and verifies them on synthetic fixtures before running on real datasets.
- **Reason:** Ensures every module is clean, reproducible, and verified for coordinate-frame and numerical correctness before multi-GB datasets are downloaded.

## ADR-007: Use Open3D `t.geometry.VoxelBlockGrid` Instead of Legacy `ScalableTSDFVolume`
- **Date:** 2026-12-29
- **Status:** Accepted
- **Decision:** Implement `TSDFFuser` on Open3D's modern sparse-hashed `o3d.t.geometry.VoxelBlockGrid` (CPU default, optional `CUDA:0`) rather than legacy `o3d.pipelines.integration.ScalableTSDFVolume`.
- **Reason:** In Open3D `0.20.0` on Python 3.12 / Ubuntu 26.04, legacy `ScalableTSDFVolume` silently produced 0 vertices on verified valid RGB-D frames, whereas `VoxelBlockGrid` reconstructs exact metric geometry, exposes `weight_threshold`, and supports GPU acceleration on the local RTX 3060.
