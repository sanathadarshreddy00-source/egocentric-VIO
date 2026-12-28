# Egocentric VIO-to-3D Reconstruction

Reproducible pipeline for stereo-inertial Visual-Inertial Odometry (VIO) coupled with metric 3D TSDF reconstruction, built around a 5-level failure ladder from sensor calibration sanity to rapid head motion, illumination jumps, and loop-closure mesh artifacts.

## Status
**In progress — Repository & architecture setup.** No real dataset results have been run yet.

## Planned Architecture
- **VIO Backends (Docker on WSL2):**
  1. **OpenVINS** (ROS 2 Humble, MSCKF) — Levels 1–3 (calibration sanity, metric scale, rapid motion & illumination diagnostics).
  2. **ORB-SLAM3** (standalone C++, loop closure) — Level 4 (loop-closure drift and monolithic TSDF double-wall study).
- **Shared Contract:** Both backends emit standardized `trajectory.tum` + `metadata.json` files with explicit coordinate-frame metadata (`T_target_source`).
- **Downstream Pipeline (`src/egovio/`):**
  - Trajectory evaluation: strict $SE(3)$ vs. $Sim(3)$ alignment, ATE/RPE, and diagnostics against angular velocity $\|\boldsymbol{\omega}\|$ and exposure changes.
  - Stereo depth: Kannala-Brandt equidistant fisheye rectification + `StereoSGBM` baseline (with an optional GPU learned-stereo hook).
  - 3D reconstruction: Open3D `ScalableTSDFVolume` integration, Marching Cubes mesh export, and VIO-pose vs. GT-pose mesh comparison.
- **Datasets:** Build and verify on **TUM VI** (`room1_512_16`, `outdoors1_512_16`, `corridor1_512_16`), then validate on **Monado SLAM (MSD)** for true head-mounted rapid motion and blur.

## Key Documents
- [egocentric_vio_to_3d_portfolio_blueprint.md](egocentric_vio_to_3d_portfolio_blueprint.md) — 5-level challenge ladder and sprint plan.
- [DECISIONS.md](DECISIONS.md) — Architecture Decision Records (ADRs).
- [AGENTS.md](AGENTS.md) — Repository conventions and interface contracts.
