# AGENTS.md — Egocentric VIO-to-3D Reconstruction

Project-specific instructions for agents working in this repository. These specialize the global rules for this repo.

## Project Goal
Build a reproducible, well-evaluated pipeline for head-mounted Visual-Inertial Odometry (VIO) coupled with metric 3D reconstruction (TSDF/mesh), built and verified on **TUM VI** first and then validated on **Monado SLAM (MSD)**.

See [DECISIONS.md](DECISIONS.md) for settled architecture decisions (do not re-litigate without asking) and [egocentric_vio_to_3d_portfolio_blueprint.md](egocentric_vio_to_3d_portfolio_blueprint.md) for the 5-level challenge ladder.

## Ownership & Workflow
- **Implementation:** The agent implements, tests, and debugs all pipeline modules in this repo (VIO Docker setup, evaluation, stereo depth, TSDF fusion, diagnostics). State every non-trivial design choice with its reason.
- **Step order:** The user drives the order of steps. Wait for confirmation before starting the next major phase.
- **Honest reporting:** Report real numbers only. Always show **$SE(3)$ ATE** (no scale forgiveness) alongside **$Sim(3)$ ATE** to expose scale drift explicitly. Flag failure cases, tracking loss, and missing ground truth plainly.

## Execution Environment
- **Docker (on WSL2):** Runs all C++ / ROS 2 VIO backends (`docker/openvins.Dockerfile`, `docker/orbslam3.Dockerfile`) and reproducible batch steps.
- **WSL2 (Linux host):** Runs interactive GUI/visualizations (Open3D viewer, plots, RViz2), debugging, and stores datasets on the Linux ext4 filesystem (e.g., `~/datasets`) — never stream large datasets across `/mnt/...`.
- **NVIDIA GPU:** Available for optional learned stereo baselines and GPU-accelerated tooling.

## Repository Layout
```text
.
├── AGENTS.md                  # Repo instructions for agents
├── DECISIONS.md               # Architecture Decision Records (ADRs)
├── README.md                  # Honest project overview, usage, and verified results
├── pyproject.toml             # Python package (`egovio`) & pytest config
├── docker/                    # Isolated Dockerfiles (OpenVINS, ORB-SLAM3) + compose
├── configs/                   # Calibration & VIO configs per dataset (tum_vi, monado_slam)
├── src/egovio/                # Reusable Python modules (io, eval, stereo, tsdf)
├── scripts/                   # Thin CLI entrypoints & Docker launcher scripts
├── tests/                     # Unit tests & synthetic pipeline tests (pytest)
└── results/                   # Trajectories, plots, and mesh renders (large binaries gitignored)
```

## Shared Interface Contract (Critical)
Every VIO backend (OpenVINS, ORB-SLAM3, or future backends) must emit the same run artifacts so downstream evaluation, stereo depth, and TSDF fusion are backend-agnostic:

1. **Trajectory file (`trajectory.tum`):** Standard TUM format, whitespace-separated:
   `timestamp_sec tx ty tz qx qy qz qw`
   - Represents $T_{W \leftarrow B}$ (pose of the specified tracked frame `B` expressed in world frame `W`), with unit quaternion $(q_x, q_y, q_z, q_w)$.
   - Timestamps in seconds (float64) matching the dataset clock.
2. **Run metadata (`metadata.json`):** Written alongside `trajectory.tum` with:
   - `backend` (`openvins` | `orbslam3`), `dataset`, `sequence`, `config_path`, `git_commit`, `timestamp_utc`
   - `world_frame` (e.g., `world_z_up`), `tracked_frame` (e.g., `imu` | `cam0_optical`)
   - `T_cam0_imu` (explicit 4x4 or reference to calibration YAML)
   - `status` / tracking diagnostics (e.g., frame count, tracking loss intervals if available)

## Coordinate Frame Conventions
Never mix frames silently. Always name transforms explicitly as `T_target_source` (mapping points from `source` into `target`: $p_{\text{target}} = T_{\text{target},\text{source}} \, p_{\text{source}}$):
- **`cam_optical`:** $+X$ right, $+Y$ down, $+Z$ forward (OpenCV / ROS optical standard).
- **`imu`:** Sensor body frame as defined in the dataset's Kalibr `camchain-imucam.yaml`.
- **`world`:** Gravity-aligned $Z$-up world frame.

## Hygiene Rules
- Never commit raw datasets, ROS bags (`.bag`, `.db3`, `.mcap`), or large raw meshes/point clouds (`.ply`, `.pcd`, `.obj`).
- Keep `src/egovio/` clean and testable without requiring ROS 2 or real datasets on disk (use synthetic fixtures in `tests/`).
- Run `pytest` after modifying Python modules and record any new architectural choices in `DECISIONS.md`.

## Commit Convention (Conventional Commits)
All commits must follow `type(optional-scope): short imperative summary`:
- Allowed types: `feat`, `fix`, `docs`, `test`, `refactor`, `build`, `ci`, `perf`, `chore`, `style`.
- Scopes match repo areas when helpful (e.g., `docker`, `io`, `eval`, `stereo`, `tsdf`, `openvins`, `orbslam3`, `ci`).
- Keep the subject line under 72 characters, lowercase after the colon, no trailing period.
- Enforced on new commits/PRs in `.github/workflows/ci.yml`.
