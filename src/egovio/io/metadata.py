"""Run metadata contract (`metadata.json`) shared across all VIO backends."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

VALID_BACKENDS = {"openvins", "orbslam3", "gt", "synthetic", "other"}


@dataclass
class RunMetadata:
    """Metadata emitted alongside every `trajectory.tum` file."""

    backend: str
    dataset: str
    sequence: str
    config_path: str
    world_frame: str = "world_z_up"
    tracked_frame: str = "imu"
    git_commit: str = "unknown"
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    T_cam0_imu: list[list[float]] | str | None = None
    status: str = "ok"
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.backend not in VALID_BACKENDS:
            raise ValueError(
                f"Unsupported backend {self.backend!r}; expected one of {sorted(VALID_BACKENDS)}."
            )
        if not self.dataset or not self.sequence:
            raise ValueError("Both `dataset` and `sequence` must be non-empty strings.")


def save_metadata(meta: RunMetadata, path: str | Path) -> Path:
    """Serialize RunMetadata to formatted JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(asdict(meta), fh, indent=2)
        fh.write("\n")
    return out


def load_metadata(path: str | Path) -> RunMetadata:
    """Load and validate a `metadata.json` file."""
    with Path(path).open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return RunMetadata(**raw)
