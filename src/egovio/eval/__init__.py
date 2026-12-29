"""Trajectory evaluation: SE(3)/Sim(3) alignment, ATE/RPE, and failure diagnostics."""

from egovio.eval.alignment import AlignmentResult, umeyama_alignment
from egovio.eval.diagnostics import (
    ExposureJump,
    GyroCorrelationReport,
    SpikeInterval,
    correlate_rpe_with_gyro,
    detect_exposure_jumps,
)
from egovio.eval.metrics import (
    ATEReport,
    ErrorStats,
    LoopClosureReport,
    RPEReport,
    compute_ate,
    compute_loop_closure_error,
    compute_rpe,
)

__all__ = [
    "ATEReport",
    "AlignmentResult",
    "ErrorStats",
    "ExposureJump",
    "GyroCorrelationReport",
    "LoopClosureReport",
    "RPEReport",
    "SpikeInterval",
    "compute_ate",
    "compute_loop_closure_error",
    "compute_rpe",
    "correlate_rpe_with_gyro",
    "detect_exposure_jumps",
    "umeyama_alignment",
]
