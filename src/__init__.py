"""Reliable ML under Distribution Shift.

A research-grade benchmark for studying prediction reliability under
distribution shift, calibration, uncertainty estimation and OOD detection.

The package is intentionally modular so each research component
(data, models, calibration, shift, OOD, evaluation, visualization)
can be inspected and tested independently.
"""

from __future__ import annotations

__all__ = [
    "config",
    "data_pipeline",
    "models",
    "calibration",
    "distribution_shift",
    "ood_detection",
    "evaluate",
    "visualization",
]

__version__ = "1.0.0"