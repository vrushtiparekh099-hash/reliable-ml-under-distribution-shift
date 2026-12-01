"""Shared pytest fixtures and path setup."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import ExperimentConfig  # noqa: E402


@pytest.fixture
def tiny_cfg() -> ExperimentConfig:
    """A fast digits-based configuration for tests."""
    cfg = ExperimentConfig.from_dict(
        {
            "random_seed": 7,
            "device": "cpu",
            "data": {
                "dataset": "digits",
                "val_fraction": 0.2,
                "test_fraction": 0.2,
                "max_train_size": 400,
                "allow_fallback": True,
            },
            "model": {
                "seeds": [0],
                "epochs": 2,
                "batch_size": 64,
                "patience": 2,
                "hidden_dims": [32],
                "rf_n_estimators": 20,
                "lr_max_iter": 200,
            },
            "calibration": {"n_bins": 8, "strategy": "equal_width",
                            "methods": ["uncalibrated", "temperature", "isotonic"]},
            "shift": {"severities": [1, 2], "corruption_types": ["gaussian_noise"],
                      "ood_corruption": "gaussian_blur", "ood_severity": 3},
        }
    )
    cfg.validate()
    return cfg