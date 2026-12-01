"""Configuration loading and path management.

All experiment knobs live in ``configs/experiment_config.json``. This module
loads that file, applies documented defaults, validates the result and exposes
resolved absolute paths so that every other module operates on a single,
consistent configuration object.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

# Repository root is the parent of the ``src`` package directory.
REPO_ROOT: Path = Path(__file__).resolve().parent.parent
CONFIG_PATH: Path = REPO_ROOT / "configs" / "experiment_config.json"
DATA_DIR: Path = REPO_ROOT / "data"
RESULTS_DIR: Path = REPO_ROOT / "results"


@dataclass
class DataConfig:
    """Dataset loading and splitting configuration."""

    dataset: str = "fashion_mnist"  # or "digits"
    val_fraction: float = 0.1
    test_fraction: float = 0.1
    max_train_size: Optional[int] = None
    download_dir: str = "data/fashion_mnist_raw"
    # Fallback is used only when the primary dataset cannot be obtained.
    allow_fallback: bool = True


@dataclass
class ModelConfig:
    """Model hyper-parameters shared by the neural and classical models."""

    seeds: List[int] = field(default_factory=lambda: [0, 1, 2])
    epochs: int = 15
    batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 4
    lr_factor: float = 0.5
    lr_patience: int = 2
    hidden_dims: List[int] = field(default_factory=lambda: [256, 128])
    rf_n_estimators: int = 200
    rf_max_depth: Optional[int] = None
    lr_max_iter: int = 200


@dataclass
class CalibrationConfig:
    """Calibration fitting/evaluation configuration."""

    n_bins: int = 15
    strategy: str = "equal_width"  # equal_width or quantile
    methods: List[str] = field(
        default_factory=lambda: ["uncalibrated", "temperature", "isotonic"]
    )


@dataclass
class ShiftConfig:
    """Distribution-shift corruption configuration."""

    severities: List[int] = field(default_factory=lambda: [1, 2, 3, 4, 5])
    corruption_types: List[str] = field(
        default_factory=lambda: [
            "gaussian_noise",
            "brightness",
            "contrast",
            "gaussian_blur",
            "pixel_dropout",
        ]
    )
    # Corruption reserved for the OOD protocol (kept disjoint from shift sweep
    # reporting to avoid conflating the two evaluations).
    ood_corruption: str = "gaussian_blur"
    ood_severity: int = 5


@dataclass
class ExperimentConfig:
    """Top-level configuration container."""

    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    shift: ShiftConfig = field(default_factory=ShiftConfig)
    random_seed: int = 1234
    device: str = "auto"  # auto|cpu|cuda

    # ---- loading / validation -------------------------------------------------
    @classmethod
    def from_json(cls, path: Path = CONFIG_PATH) -> "ExperimentConfig":
        """Load configuration from JSON, applying defaults for missing keys."""
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")
        with path.open("r", encoding="utf-8") as fh:
            raw: Dict[str, Any] = json.load(fh)
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "ExperimentConfig":
        """Build a config from a nested dictionary, ignoring unknown keys."""
        return cls(
            data=DataConfig(**raw.get("data", {})),
            model=ModelConfig(**raw.get("model", {})),
            calibration=CalibrationConfig(**raw.get("calibration", {})),
            shift=ShiftConfig(**raw.get("shift", {})),
            random_seed=int(raw.get("random_seed", 1234)),
            device=str(raw.get("device", "auto")),
        )

    def validate(self) -> None:
        """Validate configuration ranges; raise ``ValueError`` on problems."""
        d = self.data
        if d.dataset not in {"fashion_mnist", "digits"}:
            raise ValueError(f"Unknown dataset: {d.dataset}")
        if not (0.0 < d.val_fraction < 1.0 and 0.0 < d.test_fraction < 1.0):
            raise ValueError("val/test fractions must be in (0, 1)")
        if d.val_fraction + d.test_fraction >= 1.0:
            raise ValueError("val_fraction + test_fraction must be < 1.0")
        if d.max_train_size is not None and d.max_train_size <= 0:
            raise ValueError("max_train_size must be positive or null")
        m = self.model
        if not m.seeds:
            raise ValueError("At least one seed is required")
        if m.epochs <= 0:
            raise ValueError("epochs must be positive")
        c = self.calibration
        if c.n_bins <= 0:
            raise ValueError("n_bins must be positive")
        if c.strategy not in {"equal_width", "quantile"}:
            raise ValueError("calibration strategy must be equal_width|quantile")
        s = self.shift
        if not s.severities:
            raise ValueError("At least one severity level is required")

    def to_dict(self) -> Dict[str, Any]:
        """Return a plain-dict view (useful for provenance logging)."""
        return asdict(self)

    # ---- resolved paths -------------------------------------------------------
    @property
    def data_dir(self) -> Path:
        return (REPO_ROOT / self.data.download_dir).resolve()

    @property
    def results_dir(self) -> Path:
        return RESULTS_DIR.resolve()


def load_config(path: Path = CONFIG_PATH) -> ExperimentConfig:
    """Convenience loader that validates before returning."""
    cfg = ExperimentConfig.from_json(path)
    cfg.validate()
    return cfg