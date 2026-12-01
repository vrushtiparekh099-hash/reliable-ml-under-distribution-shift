"""Probability calibration methods.

All calibrators are fitted on the **validation** split only and then applied to
the test (or shifted) features. Test labels are never used to fit calibration
parameters.

Implemented methods
-------------------
* ``uncalibrated`` : identity (raw model probabilities).
* ``temperature``  : single-parameter temperature scaling on logits
  (requires a model with a logit space; minimises validation NLL).
* ``isotonic``     : multiclass one-vs-rest isotonic regression on
  probabilities, followed by renormalisation.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression

LOGGER = logging.getLogger(__name__)


def _softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax with optional temperature."""
    z = logits / max(temperature, 1e-6)
    z = z - z.max(axis=1, keepdims=True)
    exp = np.exp(z)
    return exp / exp.sum(axis=1, keepdims=True)


class BaseCalibrator:
    """Interface for calibration methods."""

    name: str = "base"
    requires_logits: bool = False

    def fit(self, probs_val: np.ndarray, y_val: np.ndarray,
            logits_val: Optional[np.ndarray] = None) -> "BaseCalibrator":
        raise NotImplementedError

    def transform(self, probs: np.ndarray,
                  logits: Optional[np.ndarray] = None) -> np.ndarray:
        raise NotImplementedError


class UncalibratedCalibrator(BaseCalibrator):
    """Identity calibrator (no change to probabilities)."""

    name = "uncalibrated"

    def fit(self, probs_val: np.ndarray, y_val: np.ndarray,
            logits_val: Optional[np.ndarray] = None) -> "UncalibratedCalibrator":
        return self

    def transform(self, probs: np.ndarray,
                  logits: Optional[np.ndarray] = None) -> np.ndarray:
        return probs


class TemperatureScaler(BaseCalibrator):
    """Single-parameter temperature scaling fitted by validation NLL."""

    name = "temperature"
    requires_logits = True

    def __init__(self) -> None:
        self.temperature: float = 1.0

    def fit(self, probs_val: np.ndarray, y_val: np.ndarray,
            logits_val: Optional[np.ndarray] = None) -> "TemperatureScaler":
        if logits_val is None:
            raise ValueError("Temperature scaling requires validation logits.")
        logits = np.asarray(logits_val, dtype=np.float64)

        def nll(log_t: float) -> float:
            t = float(np.exp(log_t))
            p = _softmax(logits, t)
            p_true = np.clip(p[np.arange(len(y_val)), y_val], 1e-12, 1.0)
            return float(-np.mean(np.log(p_true)))

        res = minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
        self.temperature = float(np.exp(res.x))
        LOGGER.info("Fitted temperature T=%.4f (val NLL=%.4f)", self.temperature, res.fun)
        return self

    def transform(self, probs: np.ndarray,
                  logits: Optional[np.ndarray] = None) -> np.ndarray:
        if logits is None:
            raise ValueError("Temperature scaling requires logits at transform time.")
        return _softmax(np.asarray(logits, dtype=np.float64), self.temperature)


class IsotonicCalibrator(BaseCalibrator):
    """Multiclass one-vs-rest isotonic regression on probabilities."""

    name = "isotonic"

    def __init__(self) -> None:
        self._models: list[IsotonicRegression] = []

    def fit(self, probs_val: np.ndarray, y_val: np.ndarray,
            logits_val: Optional[np.ndarray] = None) -> "IsotonicCalibrator":
        probs = np.asarray(probs_val, dtype=np.float64)
        n_classes = probs.shape[1]
        self._models = []
        for k in range(n_classes):
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            iso.fit(probs[:, k], (y_val == k).astype(np.float64))
            self._models.append(iso)
        return self

    def transform(self, probs: np.ndarray,
                  logits: Optional[np.ndarray] = None) -> np.ndarray:
        probs = np.asarray(probs, dtype=np.float64)
        cal = np.zeros_like(probs)
        for k, iso in enumerate(self._models):
            cal[:, k] = iso.predict(probs[:, k])
        cal = np.clip(cal, 1e-12, None)
        return cal / cal.sum(axis=1, keepdims=True)


def build_calibrator(name: str) -> BaseCalibrator:
    """Factory returning a calibrator instance by name."""
    registry = {
        "uncalibrated": UncalibratedCalibrator,
        "temperature": TemperatureScaler,
        "isotonic": IsotonicCalibrator,
    }
    if name not in registry:
        raise ValueError(f"Unknown calibration method: {name}")
    return registry[name]()


def calibrate(
    method: str,
    probs_val: np.ndarray,
    y_val: np.ndarray,
    probs_test: np.ndarray,
    logits_val: Optional[np.ndarray] = None,
    logits_test: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, BaseCalibrator]:
    """Fit ``method`` on validation data and apply it to test probabilities.

    Returns the calibrated test probabilities and the fitted calibrator.
    """
    calibrator = build_calibrator(method)
    if calibrator.requires_logits and logits_val is None:
        # Model has no logit space: temperature scaling is not applicable.
        raise ValueError(f"{method} requires logits but none were provided.")
    calibrator.fit(probs_val, y_val, logits_val)
    calibrated = calibrator.transform(probs_test, logits_test)
    return calibrated, calibrator