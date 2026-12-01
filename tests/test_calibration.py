"""Tests for calibration methods."""

from __future__ import annotations

import numpy as np

from src.calibration import (
    calibrate,
    build_calibrator,
    TemperatureScaler,
    IsotonicCalibrator,
    UncalibratedCalibrator,
)
from src.evaluate import calibration_errors


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def test_temperature_reduces_overconfidence():
    rng = np.random.default_rng(0)
    n, c = 2000, 5
    y_val = rng.integers(0, c, n)
    y_test = rng.integers(0, c, n)
    # Overconfident logits: large magnitude on a (sometimes wrong) class.
    logits_val = rng.normal(0, 5.0, (n, c))
    logits_test = rng.normal(0, 5.0, (n, c))
    probs_val = _softmax(logits_val)
    probs_test = _softmax(logits_test)

    base = calibration_errors(probs_test, y_test, n_bins=10)["ece"]
    cal_probs, scaler = calibrate(
        "temperature", probs_val, y_val, probs_test,
        logits_val=logits_val, logits_test=logits_test,
    )
    new = calibration_errors(cal_probs, y_test, n_bins=10)["ece"]
    assert isinstance(scaler, TemperatureScaler)
    assert scaler.temperature != 1.0
    assert new < base  # temperature scaling should help on overconfident logits


def test_isotonic_outputs_normalized():
    rng = np.random.default_rng(1)
    n, c = 500, 4
    probs = rng.dirichlet(np.ones(c), n)
    y = rng.integers(0, c, n)
    cal = build_calibrator("isotonic")
    assert isinstance(cal, IsotonicCalibrator)
    cal.fit(probs, y)
    out = cal.transform(probs)
    assert out.shape == probs.shape
    assert np.allclose(out.sum(axis=1), 1.0, atol=1e-6)
    assert np.all(out >= 0.0)


def test_uncalibrated_is_identity():
    rng = np.random.default_rng(2)
    probs = rng.dirichlet(np.ones(3), 100)
    y = rng.integers(0, 3, 100)
    cal = UncalibratedCalibrator()
    out = cal.transform(probs)
    assert np.array_equal(out, probs)


def test_temperature_requires_logits():
    rng = np.random.default_rng(3)
    probs = rng.dirichlet(np.ones(3), 50)
    y = rng.integers(0, 3, 50)
    try:
        calibrate("temperature", probs, y, probs)
    except ValueError:
        return
    raise AssertionError("Expected ValueError when logits are missing")


def test_calibration_uses_validation_only():
    # Transform must not depend on any test labels: output is deterministic
    # given the same fitted calibrator and test probabilities.
    rng = np.random.default_rng(4)
    n, c = 300, 4
    probs_val = rng.dirichlet(np.ones(c), n)
    y_val = rng.integers(0, c, n)
    probs_test = rng.dirichlet(np.ones(c), n)
    a, _ = calibrate("isotonic", probs_val, y_val, probs_test)
    b, _ = calibrate("isotonic", probs_val, y_val, probs_test)
    assert np.allclose(a, b)