"""Controlled, reproducible image corruptions for distribution-shift study.

Each corruption takes an image batch shaped ``(N, 1, H, W)`` with values in
``[0, 1]`` and an integer ``severity`` in ``1..5``, and returns a corrupted copy
with the same shape and range. Corruptions are deterministic given a seed so
that shifted test sets are exactly reproducible.

No shifted data is ever used to fit models or calibration parameters.
"""

from __future__ import annotations

import logging
from typing import Callable, Dict

import numpy as np
from scipy.ndimage import gaussian_filter

LOGGER = logging.getLogger(__name__)


def _as_float(images: np.ndarray) -> np.ndarray:
    return np.asarray(images, dtype=np.float32)


def _clip(images: np.ndarray) -> np.ndarray:
    return np.clip(images, 0.0, 1.0).astype(np.float32)


def gaussian_noise(images: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    """Additive Gaussian noise; ``sigma`` grows with severity."""
    sigma = 0.05 * severity
    noise = rng.normal(0.0, sigma, size=images.shape).astype(np.float32)
    return _clip(images + noise)


def brightness(images: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    """Additive brightness shift (positive delta grows with severity)."""
    delta = 0.05 * severity
    return _clip(images + delta)


def contrast(images: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    """Linear contrast scaling about the global mean."""
    factor = 1.0 - 0.12 * severity
    mean = float(images.mean())
    return _clip((images - mean) * factor + mean)


def gaussian_blur(images: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    """Gaussian blur; ``sigma`` grows with severity."""
    sigma = 0.5 * severity
    out = np.empty_like(images)
    flat = images.reshape(-1, images.shape[-2], images.shape[-1])
    out_flat = out.reshape(-1, images.shape[-2], images.shape[-1])
    for i in range(flat.shape[0]):
        out_flat[i] = gaussian_filter(flat[i], sigma=sigma)
    return _clip(out)


def pixel_dropout(images: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    """Randomly zero a fraction of pixels (feature corruption)."""
    p = 0.05 * severity
    mask = rng.random(images.shape) < p
    out = images.copy()
    out[mask] = 0.0
    return _clip(out)


CORRUPTIONS: Dict[str, Callable[[np.ndarray, int, np.random.Generator], np.ndarray]] = {
    "gaussian_noise": gaussian_noise,
    "brightness": brightness,
    "contrast": contrast,
    "gaussian_blur": gaussian_blur,
    "pixel_dropout": pixel_dropout,
}


def apply_corruption(
    images: np.ndarray, corruption: str, severity: int, seed: int
) -> np.ndarray:
    """Apply a named corruption at a given severity with a fixed seed."""
    if corruption not in CORRUPTIONS:
        raise ValueError(f"Unknown corruption: {corruption}")
    if not 1 <= severity <= 5:
        raise ValueError(f"Severity must be in 1..5, got {severity}")
    rng = np.random.default_rng(seed)
    return CORRUPTIONS[corruption](_as_float(images), severity, rng)


def make_shifted_set(
    images: np.ndarray,
    corruption: str,
    severity: int,
    seed: int,
) -> np.ndarray:
    """Return a shifted copy of ``images`` (alias of :func:`apply_corruption`)."""
    return apply_corruption(images, corruption, severity, seed)