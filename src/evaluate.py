"""Reliability and classification metrics.

Implemented metrics
-------------------
* Accuracy, macro precision/recall/F1.
* Expected Calibration Error (ECE) and Maximum Calibration Error (MCE) with
  configurable equal-width or quantile binning (default 15 equal-width bins).
* Multiclass Brier score.
* Negative log-likelihood (NLL).
* Inference latency (ms/sample) and training runtime (from model records).
"""

from __future__ import annotations

import logging
import time
from typing import Dict, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

LOGGER = logging.getLogger(__name__)


def _one_hot(y: np.ndarray, n_classes: int) -> np.ndarray:
    out = np.zeros((len(y), n_classes), dtype=np.float64)
    out[np.arange(len(y)), y] = 1.0
    return out


def brier_score(probs: np.ndarray, y: np.ndarray) -> float:
    """Multiclass Brier score: mean squared error over the one-hot target."""
    n_classes = probs.shape[1]
    return float(np.mean(np.sum((probs - _one_hot(y, n_classes)) ** 2, axis=1)))


def negative_log_likelihood(probs: np.ndarray, y: np.ndarray) -> float:
    """Mean negative log-likelihood of the true class."""
    p_true = np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)
    return float(-np.mean(np.log(p_true)))


def _bin_edges(conf: np.ndarray, n_bins: int, strategy: str) -> np.ndarray:
    """Return bin edges for the given binning strategy."""
    if strategy == "quantile":
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.quantile(conf, quantiles)
        edges = np.unique(edges)
        if len(edges) < 2:
            return np.array([0.0, 1.0])
        return edges
    return np.linspace(0.0, 1.0, n_bins + 1)


def calibration_errors(
    probs: np.ndarray, y: np.ndarray, n_bins: int = 15, strategy: str = "equal_width"
) -> Dict[str, float]:
    """Compute ECE and MCE from max-prob confidence vs accuracy."""
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y).astype(np.float64)
    edges = _bin_edges(conf, n_bins, strategy)
    ece = 0.0
    mce = 0.0
    n = len(y)
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi == lo:
            continue
        mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        count = int(mask.sum())
        if count == 0:
            continue
        acc = float(correct[mask].mean())
        avg_conf = float(conf[mask].mean())
        gap = abs(acc - avg_conf)
        ece += (count / n) * gap
        mce = max(mce, gap)
    return {"ece": float(ece), "mce": float(mce)}


def classification_metrics(probs: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    """Accuracy, macro precision/recall/F1."""
    preds = probs.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(y, preds)),
        "precision_macro": float(precision_score(y, preds, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y, preds, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y, preds, average="macro", zero_division=0)),
    }


def evaluate_predictions(
    probs: np.ndarray,
    y: np.ndarray,
    n_bins: int = 15,
    strategy: str = "equal_width",
) -> Dict[str, float]:
    """Full metric suite for one (probs, labels) pair."""
    metrics: Dict[str, float] = {}
    metrics.update(classification_metrics(probs, y))
    metrics.update(calibration_errors(probs, y, n_bins, strategy))
    metrics["brier"] = brier_score(probs, y)
    metrics["nll"] = negative_log_likelihood(probs, y)
    return metrics


def measure_latency(model, X: np.ndarray, repeats: int = 3) -> float:
    """Return mean inference latency in milliseconds per sample."""
    if len(X) == 0:
        return float("nan")
    # Warm-up.
    model.predict_proba(X[: min(64, len(X))])
    total_time = 0.0
    total_samples = 0
    for _ in range(repeats):
        t0 = time.perf_counter()
        model.predict_proba(X)
        total_time += time.perf_counter() - t0
        total_samples += len(X)
    return float((total_time / total_samples) * 1000.0)