"""Tests for evaluation metrics and OOD detection."""

from __future__ import annotations

import numpy as np

from src.evaluate import (
    evaluate_predictions,
    calibration_errors,
    brier_score,
    negative_log_likelihood,
)
from src.ood_detection import ood_metrics, fpr_at_tpr, evaluate_ood


def test_metric_keys_present():
    rng = np.random.default_rng(0)
    probs = rng.dirichlet(np.ones(5), 200)
    y = rng.integers(0, 5, 200)
    m = evaluate_predictions(probs, y, n_bins=10)
    for key in ["accuracy", "precision_macro", "recall_macro", "f1_macro",
                "ece", "mce", "brier", "nll"]:
        assert key in m
    assert 0.0 <= m["accuracy"] <= 1.0
    assert 0.0 <= m["ece"] <= 1.0
    assert m["brier"] >= 0.0
    assert m["nll"] > 0.0


def test_perfect_calibration_low_ece():
    # Confidence equals accuracy in every bin (conf=1, always correct) -> ECE ~ 0.
    n = 300
    y = np.array([0] * 150 + [1] * 150)
    probs = np.zeros((n, 2))
    probs[np.arange(n), y] = 1.0
    probs[np.arange(n), 1 - y] = 0.0
    ece = calibration_errors(probs, y, n_bins=10)["ece"]
    assert ece < 0.05


def test_brier_and_nll_sane():
    y = np.array([0, 1, 2])
    perfect = np.eye(3)
    assert brier_score(perfect, y) == 0.0
    assert abs(negative_log_likelihood(perfect, y)) < 1e-9


def test_ood_metrics_perfect_separation():
    is_ood = np.array([0] * 100 + [1] * 100)
    scores = np.array([0.0] * 100 + [1.0] * 100)  # higher = OOD
    m = ood_metrics(is_ood, scores)
    assert abs(m["auroc"] - 1.0) < 1e-9
    assert abs(m["aupr"] - 1.0) < 1e-9
    assert m["fpr@95tpr"] == 0.0


def test_fpr_at_tpr_monotonic():
    is_ood = np.array([0] * 100 + [1] * 100)
    scores = np.linspace(0, 1, 200)
    val = fpr_at_tpr(is_ood, scores, 0.95)
    assert 0.0 <= val <= 1.0


def test_evaluate_ood_requires_both_classes():
    rng = np.random.default_rng(1)
    id_probs = rng.dirichlet(np.ones(3), 50)
    ood_probs = rng.dirichlet(np.ones(3), 50)
    res = evaluate_ood(id_probs, ood_probs)
    assert "msp" in res and "entropy" in res
    assert res["__protocol__"]["n_id"] == 50
    # energy requires logits -> absent here.
    assert "energy" not in res