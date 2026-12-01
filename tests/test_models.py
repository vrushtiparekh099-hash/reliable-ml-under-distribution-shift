"""Tests for model implementations."""

from __future__ import annotations

import numpy as np

from src.data_pipeline import load_dataset
from src.models import (
    LogisticRegressionModel,
    RandomForestModel,
    MLPModel,
    CNNModel,
    build_models,
    resolve_device,
)


def test_build_models_suite(tiny_cfg):
    models = build_models(tiny_cfg, in_dim=64, num_classes=10, seed=0)
    names = {m.name for m in models}
    assert names == {"logistic_regression", "random_forest", "mlp", "cnn"}


def test_logistic_regression_fit_predict(tiny_cfg):
    bundle = load_dataset(tiny_cfg)
    model = LogisticRegressionModel(tiny_cfg).fit(
        bundle.X_train, bundle.y_train, bundle.X_val, bundle.y_val
    )
    probs = model.predict_proba(bundle.X_test)
    assert probs.shape == (len(bundle.X_test), bundle.num_classes)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    assert model.get_logits(bundle.X_test) is not None
    assert model.record.train_runtime_s > 0


def test_random_forest_has_no_logits(tiny_cfg):
    bundle = load_dataset(tiny_cfg)
    model = RandomForestModel(tiny_cfg).fit(
        bundle.X_train, bundle.y_train, bundle.X_val, bundle.y_val
    )
    probs = model.predict_proba(bundle.X_test)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    assert model.get_logits(bundle.X_test) is None


def test_mlp_training_and_logits(tiny_cfg):
    bundle = load_dataset(tiny_cfg)
    model = MLPModel(tiny_cfg, in_dim=64, num_classes=10, seed=0).fit(
        bundle.X_train, bundle.y_train, bundle.X_val, bundle.y_val
    )
    probs = model.predict_proba(bundle.X_test)
    assert probs.shape == (len(bundle.X_test), bundle.num_classes)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    logits = model.get_logits(bundle.X_test)
    assert logits is not None and logits.shape[1] == 10
    assert model.record.best_epoch >= 1


def test_cnn_training(tiny_cfg):
    bundle = load_dataset(tiny_cfg)
    model = CNNModel(tiny_cfg, num_classes=10, seed=0).fit(
        bundle.X_train, bundle.y_train, bundle.X_val, bundle.y_val
    )
    probs = model.predict_proba(bundle.X_test)
    assert probs.shape[0] == len(bundle.X_test)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_resolve_device():
    assert resolve_device("cpu").type == "cpu"