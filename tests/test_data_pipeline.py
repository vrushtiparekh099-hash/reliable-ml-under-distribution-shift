"""Tests for the data pipeline."""

from __future__ import annotations

import numpy as np

from src.data_pipeline import load_dataset, _split


def test_digits_fallback_loads(tiny_cfg):
    bundle = load_dataset(tiny_cfg)
    assert bundle.source == "digits"
    assert bundle.num_classes == 10
    assert bundle.X_train.ndim == 4 and bundle.X_train.shape[1] == 1
    assert bundle.X_train.dtype == np.float32
    assert bundle.X_train.min() >= 0.0 and bundle.X_train.max() <= 1.0


def test_split_sizes_sum_to_total(tiny_cfg):
    bundle = load_dataset(tiny_cfg)
    sizes = bundle.provenance["split_sizes"]
    total = sizes["train"] + sizes["val"] + sizes["test"]
    # With a max_train_size cap the training split is smaller than the
    # remainder; otherwise the three splits partition the full dataset.
    if tiny_cfg.data.max_train_size is None:
        assert total == bundle.provenance["n_total"]
    else:
        assert sizes["train"] == tiny_cfg.data.max_train_size
        assert total <= bundle.provenance["n_total"]
    assert sizes["val"] > 0 and sizes["test"] > 0


def test_split_is_deterministic():
    X = np.arange(1000, dtype=np.float32).reshape(1000, 1, 1, 1)
    y = np.arange(1000) % 10
    a = _split(X, y, 0.2, 0.2, seed=42)
    b = _split(X, y, 0.2, 0.2, seed=42)
    for arr_a, arr_b in zip(a, b):
        assert np.array_equal(arr_a, arr_b)


def test_class_distribution_keys(tiny_cfg):
    bundle = load_dataset(tiny_cfg)
    dist = bundle.class_distribution()
    assert set(dist.keys()) == {"train", "val", "test"}
    assert len(dist["train"]) == bundle.num_classes

def test_split_is_stratified_and_partitions_without_overlap():
    X = np.arange(1000, dtype=np.float32).reshape(1000, 1, 1, 1)
    y = np.repeat(np.arange(10), 100)
    parts = _split(X, y, val_fraction=0.2, test_fraction=0.2, seed=17)
    X_train, y_train, X_val, y_val, X_test, y_test = parts
    assert len(X_train) + len(X_val) + len(X_test) == len(X)
    assert set(X_train.ravel()).isdisjoint(set(X_val.ravel()))
    assert set(X_train.ravel()).isdisjoint(set(X_test.ravel()))
    assert set(X_val.ravel()).isdisjoint(set(X_test.ravel()))
    for labels in (y_train, y_val, y_test):
        assert np.array_equal(np.bincount(labels), np.full(10, len(labels) // 10))


def test_fashion_mnist_keeps_official_test_partition(monkeypatch, tmp_path):
    import src.data_pipeline as pipeline
    from src.config import ExperimentConfig

    # Ten balanced classes; official train and official test use disjoint
    # feature-value ranges so the test can prove they are never mixed.
    y_train = np.tile(np.arange(10), 20)
    y_test = np.tile(np.arange(10), 5)
    X_train = np.zeros((len(y_train), 28, 28), dtype=np.uint8)
    X_test = np.full((len(y_test), 28, 28), 255, dtype=np.uint8)
    monkeypatch.setattr(
        pipeline, "_load_fashion_mnist",
        lambda _path: (X_train, y_train, X_test, y_test),
    )
    cfg = ExperimentConfig.from_dict({
        "random_seed": 5,
        "data": {
            "dataset": "fashion_mnist", "val_fraction": 0.2,
            "test_fraction": 0.2, "max_train_size": None,
            "download_dir": str(tmp_path), "allow_fallback": False,
        },
    })
    cfg.validate()
    bundle = pipeline.load_dataset(cfg)
    assert len(bundle.X_test) == len(y_test)
    assert np.all(bundle.X_test == 1.0)
    assert np.all(bundle.X_train == 0.0)
    assert np.all(bundle.X_val == 0.0)
    assert bundle.provenance["official_test_size"] == len(y_test)
    assert bundle.provenance["split_protocol"].startswith("validation stratified")
