"""Data pipeline: download, parse, split and preprocess datasets.

Primary dataset is Fashion-MNIST, fetched as raw IDX files and parsed without
any deep-learning data dependency (only ``numpy`` + ``gzip``). If the download
fails and ``allow_fallback`` is set, scikit-learn's built-in ``digits`` dataset
is used instead. Fallback results are tagged with a distinct ``source`` field so
they can never be silently mixed with Fashion-MNIST results.
"""

from __future__ import annotations

import gzip
import logging
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.model_selection import train_test_split

from .config import ExperimentConfig

LOGGER = logging.getLogger(__name__)

# Fashion-MNIST raw IDX mirrors (tried in order). These are the canonical
# Zalando files re-hosted by Google for Keras/tensorflow datasets.
_FASHION_MNIST_FILES: Dict[str, str] = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}
_FASHION_MNIST_MIRRORS: List[str] = [
    "https://storage.googleapis.com/tensorflow/tf-keras-datasets/",
    "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/",
]

_FASHION_MNIST_CLASSES: Tuple[str, ...] = (
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
)
_DIGITS_CLASSES: Tuple[str, ...] = tuple(str(i) for i in range(10))


@dataclass
class DatasetBundle:
    """Container for a fully-prepared dataset split.

    Attributes
    ----------
    X_train, X_val, X_test : np.ndarray
        Image arrays shaped ``(N, 1, H, W)`` with values in ``[0, 1]``.
    y_train, y_val, y_test : np.ndarray
        Integer class labels.
    source : str
        ``"fashion_mnist"`` or ``"digits"`` (fallback).
    class_names : tuple[str, ...]
        Human-readable class names.
    provenance : dict
        Free-form metadata describing exactly what was loaded.
    """

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    source: str
    class_names: Tuple[str, ...]
    provenance: Dict[str, object] = field(default_factory=dict)

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    @property
    def image_shape(self) -> Tuple[int, int]:
        return (int(self.X_train.shape[2]), int(self.X_train.shape[3]))

    def class_distribution(self) -> Dict[str, Dict[str, int]]:
        """Return per-split class counts keyed by split then class name."""
        out: Dict[str, Dict[str, int]] = {}
        for split, labels in (
            ("train", self.y_train),
            ("val", self.y_val),
            ("test", self.y_test),
        ):
            counts = np.bincount(labels, minlength=self.num_classes)
            out[split] = {
                name: int(counts[i]) for i, name in enumerate(self.class_names)
            }
        return out


# ---------------------------------------------------------------------------
# IDX parsing / download
# ---------------------------------------------------------------------------
def _download_file(url: str, dest: Path) -> None:
    """Download ``url`` to ``dest`` with a short timeout."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Downloading %s -> %s", url, dest)
    with urllib.request.urlopen(url, timeout=60) as resp, dest.open("wb") as fh:
        while True:
            chunk = resp.read(1 << 16)
            if not chunk:
                break
            fh.write(chunk)


def _read_idx_images(path: Path) -> np.ndarray:
    """Parse an IDX3 image file into a ``(N, H, W)`` uint8 array."""
    with gzip.open(path, "rb") as fh:
        magic = int.from_bytes(fh.read(4), "big")
        if magic != 2051:
            raise ValueError(f"Bad image magic {magic} in {path}")
        n = int.from_bytes(fh.read(4), "big")
        rows = int.from_bytes(fh.read(4), "big")
        cols = int.from_bytes(fh.read(4), "big")
        data = np.frombuffer(fh.read(), dtype=np.uint8)
    if data.size != n * rows * cols:
        raise ValueError(f"Size mismatch in {path}: {data.size} vs {n * rows * cols}")
    return data.reshape(n, rows, cols)


def _read_idx_labels(path: Path) -> np.ndarray:
    """Parse an IDX1 label file into a ``(N,)`` uint8 array."""
    with gzip.open(path, "rb") as fh:
        magic = int.from_bytes(fh.read(4), "big")
        if magic != 2049:
            raise ValueError(f"Bad label magic {magic} in {path}")
        n = int.from_bytes(fh.read(4), "big")
        data = np.frombuffer(fh.read(), dtype=np.uint8)
    if data.size != n:
        raise ValueError(f"Size mismatch in {path}: {data.size} vs {n}")
    return data


def _load_fashion_mnist(download_dir: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Download (if needed) and parse Fashion-MNIST into arrays."""
    download_dir.mkdir(parents=True, exist_ok=True)
    paths = {k: download_dir / v for k, v in _FASHION_MNIST_FILES.items()}
    missing = [p for p in paths.values() if not p.exists()]
    if missing:
        last_err: Optional[Exception] = None
        for mirror in _FASHION_MNIST_MIRRORS:
            try:
                for p in missing:
                    _download_file(mirror + p.name, p)
                break
            except Exception as exc:  # noqa: BLE001 - try next mirror
                last_err = exc
                LOGGER.warning("Mirror %s failed: %s", mirror, exc)
        else:
            raise RuntimeError(
                f"Could not download Fashion-MNIST from any mirror: {last_err}"
            )
    X_train = _read_idx_images(paths["train_images"])
    y_train = _read_idx_labels(paths["train_labels"])
    X_test = _read_idx_images(paths["test_images"])
    y_test = _read_idx_labels(paths["test_labels"])
    return X_train, y_train, X_test, y_test


# ---------------------------------------------------------------------------
# Preprocessing / splitting
# ---------------------------------------------------------------------------
def _to_float01(images: np.ndarray) -> np.ndarray:
    """Scale uint8 images to float32 in ``[0, 1]`` with a channel axis."""
    arr = images.astype(np.float32) / 255.0
    if arr.ndim == 3:
        arr = arr[:, None, :, :]
    return arr


def _split(
    X: np.ndarray, y: np.ndarray, val_fraction: float, test_fraction: float, seed: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create deterministic, stratified train/validation/test partitions.

    This helper is used for datasets without a predefined official test set
    (the sklearn digits fallback). Fashion-MNIST uses its official test set
    directly and only splits the official training partition.
    """
    indices = np.arange(len(y))
    train_val_idx, test_idx = train_test_split(
        indices,
        test_size=test_fraction,
        random_state=seed,
        stratify=y,
    )
    relative_val_fraction = val_fraction / (1.0 - test_fraction)
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=relative_val_fraction,
        random_state=seed,
        stratify=y[train_val_idx],
    )
    return (
        X[train_idx], y[train_idx],
        X[val_idx], y[val_idx],
        X[test_idx], y[test_idx],
    )


def _split_official_train(
    X_train: np.ndarray, y_train: np.ndarray, val_fraction: float, seed: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stratify official training data into train and validation partitions."""
    train_idx, val_idx = train_test_split(
        np.arange(len(y_train)),
        test_size=val_fraction,
        random_state=seed,
        stratify=y_train,
    )
    return X_train[train_idx], y_train[train_idx], X_train[val_idx], y_train[val_idx]


def load_dataset(cfg: ExperimentConfig) -> DatasetBundle:
    """Load and prepare the configured dataset.

    Falls back to scikit-learn digits only if the primary load fails and the
    configuration permits it. The returned bundle records which source was
    used so downstream code never mixes the two.
    """
    if cfg.data.dataset == "digits":
        return _load_digits(cfg)

    try:
        X_tr, y_tr, X_te, y_te = _load_fashion_mnist(cfg.data_dir)
        # Preserve the canonical Fashion-MNIST split: validation is sampled
        # only from the 60k official training examples; the 10k official test
        # examples remain untouched until final evaluation.
        X_tr = _to_float01(X_tr)
        X_te = _to_float01(X_te)
        y_tr = y_tr.astype(np.int64)
        y_te = y_te.astype(np.int64)
        X_train, y_train, X_val, y_val = _split_official_train(
            X_tr, y_tr, cfg.data.val_fraction, cfg.random_seed
        )
        X_test, y_test = X_te, y_te
        source = "fashion_mnist"
        class_names = _FASHION_MNIST_CLASSES
        provenance: Dict[str, object] = {
            "dataset": "Fashion-MNIST",
            "source": source,
            "download_dir": str(cfg.data_dir),
            "n_total": int(len(y_tr) + len(y_te)),
            "official_train_size": int(len(y_tr)),
            "official_test_size": int(len(y_te)),
            "split_protocol": "validation stratified from official training set; official test set preserved unchanged",
            "note": "Raw IDX files parsed locally; values scaled to [0,1].",
        }
    except Exception as exc:  # noqa: BLE001 - deliberate fallback path
        if not cfg.data.allow_fallback:
            raise
        LOGGER.warning("Fashion-MNIST unavailable (%s); using digits fallback.", exc)
        return _load_digits(cfg)

    if cfg.data.max_train_size is not None:
        cap = int(cfg.data.max_train_size)
        if cap < len(X_train):
            sub, _ = train_test_split(
                np.arange(len(y_train)),
                train_size=cap,
                random_state=cfg.random_seed,
                stratify=y_train,
            )
            X_train, y_train = X_train[sub], y_train[sub]
            provenance["max_train_size"] = cap

    bundle = DatasetBundle(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        source=source,
        class_names=class_names,
        provenance=provenance,
    )
    provenance["split_sizes"] = {
        "train": int(len(y_train)),
        "val": int(len(y_val)),
        "test": int(len(y_test)),
    }
    return bundle


def _load_digits(cfg: ExperimentConfig) -> DatasetBundle:
    """Load scikit-learn digits as an explicit, documented fallback."""
    from sklearn.datasets import load_digits

    digits = load_digits()
    X = digits.images.astype(np.float32)  # 8x8, values 0..16
    X = X / np.max(X)
    y = digits.target.astype(np.int64)
    X = X[:, None, :, :]
    X_train, y_train, X_val, y_val, X_test, y_test = _split(
        X, y, cfg.data.val_fraction, cfg.data.test_fraction, cfg.random_seed
    )
    if cfg.data.max_train_size is not None:
        cap = int(cfg.data.max_train_size)
        if cap < len(X_train):
            sub, _ = train_test_split(
                np.arange(len(y_train)),
                train_size=cap,
                random_state=cfg.random_seed,
                stratify=y_train,
            )
            X_train, y_train = X_train[sub], y_train[sub]
    provenance: Dict[str, object] = {
        "dataset": "sklearn digits (fallback)",
        "source": "digits",
        "n_total": int(len(y)),
        "note": "8x8 grayscale digits scaled to [0,1]; fallback only.",
        "split_sizes": {
            "train": int(len(y_train)),
            "val": int(len(y_val)),
            "test": int(len(y_test)),
        },
    }
    return DatasetBundle(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        source="digits",
        class_names=_DIGITS_CLASSES,
        provenance=provenance,
    )