"""Model implementations with a single, consistent interface.

Every model exposes:

* ``fit(X_train, y_train, X_val, y_val) -> self``
* ``predict_proba(X) -> np.ndarray``  (shape ``(N, C)``, rows sum to 1)
* ``predict(X) -> np.ndarray``
* ``get_logits(X) -> Optional[np.ndarray]`` (``None`` when the model has no
  well-defined logit space, e.g. tree ensembles)

Neural models are trained with cross-entropy, AdamW, ReduceLROnPlateau
scheduling, early stopping and best-validation checkpoint restoration, on CPU
or CUDA. Classical baselines wrap scikit-learn estimators.
"""

from __future__ import annotations

import copy
import logging
import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .config import ExperimentConfig

LOGGER = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(pref: str) -> torch.device:
    """Resolve the requested device string to a concrete ``torch.device``."""
    if pref == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if pref == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class ModelRecord:
    """Training metadata captured for provenance and reporting."""

    name: str
    family: str
    train_runtime_s: float = 0.0
    best_epoch: int = 0
    best_val_loss: float = float("nan")
    history: Dict[str, List[float]] = field(default_factory=dict)
    device: str = "cpu"
    extra: Dict[str, object] = field(default_factory=dict)


class BaseModel:
    """Abstract base class for all models in the benchmark."""

    name: str = "base"
    family: str = "base"

    def fit(
        self, X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray
    ) -> "BaseModel":
        raise NotImplementedError

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def get_logits(self, X: np.ndarray) -> Optional[np.ndarray]:
        """Return raw logits if available, else ``None``."""
        return None

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

    @property
    def record(self) -> ModelRecord:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Classical baselines
# ---------------------------------------------------------------------------
class LogisticRegressionModel(BaseModel):
    """Multinomial logistic-regression baseline (softmax)."""

    family = "linear"

    def __init__(self, cfg: ExperimentConfig) -> None:
        from sklearn.linear_model import LogisticRegression

        self.name = "logistic_regression"
        self._cfg = cfg
        self._model = LogisticRegression(
            max_iter=cfg.model.lr_max_iter,
            solver="lbfgs",
            C=1.0,
        )
        self._record = ModelRecord(name=self.name, family=self.family)

    def fit(
        self, X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray
    ) -> "LogisticRegressionModel":
        set_seed(self._cfg.model.seeds[0])
        Xtr = X_train.reshape(len(X_train), -1)
        t0 = time.perf_counter()
        self._model.fit(Xtr, y_train)
        self._record.train_runtime_s = time.perf_counter() - t0
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict_proba(X.reshape(len(X), -1))

    def get_logits(self, X: np.ndarray) -> Optional[np.ndarray]:
        # decision_function is the logit vector for multinomial LR.
        return np.asarray(self._model.decision_function(X.reshape(len(X), -1)))

    @property
    def record(self) -> ModelRecord:
        return self._record


class RandomForestModel(BaseModel):
    """Random-forest baseline."""

    family = "tree"

    def __init__(self, cfg: ExperimentConfig) -> None:
        from sklearn.ensemble import RandomForestClassifier

        self.name = "random_forest"
        self._cfg = cfg
        self._model = RandomForestClassifier(
            n_estimators=cfg.model.rf_n_estimators,
            max_depth=cfg.model.rf_max_depth,
            n_jobs=-1,
            random_state=cfg.model.seeds[0],
        )
        self._record = ModelRecord(name=self.name, family=self.family)

    def fit(
        self, X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray
    ) -> "RandomForestModel":
        Xtr = X_train.reshape(len(X_train), -1)
        t0 = time.perf_counter()
        self._model.fit(Xtr, y_train)
        self._record.train_runtime_s = time.perf_counter() - t0
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict_proba(X.reshape(len(X), -1))

    @property
    def record(self) -> ModelRecord:
        return self._record


# ---------------------------------------------------------------------------
# Neural models
# ---------------------------------------------------------------------------
class MLP(nn.Module):
    """Fully-connected network for flattened images."""

    def __init__(self, in_dim: int, hidden_dims: List[int], num_classes: int) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        prev = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.flatten(1))


class CNN(nn.Module):
    """Small convolutional network for single-channel images."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        # Adaptive pooling keeps the head independent of input resolution so the
        # same architecture works for 28x28 (Fashion-MNIST) and 8x8 (digits).
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


class TorchModel(BaseModel):
    """Shared training/eval harness for PyTorch models."""

    def __init__(
        self, cfg: ExperimentConfig, module: nn.Module, name: str, seed: int
    ) -> None:
        self._cfg = cfg
        self.name = name
        self.family = "neural"
        self._seed = seed
        self._device = resolve_device(cfg.device)
        self._module = module.to(self._device)
        self._record = ModelRecord(name=name, family=self.family, device=str(self._device))

    # -- data helpers -----------------------------------------------------------
    def _loader(self, X: np.ndarray, y: np.ndarray, shuffle: bool) -> DataLoader:
        Xt = torch.as_tensor(X, dtype=torch.float32)
        yt = torch.as_tensor(y, dtype=torch.long)
        gen = torch.Generator()
        gen.manual_seed(self._seed)
        return DataLoader(
            TensorDataset(Xt, yt),
            batch_size=self._cfg.model.batch_size,
            shuffle=shuffle,
            generator=gen if shuffle else None,
            num_workers=0,
        )

    def fit(
        self, X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray
    ) -> "TorchModel":
        set_seed(self._seed)
        cfg = self._cfg.model
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(
            self._module.parameters(),
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=cfg.lr_factor, patience=cfg.lr_patience
        )
        train_loader = self._loader(X_train, y_train, shuffle=True)
        val_loader = self._loader(X_val, y_val, shuffle=False)

        best_loss = float("inf")
        best_state: Optional[Dict[str, torch.Tensor]] = None
        best_epoch = 0
        epochs_no_improve = 0
        history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "lr": []}

        t0 = time.perf_counter()
        for epoch in range(1, cfg.epochs + 1):
            self._module.train()
            running = 0.0
            seen = 0
            for xb, yb in train_loader:
                xb = xb.to(self._device)
                yb = yb.to(self._device)
                optimizer.zero_grad()
                out = self._module(xb)
                loss = criterion(out, yb)
                loss.backward()
                optimizer.step()
                running += float(loss.item()) * xb.size(0)
                seen += xb.size(0)
            train_loss = running / max(seen, 1)

            val_loss = self._evaluate_loss(val_loader, criterion)
            scheduler.step(val_loss)
            lr = optimizer.param_groups[0]["lr"]
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["lr"].append(lr)
            LOGGER.info(
                "%s seed=%d epoch=%d train_loss=%.4f val_loss=%.4f lr=%.2e",
                self.name,
                self._seed,
                epoch,
                train_loss,
                val_loss,
                lr,
            )

            if val_loss < best_loss - 1e-6:
                best_loss = val_loss
                best_epoch = epoch
                best_state = copy.deepcopy(self._module.state_dict())
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= cfg.patience:
                    LOGGER.info("%s early-stopping at epoch %d", self.name, epoch)
                    break

        self._record.train_runtime_s = time.perf_counter() - t0
        self._record.best_epoch = best_epoch
        self._record.best_val_loss = best_loss
        self._record.history = history
        if best_state is not None:
            self._module.load_state_dict(best_state)
        self._module.eval()
        return self

    def _evaluate_loss(self, loader: DataLoader, criterion: nn.Module) -> float:
        self._module.eval()
        total = 0.0
        seen = 0
        with torch.no_grad():
            for xb, yb in loader:
                xb = xb.to(self._device)
                yb = yb.to(self._device)
                out = self._module(xb)
                loss = criterion(out, yb)
                total += float(loss.item()) * xb.size(0)
                seen += xb.size(0)
        return total / max(seen, 1)

    def _forward(self, X: np.ndarray) -> np.ndarray:
        self._module.eval()
        outs: List[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(X), 1024):
                xb = torch.as_tensor(X[i : i + 1024], dtype=torch.float32).to(self._device)
                outs.append(self._module(xb).cpu().numpy())
        return np.concatenate(outs, axis=0)

    def get_logits(self, X: np.ndarray) -> Optional[np.ndarray]:
        return self._forward(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits = self._forward(X)
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / exp.sum(axis=1, keepdims=True)

    @property
    def record(self) -> ModelRecord:
        return self._record


class MLPModel(TorchModel):
    """PyTorch MLP with the benchmark training protocol."""

    def __init__(self, cfg: ExperimentConfig, in_dim: int, num_classes: int, seed: int) -> None:
        module = MLP(in_dim, list(cfg.model.hidden_dims), num_classes)
        super().__init__(cfg, module, name="mlp", seed=seed)


class CNNModel(TorchModel):
    """PyTorch CNN with the benchmark training protocol."""

    def __init__(self, cfg: ExperimentConfig, num_classes: int, seed: int) -> None:
        module = CNN(num_classes)
        super().__init__(cfg, module, name="cnn", seed=seed)


def build_models(
    cfg: ExperimentConfig, in_dim: int, num_classes: int, seed: int
) -> List[BaseModel]:
    """Instantiate the full model suite for one seed."""
    return [
        LogisticRegressionModel(cfg),
        RandomForestModel(cfg),
        MLPModel(cfg, in_dim=in_dim, num_classes=num_classes, seed=seed),
        CNNModel(cfg, num_classes=num_classes, seed=seed),
    ]