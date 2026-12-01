"""Out-of-distribution (OOD) detection baselines and metrics.

Protocol
--------
* In-distribution (ID) set: the clean test split.
* Out-of-distribution (OOD) set: the clean test split transformed by a
  corruption type reserved for OOD evaluation (``shift.ood_corruption`` at
  ``shift.ood_severity``). This synthetic OOD is disjoint from the corruption
  sweep used for the shift study, keeping the two evaluations separate.

Scores are oriented so that **higher means more OOD-like**:

* ``msp``     : negative maximum softmax probability.
* ``entropy`` : predictive entropy of the softmax distribution.
* ``energy``  : ``T * logsumexp(logits / T)`` (free energy); requires logits.

Reported metrics: AUROC, AUPR (OOD as positive class) and FPR at 95% TPR.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

import numpy as np
from scipy.special import logsumexp
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    roc_curve,
)

LOGGER = logging.getLogger(__name__)


def msp_scores(probs: np.ndarray) -> np.ndarray:
    """OOD-ness from maximum softmax probability (higher = more OOD)."""
    return -np.max(probs, axis=1)


def entropy_scores(probs: np.ndarray) -> np.ndarray:
    """Predictive entropy (higher = more OOD)."""
    p = np.clip(probs, 1e-12, 1.0)
    return -np.sum(p * np.log(p), axis=1)


def energy_scores(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Free-energy OOD score ``-T * logsumexp(logits / T)`` (higher = OOD).

    This is the energy score of Liu et al. (2020): in-distribution inputs
    produce large logits and therefore very negative energy, while OOD inputs
    produce near-zero logits and energy close to zero (i.e. higher).
    """
    z = np.asarray(logits, dtype=np.float64) / max(temperature, 1e-6)
    return -temperature * logsumexp(z, axis=1)


def compute_scores(
    probs: np.ndarray, logits: Optional[np.ndarray] = None
) -> Dict[str, np.ndarray]:
    """Compute all applicable OOD scores for one feature set."""
    scores = {
        "msp": msp_scores(probs),
        "entropy": entropy_scores(probs),
    }
    if logits is not None:
        scores["energy"] = energy_scores(logits)
    return scores


def fpr_at_tpr(
    y_true: np.ndarray, scores: np.ndarray, tpr_target: float = 0.95
) -> float:
    """False-positive rate at a fixed true-positive rate (OOD = positive)."""
    fpr, tpr, _ = roc_curve(y_true, scores, pos_label=1)
    # Find the smallest threshold achieving at least the target TPR.
    idx = np.argmax(tpr >= tpr_target)
    return float(fpr[idx])


def ood_metrics(is_ood: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    """Compute AUROC, AUPR and FPR@95TPR for one score vector."""
    y = np.asarray(is_ood, dtype=np.int64)
    if y.min() == y.max():
        raise ValueError("OOD evaluation needs both ID and OOD samples.")
    auroc = float(roc_auc_score(y, scores))
    aupr = float(average_precision_score(y, scores))
    fpr95 = fpr_at_tpr(y, scores, 0.95)
    return {"auroc": auroc, "aupr": aupr, "fpr@95tpr": fpr95}


def evaluate_ood(
    id_probs: np.ndarray,
    ood_probs: np.ndarray,
    id_logits: Optional[np.ndarray] = None,
    ood_logits: Optional[np.ndarray] = None,
) -> Dict[str, Dict[str, float]]:
    """Evaluate every OOD method on ID vs OOD feature sets.

    Returns a mapping ``method -> {auroc, aupr, fpr@95tpr}`` plus a
    ``"__protocol__"`` entry describing sample counts.
    """
    id_scores = compute_scores(id_probs, id_logits)
    ood_scores = compute_scores(ood_probs, ood_logits)
    is_ood = np.concatenate([np.zeros(len(id_probs), dtype=np.int64),
                             np.ones(len(ood_probs), dtype=np.int64)])
    results: Dict[str, Dict[str, float]] = {}
    for method in id_scores:
        combined = np.concatenate([id_scores[method], ood_scores[method]])
        if method not in ood_scores:
            continue
        results[method] = ood_metrics(is_ood, combined)
    results["__protocol__"] = {
        "n_id": int(len(id_probs)),
        "n_ood": int(len(ood_probs)),
    }
    return results