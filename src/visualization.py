"""Publication-quality visualisations (300 DPI) from real experiment outputs.

Every figure is produced from measured arrays/metrics collected during the run;
nothing is hard-coded. The :func:`generate_all` entry point consumes a context
dictionary assembled by ``run_all.py``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    precision_recall_curve,
    roc_curve,
)

LOGGER = logging.getLogger(__name__)
DPI = 300


def _save(fig: "plt.Figure", path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Wrote figure %s", path)


def plot_clean_vs_shifted(results: Dict, outdir: Path) -> None:
    """Grouped bars: clean accuracy vs mean shifted accuracy per model."""
    models = list(results["models"].keys())
    shift = results.get("shift", {})
    clean = [results["models"][m]["clean"]["metrics"]["accuracy"]["mean"] for m in models]
    shifted = []
    for m in models:
        per_type = shift.get(m, {})
        vals = []
        for sev in per_type.values():
            for s in sev["severities"].values():
                vals.append(s["accuracy"])
        shifted.append(float(np.mean(vals)) if vals else float("nan"))
    x = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - 0.2, clean, width=0.4, label="Clean test")
    ax.bar(x + 0.2, shifted, width=0.4, label="Mean shifted")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=20, ha="right")
    ax.set_ylabel("Accuracy")
    ax.set_title("Clean vs shifted accuracy")
    ax.legend()
    ax.set_ylim(0, 1)
    _save(fig, outdir / "clean_vs_shifted_accuracy.png")


def plot_reliability(reliability: Dict, outdir: Path) -> None:
    """Reliability diagrams for each model/method on clean test data."""
    models = list(reliability.keys())
    if not models:
        return
    n = len(models)
    ncols = min(2, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4 * nrows), squeeze=False)
    for idx, model in enumerate(models):
        ax = axes[idx // ncols][idx % ncols]
        methods = reliability[model]
        bins = np.linspace(0, 1, 16)
        for method, (probs, y) in methods.items():
            conf = probs.max(axis=1)
            correct = (probs.argmax(axis=1) == y).astype(float)
            xs, ys = [], []
            for lo, hi in zip(bins[:-1], bins[1:]):
                mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
                if mask.sum() > 0:
                    xs.append(conf[mask].mean())
                    ys.append(correct[mask].mean())
            ax.plot(xs, ys, marker="o", label=method)
        ax.plot([0, 1], [0, 1], "k--", linewidth=1)
        ax.set_title(model)
        ax.set_xlabel("Confidence")
        ax.set_ylabel("Accuracy")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8)
    for j in range(n, nrows * ncols):
        fig.delaxes(axes[j // ncols][j % ncols])
    fig.suptitle("Reliability diagrams (clean test)")
    _save(fig, outdir / "reliability_diagrams.png")


def plot_confidence(confidence: Dict, outdir: Path) -> None:
    """Distribution of max-softmax confidence per model/method."""
    models = list(confidence.keys())
    if not models:
        return
    n = len(models)
    ncols = min(2, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 3.5 * nrows), squeeze=False)
    for idx, model in enumerate(models):
        ax = axes[idx // ncols][idx % ncols]
        for method, probs in confidence[model].items():
            ax.hist(probs.max(axis=1), bins=30, range=(0, 1), alpha=0.5, label=method)
        ax.set_title(model)
        ax.set_xlabel("Max softmax probability")
        ax.set_ylabel("Count")
        ax.legend(fontsize=8)
    for j in range(n, nrows * ncols):
        fig.delaxes(axes[j // ncols][j % ncols])
    fig.suptitle("Confidence distributions (clean test)")
    _save(fig, outdir / "confidence_distributions.png")


def plot_ece(ece: Dict, outdir: Path) -> None:
    """Grouped bar chart of ECE per model/method.

    Methods absent for a model (e.g. temperature scaling for tree ensembles
    without a logit space) are shown as gaps rather than fabricated zeros.
    """
    models = list(ece.keys())
    methods = sorted({m for model in ece.values() for m in model.keys()})
    x = np.arange(len(models))
    width = 0.8 / max(len(methods), 1)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, method in enumerate(methods):
        vals = [ece[m].get(method, np.nan) for m in models]
        ax.bar(x + i * width, vals, width=width, label=method)
    ax.set_xticks(x + width * (len(methods) - 1) / 2)
    ax.set_xticklabels(models, rotation=20, ha="right")
    ax.set_ylabel("ECE")
    ax.set_title("Expected Calibration Error (clean test)")
    ax.legend()
    _save(fig, outdir / "ece_comparison.png")


def plot_ood_curves(ood_curves: Dict, outdir: Path) -> None:
    """OOD ROC and precision-recall curves per model/method."""
    models = list(ood_curves.keys())
    if not models:
        return
    for kind in ("roc", "pr"):
        fig, ax = plt.subplots(figsize=(7, 5.5))
        for model in models:
            for method, c in ood_curves[model].items():
                if kind == "roc":
                    ax.plot(c["fpr"], c["tpr"], label=f"{model}-{method} (AUC={c['auroc']:.3f})")
                else:
                    ax.plot(c["recall"], c["precision"],
                            label=f"{model}-{method} (AP={c['aupr']:.3f})")
        if kind == "roc":
            ax.plot([0, 1], [0, 1], "k--", linewidth=1)
            ax.set_xlabel("False positive rate")
            ax.set_ylabel("True positive rate")
            ax.set_title("OOD detection ROC")
        else:
            ax.set_xlabel("Recall")
            ax.set_ylabel("Precision")
            ax.set_title("OOD detection precision-recall")
        ax.legend(fontsize=7)
        _save(fig, outdir / f"ood_{kind}_curves.png")


def plot_severity(results: Dict, outdir: Path) -> None:
    """Accuracy vs corruption severity, one line per model/corruption."""
    shift = results.get("shift", {})
    if not shift:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    for model, per_type in shift.items():
        for corruption, info in per_type.items():
            sevs = sorted(int(k) for k in info["severities"].keys())
            accs = [info["severities"][str(s)]["accuracy"] for s in sevs]
            ax.plot(sevs, accs, marker="o", label=f"{model}:{corruption}")
    ax.set_xlabel("Corruption severity")
    ax.set_ylabel("Accuracy")
    ax.set_title("Performance degradation under corruption")
    ax.set_xticks(sorted({int(s) for pt in shift.values() for info in pt.values()
                          for s in info["severities"].keys()}))
    ax.legend(fontsize=6, ncol=2)
    _save(fig, outdir / "severity_vs_accuracy.png")


def plot_model_comparison(results: Dict, outdir: Path) -> None:
    """Grouped bars comparing accuracy, F1 and ECE across models (clean)."""
    models = list(results["models"].keys())
    metrics = ["accuracy", "f1_macro", "ece"]
    x = np.arange(len(models))
    width = 0.25
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, metric in enumerate(metrics):
        vals = [results["models"][m]["clean"]["metrics"][metric]["mean"] for m in models]
        ax.bar(x + (i - 1) * width, vals, width=width, label=metric)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=20, ha="right")
    ax.set_title("Model comparison (clean test)")
    ax.legend()
    _save(fig, outdir / "model_comparison.png")


def generate_all(ctx: Dict, outdir: Path) -> None:
    """Generate every figure from the assembled context."""
    results = ctx["results"]
    plot_clean_vs_shifted(results, outdir)
    plot_reliability(ctx["reliability"], outdir)
    plot_confidence(ctx["confidence"], outdir)
    plot_ece(ctx["ece"], outdir)
    plot_ood_curves(ctx["ood_curves"], outdir)
    plot_severity(results, outdir)
    plot_model_comparison(results, outdir)