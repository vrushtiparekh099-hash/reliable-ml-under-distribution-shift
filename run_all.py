"""End-to-end experiment orchestration.

Run with ``python run_all.py``. The script:

1. loads and validates the configuration,
2. loads the dataset (Fashion-MNIST, or documented digits fallback),
3. trains every model for every seed with the full reliability protocol,
4. fits calibration on validation data and evaluates on the clean test set,
5. runs the corruption/severity sweep,
6. runs the OOD detection protocol,
7. writes ``results/results.json`` and 300-DPI figures under ``results/``.

All numbers written to disk are measured; none are hard-coded.
"""

from __future__ import annotations

import json
import logging
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from src import calibration as calib
from src import distribution_shift as shift_mod
from src import evaluate as ev
from src import ood_detection as ood
from src import visualization as viz
from src.config import load_config, REPO_ROOT
from src.data_pipeline import load_dataset
from src.models import build_models, set_seed, BaseModel

LOGGER = logging.getLogger("run_all")


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def _agg(dicts: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """Aggregate a list of metric dicts into mean/std per key."""
    if not dicts:
        return {}
    keys = dicts[0].keys()
    out: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = np.array([d[k] for d in dicts], dtype=np.float64)
        out[k] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=0))}
    return out


def _to_py(obj):
    """Recursively convert numpy scalars/arrays to native Python types."""
    if isinstance(obj, dict):
        return {k: _to_py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_py(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def train_all_seeds(cfg, bundle) -> Dict[int, Dict[str, BaseModel]]:
    """Train the full model suite for each seed; return seed -> models."""
    in_dim = int(np.prod(bundle.image_shape))
    trained: Dict[int, Dict[str, BaseModel]] = {}
    for seed in cfg.model.seeds:
        LOGGER.info("=== Training models for seed %d ===", seed)
        set_seed(seed)
        models = build_models(cfg, in_dim=in_dim, num_classes=bundle.num_classes, seed=seed)
        by_name: Dict[str, BaseModel] = {}
        for m in models:
            m.fit(bundle.X_train, bundle.y_train, bundle.X_val, bundle.y_val)
            LOGGER.info("Trained %s (seed %d) in %.1fs", m.name, seed, m.record.train_runtime_s)
            by_name[m.name] = m
        trained[seed] = by_name
    return trained


def evaluate_clean_and_calibration(
    cfg, bundle, trained: Dict[int, Dict[str, BaseModel]]
) -> Dict:
    """Per-seed clean metrics + calibration, aggregated across seeds."""
    per_model: Dict[str, Dict] = {}
    methods = cfg.calibration.methods
    for name in trained[cfg.model.seeds[0]].keys():
        clean_per_seed: List[Dict[str, float]] = []
        calib_per_seed: Dict[str, List[Dict[str, float]]] = {m: [] for m in methods}
        latency: List[float] = []
        runtime: List[float] = []
        for seed in cfg.model.seeds:
            model = trained[seed][name]
            probs = model.predict_proba(bundle.X_test)
            clean_per_seed.append(
                ev.evaluate_predictions(probs, bundle.y_test, cfg.calibration.n_bins, cfg.calibration.strategy)
            )
            latency.append(ev.measure_latency(model, bundle.X_test))
            runtime.append(model.record.train_runtime_s)

            val_probs = model.predict_proba(bundle.X_val)
            val_logits = model.get_logits(bundle.X_val)
            test_logits = model.get_logits(bundle.X_test)
            for method in methods:
                if method == "temperature" and test_logits is None:
                    continue
                try:
                    cal_probs, _ = calib.calibrate(
                        method, val_probs, bundle.y_val, probs,
                        logits_val=val_logits, logits_test=test_logits,
                    )
                    calib_per_seed[method].append(
                        ev.evaluate_predictions(cal_probs, bundle.y_test,
                                                cfg.calibration.n_bins, cfg.calibration.strategy)
                    )
                except ValueError as exc:
                    LOGGER.info("Skipping %s for %s: %s", method, name, exc)

        per_model[name] = {
            "clean": {
                "metrics": _agg(clean_per_seed),
                "per_seed": clean_per_seed,
                "latency_ms": {"mean": float(np.mean(latency)), "std": float(np.std(latency))},
                "train_runtime_s": {"mean": float(np.mean(runtime)), "std": float(np.std(runtime))},
            },
            "calibration": {m: _agg(v) for m, v in calib_per_seed.items() if v},
            "family": trained[cfg.model.seeds[0]][name].family,
        }
    return per_model


def run_shift_sweep(cfg, bundle, seed0_models: Dict[str, BaseModel]) -> Dict:
    """Corruption x severity sweep using seed-0 checkpoints."""
    out: Dict[str, Dict] = {}
    base_seed = cfg.random_seed
    for name, model in seed0_models.items():
        out[name] = {}
        for corruption in cfg.shift.corruption_types:
            info: Dict[str, Dict] = {"severities": {}}
            for sev in cfg.shift.severities:
                Xs = shift_mod.apply_corruption(bundle.X_test, corruption, sev, seed=base_seed + sev)
                probs = model.predict_proba(Xs)
                info["severities"][str(sev)] = ev.evaluate_predictions(
                    probs, bundle.y_test, cfg.calibration.n_bins, cfg.calibration.strategy
                )
            out[name][corruption] = info
            LOGGER.info("Shift sweep done: %s / %s", name, corruption)
    return out


def run_ood(cfg, bundle, seed0_models: Dict[str, BaseModel]) -> Dict:
    """OOD detection protocol (ID = clean test, OOD = reserved corruption)."""
    X_ood = shift_mod.apply_corruption(
        bundle.X_test, cfg.shift.ood_corruption, cfg.shift.ood_severity, seed=cfg.random_seed + 999
    )
    out: Dict[str, Dict] = {}
    for name, model in seed0_models.items():
        id_probs = model.predict_proba(bundle.X_test)
        ood_probs = model.predict_proba(X_ood)
        id_logits = model.get_logits(bundle.X_test)
        ood_logits = model.get_logits(X_ood)
        metrics = ood.evaluate_ood(id_probs, ood_probs, id_logits, ood_logits)
        out[name] = metrics
        LOGGER.info("OOD done: %s", name)
    return out


def build_visual_context(cfg, bundle, seed0_models, results) -> Dict:
    """Assemble raw arrays needed by the visualisation module (seed-0 models)."""
    ctx: Dict = {"results": results, "reliability": {}, "confidence": {},
                 "ece": {}, "ood_curves": {}}
    for name, model in seed0_models.items():
        probs = model.predict_proba(bundle.X_test)
        val_probs = model.predict_proba(bundle.X_val)
        val_logits = model.get_logits(bundle.X_val)
        test_logits = model.get_logits(bundle.X_test)
        ctx["reliability"][name] = {}
        ctx["confidence"][name] = {}
        ctx["ece"][name] = {}
        for method in cfg.calibration.methods:
            if method == "temperature" and test_logits is None:
                continue
            cal_probs, _ = calib.calibrate(
                method, val_probs, bundle.y_val, probs,
                logits_val=val_logits, logits_test=test_logits,
            )
            ctx["reliability"][name][method] = (cal_probs, bundle.y_test)
            ctx["confidence"][name][method] = cal_probs
            ctx["ece"][name][method] = ev.calibration_errors(
                cal_probs, bundle.y_test, cfg.calibration.n_bins, cfg.calibration.strategy
            )["ece"]
    return ctx


def main() -> None:
    setup_logging()
    t_start = time.perf_counter()
    cfg = load_config()
    cfg.validate()
    set_seed(cfg.random_seed)

    bundle = load_dataset(cfg)
    LOGGER.info("Dataset source=%s splits=%s", bundle.source, bundle.provenance.get("split_sizes"))

    trained = train_all_seeds(cfg, bundle)
    seed0_models = trained[cfg.model.seeds[0]]

    results: Dict = {
        "meta": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "config": _to_py(cfg.to_dict()),
            "device": str(next(iter(seed0_models.values())).record.device)
            if hasattr(next(iter(seed0_models.values())), "record") else cfg.device,
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_count": __import__("os").cpu_count(),
        },
        "dataset": {
            "source": bundle.source,
            "class_names": list(bundle.class_names),
            "image_shape": list(bundle.image_shape),
            "split_sizes": bundle.provenance.get("split_sizes"),
            "class_distribution": bundle.class_distribution(),
            "provenance": _to_py(bundle.provenance),
        },
        "models": {},
        "shift": {},
        "ood": {},
    }

    LOGGER.info("=== Clean + calibration evaluation ===")
    results["models"] = evaluate_clean_and_calibration(cfg, bundle, trained)

    LOGGER.info("=== Distribution-shift sweep ===")
    results["shift"] = run_shift_sweep(cfg, bundle, seed0_models)

    LOGGER.info("=== OOD detection ===")
    results["ood"] = run_ood(cfg, bundle, seed0_models)

    # Persist metrics before visualisation so a plotting error can never lose
    # the (expensive) experimental results.
    out_path = cfg.results_dir / "results.json"
    results["meta"]["total_runtime_s"] = time.perf_counter() - t_start
    results["meta"]["results_json"] = "results/results.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(_to_py(results), fh, indent=2)
    LOGGER.info("Wrote %s", out_path)

    LOGGER.info("=== Building visualisations ===")
    ctx = build_visual_context(cfg, bundle, seed0_models, results)
    ctx["ood_curves"] = _ood_curves_from(results, bundle, seed0_models, cfg)
    # Cache the plotting context so figures can be regenerated without retraining.
    import pickle
    with (cfg.results_dir / "_ctx.pkl").open("wb") as fh:
        pickle.dump(ctx, fh)
    plots_dir = cfg.results_dir / "plots"
    viz.generate_all(ctx, plots_dir)

    results["meta"]["total_runtime_s"] = time.perf_counter() - t_start
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(_to_py(results), fh, indent=2)
    LOGGER.info("Total runtime: %.1fs", results["meta"]["total_runtime_s"])

    _print_summary(results)


def _ood_curves_from(results, bundle, seed0_models, cfg) -> Dict:
    """Recompute curve arrays for plotting (kept separate from metrics JSON)."""
    from sklearn.metrics import roc_curve, precision_recall_curve

    X_ood = shift_mod.apply_corruption(
        bundle.X_test, cfg.shift.ood_corruption, cfg.shift.ood_severity, seed=cfg.random_seed + 999
    )
    curves: Dict = {}
    is_ood = np.concatenate([np.zeros(len(bundle.X_test), dtype=np.int64),
                             np.ones(len(X_ood), dtype=np.int64)])
    for name, model in seed0_models.items():
        id_probs = model.predict_proba(bundle.X_test)
        ood_probs = model.predict_proba(X_ood)
        id_logits = model.get_logits(bundle.X_test)
        ood_logits = model.get_logits(X_ood)
        id_scores = ood.compute_scores(id_probs, id_logits)
        ood_scores = ood.compute_scores(ood_probs, ood_logits)
        curves[name] = {}
        for method in id_scores:
            if method not in ood_scores:
                continue
            combined = np.concatenate([id_scores[method], ood_scores[method]])
            fpr, tpr, _ = roc_curve(is_ood, combined, pos_label=1)
            prec, rec, _ = precision_recall_curve(is_ood, combined, pos_label=1)
            m = results["ood"][name][method]
            curves[name][method] = {
                "fpr": fpr, "tpr": tpr, "precision": prec, "recall": rec,
                "auroc": m["auroc"], "aupr": m["aupr"],
            }
    return curves


def _print_summary(results: Dict) -> None:
    print("\n================ RUN SUMMARY ================")
    print(f"Dataset source: {results['dataset']['source']}")
    print(f"Splits: {results['dataset']['split_sizes']}")
    for name, info in results["models"].items():
        acc = info["clean"]["metrics"]["accuracy"]
        ece = info["clean"]["metrics"]["ece"]
        print(f"[{name}] clean acc={acc['mean']:.4f}±{acc['std']:.4f}  ECE={ece['mean']:.4f}")
        for method, m in info["calibration"].items():
            print(f"    calib {method:12s} ECE={m['ece']['mean']:.4f}  Brier={m['brier']['mean']:.4f}  NLL={m['nll']['mean']:.4f}")
    print("--- OOD (AUROC / AUPR / FPR@95) ---")
    for name, methods in results["ood"].items():
        for method, m in methods.items():
            if method == "__protocol__":
                continue
            print(f"[{name}] {method:8s} AUROC={m['auroc']:.4f} AUPR={m['aupr']:.4f} FPR95={m['fpr@95tpr']:.4f}")
    print("============================================\n")


if __name__ == "__main__":
    main()