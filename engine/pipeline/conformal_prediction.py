from __future__ import annotations

"""
DEPRECATED: Use `finetune_and_cv_plus` in `engine.pipeline.finetune_mlp` instead.

This module implements the older split-conformal routine and an experimental
CV+ variant. The pipeline no longer calls this script. It remains available
for ad-hoc runs and backward compatibility but will be removed in a future
release. Prefer the integrated fine-tune + CV+ path which freezes the
transformer backbone and trains only the MLP head per fold.
"""

"""Split-conformal regression intervals for the FT-Transformer model.

For each target dimension this module produces prediction intervals with
marginal coverage ≥ 1 – alpha on a held-out calibration set.
"""

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Tuple, List

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split, KFold

from engine.data.datasets_creation import create_datasets
from engine.data.data_types import TabularData
from engine.modeling.ft_transformer import FeatureTokenizerTransformer

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def seed_everything(seed: int) -> None:
    import random
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    # Enable deterministic execution where possible
    os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
    os.environ.setdefault("TF_CUDNN_DETERMINISTIC", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    try:
        tf.config.experimental.enable_op_determinism(True)
    except Exception:
        pass
    try:
        tf.config.threading.set_intra_op_parallelism_threads(1)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Core routine
# ---------------------------------------------------------------------------

def run_conformal(
    model_dir: Path | str,
    output_dir: Path | str,
    *,
    alpha: float = 0.1,
    calibration_frac: float = 0.5,
    seed: int = 42,
    verbose: int = 1,
) -> Path:
    """Generate conformal prediction intervals for the fine-tuned model.

    Parameters
    ----------
    model_dir : str | Path
        Directory containing the **fine-tuned** model.
    output_dir : str | Path
        Where to write CSV/JSON artefacts.
    alpha : float, default 0.1
        Mis-coverage rate (0.1 → 90 % coverage).
    calibration_frac : float, default 0.5
        Fraction of the hold-out set used for calibration (rest for evaluation).
    seed : int, default 42
        RNG seed.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    if not 0 < calibration_frac < 1:
        raise ValueError("calibration_frac must be between 0 and 1")

    seed_everything(seed)
    model_dir = Path(model_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------------
    # Load model
    # ---------------------------------------------------------------------
    logger.info("Loading fine-tuned model from %s", model_dir)
    model = FeatureTokenizerTransformer.load_from_saved(str(model_dir))

    # ---------------------------------------------------------------------
    # Data (using hold-out set)
    # ---------------------------------------------------------------------
    pipeline_data = create_datasets(use_enriched_cache=True)
    holdout = pipeline_data.holdout

    X_pool = holdout.X
    y_pool = holdout.y

    idx_cal, idx_test = train_test_split(
        np.arange(X_pool.shape[0]),
        test_size=1 - calibration_frac,
        random_state=seed,
        shuffle=True,
    )

    X_cal_tab = X_pool.get_subset(idx_cal)
    X_test_tab = X_pool.get_subset(idx_test)

    X_cal = X_cal_tab.to_model_input()
    X_test = X_test_tab.to_model_input()

    y_cal = y_pool.iloc[idx_cal].to_numpy()
    y_test = y_pool.iloc[idx_test].to_numpy()

    logger.info("Calibration size: %d, Test size: %d", len(idx_cal), len(idx_test))

    # ---------------------------------------------------------------------
    # Predictions
    # ---------------------------------------------------------------------
    y_cal_pred = model.predict(X_cal, verbose=verbose)
    y_test_pred = model.predict(X_test, verbose=verbose)

    # Ensure 2-D shape
    if y_cal_pred.ndim == 1:
        y_cal_pred = y_cal_pred[:, None]
        y_test_pred = y_test_pred[:, None]
        y_cal = y_cal[:, None]
        y_test = y_test[:, None]

    n_outputs = y_cal_pred.shape[1]
    logger.info("Computing residual quantiles for %d outputs", n_outputs)

    intervals: List[Dict[str, Any]] = []
    coverages: List[float] = []
    for j in range(n_outputs):
        # absolute residuals
        resid = np.abs(y_cal[:, j] - y_cal_pred[:, j])
        q_hat = np.quantile(resid, 1 - alpha)

        lower = y_test_pred[:, j] - q_hat
        upper = y_test_pred[:, j] + q_hat
        coverage = np.mean((y_test[:, j] >= lower) & (y_test[:, j] <= upper))
        coverages.append(float(coverage))

        logger.info("Output %d: q̂=%.6f → empirical coverage %.3f", j, q_hat, coverage)

        # Save per-sample rows
        for i, idx in enumerate(idx_test):
            intervals.append({
                "sample_index": int(idx),
                "output_dim": int(j),
                "y_true": float(y_test[i, j]),
                "y_pred": float(y_test_pred[i, j]),
                "lower": float(lower[i]),
                "upper": float(upper[i]),
            })

    intervals_df = pd.DataFrame(intervals)
    intervals_df.to_csv(output_dir / "conformal_intervals.csv", index=False)

    summary = {
        "alpha": alpha,
        "calibration_size": int(len(idx_cal)),
        "test_size": int(len(idx_test)),
        "per_output_coverage": coverages,
        "mean_coverage": float(np.mean(coverages)),
    }

    with (output_dir / "conformal_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    logger.info("Conformal prediction complete. Mean coverage = %.3f", summary["mean_coverage"])
    return output_dir


def run_conformal_cv_plus(
    model_dir: Path | str,
    output_dir: Path | str,
    *,
    alpha: float = 0.1,
    cv_folds: int = 5,
    epochs: int = 50,
    batch_size: int = 256,
    seed: int = 42,
    verbose: int = 1,
) -> Path:
    """Jackknife⁺ / CV⁺ conformal prediction.

    This implementation trains *cv_folds* models on cross-validation splits of the
    **fine-tuning pool** (``TrainingPipelineData.finetuning``) and evaluates
    prediction intervals on the *external* hold-out set.
    It follows Algorithm 1 in Barber et al. (2021): for each fold, train on the
    other folds, collect residuals on the validation fold, predict the test
    points, then aggregate residuals and predictions across folds.

    Parameters
    ----------
    model_dir : str | Path
        Directory of an already fine-tuned model whose weights will be used as a
        starting point for each CV fold.
    output_dir : str | Path
        Where artefacts ``conformal_intervals.csv`` and ``conformal_summary.json``
        will be written.
    alpha : float, default 0.1
        Mis-coverage rate (90 % coverage for 0.1).
    cv_folds : int, default 5
        Number of cross-validation folds (K in Jackknife⁺).
    epochs, batch_size : int
        Per-fold fine-tuning hyper-parameters.  They can be small because the
        base model is already pre-trained.
    seed : int, default 42
        Random seed for reproducibility.
    """
    if cv_folds < 2:
        raise ValueError("cv_folds must be ≥ 2 for CV+; use run_conformal for split CP.")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")

    seed_everything(seed)

    model_dir = Path(model_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------------
    # Data
    # ---------------------------------------------------------------------
    logger.info("Creating datasets (use_enriched_cache=True)…")
    pipeline_data = create_datasets(use_enriched_cache=True)

    finetune_pool = pipeline_data.finetuning
    holdout = pipeline_data.holdout

    X_pool_tab = finetune_pool.X
    y_pool_df = finetune_pool.y

    X_holdout_tab = holdout.X
    y_holdout = holdout.y.to_numpy()
    X_holdout = X_holdout_tab.to_model_input()

    n_outputs = y_holdout.shape[1]
    logger.info("Finetuning pool size: %d, Hold-out size: %d, Outputs: %d",
                X_pool_tab.shape[0], X_holdout_tab.shape[0], n_outputs)

    # ---------------------------------------------------------------------
    # CV loop
    # ---------------------------------------------------------------------
    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=seed)

    residuals_list: List[np.ndarray] = []           # List of (n_val_fold, n_outputs)
    test_preds_list: List[np.ndarray] = []          # List of (n_test, n_outputs)

    for fold, (train_idx, val_idx) in enumerate(kf.split(np.arange(X_pool_tab.shape[0]))):
        logger.info("CV fold %d/%d – train=%d, val=%d", fold + 1, cv_folds, len(train_idx), len(val_idx))

        # Prepare data for this fold
        X_train_tab = X_pool_tab.get_subset(train_idx)
        y_train = y_pool_df.iloc[train_idx].to_numpy()
        X_val_tab = X_pool_tab.get_subset(val_idx)
        y_val = y_pool_df.iloc[val_idx].to_numpy()

        X_train = X_train_tab.to_model_input()
        X_val = X_val_tab.to_model_input()

        # Load a fresh copy of the fine-tuned model
        model = FeatureTokenizerTransformer.load_from_saved(str(model_dir))

        # (Re-)compile – safeguard in case the saved model is not compiled for further training
        model.compile(optimizer=tf.keras.optimizers.Adam(), loss="mean_squared_error")

        early_stop = tf.keras.callbacks.EarlyStopping(
            monitor="loss", patience=10, restore_best_weights=True)

        model.fit(
            X_train,
            y_train,
            epochs=epochs,
            batch_size=batch_size,
            verbose=verbose,
            callbacks=[early_stop],
        shuffle=False,
        )

        # Predictions on validation fold and hold-out test set
        y_val_pred = model.predict(X_val, verbose=verbose)
        y_test_pred = model.predict(X_holdout, verbose=verbose)

        # Ensure 2-D shape for scalar regression
        if y_val_pred.ndim == 1:
            y_val_pred = y_val_pred[:, None]
            y_val = y_val[:, None]
            y_test_pred = y_test_pred[:, None]

        residuals_list.append(np.abs(y_val - y_val_pred))
        test_preds_list.append(y_test_pred)

        # Free up GPU / memory explicitly
        tf.keras.backend.clear_session()

    # ---------------------------------------------------------------------
    # Aggregate residuals and predictions
    # ---------------------------------------------------------------------
    residuals_all = np.concatenate(residuals_list, axis=0)                           # (n_calib_total, n_outputs)
    test_preds_stack = np.stack(test_preds_list, axis=2)                             # (n_test, n_outputs, cv_folds)
    y_test_pred_agg = np.median(test_preds_stack, axis=2)                            # (n_test, n_outputs)

    # Quantile thresholds per output
    q_hats = [np.quantile(residuals_all[:, j], 1 - alpha) for j in range(n_outputs)]
    q_vec = np.array(q_hats)[None, :]                                                # shape (1, n_outputs) for broadcast

    lower = y_test_pred_agg - q_vec
    upper = y_test_pred_agg + q_vec

    # Empirical coverage per dimension
    coverages = [
        float(np.mean((y_holdout[:, j] >= lower[:, j]) & (y_holdout[:, j] <= upper[:, j])))
        for j in range(n_outputs)
    ]

    # ---------------------------------------------------------------------
    # Save artefacts
    # ---------------------------------------------------------------------
    intervals = []
    for i in range(y_holdout.shape[0]):
        for j in range(n_outputs):
            intervals.append({
                "sample_index": int(i),
                "output_dim": int(j),
                "y_true": float(y_holdout[i, j]),
                "y_pred": float(y_test_pred_agg[i, j]),
                "lower": float(lower[i, j]),
                "upper": float(upper[i, j]),
            })

    intervals_df = pd.DataFrame(intervals)
    intervals_df.to_csv(output_dir / "conformal_intervals.csv", index=False)

    summary = {
        "alpha": alpha,
        "cv_folds": cv_folds,
        "calibration_size": int(residuals_all.shape[0]),
        "test_size": int(y_holdout.shape[0]),
        "per_output_coverage": coverages,
        "mean_coverage": float(np.mean(coverages)),
    }
    with (output_dir / "conformal_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    logger.info("CV+ conformal complete. Mean coverage = %.3f", summary["mean_coverage"])
    return output_dir


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run split-conformal prediction on a fine-tuned model")
    p.add_argument("--model_dir", required=True, help="Fine-tuned model directory")
    p.add_argument("--output_dir", required=True, help="Where to write conformal artefacts")
    p.add_argument("--alpha", type=float, default=0.1, help="Mis-coverage rate (default 0.1 ≈ 90% coverage)")
    p.add_argument("--calibration_frac", type=float, default=0.5, help="Fraction of hold-out data for calibration")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cv_folds", type=int, default=1, help="Number of CV folds (≥2 triggers CV+ mode; 1 keeps split CP)")
    p.add_argument("--cv_epochs", type=int, default=50, help="Training epochs per CV fold (CV+ mode)")
    p.add_argument("--cv_batch_size", type=int, default=256, help="Batch size per CV fold (CV+ mode)")
    p.add_argument("--verbose", type=int, default=0)
    return p


def main() -> None:
    args = _build_arg_parser().parse_args()

    # Robust logging – console + file
    output_dir_path = Path(args.output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)
    log_file = output_dir_path / f"conformal_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, mode="w"),
        ],
    )
    logging.getLogger(__name__).info("Logging to %s", log_file)

    if args.cv_folds and args.cv_folds > 1:
        run_conformal_cv_plus(
            model_dir=args.model_dir,
            output_dir=args.output_dir,
            alpha=args.alpha,
            cv_folds=args.cv_folds,
            epochs=args.cv_epochs,
            batch_size=args.cv_batch_size,
            seed=args.seed,
            verbose=args.verbose,
        )
    else:
        run_conformal(
            model_dir=args.model_dir,
            output_dir=args.output_dir,
            alpha=args.alpha,
            calibration_frac=args.calibration_frac,
            seed=args.seed,
            verbose=args.verbose,
        )


if __name__ == "__main__":
    main()
