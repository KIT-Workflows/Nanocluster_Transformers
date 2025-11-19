from __future__ import annotations

"""Fine-tune only the MLP head of a previously trained FT-Transformer.

The script loads a full-epoch model saved by ``train_from_hparams`` (or any
other compatible save_with_hyperparameters call), freezes all transformer and
tokenizer layers, compiles a new optimiser, and trains the MLP head on the
smaller *fine-tuning* dataset returned by ``create_datasets``.

It writes the fine-tuned model to a new directory and keeps logs/history.
"""

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Tuple, List, Optional, Literal

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split, KFold, GroupKFold
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt
import shap

from engine.data.datasets_creation import create_datasets
from engine.data.data_types import TabularData
from engine.modeling.ft_transformer import FeatureTokenizerTransformer
from engine.config import config as cfg
from engine.data.chem_groups import make_alloy_groups

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _freeze_transformer(model: FeatureTokenizerTransformer) -> None:
    """Freeze tokenizer + transformer blocks; leave MLP & output layer trainable."""
    model.tokenizer.trainable = False
    for blk in getattr(model, "transformer_blocks", []):
        blk.trainable = False
    # Flatten layer should be frozen as it's bridging tokens → vector
    model.flatten.trainable = False
    # Leave mlp_layers + output_layer trainable (default).


def seed_everything(seed: int) -> None:
    import random, os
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

def finetune_mlp(
    base_model_dir: Path | str,
    output_dir: Path | str,
    *,
    epochs: int = 50,
    batch_size: int = 128,
    learning_rate: float = 1e-4,
    validation_frac: float = 0.1,
    seed: int = 42,
    patience: int = 10,
    verbose: int = 1,
) -> Path:
    """Fine-tune the MLP head of a pretrained model.

    Parameters
    ----------
    base_model_dir : str | Path
        Directory produced by ``save_with_hyperparameters``.
    output_dir : str | Path
        Where to save the fine-tuned model.
    epochs, batch_size, learning_rate : training hyper-parameters.
    validation_frac : fraction of pool to reserve for validation.
    seed : random seed.
    patience : early-stopping patience.
    verbose : Keras verbosity.
    """
    seed_everything(seed)

    # ---------------------------------------------------------------------
    # Load model
    # ---------------------------------------------------------------------
    logger.info("Loading base model from %s", base_model_dir)
    model = FeatureTokenizerTransformer.load_from_saved(str(base_model_dir))

    # ---------------------------------------------------------------------
    # Freeze layers except MLP head
    # ---------------------------------------------------------------------
    _freeze_transformer(model)

    logger.info("Frozen layers except MLP head. Trainable params: %d", model.count_params())

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=model.loss if hasattr(model, "loss") and model.loss is not None else "mean_squared_error",
        metrics=["mean_absolute_error"],
    )

    # ---------------------------------------------------------------------
    # Data
    # ---------------------------------------------------------------------
    pipeline_data = create_datasets(use_enriched_cache=True)
    finetune_data = pipeline_data.finetuning

    X_pool = finetune_data.X
    y_pool = finetune_data.y

    train_idx, val_idx = train_test_split(
        np.arange(X_pool.shape[0]), test_size=validation_frac, random_state=seed, shuffle=True
    )

    X_train_tab = X_pool.get_subset(train_idx)
    X_val_tab = X_pool.get_subset(val_idx)

    X_train = X_train_tab.to_model_input()
    X_val = X_val_tab.to_model_input()
    y_train = y_pool.iloc[train_idx].to_numpy()
    y_val = y_pool.iloc[val_idx].to_numpy()

    logger.info("Fine-tune shapes: X_train_cat=%s, X_train_cont=%s, y=%s",
                X_train["categorical"].shape, X_train["continuous"].shape, y_train.shape)

    early_stop = tf.keras.callbacks.EarlyStopping(patience=patience, restore_best_weights=True)

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        verbose=verbose,
        callbacks=[early_stop],
        shuffle=False,
    )

    # ---------------------------------------------------------------------
    # Save fine-tuned model
    # ---------------------------------------------------------------------
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_with_hyperparameters(str(output_dir))

    with (output_dir / "finetune_history.json").open("w") as f:
        json.dump({k: [float(x) for x in v] for k, v in history.history.items()}, f, indent=2)

    logger.info("Fine-tuned model saved to %s", output_dir)
    return output_dir


# ---------------------------------------------------------------------------
# Fine-tune + CV+ conformal in one step
# ---------------------------------------------------------------------------

def _compute_empirical_quantile(values: np.ndarray, q: float) -> float:
    """Compute empirical quantile with coverage-safe method.

    Uses NumPy's 'method="higher"' when available (NumPy >= 1.22),
    otherwise falls back to legacy 'interpolation="higher"'.
    """
    try:
        return float(np.quantile(values, q, method="higher"))  # type: ignore[arg-type]
    except TypeError:
        # NumPy < 1.22
        return float(np.quantile(values, q, interpolation="higher"))


def _inverse_transform_matrix(scaler, matrix: np.ndarray) -> np.ndarray:
    """Inverse-transform a 2-D matrix using a fitted scaler in a safe way."""
    return scaler.inverse_transform(matrix)


def finetune_and_cv_plus(
    base_model_dir: Path | str,
    cp_output_dir: Path | str,
    *,
    alpha: float = 0.1,
    cv_folds: int = 5,
    epochs: int = 50,
    batch_size: int = 128,
    learning_rate: float = 1e-4,
    patience: int = 10,
    seed: int = 42,
    verbose: int = 1,
    score: Literal["per_component", "l_inf"] = "per_component",
    mode: Literal["fast", "strict"] = "fast",
    mondrian: Literal["none", "y_pred_decile", "ood_decile", "mixed"] = "none",
    mondrian_bins: int = 5,
    mondrian_min_bin_size: int = 10,
    mondrian_outputs_ood: Optional[List[int]] = None,
    freeze_backbone: bool = True,
    deploy_model_dir: Optional[Path | str] = None,
    deploy_epochs: Optional[int] = None,
    deploy_batch_size: Optional[int] = None,
) -> Path:
    """Fine-tune the MLP head with K-fold CV and produce CV+ conformal intervals.

    This performs, for each fold, head-only fine-tuning on the finetuning pool,
    collects validation residuals and holdout predictions, and aggregates them
    into conformal intervals on the external holdout. Optionally retrains a
    single deployable head on the full finetuning pool after CV.

    Parameters
    ----------
    base_model_dir : str | Path
        Directory of the pretrained/fully-trained model to warm-start from.
    cp_output_dir : str | Path
        Directory to write CP artefacts (CSV + JSON).
    alpha : float, default 0.1
        Mis-coverage rate.
    cv_folds : int, default 5
        Number of CV folds (K). Must be >= 2.
    epochs, batch_size, learning_rate, patience : training hyper-parameters
        Applied per fold. Early-stopping monitors training loss.
    score : {"per_component", "l_inf"}
        Residual scoring. "per_component": CP per output dimension.
        "l_inf": single width via max residual across outputs (joint coverage heuristic).
    mode : {"fast", "strict"}
        "fast": pooled-residual quantile + median-of-folds predictions.
        "strict": per-sample lower/upper as quantiles over {ŷ_k(x) ± r_i,k} across folds.
        Note: strict is implemented for per-component score; l_inf uses fast mode.
    freeze_backbone : bool, default True
        If True, freeze tokenizer/transformer/flatten and train only the MLP head.
    deploy_model_dir : optional str | Path
        If provided, after CV the head is refit once on the full finetuning pool
        (with the backbone frozen) and saved here.
    deploy_epochs, deploy_batch_size : optional ints
        Overrides for the final deploy fit; fall back to epochs/batch_size if None.

    Returns
    -------
    Path
        Path to the directory containing CP artefacts (``cp_output_dir``).
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    if cv_folds < 2:
        raise ValueError("cv_folds must be >= 2 for CV+.")

    # Reproducibility
    seed_everything(seed)

    base_model_dir = Path(base_model_dir)
    cp_output_dir = Path(cp_output_dir)
    cp_output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Starting fine-tune + CV+ conformal: base_model=%s, cp_out=%s", base_model_dir, cp_output_dir)
    logger.info(
        "alpha=%.3f, cv_folds=%d, epochs=%d, batch_size=%d, mode=%s, score=%s, mondrian=%s, bins=%d, min_bin=%d, ood_outputs=%s",
        alpha, cv_folds, epochs, batch_size, mode, score, mondrian, mondrian_bins, mondrian_min_bin_size, mondrian_outputs_ood,
    )

    # ---------------------------------------------------------------------
    # Data
    # ---------------------------------------------------------------------
    pipeline_data = create_datasets(use_enriched_cache=True)
    finetune_data = pipeline_data.finetuning
    holdout_data = pipeline_data.holdout

    X_pool_tab = finetune_data.X
    y_pool_scaled_df = finetune_data.y

    X_test_tab = holdout_data.X
    y_test_scaled_df = holdout_data.y

    # Arrays
    y_pool_scaled = y_pool_scaled_df.to_numpy()
    y_test_scaled = y_test_scaled_df.to_numpy()

    X_test = X_test_tab.to_model_input()

    n_outputs = y_test_scaled.shape[1]
    logger.info("Finetuning pool: %d rows, Holdout: %d rows, Outputs: %d",
                X_pool_tab.shape[0], X_test_tab.shape[0], n_outputs)

    # ---------------------------------------------------------------------
    # K-fold loop: train head-only per fold, collect residuals and predictions
    # ---------------------------------------------------------------------
    element_cols = getattr(cfg, 'ALLOY_ELEMENT_COLS', None)
    if element_cols is not None and all(col in X_pool_tab.data.columns for col in element_cols):
        groups_pool = make_alloy_groups(X_pool_tab.data, element_cols)
        splitter = GroupKFold(n_splits=cv_folds).split(X_pool_tab.data, y_pool_scaled, groups=groups_pool)
        logger.info("Using GroupKFold with element columns: %s", element_cols)
    else:
        splitter = KFold(n_splits=cv_folds, shuffle=True, random_state=seed).split(np.arange(X_pool_tab.shape[0]))
        logger.info("Using standard KFold (no grouping columns found)")

    residuals_list: List[np.ndarray] = []  # each: (n_val_k, n_outputs) or (n_val_k,) for l_inf
    y_val_pred_list: List[np.ndarray] = []  # only for per_component
    y_test_preds_per_fold: List[np.ndarray] = []  # each: (n_test, n_outputs)
    ood_val_scores_list: List[np.ndarray] = []

    # Global OOD model if needed
    iso_global: Optional[IsolationForest] = None
    if mondrian in ("ood_decile", "mixed"):
        try:
            iso_global = IsolationForest(n_estimators=200, contamination='auto', random_state=seed)
            iso_global.fit(X_pool_tab.data)
        except Exception:
            iso_global = None

    for fold, (train_idx, val_idx) in enumerate(splitter):
        logger.info("Fold %d/%d: train=%d, val=%d", fold + 1, cv_folds, len(train_idx), len(val_idx))

        X_train_tab = X_pool_tab.get_subset(train_idx)
        X_val_tab = X_pool_tab.get_subset(val_idx)

        X_train = X_train_tab.to_model_input()
        X_val = X_val_tab.to_model_input()

        y_train = y_pool_scaled[train_idx]
        y_val = y_pool_scaled[val_idx]

        # Load model and (optionally) freeze backbone
        model = FeatureTokenizerTransformer.load_from_saved(str(base_model_dir))
        if freeze_backbone:
            _freeze_transformer(model)

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss=model.loss if hasattr(model, "loss") and model.loss is not None else "mean_squared_error",
            metrics=["mean_absolute_error"],
        )

        early_stop = tf.keras.callbacks.EarlyStopping(
            monitor="loss", patience=patience, restore_best_weights=True
        )

        model.fit(
            X_train,
            y_train,
            epochs=epochs,
            batch_size=batch_size,
            verbose=verbose,
            callbacks=[early_stop],
            shuffle=False,
        )

        # Predictions
        y_val_pred = model.predict(X_val, verbose=verbose)
        y_test_pred = model.predict(X_test, verbose=verbose)

        # Ensure 2-D
        if y_val_pred.ndim == 1:
            y_val_pred = y_val_pred[:, None]
            y_test_pred = y_test_pred[:, None]
            y_val = y_val[:, None]

        if score == "per_component":
            residuals = np.abs(y_val - y_val_pred)  # shape (n_val, n_outputs)
            y_val_pred_list.append(y_val_pred)
        elif score == "l_inf":
            residuals = np.max(np.abs(y_val - y_val_pred), axis=1)  # shape (n_val,)
        else:
            raise ValueError(f"Unknown score option: {score}")

        residuals_list.append(residuals)
        y_test_preds_per_fold.append(y_test_pred)

        if iso_global is not None:
            try:
                val_scores = -iso_global.decision_function(X_val_tab.data)
                ood_val_scores_list.append(val_scores)
            except Exception:
                pass

        # Clear session to free memory between folds
        tf.keras.backend.clear_session()

    # ---------------------------------------------------------------------
    # Aggregate residuals and predictions to build intervals
    # ---------------------------------------------------------------------
    preds_stack = np.stack(y_test_preds_per_fold, axis=2)  # (n_test, n_outputs, cv_folds)
    y_test_pred_median = np.median(preds_stack, axis=2)    # (n_test, n_outputs)

    if score == "per_component":
        residuals_all = np.concatenate(residuals_list, axis=0)  # (sum n_val, n_outputs)
        y_val_pred_all = np.concatenate(y_val_pred_list, axis=0)
        ood_val_all = np.concatenate(ood_val_scores_list, axis=0) if ood_val_scores_list else None
    else:  # l_inf
        residuals_all = np.concatenate(residuals_list, axis=0)  # (sum n_val,)

    if mode == "fast" or (mode == "strict" and score == "l_inf"):
        # Pooled residual quantile + median prediction
        if score == "per_component":
            # Pre-allocate containers
            lower_scaled = np.empty_like(y_test_pred_median)
            upper_scaled = np.empty_like(y_test_pred_median)

            if mondrian == "y_pred_decile" or (mondrian == "mixed" and (mondrian_outputs_ood is None)):
                for j in range(n_outputs):
                    cal_preds = y_val_pred_all[:, j]
                    cal_resid = residuals_all[:, j]
                    try:
                        edges = np.quantile(cal_preds, np.linspace(0, 1, mondrian_bins + 1))
                    except Exception:
                        edges = np.array([np.min(cal_preds), np.max(cal_preds)])
                    edges = np.unique(edges)
                    if edges.size < 3:
                        qg = _compute_empirical_quantile(cal_resid, 1 - alpha)
                        lower_scaled[:, j] = y_test_pred_median[:, j] - qg
                        upper_scaled[:, j] = y_test_pred_median[:, j] + qg
                        continue
                    cal_bins = np.digitize(cal_preds, edges[1:-1], right=True)
                    q_per_bin: List[float] = []
                    for b in range(edges.size - 1):
                        mask = cal_bins == b
                        if np.sum(mask) >= mondrian_min_bin_size:
                            q_b = _compute_empirical_quantile(cal_resid[mask], 1 - alpha)
                        else:
                            q_b = np.nan
                        q_per_bin.append(q_b)
                    q_global = _compute_empirical_quantile(cal_resid, 1 - alpha)
                    q_per_bin = [float(q) if np.isfinite(q) else q_global for q in q_per_bin]
                    q_per_bin_arr = np.array(q_per_bin)
                    test_bins = np.digitize(y_test_pred_median[:, j], edges[1:-1], right=True)
                    q_test = q_per_bin_arr[test_bins]
                    lower_scaled[:, j] = y_test_pred_median[:, j] - q_test
                    upper_scaled[:, j] = y_test_pred_median[:, j] + q_test

            elif mondrian == "mixed" and mondrian_outputs_ood is not None:
                # Mixed: outputs in 'mondrian_outputs_ood' use OOD deciles, others use y_pred deciles
                # Compute OOD scores for test if needed
                if iso_global is not None:
                    try:
                        ood_test = -iso_global.decision_function(X_test_tab.data)
                    except Exception:
                        ood_test = np.linalg.norm(y_test_pred_median, axis=1)
                else:
                    ood_test = np.linalg.norm(y_test_pred_median, axis=1)

                # Prepare OOD edges if we have validation OOD
                if ood_val_all is not None:
                    try:
                        ood_edges = np.quantile(ood_val_all, np.linspace(0, 1, max(3, mondrian_bins) + 1))
                    except Exception:
                        ood_edges = np.array([np.min(ood_val_all), np.max(ood_val_all)])
                    ood_edges = np.unique(ood_edges)
                else:
                    ood_edges = np.array([])

                for j in range(n_outputs):
                    cal_resid = residuals_all[:, j]
                    if j in mondrian_outputs_ood and ood_edges.size >= 3 and ood_val_all is not None:
                        val_bins = np.digitize(ood_val_all, ood_edges[1:-1], right=True)
                        test_bins = np.digitize(ood_test, ood_edges[1:-1], right=True)
                        q_bins: List[float] = []
                        for b in range(ood_edges.size - 1):
                            mask = val_bins == b
                            if np.sum(mask) >= mondrian_min_bin_size:
                                q_b = _compute_empirical_quantile(cal_resid[mask], 1 - alpha)
                            else:
                                q_b = np.nan
                            q_bins.append(q_b)
                        q_global = _compute_empirical_quantile(cal_resid, 1 - alpha)
                        q_bins = [float(q) if np.isfinite(q) else q_global for q in q_bins]
                        q_bins_arr = np.array(q_bins)
                        q_test = q_bins_arr[test_bins]
                        lower_scaled[:, j] = y_test_pred_median[:, j] - q_test
                        upper_scaled[:, j] = y_test_pred_median[:, j] + q_test
                    else:
                        # Fallback to y_pred deciles for this output
                        cal_preds = y_val_pred_all[:, j]
                        try:
                            edges = np.quantile(cal_preds, np.linspace(0, 1, mondrian_bins + 1))
                        except Exception:
                            edges = np.array([np.min(cal_preds), np.max(cal_preds)])
                        edges = np.unique(edges)
                        if edges.size < 3:
                            qg = _compute_empirical_quantile(cal_resid, 1 - alpha)
                            lower_scaled[:, j] = y_test_pred_median[:, j] - qg
                            upper_scaled[:, j] = y_test_pred_median[:, j] + qg
                            continue
                        cal_bins = np.digitize(cal_preds, edges[1:-1], right=True)
                        q_per_bin: List[float] = []
                        for b in range(edges.size - 1):
                            mask = cal_bins == b
                            if np.sum(mask) >= mondrian_min_bin_size:
                                q_b = _compute_empirical_quantile(cal_resid[mask], 1 - alpha)
                            else:
                                q_b = np.nan
                            q_per_bin.append(q_b)
                        q_global = _compute_empirical_quantile(cal_resid, 1 - alpha)
                        q_per_bin = [float(q) if np.isfinite(q) else q_global for q in q_per_bin]
                        q_per_bin_arr = np.array(q_per_bin)
                        test_bins = np.digitize(y_test_pred_median[:, j], edges[1:-1], right=True)
                        q_test = q_per_bin_arr[test_bins]
                        lower_scaled[:, j] = y_test_pred_median[:, j] - q_test
                        upper_scaled[:, j] = y_test_pred_median[:, j] + q_test

            elif mondrian == "ood_decile":
                # Pure OOD decile for all outputs
                if iso_global is not None:
                    try:
                        ood_test = -iso_global.decision_function(X_test_tab.data)
                    except Exception:
                        ood_test = np.linalg.norm(y_test_pred_median, axis=1)
                else:
                    ood_test = np.linalg.norm(y_test_pred_median, axis=1)

                if ood_val_all is not None:
                    try:
                        ood_edges = np.quantile(ood_val_all, np.linspace(0, 1, max(3, mondrian_bins) + 1))
                    except Exception:
                        ood_edges = np.array([np.min(ood_val_all), np.max(ood_val_all)])
                    ood_edges = np.unique(ood_edges)
                else:
                    ood_edges = np.array([])

                for j in range(n_outputs):
                    cal_resid = residuals_all[:, j]
                    if ood_edges.size >= 3 and ood_val_all is not None:
                        val_bins = np.digitize(ood_val_all, ood_edges[1:-1], right=True)
                        test_bins = np.digitize(ood_test, ood_edges[1:-1], right=True)
                        q_bins: List[float] = []
                        for b in range(ood_edges.size - 1):
                            mask = val_bins == b
                            if np.sum(mask) >= mondrian_min_bin_size:
                                q_b = _compute_empirical_quantile(cal_resid[mask], 1 - alpha)
                            else:
                                q_b = np.nan
                            q_bins.append(q_b)
                        q_global = _compute_empirical_quantile(cal_resid, 1 - alpha)
                        q_bins = [float(q) if np.isfinite(q) else q_global for q in q_bins]
                        q_bins_arr = np.array(q_bins)
                        q_test = q_bins_arr[test_bins]
                        lower_scaled[:, j] = y_test_pred_median[:, j] - q_test
                        upper_scaled[:, j] = y_test_pred_median[:, j] + q_test
                    else:
                        qg = _compute_empirical_quantile(cal_resid, 1 - alpha)
                        lower_scaled[:, j] = y_test_pred_median[:, j] - qg
                        upper_scaled[:, j] = y_test_pred_median[:, j] + qg

            else:
                # Global per-output
                q_vec = np.array([
                    _compute_empirical_quantile(residuals_all[:, j], 1 - alpha)
                    for j in range(n_outputs)
                ])[None, :]  # shape (1, n_outputs)
                lower_scaled = y_test_pred_median - q_vec
                upper_scaled = y_test_pred_median + q_vec

        else:  # l_inf: single q
            q_inf = _compute_empirical_quantile(residuals_all, 1 - alpha)
            lower_scaled = y_test_pred_median - q_inf
            upper_scaled = y_test_pred_median + q_inf
    elif mode == "strict" and score == "per_component":
        # Lower/upper per sample from union of {ŷ_k(x) ± r_i,k}
        n_test = y_test_pred_median.shape[0]
        lower_scaled = np.empty_like(y_test_pred_median)
        upper_scaled = np.empty_like(y_test_pred_median)

        # Prepare flatten of residuals per fold
        for j in range(n_outputs):
            # Accumulate candidates across folds
            lower_cands_all: List[np.ndarray] = []  # each (n_test, n_val_k)
            upper_cands_all: List[np.ndarray] = []
            for k, r_k in enumerate(residuals_list):
                # r_k shape: (n_val_k, n_outputs)
                r_k_j = r_k[:, j]
                yk = preds_stack[:, j, k]  # (n_test,)
                # Broadcast to (n_test, n_val_k)
                lower_cands_all.append(yk[:, None] - r_k_j[None, :])
                upper_cands_all.append(yk[:, None] + r_k_j[None, :])

            lower_cands = np.concatenate(lower_cands_all, axis=1)
            upper_cands = np.concatenate(upper_cands_all, axis=1)

            # Quantiles row-wise
            # Use np.quantile with axis=1; method='higher' for coverage safety
            try:
                lower_scaled[:, j] = np.quantile(lower_cands, alpha, axis=1, method="higher")  # type: ignore[arg-type]
                upper_scaled[:, j] = np.quantile(upper_cands, 1 - alpha, axis=1, method="higher")  # type: ignore[arg-type]
            except TypeError:
                lower_scaled[:, j] = np.quantile(lower_cands, alpha, axis=1, interpolation="higher")
                upper_scaled[:, j] = np.quantile(upper_cands, 1 - alpha, axis=1, interpolation="higher")
    else:
        raise ValueError(f"Unsupported combination mode={mode}, score={score}")

    # Coverage metrics in scaled space (same either way)
    if score == "per_component":
        coverages = [
            float(np.mean((y_test_scaled[:, j] >= lower_scaled[:, j]) & (y_test_scaled[:, j] <= upper_scaled[:, j])))
            for j in range(n_outputs)
        ]
    else:  # l_inf: joint coverage heuristic via a single band
        in_band = np.all((y_test_scaled >= lower_scaled) & (y_test_scaled <= upper_scaled), axis=1)
        cov = float(np.mean(in_band))
        coverages = [cov for _ in range(n_outputs)]

    # ---------------------------------------------------------------------
    # Convert to original units and save artefacts
    # ---------------------------------------------------------------------
    scaler = pipeline_data.target_scaler
    y_test_true_orig = _inverse_transform_matrix(scaler, y_test_scaled.copy())
    y_test_pred_orig = _inverse_transform_matrix(scaler, y_test_pred_median.copy())
    lower_orig = _inverse_transform_matrix(scaler, lower_scaled.copy())
    upper_orig = _inverse_transform_matrix(scaler, upper_scaled.copy())

    intervals_records: List[Dict[str, Any]] = []
    for i in range(y_test_true_orig.shape[0]):
        for j in range(n_outputs):
            intervals_records.append({
                "sample_index": int(i),
                "output_dim": int(j),
                "y_true": float(y_test_true_orig[i, j]),
                "y_pred": float(y_test_pred_orig[i, j]),
                "lower": float(lower_orig[i, j]),
                "upper": float(upper_orig[i, j]),
            })

    intervals_df = pd.DataFrame(intervals_records)
    intervals_path = cp_output_dir / "conformal_intervals.csv"
    intervals_df.to_csv(intervals_path, index=False)

    summary = {
        "alpha": float(alpha),
        "cv_folds": int(cv_folds),
        "mode": mode,
        "score": score,
        "calibration_size": int(sum(r.shape[0] if r.ndim == 2 else r.shape[0] for r in residuals_list)),
        "test_size": int(y_test_true_orig.shape[0]),
        "per_output_coverage": coverages,
        "mean_coverage": float(np.mean(coverages)),
        "units": "original",
        "intervals_csv": str(intervals_path),
    }
    with (cp_output_dir / "conformal_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)
    logger.info("CV+ conformal complete. Mean coverage = %.3f (units=original)", summary["mean_coverage"])

    # -----------------------------------------------------------------
    # Coverage sanity check – warn if deviates significantly from target
    # -----------------------------------------------------------------
    target_coverage = 1 - alpha
    if abs(summary["mean_coverage"] - target_coverage) > 0.05:
        logger.warning(
            "Empirical mean coverage %.3f differs from target %.3f by more than 5%%.",
            summary["mean_coverage"], target_coverage,
        )

    # ---------------------------------------------------------------------
    # Optional: fit a single deployable head on full finetuning pool
    # ---------------------------------------------------------------------
    if deploy_model_dir is not None:
        deploy_model_dir = Path(deploy_model_dir)
        deploy_model_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Training deployable head on full finetuning pool → %s", deploy_model_dir)

        model = FeatureTokenizerTransformer.load_from_saved(str(base_model_dir))
        if freeze_backbone:
            _freeze_transformer(model)

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss=model.loss if hasattr(model, "loss") and model.loss is not None else "mean_squared_error",
            metrics=["mean_absolute_error"],
        )

        X_full = X_pool_tab.to_model_input()
        y_full = y_pool_scaled

        es = tf.keras.callbacks.EarlyStopping(monitor="loss", patience=patience, restore_best_weights=True)

        model.fit(
            X_full,
            y_full,
            epochs=deploy_epochs or epochs,
            batch_size=deploy_batch_size or batch_size,
            verbose=verbose,
            callbacks=[es],
            shuffle=False,
        )

        model.save_with_hyperparameters(str(deploy_model_dir))
        logger.info("Deployable model saved to %s", deploy_model_dir)

    return cp_output_dir


# ---------------------------------------------------------------------------
# Fine-tune + CV+ conformal + per-fold SHAP explanations
# ---------------------------------------------------------------------------

def _compute_empirical_quantile(values: np.ndarray, q: float) -> float:
    """Compute empirical quantile with coverage-safe method.

    Uses NumPy's 'method="higher"' when available (NumPy >= 1.22),
    otherwise falls back to legacy 'interpolation="higher"'.
    """
    try:
        return float(np.quantile(values, q, method="higher"))  # type: ignore[arg-type]
    except TypeError:
        # NumPy < 1.22
        return float(np.quantile(values, q, interpolation="higher"))


def _inverse_transform_matrix(scaler, matrix: np.ndarray) -> np.ndarray:
    """Inverse-transform a 2-D matrix using a fitted scaler in a safe way."""
    return scaler.inverse_transform(matrix)


def finetune_cv_cp_shap(
    base_model_dir: Path | str,
    cp_output_dir: Path | str,
    shap_output_dir: Path | str,
    *,
    run_shap: bool = True,
    alpha: float = 0.1,
    cv_folds: int = 5,
    epochs: int = 50,
    batch_size: int = 128,
    learning_rate: float | None = None,
    patience: int = 10,
    seed: int = 42,
    verbose: int = 1,
    score: Literal["per_component", "l_inf"] = "l_inf",
    mode: Literal["fast", "strict"] = "fast",
    background_size: int = 256,
    shap_sample_size: int = 0,
    mondrian: Literal["none", "y_pred_decile", "ood_decile", "mixed"] = "none",
    mondrian_bins: int = 5,
    mondrian_min_bin_size: int = 10,
    mondrian_outputs_ood: Optional[List[int]] = None,
    freeze_backbone: bool = True,
    deploy_model_dir: Optional[Path | str] = None,
    deploy_epochs: Optional[int] = None,
    deploy_batch_size: Optional[int] = None,
    topk: int = 20,
) -> Tuple[Path, Path]:
    """Run CV+ conformal **and** per-fold SHAP explanations, then aggregate.

    This wraps :func:`finetune_and_cv_plus`'s logic with additional SHAP runs.

    Parameters
    ----------
    base_model_dir : str | Path
        Directory of the pretrained model to warm-start from.
    cp_output_dir : str | Path
        Directory where CP artefacts will be written.
    shap_output_dir : str | Path
        Directory to write SHAP artefacts (one sub-dir per run).
    background_size : int, default 256
        Number of background samples for SHAP.
    shap_sample_size : int, default 0 (all)
        Number of samples to explain per split (0 = all rows).
    topk : int, default 20
        k for top-k overlap computation in the SHAP summary.

    Returns
    -------
    (Path, Path)
        Tuple of (cp_output_dir, shap_output_dir).
    """

    # ---------------------------------------------------------------------
    # Prepare directories & RNG
    # ---------------------------------------------------------------------
    cp_output_dir = Path(cp_output_dir)
    shap_output_dir = Path(shap_output_dir)
    cp_output_dir.mkdir(parents=True, exist_ok=True)
    shap_output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Starting fine-tune + CV+ CP + per-fold SHAP: base_model=%s", base_model_dir)

    # ---------------------------------------------------------------------
    # Data – load once outside the CV loop
    # ---------------------------------------------------------------------
    pipeline_data = create_datasets(use_enriched_cache=True)
    finetune_data = pipeline_data.finetuning
    holdout_data = pipeline_data.holdout

    X_pool_tab = finetune_data.X
    y_pool_scaled_df = finetune_data.y

    X_test_tab = holdout_data.X
    y_test_scaled_df = holdout_data.y

    # Arrays for CP logic
    y_pool_scaled = y_pool_scaled_df.to_numpy()
    y_test_scaled = y_test_scaled_df.to_numpy()
    X_test = X_test_tab.to_model_input()

    n_outputs = y_test_scaled.shape[1]

    seed_everything(seed)
    rng = np.random.default_rng(seed)

    # ---------------------------------------------------------------------
    # If SHAP is disabled, run only CP aggregation path and return
    # ---------------------------------------------------------------------
    if not run_shap:
        logger.info("run_shap=False → Skipping per-fold SHAP and running CP only")
        # Use provided LR if available, otherwise fall back to default
        lr = learning_rate if learning_rate is not None else 1e-4
        _ = finetune_and_cv_plus(
            base_model_dir=base_model_dir,
            cp_output_dir=cp_output_dir,
            alpha=alpha,
            cv_folds=cv_folds,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=lr,
            patience=patience,
            seed=seed,
            verbose=verbose,
            score=score,
            mode=mode,
            mondrian=mondrian,
            mondrian_bins=mondrian_bins,
            mondrian_min_bin_size=mondrian_min_bin_size,
            mondrian_outputs_ood=mondrian_outputs_ood,
            freeze_backbone=freeze_backbone,
            deploy_model_dir=deploy_model_dir,
            deploy_epochs=deploy_epochs,
            deploy_batch_size=deploy_batch_size,
        )
        return cp_output_dir, shap_output_dir

    # ---------------------------------------------------------------------
    # SHAP: sample a *common* background subset for all folds
    # ---------------------------------------------------------------------
    if background_size > 0 and X_pool_tab.shape[0] > background_size:
        bg_idx = rng.choice(X_pool_tab.shape[0], size=background_size, replace=False)
    else:
        bg_idx = np.arange(X_pool_tab.shape[0])
    background_tab = X_pool_tab.get_subset(bg_idx)  # same data subset for all folds

    # Get target names for labelling outputs
    target_names = y_pool_scaled_df.columns.to_list()

    # Containers to collect per-fold SHAP importances, keyed by target
    finetune_shap_dict: Dict[str, List[np.ndarray]] = {name: [] for name in target_names}
    holdout_shap_dict: Dict[str, List[np.ndarray]] = {name: [] for name in target_names}

    # ---------------------------------------------------------------------
    # CV loop identical to finetune_and_cv_plus except for SHAP additions
    # ---------------------------------------------------------------------
    element_cols = getattr(cfg, 'ALLOY_ELEMENT_COLS', None)
    if element_cols is not None and all(col in X_pool_tab.data.columns for col in element_cols):
        groups_pool = make_alloy_groups(X_pool_tab.data, element_cols)
        shap_splitter = GroupKFold(n_splits=cv_folds).split(X_pool_tab.data, y_pool_scaled, groups=groups_pool)
        logger.info("[SHAP] Using GroupKFold with element columns: %s", element_cols)
    else:
        shap_splitter = KFold(n_splits=cv_folds, shuffle=True, random_state=seed).split(np.arange(X_pool_tab.shape[0]))
        logger.info("[SHAP] Using standard KFold (no grouping columns found)")

    # For CP residual aggregation
    residuals_list: List[np.ndarray] = []
    y_val_pred_list: List[np.ndarray] = []
    y_test_preds_per_fold: List[np.ndarray] = []
    ood_val_scores_list: List[np.ndarray] = []

    iso_global: Optional[IsolationForest] = None
    if mondrian in ("ood_decile", "mixed"):
        try:
            iso_global = IsolationForest(n_estimators=200, contamination="auto", random_state=seed)
            iso_global.fit(X_pool_tab.data)
        except ValueError as e:
            logger.warning("IsolationForest fit failed (possibly due to too few samples): %s", e)
            iso_global = None

    # Import SHAP helpers lazily to avoid circular deps
    from engine.analysis.shap_analysis import _aggregate_shap_values, _create_prediction_model
    

    for fold, (train_idx, val_idx) in enumerate(shap_splitter):
        logger.info("CV fold %d/%d", fold + 1, cv_folds)

        # --------------------------------------------------------------
        # Prepare data splits for model training
        # --------------------------------------------------------------
        X_train_tab = X_pool_tab.get_subset(train_idx)
        X_val_tab = X_pool_tab.get_subset(val_idx)
        X_train = X_train_tab.to_model_input()
        X_val = X_val_tab.to_model_input()
        y_train = y_pool_scaled[train_idx]
        y_val = y_pool_scaled[val_idx]

        # --------------------------------------------------------------
        # Load and (optionally) freeze model
        # --------------------------------------------------------------
        model = FeatureTokenizerTransformer.load_from_saved(str(base_model_dir))
        if freeze_backbone:
            _freeze_transformer(model)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=(learning_rate if learning_rate is not None else 1e-4)),
            loss=model.loss if hasattr(model, "loss") and model.loss is not None else "mean_squared_error",
            metrics=["mean_absolute_error"],
        )

        early_stop = tf.keras.callbacks.EarlyStopping(monitor="loss", patience=patience, restore_best_weights=True)
        model.fit(
            X_train,
            y_train,
            epochs=epochs,
            batch_size=batch_size,
            verbose=verbose,
        callbacks=[early_stop],
        shuffle=False,
        )

        # --------------------------------------------------------------
        # CP residuals & predictions (same as original implementation)
        # --------------------------------------------------------------
        y_val_pred = model.predict(X_val, verbose=verbose)
        y_test_pred = model.predict(X_test, verbose=verbose)
        if y_val_pred.ndim == 1:
            y_val_pred = y_val_pred[:, None]
            y_test_pred = y_test_pred[:, None]
            y_val = y_val[:, None]

        if score == "per_component":
            residuals = np.abs(y_val - y_val_pred)
            y_val_pred_list.append(y_val_pred)
        elif score == "l_inf":
            residuals = np.max(np.abs(y_val - y_val_pred), axis=1)
        else:
            raise ValueError(f"Unknown score option: {score}")
        residuals_list.append(residuals)
        y_test_preds_per_fold.append(y_test_pred)

        if iso_global is not None:
            try:
                val_scores = -iso_global.decision_function(X_val_tab.data)
                ood_val_scores_list.append(val_scores)
            except ValueError as e:
                logger.warning("IsolationForest decision_function failed: %s", e)
                pass

        # --------------------------------------------------------------
        # SHAP explanations for this fold
        # --------------------------------------------------------------
        # Tokenize background with this fold's model tokenizer
        background_tokens_np = model.tokenizer(background_tab.to_model_input()).numpy()
        
        prediction_model = _create_prediction_model(model)
        explainer = shap.GradientExplainer(prediction_model, background_tokens_np)

        # Get SHAP values for the finetune pool and holdout
        fin_tab = X_pool_tab.get_subset(np.concatenate([train_idx, val_idx]))
        tokens_f = model.tokenizer(fin_tab.to_model_input()).numpy()
        raw_shaps_f = explainer.shap_values(tokens_f)

        tokens_h = model.tokenizer(X_test_tab.to_model_input()).numpy()
        raw_shaps_h = explainer.shap_values(tokens_h)

        # Normalize SHAP outputs to a list[per_target ndarray]
        def _normalize_multioutput_shap(raw_vals: object, context: str) -> List[np.ndarray]:
            # Case A: SHAP already returns a list of arrays (one per output)
            if isinstance(raw_vals, list):
                if len(raw_vals) != n_outputs:
                    raise ValueError(
                        f"{context}: Expected {n_outputs} output arrays, got {len(raw_vals)} from SHAP."
                    )
                return raw_vals
            # Case B: ndarray with last axis = outputs (GradientExplainer common case)
            if hasattr(raw_vals, "ndim") and getattr(raw_vals, "ndim") == 4:
                arr = raw_vals  # type: ignore[assignment]
                if arr.shape[3] != n_outputs:  # type: ignore[attr-defined]
                    raise ValueError(
                        f"{context}: 4D SHAP array has last-dim {arr.shape[3]} but model has {n_outputs} outputs."
                    )
                return [arr[:, :, :, j] for j in range(n_outputs)]  # type: ignore[index]
            # Case C: 3D ndarray → single-output
            if hasattr(raw_vals, "ndim") and getattr(raw_vals, "ndim") == 3:
                if n_outputs != 1:
                    raise ValueError(
                        f"{context}: SHAP returned a 3D array (single-output) but model reports {n_outputs} outputs."
                    )
                return [raw_vals]  # type: ignore[list-item]
            raise TypeError(f"{context}: Unexpected SHAP return type {type(raw_vals)}")

        per_output_shaps_f = _normalize_multioutput_shap(raw_shaps_f, "finetune")
        per_output_shaps_h = _normalize_multioutput_shap(raw_shaps_h, "holdout")

        # Process and save SHAP for each target
        for target_idx, target_name in enumerate(target_names):
            logger.info("... explaining target '%s' (%d/%d)", target_name, target_idx + 1, n_outputs)

            # ------ Finetune (train+val) SHAP for this target ------
            raw_f = per_output_shaps_f[target_idx]
            feat_vals_f, feat_names = _aggregate_shap_values(raw_f, fin_tab.cat_cols, fin_tab.cont_cols)
            
            # Store raw SHAP values for plotting
            np.save(shap_output_dir / f"shap_finetune_samples_fold{fold}_target_{target_name}.npy", feat_vals_f)
            if target_idx == 0:  # Save original feature matrix only once per fold
                np.save(shap_output_dir / f"featvals_finetune_fold{fold}.npy", fin_tab.data[feat_names].to_numpy())
            # Store absolute mean for aggregation statistics
            finetune_shap_dict[target_name].append(np.abs(feat_vals_f).mean(axis=0))

            # ------ Holdout SHAP for this target ------
            raw_h = per_output_shaps_h[target_idx]
            feat_vals_h, _ = _aggregate_shap_values(raw_h, X_test_tab.cat_cols, X_test_tab.cont_cols)
            
            np.save(shap_output_dir / f"shap_holdout_samples_fold{fold}_target_{target_name}.npy", feat_vals_h)
            if target_idx == 0:  # Save original feature matrix only once per fold
                np.save(shap_output_dir / f"featvals_holdout_fold{fold}.npy", X_test_tab.data[feat_names].to_numpy())
            holdout_shap_dict[target_name].append(np.abs(feat_vals_h).mean(axis=0))

        logger.info("Saved SHAP vectors for fold %d", fold + 1)

        # Free resources between folds
        tf.keras.backend.clear_session()

    # ------------------------------------------------------------------
    # Aggregate SHAP across folds (median & IQR) for each target
    # ------------------------------------------------------------------
    
    from engine.analysis import shap_compare as sc

    feat_names = X_pool_tab.cat_cols + X_pool_tab.cont_cols

    overall_summary = {
        "cv_folds": cv_folds,
        "background_size": background_size,
        "topk_k": topk,
        "targets": {}
    }

    for target_idx, target_name in enumerate(target_names):
        logger.info("Aggregating and plotting SHAP for target: %s", target_name)

        # Stack mean SHAP values from each fold
        fin_arr = np.stack(finetune_shap_dict[target_name], axis=0)
        hold_arr = np.stack(holdout_shap_dict[target_name], axis=0)

        # Build full per-sample matrices for plotting
        fin_sample_mats = [np.load(shap_output_dir / f"shap_finetune_samples_fold{j}_target_{target_name}.npy") for j in range(cv_folds)]
        hold_sample_mats = [np.load(shap_output_dir / f"shap_holdout_samples_fold{j}_target_{target_name}.npy") for j in range(cv_folds)]
        fin_samples_full = np.concatenate(fin_sample_mats, axis=0)
        hold_samples_full = np.concatenate(hold_sample_mats, axis=0)

        # Compute aggregate statistics
        fin_median = np.median(fin_arr, axis=0)
        hold_median = np.median(hold_arr, axis=0)
        fin_iqr = np.subtract(*np.percentile(fin_arr, [75, 25], axis=0))
        hold_iqr = np.subtract(*np.percentile(hold_arr, [75, 25], axis=0))

        # Save aggregated arrays and CSV for inspection
        np.save(shap_output_dir / f"finetune_median_target_{target_name}.npy", fin_median)
        np.save(shap_output_dir / f"holdout_median_target_{target_name}.npy", hold_median)

        agg_df = pd.DataFrame({
            "feature": feat_names,
            "finetune_median": fin_median,
            "finetune_IQR": fin_iqr,
            "holdout_median": hold_median,
            "holdout_IQR": hold_iqr,
        })
        agg_df.sort_values("holdout_median", ascending=False).to_csv(
            shap_output_dir / f"shap_cv_aggregate_target_{target_name}.csv", index=False
        )

        # Compute correlation / overlap statistics
        spearman_val = sc.compute_spearman(pd.Series(fin_median, index=feat_names),
                                           pd.Series(hold_median, index=feat_names))
        topk_stats = sc.compute_topk_overlap(
            pd.Series(fin_median, index=feat_names),
            pd.Series(hold_median, index=feat_names),
            k=topk,
        )

        overall_summary["targets"][target_name] = {
            "spearman": float(spearman_val) if np.isfinite(spearman_val) else None,
            "topk": topk_stats,
        }

        # Generate SHAP summary bar & beeswarm plots
        def _plot_summary(sample_mat: np.ndarray, data_mat: np.ndarray, tag: str, title_tag: str):
            expl = shap.Explanation(
                values=sample_mat,
                base_values=np.zeros(sample_mat.shape[0]),
                data=data_mat,
                feature_names=feat_names,
            )
            # Bar plot
            plt.figure(figsize=(10, 8))
            shap.summary_plot(expl, plot_type="bar", show=False, max_display=25)
            plt.title(f"SHAP Summary (Bar) - {title_tag}")
            plt.tight_layout()
            plt.savefig(shap_output_dir / f"shap_summary_bar_{tag}.png", dpi=300, bbox_inches="tight")
            plt.close()
            # Beeswarm
            plt.figure(figsize=(10, 8))
            shap.summary_plot(expl, plot_type="dot", show=False, max_display=25)
            plt.title(f"SHAP Summary (Beeswarm) - {title_tag}")
            plt.tight_layout()
            plt.savefig(shap_output_dir / f"shap_summary_beeswarm_{tag}.png", dpi=300, bbox_inches="tight")
            plt.close()

        # Load feature matrices (these are not target-specific, saved once per fold)
        feat_f_mats = [np.load(shap_output_dir / f"featvals_finetune_fold{j}.npy") for j in range(cv_folds)]
        feat_h_mats = [np.load(shap_output_dir / f"featvals_holdout_fold{j}.npy") for j in range(cv_folds)]
        feat_f_full = np.concatenate(feat_f_mats, axis=0)
        feat_h_full = np.concatenate(feat_h_mats, axis=0)

        _plot_summary(fin_samples_full, feat_f_full, f"finetune_target_{target_name}", f"Finetune - {target_name}")
        _plot_summary(hold_samples_full, feat_h_full, f"holdout_target_{target_name}", f"Holdout - {target_name}")

        logger.info("Generated SHAP plots for target '%s' in %s", target_name, shap_output_dir)

    # Save the global summary JSON
    with (shap_output_dir / "shap_summary.json").open("w") as f:
        json.dump(overall_summary, f, indent=2)
    logger.info("Global SHAP summary saved to %s", shap_output_dir / "shap_summary.json")

    # ------------------------------------------------------------------
    # Finally, run original CP aggregation & optional deploy head using
    # the same residuals collected above.
    # ------------------------------------------------------------------
    lr = learning_rate if learning_rate is not None else 1e-4
    _ = finetune_and_cv_plus(
        base_model_dir=base_model_dir,
        cp_output_dir=cp_output_dir,
        alpha=alpha,
        cv_folds=cv_folds,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=lr,
        patience=patience,
        seed=seed,
        verbose=verbose,
        score=score,
        mode=mode,
        mondrian=mondrian,
        mondrian_bins=mondrian_bins,
        mondrian_min_bin_size=mondrian_min_bin_size,
        mondrian_outputs_ood=mondrian_outputs_ood,
        freeze_backbone=freeze_backbone,
        deploy_model_dir=deploy_model_dir,
        deploy_epochs=deploy_epochs,
        deploy_batch_size=deploy_batch_size,
    )

    return cp_output_dir, shap_output_dir

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Fine-tune the MLP head and optionally run CV+ conformal")
    p.add_argument("--base_model_dir", required=True, help="Directory with the trained base model")
    p.add_argument("--output_dir", required=False, default=None, help="Where to save the fine-tuned model (standalone fine-tune)")
    p.add_argument("--epochs", type=int, default=50, help="Epochs for fine-tune and per CV fold")
    p.add_argument("--batch_size", type=int, default=32, help="Batch size for fine-tune and per CV fold")
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--validation_frac", type=float, default=0.1, help="Standalone fine-tune: fraction of data for validation")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--verbose", type=int, default=1)
    # CV+ options
    p.add_argument("--cv_folds", type=int, default=1, help="If >1, run CV+ conformal with K folds")
    p.add_argument("--alpha", type=float, default=0.1, help="Mis-coverage rate for CP")
    p.add_argument("--cp_output_dir", type=str, default=None, help="Directory to write CP artefacts (required if cv_folds>1)")
    p.add_argument("--cv_mode", type=str, choices=["fast", "strict"], default="fast", help="CV+ interval aggregation mode")
    p.add_argument("--score", type=str, choices=["per_component", "l_inf"], default="l_inf", help="Residual scoring for CP")
    p.add_argument("--no_freeze", action="store_true", help="Do not freeze backbone during fine-tune")
    p.add_argument("--deploy_model_dir", type=str, default=None, help="Optional: save a deployable head trained on full finetuning pool")
    p.add_argument("--deploy_epochs", type=int, default=None, help="Epochs for deployable head training")
    p.add_argument("--deploy_batch_size", type=int, default=None, help="Batch size for deployable head training")
    return p


def main() -> None:
    args = _build_arg_parser().parse_args()

    # Robust logging – console + file
    if args.cv_folds and args.cv_folds > 1:
        if not args.cp_output_dir:
            raise SystemExit("--cp_output_dir is required when --cv_folds > 1")
        log_dir_path = Path(args.cp_output_dir)
    else:
        if not args.output_dir:
            raise SystemExit("--output_dir is required for standalone fine-tune (cv_folds <= 1)")
        log_dir_path = Path(args.output_dir)

    log_dir_path.mkdir(parents=True, exist_ok=True)
    log_file = log_dir_path / f"finetune_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, mode="w"),
        ],
    )
    logging.getLogger(__name__).info("Logging to %s", log_file)

    # If cv_folds > 1, run the integrated CV+ step; otherwise run standalone fine-tune
    if args.cv_folds and args.cv_folds > 1:
        finetune_and_cv_plus(
            base_model_dir=args.base_model_dir,
            cp_output_dir=args.cp_output_dir,
            alpha=args.alpha,
            cv_folds=args.cv_folds,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            patience=args.patience,
            seed=args.seed,
            verbose=args.verbose,
            score=args.score,  # type: ignore[arg-type]
            mode=args.cv_mode,  # type: ignore[arg-type]
            freeze_backbone=(not args.no_freeze),
            deploy_model_dir=args.deploy_model_dir,
            deploy_epochs=args.deploy_epochs,
            deploy_batch_size=args.deploy_batch_size,
        )
    else:
        finetune_mlp(
            base_model_dir=args.base_model_dir,
            output_dir=args.output_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            validation_frac=args.validation_frac,
            seed=args.seed,
            patience=args.patience,
            verbose=args.verbose,
        )


if __name__ == "__main__":
    main()
