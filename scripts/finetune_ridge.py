#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

# Suppress all numpy warnings at import time
import numpy as np
np.seterr(all='ignore')
warnings.filterwarnings("ignore", category=RuntimeWarning)
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest

from engine.modeling.ft_transformer import FeatureTokenizerTransformer
from engine.data.datasets_creation import create_datasets
from engine.config import config as cfg
from engine.logmaker import setup_logger

# Suppress numpy overflow/invalid warnings for matrix operations
warnings.filterwarnings("ignore", message="overflow encountered in matmul")
warnings.filterwarnings("ignore", message="invalid value encountered in matmul")
warnings.filterwarnings("ignore", message="overflow encountered in multiply")
warnings.filterwarnings("ignore", message="invalid value encountered in multiply")
warnings.filterwarnings("ignore", message="divide by zero encountered in matmul")
warnings.filterwarnings("ignore", message="divide by zero encountered in multiply")
warnings.filterwarnings("ignore", message="divide by zero encountered in true_divide")
warnings.filterwarnings("ignore", category=RuntimeWarning, module="numpy")

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RidgeFit:
    W: np.ndarray           # (D, T)
    b: np.ndarray           # (T,)
    y_mean: np.ndarray      # (T,)
    x_mean: np.ndarray      # (D,)
    x_std: np.ndarray       # (D,)
    alpha: float            # regularization strength


def _extract_backbone_features(
    model: FeatureTokenizerTransformer,
    X_dict: Dict[str, np.ndarray],
    batch_size: int = 512,
) -> np.ndarray:
    """Run tokenizer + transformer + flatten (frozen) to produce z features.

    Returns an array with shape (N, D_z).
    """
    # Ensure backbone is frozen
    model.tokenizer.trainable = False
    for tb in model.transformer_blocks:
        tb.trainable = False

    cat = tf.convert_to_tensor(X_dict["categorical"], dtype=tf.int32)
    cont = tf.convert_to_tensor(X_dict["continuous"], dtype=tf.float32)
    ds = tf.data.Dataset.from_tensor_slices({"categorical": cat, "continuous": cont}).batch(batch_size)

    feats: List[np.ndarray] = []
    for batch in ds:
        x = model.tokenizer(batch, training=False)
        for tb in model.transformer_blocks:
            x = tb(x, training=False)
        x = model.flatten(x)
        feats.append(x.numpy().astype(np.float32))

    return np.concatenate(feats, axis=0)


def _ridge_closed_form(
    X: np.ndarray,  # (n, d)
    Y: np.ndarray,  # (n, t)
    alpha: float,
    standardize: bool = True,
) -> RidgeFit:
    """Closed-form ridge with unpenalized bias via centering/standardization.

    Solves W = argmin ||(X - mean)/std @ W - (Y - mean)||^2 + alpha * ||W||^2
    Returns weights W, bias b, and the normalization stats (x_mean, x_std, y_mean).
    """
    X = X.astype(np.float64)
    Y = Y.astype(np.float64)

    logger.debug("Ridge closed-form: X.shape=%s, Y.shape=%s, alpha=%.6f, standardize=%s", 
                 X.shape, Y.shape, alpha, standardize)
    
    if X.ndim != 2:
        raise ValueError("X must be 2-D")
    if Y.ndim == 1:
        Y = Y[:, None]
    if Y.ndim != 2:
        raise ValueError("Y must be 2-D after coercion")

    x_mean = X.mean(axis=0)
    Xc = X - x_mean

    if standardize:
        x_std = Xc.std(axis=0, ddof=0)
        x_std[x_std == 0] = 1.0
        Xn = Xc / x_std
        logger.debug("Standardizing features: x_std range [%.6f, %.6f]", x_std.min(), x_std.max())
    else:
        x_std = np.ones_like(x_mean)
        Xn = Xc
        logger.debug("Using centered features without standardization")

    y_mean = Y.mean(axis=0)
    Yc = Y - y_mean

    n, d = Xn.shape
    # Ensure minimum regularization for numerical stability
    alpha = max(alpha, 1e-12)
    
    # Choose primal or dual depending on dimensions
    if n >= d:
        logger.debug("Using primal formulation (n=%d >= d=%d)", n, d)
        # (X^T X + a I) W = X^T Y
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="overflow encountered in matmul")
            XtX = Xn.T @ Xn
            XtY = Xn.T @ Yc
        A = XtX + alpha * np.eye(d, dtype=Xn.dtype)
        W = np.linalg.solve(A, XtY)
    else:
        logger.debug("Using dual formulation (n=%d < d=%d)", n, d)
        # Dual: W = X^T (X X^T + a I)^-1 Y
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="overflow encountered in matmul")
            XXt = Xn @ Xn.T
        B = XXt + alpha * np.eye(n, dtype=Xn.dtype)
        coeff = np.linalg.solve(B, Yc)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="overflow encountered in matmul")
            W = Xn.T @ coeff

    # Bias in original scaled space: b = y_mean - (x_mean/std) @ W
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="overflow encountered in matmul")
        b = y_mean - (x_mean / x_std) @ W

    return RidgeFit(W=W, b=b, y_mean=y_mean, x_mean=x_mean, x_std=x_std, alpha=float(alpha))


def _ridge_predict(Z: np.ndarray, fit: RidgeFit) -> np.ndarray:
    # Ensure input arrays are finite
    Z = np.asarray(Z, dtype=np.float64)
    if not np.all(np.isfinite(Z)):
        logger.warning("Non-finite input detected in ridge prediction, replacing with zeros")
        Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Standardize input
    Zc = (Z - fit.x_mean) / fit.x_std
    
    # Ensure standardized features are finite
    if not np.all(np.isfinite(Zc)):
        Zc = np.nan_to_num(Zc, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Matrix multiplication with overflow handling
    try:
        result = np.dot(Zc, fit.W) + fit.y_mean
    except (FloatingPointError, RuntimeWarning):
        # Fallback to element-wise computation if matrix ops fail
        result = np.zeros((Z.shape[0], fit.W.shape[1]), dtype=np.float64)
        for i in range(Z.shape[0]):
            result[i] = np.dot(Zc[i], fit.W) + fit.y_mean
    
    # Final safety check and clipping
    if not np.all(np.isfinite(result)):
        logger.warning("Non-finite values detected in ridge prediction output, applying safe clipping")
        result = np.nan_to_num(result, nan=0.0, posinf=1e10, neginf=-1e10)
    
    return result


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    if y_true.ndim == 1:
        y_true = y_true[:, None]
    if y_pred.ndim == 1:
        y_pred = y_pred[:, None]
    mae = float(mean_absolute_error(y_true, y_pred, multioutput="uniform_average"))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred, multioutput="uniform_average")))
    r2 = float(r2_score(y_true, y_pred, multioutput="variance_weighted"))
    return {"mae": mae, "rmse": rmse, "r2": r2}


def _inverse_transform_matrix(scaler, matrix: np.ndarray) -> np.ndarray:
    """Inverse-transform a 2-D matrix using a fitted scaler in a safe way."""
    return scaler.inverse_transform(matrix)


def _empirical_quantile(x: np.ndarray, q: float) -> float:
    x = np.asarray(x, dtype=float)
    return float(np.quantile(x, q))


def _build_intervals_cv_plus(
    *,
    residuals_list: List[np.ndarray],        # per fold residuals on val, shape (n_val, t)
    test_pred_list: List[np.ndarray],        # per fold predictions on test, shape (n_test, t)
    y_test: np.ndarray,                      # (n_test, t)
    mode: Literal["fast", "strict"],
    score: Literal["per_component", "l_inf"],
    mondrian: Literal["none", "y_pred_decile", "ood_decile", "mixed"],
    mondrian_bins: int,
    mondrian_min_bin_size: int,
    y_val_pred_list: Optional[List[np.ndarray]] = None,
    ood_val_all: Optional[np.ndarray] = None,
    ood_test: Optional[np.ndarray] = None,
    alpha: float = 0.1,
    mondrian_outputs_ood: Optional[List[int]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate residuals and predictions into CV+ intervals (scaled space).

    Returns (y_test_pred_median, lower, upper), each (n_test, t).
    Implements the same variants as finetune_mlp for fair comparison.
    """
    preds_stack = np.stack(test_pred_list, axis=2)  # (n_test, t, K)
    y_test_pred_median = np.median(preds_stack, axis=2)

    if score == "per_component":
        if y_val_pred_list is None:
            raise ValueError("y_val_pred_list required for per_component score")
        residuals_all = np.concatenate(residuals_list, axis=0)  # (sum n_val, t)
        y_val_pred_all = np.concatenate(y_val_pred_list, axis=0)
    else:
        residuals_all = np.concatenate(residuals_list, axis=0)  # (sum n_val,)

    n_outputs = y_test.shape[1]

    if score == "per_component":
        lower = np.empty_like(y_test_pred_median)
        upper = np.empty_like(y_test_pred_median)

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
                    qg = _empirical_quantile(cal_resid, 1 - alpha)
                    lower[:, j] = y_test_pred_median[:, j] - qg
                    upper[:, j] = y_test_pred_median[:, j] + qg
                    continue
                cal_bins = np.digitize(cal_preds, edges[1:-1], right=True)
                q_per_bin: List[float] = []
                for b in range(edges.size - 1):
                    mask = cal_bins == b
                    if np.sum(mask) >= mondrian_min_bin_size:
                        q_b = _empirical_quantile(cal_resid[mask], 1 - alpha)
                    else:
                        q_b = np.nan
                    q_per_bin.append(q_b)
                q_global = _empirical_quantile(cal_resid, 1 - alpha)
                q_per_bin = [float(q) if np.isfinite(q) else q_global for q in q_per_bin]
                q_bins_arr = np.array(q_per_bin)
                test_bins = np.digitize(y_test_pred_median[:, j], edges[1:-1], right=True)
                q_test = q_bins_arr[test_bins]
                lower[:, j] = y_test_pred_median[:, j] - q_test
                upper[:, j] = y_test_pred_median[:, j] + q_test

        elif mondrian == "ood_decile" or (mondrian == "mixed" and mondrian_outputs_ood is not None):
            # Mixed: some outputs by OOD, others by y_pred decile
            for j in range(n_outputs):
                cal_resid = residuals_all[:, j]
                use_ood = (mondrian == "ood_decile") or (mondrian == "mixed" and mondrian_outputs_ood and j in mondrian_outputs_ood)
                if use_ood and ood_val_all is not None and ood_test is not None:
                    try:
                        ood_edges = np.quantile(ood_val_all, np.linspace(0, 1, max(3, mondrian_bins) + 1))
                    except Exception:
                        ood_edges = np.array([np.min(ood_val_all), np.max(ood_val_all)])
                    ood_edges = np.unique(ood_edges)
                    if ood_edges.size >= 3:
                        val_bins = np.digitize(ood_val_all, ood_edges[1:-1], right=True)
                        test_bins = np.digitize(ood_test, ood_edges[1:-1], right=True)
                        q_bins: List[float] = []
                        for b in range(ood_edges.size - 1):
                            mask = val_bins == b
                            if np.sum(mask) >= mondrian_min_bin_size:
                                q_b = _empirical_quantile(cal_resid[mask], 1 - alpha)
                            else:
                                q_b = np.nan
                            q_bins.append(q_b)
                        q_global = _empirical_quantile(cal_resid, 1 - alpha)
                        q_bins = [float(q) if np.isfinite(q) else q_global for q in q_bins]
                        q_bins_arr = np.array(q_bins)
                        q_test = q_bins_arr[test_bins]
                        lower[:, j] = y_test_pred_median[:, j] - q_test
                        upper[:, j] = y_test_pred_median[:, j] + q_test
                        continue
                # Fallback to y_pred deciles
                cal_preds = y_val_pred_all[:, j]
                try:
                    edges = np.quantile(cal_preds, np.linspace(0, 1, mondrian_bins + 1))
                except Exception:
                    edges = np.array([np.min(cal_preds), np.max(cal_preds)])
                edges = np.unique(edges)
                if edges.size < 3:
                    qg = _empirical_quantile(cal_resid, 1 - alpha)
                    lower[:, j] = y_test_pred_median[:, j] - qg
                    upper[:, j] = y_test_pred_median[:, j] + qg
                else:
                    cal_bins = np.digitize(cal_preds, edges[1:-1], right=True)
                    q_per_bin: List[float] = []
                    for b in range(edges.size - 1):
                        mask = cal_bins == b
                        if np.sum(mask) >= mondrian_min_bin_size:
                            q_b = _empirical_quantile(cal_resid[mask], 1 - alpha)
                        else:
                            q_b = np.nan
                        q_per_bin.append(q_b)
                    q_global = _empirical_quantile(cal_resid, 1 - alpha)
                    q_per_bin = [float(q) if np.isfinite(q) else q_global for q in q_per_bin]
                    q_bins_arr = np.array(q_per_bin)
                    test_bins = np.digitize(y_test_pred_median[:, j], edges[1:-1], right=True)
                    q_test = q_bins_arr[test_bins]
                    lower[:, j] = y_test_pred_median[:, j] - q_test
                    upper[:, j] = y_test_pred_median[:, j] + q_test

        else:
            # Global per-output pooled residuals
            q_vec = np.array([_empirical_quantile(residuals_all[:, j], 1 - alpha) for j in range(n_outputs)])[None, :]
            lower = y_test_pred_median - q_vec
            upper = y_test_pred_median + q_vec

        return y_test_pred_median, lower, upper

    # l_inf (joint) score -> single width
    q = _empirical_quantile(residuals_all, 1 - alpha)
    lower = y_test_pred_median - q
    upper = y_test_pred_median + q
    return y_test_pred_median, lower, upper


def _compute_ood_scores_if_needed(mode: Literal["none", "y_pred_decile", "ood_decile", "mixed"], X_df: pd.DataFrame, seed: int) -> Optional[IsolationForest]:
    if mode in ("ood_decile", "mixed"):
        try:
            iso = IsolationForest(n_estimators=200, contamination="auto", random_state=seed)
            iso.fit(X_df)
            return iso
        except Exception:
            return None
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Ridge (closed-form) last-layer with CV+ conformal")
    parser.add_argument("--base_model_dir", type=Path, required=True, help="Directory containing saved model (weights + hyperparameters.json)")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--cv_folds", type=int, default=5)
    parser.add_argument("--cp_alpha", type=float, default=0.1)
    parser.add_argument("--an26_holdout_fraction", type=float, default=None)
    parser.add_argument("--score", type=str, default="per_component", choices=["per_component", "l_inf"])
    parser.add_argument("--mode", type=str, default="fast", choices=["fast", "strict"])  # strict not implemented for l_inf
    parser.add_argument("--mondrian", type=str, default="none", choices=["none", "y_pred_decile", "ood_decile", "mixed"])
    parser.add_argument("--mondrian_bins", type=int, default=5)
    parser.add_argument("--mondrian_min_bin_size", type=int, default=10)
    parser.add_argument("--mondrian_outputs_ood", type=int, nargs="*", default=None, help="Output indices to use OOD deciles when mondrian=mixed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lambda_min_log10", type=float, default=-6.0)
    parser.add_argument("--lambda_max_log10", type=float, default=3.0)
    parser.add_argument("--lambda_num", type=int, default=25)
    parser.add_argument("--standardize_z", action="store_true", help="Standardize z before ridge (default centers only)")
    parser.add_argument("--verbose", type=int, default=1)

    args = parser.parse_args()

    # Configure numpy error handling to suppress all numerical warnings
    old_settings = np.seterr(all='ignore')
    
    setup_logger("DEBUG" if args.verbose > 0 else "INFO")
    logger.info("Starting ridge head CV+ run: base_model=%s", args.base_model_dir)

    # Seed
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    # Data
    pipeline_data = create_datasets(use_enriched_cache=True, an26_holdout_fraction=args.an26_holdout_fraction)
    finetune = pipeline_data.finetuning
    holdout = pipeline_data.holdout

    X_pool_tab = finetune.X
    y_pool_scaled = finetune.y.to_numpy()
    X_test_tab = holdout.X
    y_test_scaled = holdout.y.to_numpy()

    n_train = X_pool_tab.shape[0]
    n_test = X_test_tab.shape[0]
    n_outputs = y_test_scaled.shape[1]
    logger.info("Finetuning pool: %d rows, Holdout: %d rows, Outputs: %d", n_train, n_test, n_outputs)

    # Load model once
    model = FeatureTokenizerTransformer.load_from_saved(str(args.base_model_dir))
    # Extract frozen features once for pool and test
    Z_pool = _extract_backbone_features(model, X_pool_tab.to_model_input())
    Z_test = _extract_backbone_features(model, X_test_tab.to_model_input())
    dz = Z_pool.shape[1]
    logger.info("Extracted z features: train=%s, test=%s, D_z=%d", Z_pool.shape, Z_test.shape, dz)

    # Prepare CV split (respect grouping if available)
    element_cols = getattr(cfg, 'ALLOY_ELEMENT_COLS', None)
    if element_cols is not None and all(col in X_pool_tab.data.columns for col in element_cols):
        from engine.data.chem_groups import make_alloy_groups
        groups_pool = make_alloy_groups(X_pool_tab.data, element_cols)
        splitter = GroupKFold(n_splits=args.cv_folds).split(np.arange(n_train), groups=groups_pool)
        logger.info("Using GroupKFold with element columns: %s", element_cols)
    else:
        splitter = KFold(n_splits=args.cv_folds, shuffle=True, random_state=args.seed).split(np.arange(n_train))
        logger.info("Using standard KFold (no grouping)")

    # IsolationForest for OOD if needed
    iso_global = _compute_ood_scores_if_needed(args.mondrian, X_pool_tab.data, args.seed)

    # Lambda grid
    lambdas = np.logspace(args.lambda_min_log10, args.lambda_max_log10, num=args.lambda_num, base=10.0)

    # Storage
    residuals_list: List[np.ndarray] = []
    y_val_pred_list: List[np.ndarray] = []
    y_test_preds_per_fold: List[np.ndarray] = []
    ood_val_scores_list: List[np.ndarray] = []
    per_fold_alpha: List[float] = []

    # For lambda sweep reporting (validation MAE per alpha aggregated across folds)
    sweep_records: List[Dict[str, float]] = []

    for fold, (train_idx, val_idx) in enumerate(splitter):
        logger.info("Fold %d/%d: train=%d, val=%d", fold + 1, args.cv_folds, len(train_idx), len(val_idx))
        Z_tr, Z_val = Z_pool[train_idx], Z_pool[val_idx]
        y_tr, y_val = y_pool_scaled[train_idx], y_pool_scaled[val_idx]

        # Standardize z per fold (optional)
        if args.standardize_z:
            scaler = StandardScaler(with_mean=True, with_std=True)
            Z_tr_n = scaler.fit_transform(Z_tr)
            Z_val_n = scaler.transform(Z_val)
            Z_test_n = scaler.transform(Z_test)
        else:
            # Centering handled inside ridge solver; here we pass raw Z
            Z_tr_n, Z_val_n, Z_test_n = Z_tr, Z_val, Z_test

        # Lambda sweep on this fold's validation
        val_mae_by_alpha: List[Tuple[float, float]] = []  # (alpha, mean MAE across outputs)
        for a in lambdas:
            fit = _ridge_closed_form(Z_tr_n, y_tr, alpha=float(a), standardize=False)
            y_val_hat = _ridge_predict(Z_val_n, fit)
            mae = float(mean_absolute_error(y_val, y_val_hat, multioutput="uniform_average"))
            val_mae_by_alpha.append((float(a), mae))
            sweep_records.append({"fold": fold, "alpha": float(a), "val_mae": mae})

        # Select best alpha
        best_alpha = min(val_mae_by_alpha, key=lambda x: x[1])[0]
        per_fold_alpha.append(best_alpha)
        logger.info("Fold %d: selected alpha=%.3e", fold + 1, best_alpha)

        # Refit on train with best alpha and evaluate
        best_fit = _ridge_closed_form(Z_tr_n, y_tr, alpha=best_alpha, standardize=False)
        y_val_pred = _ridge_predict(Z_val_n, best_fit)
        y_test_pred = _ridge_predict(Z_test_n, best_fit)

        # Residuals for CP
        if args.score == "per_component":
            residuals = np.abs(y_val - y_val_pred)
            y_val_pred_list.append(y_val_pred)
        elif args.score == "l_inf":
            residuals = np.max(np.abs(y_val - y_val_pred), axis=1)
        else:
            raise ValueError(f"Unknown score option: {args.score}")
        residuals_list.append(residuals)
        y_test_preds_per_fold.append(y_test_pred)

        # OOD scores for validation if needed
        if iso_global is not None:
            try:
                ood_val = -iso_global.decision_function(X_pool_tab.data.iloc[val_idx])
                ood_val_scores_list.append(ood_val)
            except Exception:
                pass

    # Aggregate for intervals
    ood_val_all = np.concatenate(ood_val_scores_list, axis=0) if ood_val_scores_list else None
    if iso_global is not None:
        try:
            ood_test = -iso_global.decision_function(X_test_tab.data)
        except Exception:
            ood_test = None
    else:
        ood_test = None

    y_test_pred_median, lower_scaled, upper_scaled = _build_intervals_cv_plus(
        residuals_list=residuals_list,
        test_pred_list=y_test_preds_per_fold,
        y_test=y_test_scaled,
        mode=args.mode,
        score=args.score,
        mondrian=args.mondrian,
        mondrian_bins=args.mondrian_bins,
        mondrian_min_bin_size=args.mondrian_min_bin_size,
        y_val_pred_list=y_val_pred_list if args.score == "per_component" else None,
        ood_val_all=ood_val_all,
        ood_test=ood_test,
        alpha=args.cp_alpha,
        mondrian_outputs_ood=args.mondrian_outputs_ood,
    )

    # Coverage and width on scaled space
    covered = (y_test_scaled >= lower_scaled) & (y_test_scaled <= upper_scaled)
    widths = upper_scaled - lower_scaled
    per_output_coverage = [float(np.mean(covered[:, j])) for j in range(n_outputs)]
    per_output_mean_width = [float(np.mean(widths[:, j])) for j in range(n_outputs)]

    # Train predictions (using per-fold fits on their validation? Instead, fit once on full pool with median alpha)
    sweep_df_for_alpha = pd.DataFrame(sweep_records)
    mean_mae_per_alpha = sweep_df_for_alpha.groupby("alpha")["val_mae"].mean()
    chosen_alpha_global = float(mean_mae_per_alpha.idxmin())
    logger.info("Chosen global alpha (best mean val MAE): %.3e", chosen_alpha_global)

    # Refit on full pool with global alpha for train predictions
    if args.standardize_z:
        scaler_full = StandardScaler(with_mean=True, with_std=True)
        Z_pool_full = scaler_full.fit_transform(Z_pool)
        Z_test_full = scaler_full.transform(Z_test)
    else:
        Z_pool_full, Z_test_full = Z_pool, Z_test

    full_fit = _ridge_closed_form(Z_pool_full, y_pool_scaled, alpha=chosen_alpha_global, standardize=False)
    y_train_pred = _ridge_predict(Z_pool_full, full_fit)
    y_test_pred_full = _ridge_predict(Z_test_full, full_fit)

    # Convert to original units for metrics and saving
    scaler = pipeline_data.target_scaler
    y_pool_orig = _inverse_transform_matrix(scaler, y_pool_scaled.copy())
    y_train_pred_orig = _inverse_transform_matrix(scaler, y_train_pred.copy())
    y_test_orig = _inverse_transform_matrix(scaler, y_test_scaled.copy())
    y_test_pred_median_orig = _inverse_transform_matrix(scaler, y_test_pred_median.copy())
    lower_orig = _inverse_transform_matrix(scaler, lower_scaled.copy())
    upper_orig = _inverse_transform_matrix(scaler, upper_scaled.copy())

    # Metrics in both spaces
    train_metrics_scaled = _compute_metrics(y_pool_scaled, y_train_pred)
    holdout_metrics_scaled = _compute_metrics(y_test_scaled, y_test_pred_median)
    train_metrics_orig = _compute_metrics(y_pool_orig, y_train_pred_orig)
    holdout_metrics_orig = _compute_metrics(y_test_orig, y_test_pred_median_orig)

    # Coverage and width in original space
    covered_orig = (y_test_orig >= lower_orig) & (y_test_orig <= upper_orig)
    widths_orig = upper_orig - lower_orig
    per_output_coverage_orig = [float(np.mean(covered_orig[:, j])) for j in range(n_outputs)]
    per_output_mean_width_orig = [float(np.mean(widths_orig[:, j])) for j in range(n_outputs)]

    # Emit artefacts
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save raw dataframes if they exist
    if hasattr(pipeline_data, "finetuning_raw_df"):
        try:
            finetuning_raw_df = getattr(pipeline_data, "finetuning_raw_df")
            finetuning_raw_df.to_csv(out_dir / "finetuning_pool_raw.csv", index=False)
            logger.info("Saved raw finetuning pool to %s", out_dir / "finetuning_pool_raw.csv")
        except Exception as e:
            logger.warning("Failed to save raw finetuning pool: %s", e)
    if hasattr(pipeline_data, "holdout_raw_df"):
        try:
            holdout_raw_df = getattr(pipeline_data, "holdout_raw_df")
            holdout_raw_df.to_csv(out_dir / "holdout_raw.csv", index=False)
            logger.info("Saved raw holdout set to %s", out_dir / "holdout_raw.csv")
        except Exception as e:
            logger.warning("Failed to save raw holdout set: %s", e)

    # Lambda sweep CSV
    sweep_df = pd.DataFrame(sweep_records)
    sweep_pivot = sweep_df.pivot_table(index="alpha", values="val_mae", aggfunc=["mean", "std"]).reset_index()
    sweep_pivot.columns = ["alpha", "val_mae_mean", "val_mae_std"]
    sweep_pivot.to_csv(out_dir / "lambda_sweep.csv", index=False)

    # Train predictions CSV (original units)
    train_rows: List[Dict[str, float]] = []
    for i in range(n_train):
        row: Dict[str, float] = {"sample_index": int(i)}
        for j in range(n_outputs):
            row[f"y_true_{j}"] = float(y_pool_orig[i, j])
            row[f"y_pred_{j}"] = float(y_train_pred_orig[i, j])
            row[f"residual_{j}"] = float(y_pool_orig[i, j] - y_train_pred_orig[i, j])
            # Also include scaled values for reference
            row[f"y_true_scaled_{j}"] = float(y_pool_scaled[i, j])
            row[f"y_pred_scaled_{j}"] = float(y_train_pred[i, j])
        train_rows.append(row)
    pd.DataFrame(train_rows).to_csv(out_dir / "train.csv", index=False)

    # Holdout predictions with intervals (original units)
    hold_rows: List[Dict[str, float]] = []
    for i in range(n_test):
        row = {"sample_index": int(i)}
        for j in range(n_outputs):
            row[f"y_true_{j}"] = float(y_test_orig[i, j])
            row[f"y_pred_{j}"] = float(y_test_pred_median_orig[i, j])
            row[f"lower_{j}"] = float(lower_orig[i, j])
            row[f"upper_{j}"] = float(upper_orig[i, j])
            row[f"covered_{j}"] = bool(covered_orig[i, j])
            row[f"width_{j}"] = float(widths_orig[i, j])
            # Also include scaled values for reference
            row[f"y_true_scaled_{j}"] = float(y_test_scaled[i, j])
            row[f"y_pred_scaled_{j}"] = float(y_test_pred_median[i, j])
            row[f"lower_scaled_{j}"] = float(lower_scaled[i, j])
            row[f"upper_scaled_{j}"] = float(upper_scaled[i, j])
            row[f"covered_scaled_{j}"] = bool(covered[i, j])
            row[f"width_scaled_{j}"] = float(widths[i, j])
        hold_rows.append(row)
    pd.DataFrame(hold_rows).to_csv(out_dir / "holdout.csv", index=False)

    # Summary metrics JSON (both scaled and original space)
    summary = {
        "cv_folds": int(args.cv_folds),
        "cp_alpha": float(args.cp_alpha),
        "score": str(args.score),
        "mode": str(args.mode),
        "mondrian": str(args.mondrian),
        "mondrian_bins": int(args.mondrian_bins),
        "seed": int(args.seed),
        "dz": int(dz),
        "chosen_alpha_global": float(chosen_alpha_global),
        "per_fold_alpha": [float(a) for a in per_fold_alpha],
        # Scaled space metrics (for backward compatibility)
        "train_metrics_scaled": train_metrics_scaled,
        "holdout_metrics_scaled": holdout_metrics_scaled,
        "per_output_coverage_scaled": per_output_coverage,
        "per_output_mean_width_scaled": per_output_mean_width,
        # Original space metrics (new)
        "train_metrics_orig": train_metrics_orig,
        "holdout_metrics_orig": holdout_metrics_orig,
        "per_output_coverage_orig": per_output_coverage_orig,
        "per_output_mean_width_orig": per_output_mean_width_orig,
    }
    with (out_dir / "metrics.json").open("w") as f:
        json.dump(summary, f, indent=2)

    # Also emit a compact intervals JSON for convenience (original units)
    intervals_payload = {
        "y_pred": y_test_pred_median_orig.tolist(),
        "lower": lower_orig.tolist(),
        "upper": upper_orig.tolist(),
        "covered": covered_orig.tolist(),
        # Also include scaled versions for reference
        "y_pred_scaled": y_test_pred_median.tolist(),
        "lower_scaled": lower_scaled.tolist(),
        "upper_scaled": upper_scaled.tolist(),
        "covered_scaled": covered.tolist(),
    }
    with (out_dir / "prediction_intervals.json").open("w") as f:
        json.dump(intervals_payload, f)

    # Save ridge weights to enable downstream SHAP-on-z analysis
    # Include shape info to map back to tokens if needed
    seq_len = len(pipeline_data.cat_cardinalities) + X_pool_tab.continuous_dim
    emb_dim = int(model.hyperparameters.get("cat_embedding_dim", Z_pool.shape[1] // max(1, seq_len)))
    weights_path = out_dir / "ridge_weights.npz"
    np.savez_compressed(
        weights_path,
        W=full_fit.W,
        b=full_fit.b,
        y_mean=full_fit.y_mean,
        x_mean=full_fit.x_mean,
        x_std=full_fit.x_std,
        alpha=chosen_alpha_global,
        sequence_length=seq_len,
        embedding_dim=emb_dim,
    )
    logger.info("Saved ridge weights to %s", weights_path)

    logger.info("Wrote artefacts to %s", out_dir)


if __name__ == "__main__":
    main()


