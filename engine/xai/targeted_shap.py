from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np
import pandas as pd
import shap
import tensorflow as tf

from engine.analysis.shap_analysis import _create_prediction_model, _aggregate_shap_values
from engine.modeling.ft_transformer import FeatureTokenizerTransformer
from engine.data.datasets_creation import create_datasets

logger = logging.getLogger(__name__)


def explain_specific_indices(
    *,
    model_dir: str | Path,
    indices: Iterable[int],
    output_dir: str | Path,
    background_size: int = 256,
    dataset: str = "holdout",
    random_state: int = 42,
    max_display: int = 20,
) -> Path:
    """Compute SHAP explanations for a specific set of sample indices.

    Saves: shap_values.npy, feature_values.npy, baseline_value.npy, feature_names.txt
    and a summary bar plot under output_dir.
    """
    rng = np.random.default_rng(random_state)
    model = FeatureTokenizerTransformer.load_from_saved(str(model_dir))
    data = create_datasets(use_enriched_cache=True)

    if dataset == "holdout":
        X_tab = data.holdout.X
    elif dataset == "finetuning":
        X_tab = data.finetuning.X
    else:
        raise ValueError("dataset must be 'holdout' or 'finetuning'")

    # Sanitize and clip indices
    n = X_tab.shape[0]
    idx = sorted(set(int(i) for i in indices if 0 <= int(i) < n))
    if not idx:
        raise ValueError("No valid indices to explain")

    # Select background uniformly
    all_idx = np.arange(n)
    bg_idx = rng.choice(all_idx, size=min(background_size, n), replace=False)

    X_bg = X_tab.get_subset(bg_idx).to_model_input()
    X_explain = X_tab.get_subset(idx).to_model_input()

    # Build token-level prediction model
    pred_model = _create_prediction_model(model)

    # Build token inputs via tokenizer
    bg_tokens = model.tokenizer(X_bg)
    ex_tokens = model.tokenizer(X_explain)

    # Ensure numpy arrays for SHAP where needed
    try:
        bg_tokens_np = bg_tokens.numpy()  # type: ignore[attr-defined]
        ex_tokens_np = ex_tokens.numpy()  # type: ignore[attr-defined]
    except Exception:
        bg_tokens_np = np.array(bg_tokens)
        ex_tokens_np = np.array(ex_tokens)

    # SHAP
    # Try DeepExplainer → fallback to GradientExplainer → fallback to KernelExplainer on flattened tokens
    raw_shap_values = None
    try:
        explainer = shap.DeepExplainer(pred_model, bg_tokens_np)
        raw_shap_values = explainer.shap_values(ex_tokens_np)
    except Exception as e:
        logger.warning("DeepExplainer failed, falling back to GradientExplainer: %s", e)
        try:
            explainer = shap.GradientExplainer(pred_model, bg_tokens_np)
            raw_shap_values = explainer.shap_values(ex_tokens_np)
        except Exception as e2:
            logger.warning("GradientExplainer failed, falling back to KernelExplainer: %s", e2)
            # Flatten tokens to 2D and wrap a prediction function that reshapes back
            n_tokens = len(model.hyperparameters["cat_cardinalities"]) + model.hyperparameters["continuous_dim"]
            emb_dim = model.hyperparameters["cat_embedding_dim"]
            bg_flat = bg_tokens_np.reshape((bg_tokens_np.shape[0], n_tokens * emb_dim))
            ex_flat = ex_tokens_np.reshape((ex_tokens_np.shape[0], n_tokens * emb_dim))

            # Try a feature-based KernelExplainer instead of token-based
            logger.info("Attempting feature-based KernelExplainer as final fallback...")
            
            # Use original feature inputs instead of tokens
            X_bg_orig = X_bg
            X_ex_orig = X_explain
            
            def f_features(x_dict_batch: np.ndarray) -> np.ndarray:
                # x_dict_batch is (batch_size, n_features) where features are ordered as cat+cont
                n_cat = len(X_tab.cat_cols)
                n_cont = len(X_tab.cont_cols)
                
                if x_dict_batch.ndim == 1:
                    x_dict_batch = x_dict_batch[None, :]
                
                cat_part = x_dict_batch[:, :n_cat].astype(np.int32) if n_cat > 0 else np.empty((x_dict_batch.shape[0], 0), dtype=np.int32)
                cont_part = x_dict_batch[:, n_cat:n_cat+n_cont].astype(np.float32) if n_cont > 0 else np.empty((x_dict_batch.shape[0], 0), dtype=np.float32)
                
                x_dict = {"categorical": cat_part, "continuous": cont_part}
                y = model(x_dict, training=False)
                return y.numpy()
            
            # Prepare feature-based inputs
            bg_feat = np.concatenate([X_bg["categorical"], X_bg["continuous"]], axis=1)
            ex_feat = np.concatenate([X_ex_orig["categorical"], X_ex_orig["continuous"]], axis=1)
            
            kexp = shap.KernelExplainer(f_features, bg_feat, link="identity")
            raw_shap_values = kexp.shap_values(ex_feat)

    if isinstance(raw_shap_values, list):
        raw_shap_values = raw_shap_values[0]
    # Robustly coerce to (n_samples, n_tokens, emb_dim)
    n_tokens = len(model.hyperparameters["cat_cardinalities"]) + model.hyperparameters["continuous_dim"]
    emb_dim = model.hyperparameters["cat_embedding_dim"]
    if raw_shap_values.ndim == 2 and raw_shap_values.shape[1] == n_tokens * emb_dim:
        raw_shap_values = raw_shap_values.reshape((raw_shap_values.shape[0], n_tokens, emb_dim))
    elif raw_shap_values.ndim == 3:
        # Handle cases like (n_samples, n_tokens*emb_dim, 1)
        if raw_shap_values.shape[1] == n_tokens * emb_dim and raw_shap_values.shape[2] == 1:
            raw_shap_values = raw_shap_values.reshape((raw_shap_values.shape[0], n_tokens, emb_dim))
        # If it's already (n_samples, n_tokens, emb_dim) keep as-is
    elif raw_shap_values.ndim == 4:
        # Multi-output: take first output then try to coerce
        raw_shap_values = raw_shap_values[:, :, :, 0]
        if raw_shap_values.shape[1] == n_tokens * emb_dim:
            raw_shap_values = raw_shap_values.reshape((raw_shap_values.shape[0], n_tokens, emb_dim))

    feature_shap, feature_names = _aggregate_shap_values(
        raw_shap_values, X_tab.cat_cols, X_tab.cont_cols
    )

    # Guard against name/shape mismatch
    num_features = feature_shap.shape[1]
    if len(feature_names) != num_features:
        logger.warning(
            "Feature name count (%d) mismatches SHAP feature count (%d); synthesizing names.",
            len(feature_names), num_features,
        )
        feature_names = [f"feature_{i}" for i in range(num_features)]

    # Persist
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_dir / "shap_values.npy", feature_shap)
    
    # Handle feature values - always use the actual feature names from the data
    actual_feature_names = X_tab.cat_cols + X_tab.cont_cols
    original_feature_values = X_tab.data.iloc[idx][actual_feature_names].to_numpy()
    
    # If SHAP produced more features than we have, truncate or pad the feature values
    if num_features != len(actual_feature_names):
        if num_features < len(actual_feature_names):
            # Truncate to match SHAP output
            original_feature_values = original_feature_values[:, :num_features]
            logger.warning("Truncated feature values to match SHAP output size (%d)", num_features)
        else:
            # Pad with zeros if SHAP produced more features
            pad_width = num_features - len(actual_feature_names)
            original_feature_values = np.pad(original_feature_values, ((0, 0), (0, pad_width)), mode='constant')
            logger.warning("Padded feature values to match SHAP output size (%d)", num_features)
    np.save(out_dir / "feature_values.npy", original_feature_values)

    # Baseline value
    baseline = pred_model.predict(bg_tokens, verbose=0)
    baseline_value = float(np.mean(baseline[:, 0]) if baseline.ndim > 1 else np.mean(baseline))
    np.save(out_dir / "baseline_value.npy", baseline_value)

    with open(out_dir / "feature_names.txt", "w") as f:
        for name in feature_names:
            f.write(f"{name}\n")

    # Quick bar plot
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 8))
    mean_abs = np.mean(np.abs(feature_shap), axis=0)
    order = np.argsort(mean_abs)[::-1][:min(max_display, len(mean_abs))]
    labels = [feature_names[i] if i < len(feature_names) else f"feature_{i}" for i in order]
    plt.barh(labels[::-1], mean_abs[order][::-1])
    plt.tight_layout()
    plt.savefig(out_dir / "shap_summary_bar.png", dpi=300, bbox_inches="tight")
    plt.close()

    logger.info("Targeted SHAP saved to %s for %d samples", out_dir, len(idx))
    return out_dir

if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Targeted SHAP for specific sample indices")
    p.add_argument("--model_dir", required=True)
    p.add_argument("--indices", required=True, help="Comma-separated sample indices relative to chosen dataset")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--dataset", choices=["holdout", "finetuning"], default="holdout")
    p.add_argument("--background_size", type=int, default=256)
    p.add_argument("--random_state", type=int, default=42)
    p.add_argument("--max_display", type=int, default=20)
    args = p.parse_args()

    idx_list = [int(s) for s in args.indices.split(",") if s.strip() != ""]
    explain_specific_indices(
        model_dir=args.model_dir,
        indices=idx_list,
        output_dir=args.output_dir,
        background_size=args.background_size,
        dataset=args.dataset,
        random_state=args.random_state,
        max_display=args.max_display,
    )


