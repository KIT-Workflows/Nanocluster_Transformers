import argparse
import logging
import os
from pathlib import Path
from typing import List, Optional, Tuple
from datetime import datetime

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import tensorflow as tf

from engine.data.data_types import TabularData
from engine.data.datasets_creation import create_datasets
from engine.modeling.ft_transformer import FeatureTokenizerTransformer
from engine.config import config as cfg

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------------

def _parse_cols_arg(arg: Optional[str]) -> List[str]:
    """Convert a comma-separated CLI argument to list, handling None."""
    if arg is None or arg.strip() == "":
        return []
    return [c.strip() for c in arg.split(",") if c.strip()]


def _aggregate_shap_values(
    shap_values: np.ndarray, cat_cols: List[str], cont_cols: List[str]
) -> Tuple[np.ndarray, List[str]]:
    """
    Aggregate SHAP values from token-level to feature-level.

    For FT-Transformer, each categorical and continuous feature now has its
    own token. This function sums the SHAP values across the embedding
    dimension for each token to get a single value per feature.
    """
    # The raw shap_values ideally have shape (n_samples, n_tokens, embedding_dim)
    # The first n_cat tokens correspond to categorical features.
    # The remaining n_cont tokens correspond to continuous features.
    
    # Sum SHAP values across the embedding dimension for ALL tokens
    # Handle different SHAP output formats
    if shap_values.ndim == 2:
        n_tokens = len(cat_cols) + len(cont_cols)
        # Check if this is flattened token embeddings
        if n_tokens > 0 and shap_values.shape[1] % n_tokens == 0:
            emb_dim = shap_values.shape[1] // n_tokens
            shap_values = shap_values.reshape((shap_values.shape[0], n_tokens, emb_dim))
            final_shap_values = shap_values.sum(axis=2)
        else:
            # This is already per-feature (e.g., from KernelExplainer on original features)
            # Check if it matches expected feature count
            if shap_values.shape[1] == n_tokens:
                final_shap_values = shap_values
            else:
                # Fallback: treat as flattened tokens with emb_dim=1
                shap_values = shap_values.reshape((shap_values.shape[0], shap_values.shape[1], 1))
                final_shap_values = shap_values.sum(axis=2)
    else:
        # Already 3D, sum over embedding dimension
        final_shap_values = shap_values.sum(axis=2)

    # The order of tokens is the same as the order of columns
    final_feature_names = cat_cols + cont_cols
    
    return final_shap_values, final_feature_names


def _create_prediction_model(model: FeatureTokenizerTransformer) -> tf.keras.Model:
    """
    Create a Keras model that wraps the transformer part for SHAP analysis.
    
    This model takes tokenized inputs and returns the raw logits (before any activation).
    """
    # Define input shape based on the tokenizer output
    n_cat_features = len(model.hyperparameters["cat_cardinalities"])
    n_cont_features = model.hyperparameters["continuous_dim"]
    n_tokens = n_cat_features + n_cont_features
    embedding_dim = model.hyperparameters["cat_embedding_dim"]
    
    token_inputs = tf.keras.Input(shape=(n_tokens, embedding_dim), name="token_input")
    
    # Apply transformer blocks
    x = token_inputs
    for transformer_block in model.transformer_blocks:
        x = transformer_block(x)
    
    # Apply MLP head to get logits
    x = model.flatten(x)
    for layer in model.mlp_layers:
        x = layer(x)
    
    # Output raw logits (no activation)
    logits = model.output_layer(x)
    
    return tf.keras.Model(inputs=token_inputs, outputs=logits)


# ----------------------------------------------------------------------------
# Main routine
# ----------------------------------------------------------------------------

def run_shap_analysis(
    model_dir: str,
    output_dir: str,
    background_size: int = 256,
    sample_size: int = 1024,
    random_state: int = 42,
    max_display: int = 20,
    log_n_samples: int = 0,
    dataset: str = "finetuning",
    force_cpu: bool = False,
):
    """
    Compute SHAP values for a saved FeatureTokenizerTransformer model using the proper data pipeline.
    """
    rng = np.random.default_rng(random_state)
    model_dir = Path(model_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------------
    # Device configuration (CPU-only if requested)
    # ---------------------------------------------------------------------
    if force_cpu:
        gpus = tf.config.experimental.list_physical_devices('GPU')
        if gpus:
            try:
                tf.config.experimental.set_visible_devices([], 'GPU')
                logger.info("force_cpu=True → Disabled %d GPU(s). Running on CPU.", len(gpus))
            except Exception as e:
                logger.warning("Could not disable GPUs: %s", e)

    # ---------------------------------------------------------------------
    # 1. Load the trained model
    logger.info("Loading trained model...")
    model = FeatureTokenizerTransformer.load_from_saved(str(model_dir))
    
    # 2. Load and process data using the same pipeline as training
    logger.info("Loading and processing data using training pipeline...")
    pipeline_data = create_datasets(use_enriched_cache=True)
    
    if dataset == "pretraining":
        data_splits = [pipeline_data.pretraining['train'], pipeline_data.pretraining['val']]
    elif dataset == "finetuning":
        data_splits = [pipeline_data.finetuning]
    elif dataset == "holdout":
        data_splits = [pipeline_data.holdout]
    else:
        raise ValueError("dataset must be one of {'pretraining','finetuning','holdout'}")

    # use cat/cont cols from the first split (they are consistent)
    first_split = data_splits[0]
    cat_cols_choice = first_split.X.cat_cols
    cont_cols_choice = first_split.X.cont_cols

    combined_df = pd.concat([d.X.data for d in data_splits], axis=0).reset_index(drop=True)

    logger.info("Selected dataset '%s' with %d samples", dataset, len(combined_df))

    combined_tabular = TabularData(
        data=combined_df,
        cat_cols=cat_cols_choice,
        cont_cols=cont_cols_choice,
    )
    
    # Get model input format
    model_input = combined_tabular.to_model_input()
    
    logger.info(f"Total data available: {len(combined_df)} samples")
    logger.info(f"Categorical columns: {cat_cols_choice}")
    logger.info(f"Continuous columns ({len(cont_cols_choice)}): {cont_cols_choice[:5]}...")
    
    # 3. Create background dataset for explainer
    if background_size > 0 and len(combined_df) > background_size:
        bg_idx = rng.choice(len(combined_df), size=background_size, replace=False)
        background_data = {
            "categorical": model_input["categorical"][bg_idx],
            "continuous": model_input["continuous"][bg_idx],
        }
        background_df = combined_df.iloc[bg_idx].reset_index(drop=True)
    else:
        background_data = model_input
        background_df = combined_df
    
    logger.info(f"Background dataset size: {len(background_df)}")
    
    # 4. Create explanation dataset (samples to explain)
    if sample_size > 0 and len(combined_df) > sample_size:
        explain_idx = rng.choice(len(combined_df), size=sample_size, replace=False)
        data_to_explain = {
            "categorical": model_input["categorical"][explain_idx],
            "continuous": model_input["continuous"][explain_idx],
        }
        explain_df = combined_df.iloc[explain_idx].reset_index(drop=True)
    else:
        data_to_explain = model_input
        explain_df = combined_df
    
    logger.info(f"Explanation dataset size: {len(explain_df)}")
    
    # 5. Tokenize data for SHAP explainer
    logger.info("Tokenizing data...")
    background_tokens = model.tokenizer(background_data)
    tokens_to_explain = model.tokenizer(data_to_explain)
    
    # Convert to numpy arrays for SHAP compatibility
    background_tokens_np = background_tokens.numpy()
    tokens_to_explain_np = tokens_to_explain.numpy()
    
    logger.info(f"Token shapes - Background: {background_tokens_np.shape}, Explain: {tokens_to_explain_np.shape}")
    
    # 6. Create prediction model for SHAP (explains logits)
    logger.info("Creating prediction model wrapper...")
    prediction_model = _create_prediction_model(model)
    
    # 7. Initialize SHAP GradientExplainer
    logger.info("Initializing SHAP GradientExplainer...")
    explainer = shap.GradientExplainer(prediction_model, background_tokens_np)
    
    # 8. Compute SHAP values
    logger.info("Computing SHAP values...")
    raw_shap_values = explainer.shap_values(tokens_to_explain_np)
    
    # Handle multi-output case
    if isinstance(raw_shap_values, list):
        # For multi-output models, use the first output or combine them
        raw_shap_values = raw_shap_values[0]
    
    logger.info(f"Raw SHAP values shape: {raw_shap_values.shape}")
    
    # Handle multi-output model case (shape: samples, tokens, embedding_dim, outputs)
    if len(raw_shap_values.shape) == 4:
        # For multi-output models, we'll focus on the first output for simplicity
        # You could also sum across outputs or analyze each output separately
        raw_shap_values = raw_shap_values[:, :, :, 0]
        logger.info(f"Selected first output, new shape: {raw_shap_values.shape}")
    
    # 9. Aggregate SHAP values from tokens to features
    logger.info("Aggregating SHAP values to feature level...")
    feature_shap_values, feature_names = _aggregate_shap_values(
        raw_shap_values, cat_cols_choice, cont_cols_choice
    )
    
    logger.info(f"Feature-level SHAP values shape: {feature_shap_values.shape}")
    
    # 10. Calculate baseline (expected value) by computing mean prediction on background
    logger.info("Computing baseline prediction...")
    background_predictions = prediction_model.predict(background_tokens_np, verbose=0)
    if len(background_predictions.shape) > 1 and background_predictions.shape[1] > 1:
        # Multi-output model - use first output
        baseline_value = np.mean(background_predictions[:, 0])
    else:
        baseline_value = np.mean(background_predictions)
    
    logger.info(f"Baseline value: {baseline_value}")
    
    # 11. Create SHAP Explanation object using original feature values
    # Use the unscaled, original feature values for better interpretability
    original_feature_values = explain_df[feature_names].values
    
    explanation = shap.Explanation(
        values=feature_shap_values,
        base_values=baseline_value,
        data=original_feature_values,
        feature_names=feature_names,
    )
    
    # 12. Save artifacts
    logger.info(f"Saving SHAP artifacts to {output_dir}")
    np.save(output_dir / "shap_values.npy", feature_shap_values)
    np.save(output_dir / "feature_values.npy", original_feature_values)
    np.save(output_dir / "baseline_value.npy", baseline_value)
    joblib.dump(explanation, output_dir / "shap_explanation.gz")
    
    # Save feature names for reference
    with open(output_dir / "feature_names.txt", "w") as f:
        for name in feature_names:
            f.write(f"{name}\n")
    
    # 13. Log detailed sample outputs if requested
    if log_n_samples > 0:
        logger.info(f"--- Top {log_n_samples} SHAP explanations ---")
        for i in range(min(log_n_samples, len(explain_df))):
            logger.info(f"--- Sample {i} ---")
            for j, name in enumerate(feature_names):
                val = original_feature_values[i, j]
                shap_val = feature_shap_values[i, j]
                logger.info(f"  {name:<30} | Val={val:<15.4f} | SHAP={shap_val:<15.4f}")
            logger.info("-" * 70)
    
    # 14. Generate and save plots
    logger.info("Generating SHAP summary plots...")
    
    # Summary plot (bar chart showing feature importance)
    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        explanation,
        plot_type="bar",
        show=False,
        max_display=max_display,
    )
    plt.tight_layout()
    plt.savefig(output_dir / "shap_summary_bar.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # Beeswarm plot (showing feature values and SHAP values)
    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        explanation,
        plot_type="dot",
        show=False,
        max_display=max_display,
    )
    plt.tight_layout()
    plt.savefig(output_dir / "shap_summary_beeswarm.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"SHAP analysis complete. Artifacts saved to {output_dir}")
    logger.info(f"Explained {len(explain_df)} samples using {len(background_df)} background samples")


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run SHAP GradientExplainer on a saved FT-Transformer model using the training data pipeline."
    )
    p.add_argument(
        "--model_dir",
        required=True,
        help="Directory containing model weights and hyperparameters",
    )
    p.add_argument(
        "--output_dir", 
        required=True, 
        help="Directory to save SHAP analysis artifacts"
    )
    p.add_argument(
        "--background_size",
        type=int,
        default=256,
        help="Number of background samples for SHAP explainer (0 = use all data)",
    )
    p.add_argument(
        "--sample_size", 
        type=int, 
        default=1024, 
        help="Number of samples to explain (0 = use all data)"
    )
    p.add_argument("--random_state", type=int, default=42, help="Random seed")
    p.add_argument(
        "--max_display",
        type=int,
        default=20,
        help="Maximum number of features to display in plots",
    )
    p.add_argument(
        "--log_n_samples",
        type=int,
        default=5,
        help="Number of sample explanations to log in detail (0 = none)",
    )
    p.add_argument(
        "--dataset",
        choices=["pretraining", "finetuning", "holdout"],
        default="finetuning",
        help="Which split to sample SHAP explanations from",
    )
    p.add_argument(
        "--force_cpu",
        action="store_true",
        help="Disable GPUs and force TensorFlow to run on CPU",
    )
    return p


def main():
    parser = _build_arg_parser()
    args = parser.parse_args()

    # Set up logger
    log_path = Path(cfg.LOGS_DIR) 

    # set name of logger to the name of the script
    logger.name = "shap_analysis"
    logger.setLevel(logging.DEBUG)
    logger.addHandler(logging.StreamHandler())
    logger.addHandler(logging.FileHandler(log_path / f"shap_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"))

    try:
        run_shap_analysis(
            model_dir=args.model_dir,
            output_dir=args.output_dir,
            background_size=args.background_size,
            sample_size=args.sample_size,
            random_state=args.random_state,
            max_display=args.max_display,
            log_n_samples=args.log_n_samples,
            dataset=args.dataset,
            force_cpu=args.force_cpu or True,
        )
    except Exception as e:
        logger.error("SHAP analysis failed", exc_info=True)
        raise


if __name__ == "__main__":
    main()