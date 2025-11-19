from __future__ import annotations

"""Train a FeatureTokenizerTransformer from a saved hyper-parameter JSON.

This module is the first step of the post-Optuna pipeline.  It takes a file
containing the best trial's hyper-parameters, trains the model for a full set
of epochs on the *combined* pre-training split produced by
``create_datasets`` and stores the resulting model directory.  It can be used
as a library function or via its CLI.
"""

import argparse
import ast
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Tuple, Optional

import sys
from datetime import datetime

import numpy as np
import pandas as pd
import tensorflow as tf

from engine.config import config as cfg
from engine.data.data_types import TabularData
from engine.data.datasets_creation import create_datasets
from engine.modeling.ft_transformer import FeatureTokenizerTransformer
from engine.modeling.contrastive import ContrastiveFTTransformer

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and TensorFlow for reproducibility."""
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
    logger.info("Seeds set to %s (deterministic ops enabled)", seed)


def _parse_value(value: Any) -> Any:
    """Attempt to convert strings that look like Python literals back to objects."""
    if isinstance(value, str) and value and value[0] in "([" and value[-1] in ")]":
        try:
            return ast.literal_eval(value)
        except (SyntaxError, ValueError):
            return value
    return value


def load_hparams(path: Path | str) -> Dict[str, Any]:
    """Load hyper-parameters from JSON/YAML; currently supports JSON only."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Hyper-parameter file not found: {path}")

    if path.suffix.lower() != ".json":
        raise ValueError("Only JSON hyper-parameter files are supported for now.")

    with path.open() as f:
        hp_raw = json.load(f)

    # Map any string literals back to Python objects (e.g. "(64, 32)" -> (64, 32))
    hparams = {k: _parse_value(v) for k, v in hp_raw.items()}
    return hparams


# ---------------------------------------------------------------------------
# Core training routine
# ---------------------------------------------------------------------------

def _build_model(
    hparams: Dict[str, Any],
    cat_cardinalities: Dict[str, int],
    continuous_dim: int,
    output_dim: int,
    learning_rate: float,
    weight_decay: float,
    loss_function: str,
) -> tf.keras.Model:
    """Instantiate and compile a FeatureTokenizerTransformer."""
    tf.keras.backend.clear_session()

    # Cast float-int hyperparameters to int where necessary
    int_params = [
        "cat_embedding_dim",
        "n_heads",
        "n_blocks",
        "d_ff",
    ]
    for k in int_params:
        if k in hparams and isinstance(hparams[k], float):
            hparams[k] = int(hparams[k])

    model = FeatureTokenizerTransformer(
        cat_cardinalities=cat_cardinalities,
        continuous_dim=continuous_dim,
        output_dim=output_dim,
        **hparams,
    )

    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=weight_decay),
        loss=loss_function,
        metrics=["mean_absolute_error"],
    )
    return model


def train_from_hparams(
    hparams_path: Path | str,
    output_dir: Path | str,
    *,
    epochs: int = 400,
    batch_size: int | None = None,
    learning_rate: float | None = None,
    seed: int = 42,
    verbose: int = 1,
    patience: int = 50,
) -> Path:
    """Train full-epoch model from hyper-parameters and save it.

    Parameters
    ----------
    hparams_path: Path | str
        JSON file produced from Optuna containing a *single* trial's ``trial.params``.
    output_dir: Path | str
        Where the trained model (and copied hyper-parameters) will be saved.
    epochs: int, default 400
        Full training epochs.
    batch_size, learning_rate: optional overrides.  If ``None`` the values
        from the JSON are used.
    seed: int, default 42
        Global random seed.
    verbose: int, default 1
        Keras fit verbosity.
    patience: int, default 50
        Early-stopping patience.

    Returns
    -------
    Path to the saved model directory (``output_dir``).
    """
    seed_everything(seed)

    hparams_all = load_hparams(hparams_path)

    # Extract special keys (they may be overridden via CLI)
    learning_rate = learning_rate or hparams_all.pop("learning_rate", 1e-3)
    # Ensure batch_size is an int (JSON may store it as float)
    batch_size = batch_size or hparams_all.pop("batch_size", 256)
    batch_size = int(batch_size)
    weight_decay = hparams_all.pop("weight_decay", 0.0)
    loss_function = hparams_all.pop("loss_function", "mean_squared_error")

    logger.info("Loaded hyper-parameters from %s", hparams_path)
    logger.info("Core optimisation params: lr=%s, batch_size=%s, weight_decay=%s, loss=%s",
                learning_rate, batch_size, weight_decay, loss_function)

    # ---------------------------------------------------------------------
    # Data
    # ---------------------------------------------------------------------
    logger.info("Creating datasets (use_enriched_cache=True)…")
    pipeline_data = create_datasets(use_enriched_cache=True)

    # Combine train + val for full pre-training
    train_df = (
        pipeline_data.pretraining["train"].X.data.copy()
    )
    val_df = pipeline_data.pretraining["val"].X.data.copy()
    full_X_df = pd.concat([train_df, val_df], axis=0, ignore_index=True)

    train_y = pipeline_data.pretraining["train"].y.copy()
    val_y = pipeline_data.pretraining["val"].y.copy()
    full_y = pd.concat([train_y, val_y], axis=0, ignore_index=True)

    full_tab = TabularData(
        data=full_X_df,
        cat_cols=pipeline_data.pretraining["train"].X.cat_cols,
        cont_cols=pipeline_data.pretraining["train"].X.cont_cols,
    )
    X_full = full_tab.to_model_input()
    y_full = full_y.to_numpy()

    cat_cardinalities = pipeline_data.cat_cardinalities
    continuous_dim = full_tab.continuous_dim
    output_dim = y_full.shape[1]

    logger.info("Training data shape: X_cat=%s, X_cont=%s, y=%s",
                X_full["categorical"].shape, X_full["continuous"].shape, y_full.shape)

    # ---------------------------------------------------------------------
    model = _build_model(
        hparams=hparams_all,
        cat_cardinalities=cat_cardinalities,
        continuous_dim=continuous_dim,
        output_dim=output_dim,
        learning_rate=float(learning_rate),
        weight_decay=float(weight_decay),
        loss_function=str(loss_function),
    )

    # With full-training (no validation set), monitor training loss for early stopping
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="loss",
        patience=patience,
        restore_best_weights=True,
    )

    history = model.fit(
        X_full,
        y_full,
        epochs=epochs,
        batch_size=batch_size,
        verbose=verbose,
        callbacks=[early_stop],
        shuffle=False,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Ensure model is built before saving (subclassed models with custom train_step can be lazy-built)
    try:
        dummy_cat = tf.zeros((1, len(cat_cardinalities)), dtype=tf.int32)
        dummy_cont = tf.zeros((1, continuous_dim), dtype=tf.float32)
        _ = model({"categorical": dummy_cat, "continuous": dummy_cont}, training=False)
    except Exception as e:
        logger.warning("[CL] Dummy build before save failed (continuing): %s", e)

    model.save_with_hyperparameters(str(output_dir))

    # Save training history for reference
    with (output_dir / "training_history.json").open("w") as f:
        json.dump({k: [float(x) for x in v] for k, v in history.history.items()}, f, indent=2)

    # Copy hyper-parameters (after overrides) for posterity
    final_hp = hparams_all.copy()
    final_hp.update({
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "weight_decay": weight_decay,
        "loss_function": loss_function,
        "epochs": epochs,
    })
    with (output_dir / "hparams_final.json").open("w") as f:
        json.dump(final_hp, f, indent=2)

    logger.info("Model saved to %s", output_dir)
    return output_dir


# ---------------------------------------------------------------------------
# Continue training from an existing base model
# ---------------------------------------------------------------------------

def continue_full_training(
    base_model_dir: Path | str,
    output_dir: Path | str,
    *,
    epochs: int,
    batch_size: Optional[int] = None,
    learning_rate: Optional[float] = None,
    hparams_json: Optional[Path | str] = None,
    seed: int = 42,
    verbose: int = 1,
    patience: int = 50,
) -> Path:
    """Continue full training from a previously saved model directory.
    Trains for ``epochs`` additional epochs on the combined pretraining split.
    """
    if epochs <= 0:
        raise ValueError("epochs must be > 0 to continue training")
    seed_everything(seed)

    # Data: identical to train_from_hparams
    logger.info("Creating datasets (use_enriched_cache=True)…")
    pipeline_data = create_datasets(use_enriched_cache=True)

    # Combine train + val for full pre-training
    train_df = pipeline_data.pretraining["train"].X.data.copy()
    val_df = pipeline_data.pretraining["val"].X.data.copy()
    full_X_df = pd.concat([train_df, val_df], axis=0, ignore_index=True)

    train_y = pipeline_data.pretraining["train"].y.copy()
    val_y = pipeline_data.pretraining["val"].y.copy()
    full_y = pd.concat([train_y, val_y], axis=0, ignore_index=True)

    full_tab = TabularData(
        data=full_X_df,
        cat_cols=pipeline_data.pretraining["train"].X.cat_cols,
        cont_cols=pipeline_data.pretraining["train"].X.cont_cols,
    )
    X_full = full_tab.to_model_input()
    y_full = full_y.to_numpy()

    logger.info(
        "Continue training data shape: X_cat=%s, X_cont=%s, y=%s",
        X_full["categorical"].shape,
        X_full["continuous"].shape,
        y_full.shape,
    )

    # Load base model
    base_model_dir = Path(base_model_dir)
    logger.info("Loading base model from %s", base_model_dir)
    model = FeatureTokenizerTransformer.load_from_saved(str(base_model_dir))

    # Resolve training hyper-parameters
    # Priority: CLI args > hparams_final.json > provided hparams_json > model defaults > fallbacks
    hp_final_path = base_model_dir / "hparams_final.json"
    
    # Load optional external hparams JSON (e.g., best_trial_*.json)
    hp_from_json: Dict[str, Any] | None = None
    if hparams_json is not None:
        try:
            hp_from_json = load_hparams(hparams_json)
            logger.info("Loaded external hyperparameters from %s", hparams_json)
        except Exception as e:
            logger.warning("Failed to load external hparams from %s: %s", hparams_json, e)
            hp_from_json = None

    # Try loading hparams_final.json from previous run
    hp_final: Dict[str, Any] | None = None
    if hp_final_path.exists():
        try:
            with hp_final_path.open() as f:
                hp_final = json.load(f)
            logger.info("Loaded previous run hyperparameters from %s", hp_final_path)
        except Exception as e:
            logger.warning("Failed to load hparams_final.json: %s", e)
            hp_final = None

    # Resolve each parameter with proper priority - NO FALLBACK DEFAULTS
    # Learning rate
    if learning_rate is not None:
        lr = float(learning_rate)
    elif hp_final is not None and "learning_rate" in hp_final:
        lr = float(hp_final["learning_rate"])
    elif hp_from_json is not None and "learning_rate" in hp_from_json:
        lr = float(hp_from_json["learning_rate"])
    else:
        raise ValueError(
            f"Cannot determine learning_rate for continuing training from {base_model_dir}. "
            "Provide it via CLI argument, ensure hparams_final.json exists in the model directory, "
            "or provide hparams_json parameter."
        )

    # Batch size  
    if batch_size is not None:
        bs = int(batch_size)
    elif hp_final is not None and "batch_size" in hp_final:
        bs = int(hp_final["batch_size"])
    elif hp_from_json is not None and "batch_size" in hp_from_json:
        bs = int(hp_from_json["batch_size"])
    else:
        raise ValueError(
            f"Cannot determine batch_size for continuing training from {base_model_dir}. "
            "Provide it via CLI argument, ensure hparams_final.json exists in the model directory, "
            "or provide hparams_json parameter."
        )

    # Weight decay
    if hp_final is not None and "weight_decay" in hp_final:
        weight_decay = float(hp_final["weight_decay"])
    elif hp_from_json is not None and "weight_decay" in hp_from_json:
        weight_decay = float(hp_from_json["weight_decay"])
    elif "weight_decay" in model.hyperparameters:
        weight_decay = float(model.hyperparameters["weight_decay"])
    else:
        raise ValueError(
            f"Cannot determine weight_decay for continuing training from {base_model_dir}. "
            "Ensure hparams_final.json exists in the model directory, provide hparams_json parameter, "
            "or the model hyperparameters contain weight_decay."
        )

    # Loss function
    if hp_final is not None and "loss_function" in hp_final:
        loss_function = str(hp_final["loss_function"])
    elif hp_from_json is not None and "loss_function" in hp_from_json:
        loss_function = str(hp_from_json["loss_function"])
    elif "loss_function" in model.hyperparameters:
        loss_function = str(model.hyperparameters["loss_function"])
    else:
        raise ValueError(
            f"Cannot determine loss_function for continuing training from {base_model_dir}. "
            "Ensure hparams_final.json exists in the model directory, provide hparams_json parameter, "
            "or the model hyperparameters contain loss_function."
        )

    # Log model architecture and resolved training HPs for consistency checks
    try:
        logger.info("Loaded model hyperparameters (architecture):\n%s", json.dumps(model.hyperparameters, indent=2, sort_keys=True))
    except Exception:
        logger.info("Loaded model hyperparameters (architecture): %s", model.hyperparameters)

    logger.info(
        "Resolved training hyperparameters → lr=%s, batch_size=%s, weight_decay=%s, loss=%s",
        lr, bs, weight_decay, loss_function,
    )

    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=lr, weight_decay=weight_decay),
        loss=loss_function,
        metrics=["mean_absolute_error"],
    )

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="loss",
        patience=patience,
        restore_best_weights=True,
    )

    history = model.fit(
        X_full,
        y_full,
        epochs=int(epochs),
        batch_size=int(bs),
        verbose=verbose,
        callbacks=[early_stop],
        shuffle=False,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_with_hyperparameters(str(output_dir))

    with (output_dir / "continued_training_history.json").open("w") as f:
        json.dump({k: [float(x) for x in v] for k, v in history.history.items()}, f, indent=2)

    # Write resolved hyper-parameters used for this continuation
    final_hp = {
        "learning_rate": lr,
        "batch_size": bs,
        "weight_decay": weight_decay,
        "loss_function": loss_function,
        "epochs_additional": int(epochs),
        "continued_from": str(base_model_dir),
    }
    with (output_dir / "hparams_final.json").open("w") as f:
        json.dump(final_hp, f, indent=2)

    logger.info("Continued model saved to %s", output_dir)
    return output_dir


# ---------------------------------------------------------------------------
# Multi-task contrastive pretraining (uses combined pretraining split)
# ---------------------------------------------------------------------------

def train_multitask_contrastive_from_hparams(
    hparams_path: Path | str,
    output_dir: Path | str,
    *,
    epochs: int = 200,
    batch_size: int | None = None,
    learning_rate: float | None = None,
    seed: int = 42,
    verbose: int = 1,
    patience: int = 25,
    # Contrastive-specific sensible defaults
    contrastive_weight: float = 0.5,
    temperature: float = 0.2,
    projection_dim: int = 128,
    cont_jitter_std: float = 0.05,
    cont_dropout_prob: float = 0.1,
    cat_replace_prob: float = 0.05,
    monitor: str = "total_loss",
) -> Path:
    """Multi-task contrastive + supervised pretraining with sensible defaults.

    Reuses the Optuna-chosen backbone from ``hparams_path`` and mixes a
    contrastive objective with the supervised regression loss during pretraining.
    Saves a model directory compatible with the existing fine-tuning stages.
    """
    seed_everything(seed)

    hparams_all = load_hparams(hparams_path)

    # Extract optimisation params and leave only architecture in hparams_all
    learning_rate = learning_rate or hparams_all.pop("learning_rate", 1e-3)
    batch_size = batch_size or hparams_all.pop("batch_size", 256)
    batch_size = int(batch_size)
    weight_decay = hparams_all.pop("weight_decay", 0.0)
    loss_function = hparams_all.pop("loss_function", "mean_squared_error")

    logger.info("[CL] Loaded hyper-parameters from %s", hparams_path)
    logger.info(
        "[CL] Optimisation params: lr=%s, batch_size=%s, weight_decay=%s, loss=%s",
        learning_rate,
        batch_size,
        weight_decay,
        loss_function,
    )

    # Data: use enriched cache and combine onemetal train + val
    logger.info("[CL] Creating datasets (use_enriched_cache=True)…")
    pipeline_data = create_datasets(use_enriched_cache=True)

    train_df = pipeline_data.pretraining["train"].X.data.copy()
    val_df = pipeline_data.pretraining["val"].X.data.copy()
    full_X_df = pd.concat([train_df, val_df], axis=0, ignore_index=True)

    train_y = pipeline_data.pretraining["train"].y.copy()
    val_y = pipeline_data.pretraining["val"].y.copy()
    full_y = pd.concat([train_y, val_y], axis=0, ignore_index=True)

    full_tab = TabularData(
        data=full_X_df,
        cat_cols=pipeline_data.pretraining["train"].X.cat_cols,
        cont_cols=pipeline_data.pretraining["train"].X.cont_cols,
    )
    X_full = full_tab.to_model_input()
    y_full = full_y.to_numpy()

    cat_cardinalities = pipeline_data.cat_cardinalities
    continuous_dim = full_tab.continuous_dim
    output_dim = y_full.shape[1]

    logger.info(
        "[CL] Data shape: X_cat=%s, X_cont=%s, y=%s",
        X_full["categorical"].shape,
        X_full["continuous"].shape,
        y_full.shape,
    )

    # Build contrastive multi-task model using the same backbone hyperparameters
    tf.keras.backend.clear_session()

    # Cast int-like floats
    for k in ["cat_embedding_dim", "n_heads", "n_blocks", "d_ff"]:
        if k in hparams_all and isinstance(hparams_all[k], float):
            hparams_all[k] = int(hparams_all[k])

    model = ContrastiveFTTransformer(
        cat_cardinalities=cat_cardinalities,
        continuous_dim=continuous_dim,
        output_dim=output_dim,
        projection_dim=int(projection_dim),
        contrastive_weight=float(contrastive_weight),
        temperature=float(temperature),
        cont_jitter_std=float(cont_jitter_std),
        cont_dropout_prob=float(cont_dropout_prob),
        cat_replace_prob=float(cat_replace_prob),
        **hparams_all,
    )

    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=float(learning_rate), weight_decay=float(weight_decay)),
        loss=str(loss_function),
        metrics=["mean_absolute_error"],
    )

    # Monitor combined objective returned by train_step
    # Choose direction for early stopping
    monitor_lower_is_better = {
        "loss",
        "val_loss",
        "total_loss",
        "contrastive_loss",
        "mean_absolute_error",
        "val_mean_absolute_error",
    }
    mode = "min" if monitor in monitor_lower_is_better or monitor.endswith("loss") else "auto"

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor=monitor,
        patience=int(patience),
        restore_best_weights=True,
        mode=mode,
    )

    history = model.fit(
        X_full,
        y_full,
        epochs=int(epochs),
        batch_size=int(batch_size),
        verbose=verbose,
        callbacks=[early_stop],
        shuffle=False,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Ensure model is built before saving (subclassed models with custom train_step can be lazy-built)
    try:
        dummy_cat = tf.zeros((1, len(cat_cardinalities)), dtype=tf.int32)
        dummy_cont = tf.zeros((1, continuous_dim), dtype=tf.float32)
        _ = model({"categorical": dummy_cat, "continuous": dummy_cont}, training=False)
    except Exception as e:
        logger.warning("[CL] Dummy build before save failed (continuing): %s", e)
    
    model.save_with_hyperparameters(str(output_dir))

    # Persist training curves including total_loss/contrastive_loss
    with (output_dir / "training_history_contrastive.json").open("w") as f:
        json.dump({k: [float(x) for x in v] for k, v in history.history.items()}, f, indent=2)

    # Record run hyperparameters actually used
    final_hp = hparams_all.copy()
    final_hp.update({
        "learning_rate": float(learning_rate),
        "batch_size": int(batch_size),
        "weight_decay": float(weight_decay),
        "loss_function": str(loss_function),
        "epochs": int(epochs),
        "contrastive_weight": float(contrastive_weight),
        "temperature": float(temperature),
        "projection_dim": int(projection_dim),
        "cont_jitter_std": float(cont_jitter_std),
        "cont_dropout_prob": float(cont_dropout_prob),
        "cat_replace_prob": float(cat_replace_prob),
        "monitor": monitor,
    })
    with (output_dir / "hparams_final.json").open("w") as f:
        json.dump(final_hp, f, indent=2)

    logger.info("[CL] Multi-task contrastive model saved to %s", output_dir)
    return output_dir

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train FT-Transformer from a saved hyper-parameter JSON")
    p.add_argument("--hparams_json", required=True, help="Path to JSON file with hyper-parameters")
    p.add_argument("--output_dir", required=True, help="Where to save the trained model")
    p.add_argument("--epochs", type=int, default=400, help="Training epochs (default: 400)")
    p.add_argument("--batch_size", type=int, default=None, help="Override batch size")
    p.add_argument("--learning_rate", type=float, default=None, help="Override learning rate")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--patience", type=int, default=50, help="Early-stopping patience")
    p.add_argument("--verbose", type=int, default=1, help="Keras verbosity level")
    return p


def main() -> None:
    args = _build_arg_parser().parse_args()

    # ---------------------------------------------------------------------
    # Robust logging: stream to console AND write to a timestamped log file
    # ---------------------------------------------------------------------
    output_dir_path = Path(args.output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    log_file = output_dir_path / f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, mode="w"),
        ],
    )
    logging.getLogger(__name__).info("Logging to %s", log_file)

    train_from_hparams(
        hparams_path=args.hparams_json,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        verbose=args.verbose,
        patience=args.patience,
    )


if __name__ == "__main__":
    main()
