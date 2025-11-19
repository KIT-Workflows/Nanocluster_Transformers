#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
import tensorflow as tf

from engine.modeling.ft_transformer import FeatureTokenizerTransformer
from engine.logmaker import setup_logger


logger = logging.getLogger(__name__)


def _freeze_backbone(m: FeatureTokenizerTransformer) -> None:
    m.tokenizer.trainable = False
    for tb in m.transformer_blocks:
        tb.trainable = False


def _copy_backbone_weights(src: FeatureTokenizerTransformer, dst: FeatureTokenizerTransformer) -> None:
    # Tokenizer: embeddings dict, normalization, and cont projections
    # Copy embeddings by feature name
    for feat_name, emb_layer in src.tokenizer.cat_embeddings.items():
        if feat_name in dst.tokenizer.cat_embeddings:
            dst.tokenizer.cat_embeddings[feat_name].set_weights(emb_layer.get_weights())
    # Layer norm
    dst.tokenizer.cont_norm.set_weights(src.tokenizer.cont_norm.get_weights())
    # Continuous projections (lists aligned by index)
    for i in range(len(dst.tokenizer.cont_projections)):
        dst.tokenizer.cont_projections[i].set_weights(src.tokenizer.cont_projections[i].get_weights())

    # Transformer blocks
    if len(src.transformer_blocks) != len(dst.transformer_blocks):
        raise ValueError("Backbone block count mismatch")
    for i in range(len(src.transformer_blocks)):
        dst.transformer_blocks[i].set_weights(src.transformer_blocks[i].get_weights())


def main() -> None:
    ap = argparse.ArgumentParser(description="Build a Keras model with a ridge head (Dense) on frozen transformer features")
    ap.add_argument("--base_model_dir", type=Path, required=True, help="Directory of the pretrained/finetuned backbone")
    ap.add_argument("--ridge_dir", type=Path, required=True, help="Directory from finetune_ridge.py containing ridge_weights.npz")
    ap.add_argument("--out_model_dir", type=Path, required=True, help="Directory to save the composed Keras model")
    args = ap.parse_args()

    setup_logger("INFO")
    base_model_dir = Path(args.base_model_dir)
    ridge_dir = Path(args.ridge_dir)
    out_dir = Path(args.out_model_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load backbone model and ridge weights
    logger.info("Loading backbone from %s", base_model_dir)
    backbone = FeatureTokenizerTransformer.load_from_saved(str(base_model_dir))
    _freeze_backbone(backbone)

    weights_path = ridge_dir / "ridge_weights.npz"
    if not weights_path.exists():
        raise FileNotFoundError(f"ridge_weights.npz not found at {weights_path}")
    pack = np.load(weights_path)
    W = pack["W"]   # (D_z, T)
    b = pack["b"]   # (T,)

    # Construct a new model with no MLP layers so output_layer is linear on flattened z
    hp = dict(backbone.hyperparameters)
    hp["mlp_hidden_factors"] = []
    output_dim = int(W.shape[1])

    model = FeatureTokenizerTransformer(
        cat_cardinalities=hp["cat_cardinalities"],
        continuous_dim=hp["continuous_dim"],
        output_dim=output_dim,
        cat_embedding_dim=hp["cat_embedding_dim"],
        n_heads=hp["n_heads"],
        n_blocks=hp["n_blocks"],
        d_ff=hp["d_ff"],
        dropout_rate=hp["dropout_rate"],
        transformer_activation=hp["transformer_activation"],
        mlp_hidden_factors=[],
        mlp_activation=hp["mlp_activation"],
    )

    # Build model with dummy input to initialize variables
    n_cat = len(hp["cat_cardinalities"])
    n_cont = int(hp["continuous_dim"]) if isinstance(hp["continuous_dim"], int) else backbone.hyperparameters["continuous_dim"]
    dummy_cat = tf.zeros((1, n_cat), dtype=tf.int32)
    dummy_cont = tf.zeros((1, n_cont), dtype=tf.float32)
    _ = model({"categorical": dummy_cat, "continuous": dummy_cont}, training=False)

    # Copy backbone weights
    _copy_backbone_weights(backbone, model)

    # Set linear head weights from ridge closed form
    # Ensure shapes match
    kernel_shape = model.output_layer.kernel.shape
    if kernel_shape != W.shape:
        raise ValueError(f"Shape mismatch: output_layer kernel {kernel_shape} vs W {W.shape}")
    model.output_layer.set_weights([W, b])

    # Update hyperparameters snapshot to reflect empty MLP
    model.hyperparameters["mlp_hidden_factors"] = []
    model.hyperparameters["output_dim"] = output_dim

    # Save model in the project’s canonical format
    model.save_with_hyperparameters(str(out_dir))
    logger.info("Saved Keras ridge-head model to %s", out_dir)


if __name__ == "__main__":
    main()


