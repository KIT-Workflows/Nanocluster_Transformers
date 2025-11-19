from __future__ import annotations

from typing import Dict, Tuple
from pathlib import Path

import numpy as np
import tensorflow as tf

from engine.modeling.ft_transformer import FeatureTokenizerTransformer


def build_penultimate_model(model: FeatureTokenizerTransformer) -> tf.keras.Model:
    """Create a Keras model that outputs the penultimate (pre-output) vector.

    This taps into the model after the MLP head and before the final Dense output layer.
    """
    n_cat = len(model.hyperparameters["cat_cardinalities"])
    n_cont = model.hyperparameters["continuous_dim"]

    cat_inp = tf.keras.Input(shape=(n_cat,), dtype=tf.int32, name="categorical")
    cont_inp = tf.keras.Input(shape=(n_cont,), dtype=tf.float32, name="continuous")

    tokens = model.tokenizer({"categorical": cat_inp, "continuous": cont_inp})
    x = tokens
    for blk in model.transformer_blocks:
        x = blk(x)
    x = model.flatten(x)
    for layer in model.mlp_layers:
        x = layer(x)
    # Do not apply output_layer; return the pre-output representation
    return tf.keras.Model(inputs={"categorical": cat_inp, "continuous": cont_inp}, outputs=x)


def compute_embeddings(
    model: FeatureTokenizerTransformer,
    X: Dict[str, np.ndarray],
) -> np.ndarray:
    """Compute penultimate-layer embeddings for a batch of samples."""
    rep_model = build_penultimate_model(model)
    return rep_model.predict(X, verbose=0)


