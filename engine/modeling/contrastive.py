from __future__ import annotations

from typing import Dict, Tuple

import logging
import tensorflow as tf
from tensorflow.keras import layers

from .ft_transformer import FeatureTokenizerTransformer

logger = logging.getLogger(__name__)


def _l2_normalize(x: tf.Tensor, axis: int = -1) -> tf.Tensor:
    return tf.math.l2_normalize(x, axis=axis)


def nt_xent_loss(z_i: tf.Tensor, z_j: tf.Tensor, temperature: float = 0.2) -> tf.Tensor:
    """
    NT-Xent (InfoNCE) loss for a batch of positive pairs (z_i, z_j).

    Inputs are assumed to be L2-normalized. Shapes: (batch, dim).
    """
    batch_size = tf.shape(z_i)[0]
    z = tf.concat([z_i, z_j], axis=0)  # (2B, D)

    # Cosine similarity matrix since z is normalized
    sim = tf.linalg.matmul(z, z, transpose_b=True)  # (2B, 2B)

    # Mask out self-similarity by setting diagonal to a very negative value
    very_neg = tf.constant(-1e9, dtype=sim.dtype)
    sim = tf.linalg.set_diag(sim, tf.fill([tf.shape(sim)[0]], very_neg))

    # Temperature scaling
    logits = sim / temperature

    # Positive indices: for i in [0..B-1], positive is i+B; for i in [B..2B-1], positive is i-B
    labels_first = tf.range(batch_size, 2 * batch_size)
    labels_second = tf.range(0, batch_size)
    labels = tf.concat([labels_first, labels_second], axis=0)

    loss = tf.keras.losses.sparse_categorical_crossentropy(labels, logits, from_logits=True)
    return tf.reduce_mean(loss)


class ContrastiveFTTransformer(FeatureTokenizerTransformer):
    """
    Multi-task variant that mixes supervised loss with a contrastive objective in train_step.

    The public call() remains unchanged for compatibility with existing inference/fine-tuning code.
    """

    def __init__(
        self,
        *,
        projection_dim: int = 128,
        contrastive_weight: float = 0.5,
        temperature: float = 0.2,
        cont_jitter_std: float = 0.05,
        cont_dropout_prob: float = 0.1,
        cat_replace_prob: float = 0.05,
        **kwargs,
    ):
        super().__init__(**kwargs)

        # Augmentation + contrastive hyperparameters (kept separate from self.hyperparameters to avoid load issues)
        self.projection_dim = projection_dim
        self.contrastive_weight = contrastive_weight
        self.temperature = temperature
        self.cont_jitter_std = cont_jitter_std
        self.cont_dropout_prob = cont_dropout_prob
        self.cat_replace_prob = cat_replace_prob

        # Simple pooling of token sequence, then projection + L2 norm
        self._token_pool = layers.GlobalAveragePooling1D()
        self._proj_head = tf.keras.Sequential([
            layers.Dense(self.hyperparameters["d_ff"], activation=self.hyperparameters["mlp_activation"]),
            layers.Dense(self.projection_dim, use_bias=False),
            layers.Lambda(lambda t: _l2_normalize(t, axis=-1)),
        ])

    # Encoder used for contrastive embeddings
    def encode(self, inputs: Dict[str, tf.Tensor], training: bool = False) -> tf.Tensor:
        x = self.tokenizer(inputs, training=training)
        for blk in self.transformer_blocks:
            x = blk(x, training=training)
        h = self._token_pool(x)
        return self._proj_head(h, training=training)

    def _augment(self, inputs: Dict[str, tf.Tensor]) -> Dict[str, tf.Tensor]:
        """
        Lightweight tabular augmentations.
        Assumes continuous inputs were scaled (RobustScaler), so jitter std in [0.01, 0.1] is sensible.
        """
        cat = inputs["categorical"]
        cont = inputs["continuous"]

        # Continuous: Gaussian jitter + feature dropout
        if self.tokenizer.continuous_dim > 0:
            cont_noise = tf.random.normal(tf.shape(cont), mean=0.0, stddev=self.cont_jitter_std, dtype=cont.dtype)
            cont_aug = cont + cont_noise
            if self.cont_dropout_prob > 0.0:
                keep_mask = tf.cast(tf.random.uniform(tf.shape(cont_aug)) > self.cont_dropout_prob, cont_aug.dtype)
                cont_aug = cont_aug * keep_mask
        else:
            cont_aug = cont

        # Categorical: random replacement with small probability per feature
        if len(self.tokenizer.cat_cardinalities) > 0:
            cat = tf.cast(cat, tf.int32)
            batch_size = tf.shape(cat)[0]
            n_cat = tf.shape(cat)[1]

            if self.cat_replace_prob > 0.0:
                replace_mask = tf.random.uniform(tf.shape(cat), dtype=tf.float32) < tf.cast(self.cat_replace_prob, tf.float32)

                # Build per-column random values within each column's cardinality
                rand_cols = []
                # Preserve the insertion order used to build cat inputs
                feat_names = list(self.tokenizer.cat_cardinalities.keys())
                for j, feat_name in enumerate(feat_names):
                    cardinality = int(self.tokenizer.cat_cardinalities[feat_name])
                    if cardinality <= 1:
                        rand_col = tf.zeros((batch_size,), dtype=tf.int32)
                    else:
                        rand_col = tf.random.uniform((batch_size,), minval=0, maxval=cardinality, dtype=tf.int32)
                    rand_cols.append(rand_col)
                rand_vals = tf.stack(rand_cols, axis=1)  # (B, n_cat)
                cat_aug = tf.where(replace_mask, rand_vals, cat)
            else:
                cat_aug = cat
        else:
            cat_aug = cat

        return {"categorical": cat_aug, "continuous": cont_aug}

    def train_step(self, data: Tuple[Dict[str, tf.Tensor], tf.Tensor]):
        inputs, y_true = data
        v1 = self._augment(inputs)
        v2 = self._augment(inputs)

        with tf.GradientTape() as tape:
            # Supervised forward
            y_pred = super().call(inputs, training=True)

            # Contrastive views
            z1 = self.encode(v1, training=True)
            z2 = self.encode(v2, training=True)

            # Mix supervised and contrastive objectives
            task_loss = self.compute_loss(x=inputs, y=y_true, y_pred=y_pred, training=True)
            cl_loss = nt_xent_loss(z1, z2, temperature=self.temperature)
            total_loss = task_loss + self.contrastive_weight * cl_loss

        trainable_vars = self.trainable_variables
        grads = tape.gradient(total_loss, trainable_vars)
        self.optimizer.apply_gradients(zip(grads, trainable_vars))

        # Update standard metrics on the supervised predictions (Keras 3 style)
        for metric in self.metrics:
            metric.update_state(y_true, y_pred)
        results = {metric.name: metric.result() for metric in self.metrics}
        # Ensure logs include supervised loss as 'loss' and the combined objective as 'total_loss'
        results.update({
            "loss": task_loss,
            "contrastive_loss": cl_loss,
            "total_loss": total_loss,
        })
        return results



