import os
import json
import tensorflow as tf
from tensorflow.keras import layers, Model
from typing import Dict, List, Optional, Tuple
import numpy as np
from ..config import config as cfg
from ..data.data_types import TabularData

class FeatureTokenizer(layers.Layer):
    """
    Tokenizes categorical and continuous features into a unified token sequence.
    """
    def __init__(
        self,
        cat_cardinalities: Dict[str, int],
        cat_embedding_dim: int,
        continuous_dim: int,
        dropout_rate: float = 0.1,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.cat_cardinalities = cat_cardinalities
        self.cat_embedding_dim = cat_embedding_dim
        self.continuous_dim = continuous_dim
        self.dropout_rate = dropout_rate
        
        # Create embedding layers for each categorical feature
        self.cat_embeddings = {}
        for feat_name, cardinality in cat_cardinalities.items():
            self.cat_embeddings[feat_name] = layers.Embedding(
                input_dim=cardinality,
                output_dim=cat_embedding_dim,
                name=f"embedding_{feat_name}"
            )
        
        # Layers for continuous features: one projection layer per feature
        self.cont_norm = layers.LayerNormalization(name="continuous_norm")
        self.cont_projections = [
            layers.Dense(cat_embedding_dim, activation="linear", name=f"cont_projection_{i}")
            for i in range(self.continuous_dim)
        ]
        self.dropout = layers.Dropout(dropout_rate)

    def call(self, inputs: Dict[str, tf.Tensor], training: bool = False) -> tf.Tensor:
        cat_inputs = inputs["categorical"]  # Shape: (batch_size, n_cat_features)
        cont_inputs = inputs["continuous"]  # Shape: (batch_size, n_cont_features)
        
        # Process categorical features
        cat_embeddings = []
        for i, (feat_name, _) in enumerate(self.cat_cardinalities.items()):
            embedding_layer = self.cat_embeddings[feat_name]
            cat_feature = cat_inputs[:, i]
            embedded = embedding_layer(cat_feature)  # (batch_size, embedding_dim)
            cat_embeddings.append(embedded)
        
        # Stack categorical embeddings
        if cat_embeddings:
            cat_tokens = tf.stack(cat_embeddings, axis=1)  # (batch_size, n_cat_features, embedding_dim)
        else:
            batch_size = tf.shape(cont_inputs)[0] if self.continuous_dim > 0 else 0
            cat_tokens = tf.zeros((batch_size, 0, self.cat_embedding_dim))
        
        # Process continuous features: one token per feature
        cont_embeddings = []
        if self.continuous_dim > 0:
            cont_normalized = self.cont_norm(cont_inputs)
            for i in range(self.continuous_dim):
                cont_feature = cont_normalized[:, i:i+1] # Shape: (batch_size, 1)
                projection_layer = self.cont_projections[i]
                embedded = projection_layer(cont_feature) # Shape: (batch_size, cat_embedding_dim)
                cont_embeddings.append(embedded)

        if cont_embeddings:
            cont_tokens = tf.stack(cont_embeddings, axis=1) # (batch_size, n_cont_features, embedding_dim)
        else:
            batch_size = tf.shape(cat_inputs)[0] if cat_embeddings else 0
            cont_tokens = tf.zeros((batch_size, 0, self.cat_embedding_dim))
        
        # Combine tokens
        all_tokens = tf.concat([cat_tokens, cont_tokens], axis=1)
        return self.dropout(all_tokens, training=training)

    def get_config(self):
        config = super().get_config()
        config.update({
            "cat_cardinalities": self.cat_cardinalities,
            "cat_embedding_dim": self.cat_embedding_dim,
            "continuous_dim": self.continuous_dim,
            "dropout_rate": self.dropout_rate,
        })
        return config

class TransformerBlock(layers.Layer):
    """
    A transformer block with multi-head attention and feed-forward network.
    """
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        ff_dim: int,
        dropout_rate: float = 0.1,
        activation: str = "relu",
        **kwargs
    ):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.dropout_rate = dropout_rate
        self.activation = activation

        assert embed_dim % num_heads == 0, "Embedding dimension must be divisible by number of heads"
        self.att = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim // num_heads,
            dropout=dropout_rate
        )
        self.ffn = tf.keras.Sequential([
            layers.Dense(ff_dim, activation=activation),
            layers.Dense(embed_dim),
        ])
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(dropout_rate)
        self.dropout2 = layers.Dropout(dropout_rate)

    def call(self, inputs: tf.Tensor, training: bool = False) -> tf.Tensor:
        attn_output = self.att(inputs, inputs)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)
        
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)

    def get_config(self):
        config = super().get_config()
        config.update({
            "embed_dim": self.embed_dim,
            "num_heads": self.num_heads,
            "ff_dim": self.ff_dim,
            "dropout_rate": self.dropout_rate,
            "activation": self.activation,
        })
        return config

class FeatureTokenizerTransformer(Model):
    """
    Main model class that combines feature tokenization, transformer blocks, and prediction head.
    """
    def __init__(
        self,
        cat_cardinalities: Dict[str, int],
        continuous_dim: int,
        output_dim: int,
        cat_embedding_dim: int = 32,
        n_heads: int = 4,
        n_blocks: int = 3,
        d_ff: int = 128,
        dropout_rate: float = 0.1,
        transformer_activation: str = "relu",
        mlp_hidden_factors: List[int] = [2, 1],
        mlp_activation: str = "relu",
        weight_decay: float = 1e-4,
        loss_function: str = "mse",
        **kwargs
    ):
        super().__init__(**kwargs)
        
        # Save hyperparameters
        self.hyperparameters = {
            "cat_cardinalities": cat_cardinalities,
            "continuous_dim": continuous_dim,
            "output_dim": output_dim,
            "cat_embedding_dim": cat_embedding_dim,
            "n_heads": n_heads,
            "n_blocks": n_blocks,
            "d_ff": d_ff,
            "dropout_rate": dropout_rate,
            "transformer_activation": transformer_activation,
            "mlp_hidden_factors": mlp_hidden_factors,
            "mlp_activation": mlp_activation,
            "weight_decay": weight_decay,
            "loss_function": loss_function,
        }
        
        # Feature tokenization
        self.tokenizer = FeatureTokenizer(
            cat_cardinalities=cat_cardinalities,
            cat_embedding_dim=cat_embedding_dim,
            continuous_dim=continuous_dim,
            dropout_rate=dropout_rate
        )
        
        # Transformer blocks
        self.transformer_blocks = [
            TransformerBlock(
                embed_dim=cat_embedding_dim,
                num_heads=n_heads,
                ff_dim=d_ff,
                dropout_rate=dropout_rate,
                activation=transformer_activation
            ) for _ in range(int(n_blocks))
        ]
        
        # Prediction head
        self.flatten = layers.Flatten()
        
        # Calculate MLP layer dimensions
        # The input to the MLP is the flattened output of the transformer blocks.
        # Its dimension is sequence_length * embedding_dim.
        sequence_length = len(cat_cardinalities) + continuous_dim
        flattened_dim = sequence_length * cat_embedding_dim
        
        mlp_dims = [int(flattened_dim * factor) for factor in mlp_hidden_factors]
        
        # Build MLP layers
        self.mlp_layers = []
        for dim in mlp_dims:
            self.mlp_layers.extend([
                layers.Dense(dim, activation=mlp_activation),
                layers.Dropout(dropout_rate)
            ])
        
        # Output layer
        self.output_layer = layers.Dense(output_dim)

    def call(self, inputs: Dict[str, tf.Tensor], training: bool = False) -> tf.Tensor:
        # Tokenize features
        x = self.tokenizer(inputs, training=training)
        
        # Apply transformer blocks
        for transformer_block in self.transformer_blocks:
            x = transformer_block(x, training=training)
        
        # Flatten and apply MLP
        x = self.flatten(x)
        for layer in self.mlp_layers:
            x = layer(x, training=training)
        
        # Final prediction
        return self.output_layer(x)

    def save_with_hyperparameters(self, save_path: str):
        """Save both the model weights and hyperparameters."""
        # Create directory if it doesn't exist
        os.makedirs(save_path, exist_ok=True)
        
        # Save model weights with correct extension
        self.save_weights(os.path.join(save_path, "model_weights.weights.h5"))
        
        # Save hyperparameters
        with open(os.path.join(save_path, "hyperparameters.json"), "w") as f:
            json.dump(self.hyperparameters, f, indent=2)

    @classmethod
    def load_from_saved(cls, load_path: str) -> "FeatureTokenizerTransformer":
        """Load model from saved weights and hyperparameters."""
        # Load hyperparameters
        with open(os.path.join(load_path, "hyperparameters.json"), "r") as f:
            hyperparameters = json.load(f)
        
        # Create model instance
        model = cls(**hyperparameters)
        
        # Build model with a dummy input
        dummy_cat = tf.zeros((1, len(hyperparameters["cat_cardinalities"])), dtype=tf.int32)
        dummy_cont = tf.zeros((1, hyperparameters["continuous_dim"]), dtype=tf.float32)
        model({"categorical": dummy_cat, "continuous": dummy_cont}, training=False)
        
        # Load weights with correct extension
        model.load_weights(os.path.join(load_path, "model_weights.weights.h5"))
        
        return model

def create_model(
    data: TabularData,
    output_dim: int,
    cat_cardinalities: Dict[str, int],
    **kwargs
) -> FeatureTokenizerTransformer:
    """
    Factory function to create a model instance with the right dimensions.
    """
    # Get default hyperparameters
    hp = cfg.PRETRAIN_HP.copy()
    
    # Update with any provided overrides
    hp.update(kwargs)
    
    # Filter out training-specific hyperparameters
    model_hp = {
        k: v for k, v in hp.items() 
        if k in [
            "cat_embedding_dim",
            "n_heads",
            "n_blocks",
            "d_ff",
            "dropout_rate",
            "transformer_activation",
            "mlp_hidden_factors",
            "mlp_activation"
        ]
    }
    
    return FeatureTokenizerTransformer(
        cat_cardinalities=cat_cardinalities,
        continuous_dim=data.continuous_dim,
        output_dim=output_dim,
        **model_hp
    )
