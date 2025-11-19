#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from engine.logmaker import setup_logger
from engine.modeling.ft_transformer import FeatureTokenizerTransformer
from engine.data.datasets_creation import create_datasets


logger = logging.getLogger(__name__)

plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "font.size": 19,
    "axes.labelsize": 19,
    "axes.linewidth": 1.5,
    "xtick.major.width": 2.5,
    "ytick.major.width": 2.5,
    "xtick.major.size": 5,
    "ytick.major.size": 5,
    "xtick.labelsize": 19,
    "ytick.labelsize": 19,
    "legend.fontsize": 19,
    "figure.titlesize": 19,
    "figure.autolayout": True,
    "figure.figsize": (10, 6),
    "xtick.direction": "in",
    "ytick.direction": "in"
})

atomic_config = {
    0: 'in',
    1: 'out'
}

def _extract_z(model: FeatureTokenizerTransformer, X_dict: Dict[str, np.ndarray], batch_size: int = 512) -> np.ndarray:
    model.tokenizer.trainable = False
    for tb in model.transformer_blocks:
        tb.trainable = False
    import tensorflow as tf
    cat = tf.convert_to_tensor(X_dict["categorical"], dtype=tf.int32)
    cont = tf.convert_to_tensor(X_dict["continuous"], dtype=tf.float32)
    ds = tf.data.Dataset.from_tensor_slices({"categorical": cat, "continuous": cont}).batch(batch_size)
    outs: List[np.ndarray] = []
    for b in ds:
        x = model.tokenizer(b, training=False)
        for tb in model.transformer_blocks:
            x = tb(x, training=False)
        x = model.flatten(x)
        outs.append(x.numpy().astype(np.float32))
    return np.concatenate(outs, axis=0)


def _aggregate_token_contrib(phi_z: np.ndarray, sequence_length: int, embedding_dim: int) -> np.ndarray:
    # phi_z shape: (N, D) where D = seq_len * emb_dim
    N, D = phi_z.shape
    assert D == sequence_length * embedding_dim, "Mismatch in D vs seq_len * emb_dim"
    reshaped = phi_z.reshape(N, sequence_length, embedding_dim)
    # Sum absolute contributions over embedding dims per token
    token_contrib = np.mean(np.abs(reshaped), axis=2)  # (N, seq_len)
    # Return mean over samples for summary
    return token_contrib.mean(axis=0)  # (seq_len,)


def main() -> None:
    ap = argparse.ArgumentParser(description="Token-level SHAP-like attributions for ridge head on z")
    ap.add_argument("--base_model_dir", type=Path, required=True)
    ap.add_argument("--ridge_dir", type=Path, required=True, help="Directory from finetune_ridge with ridge_weights.npz")
    ap.add_argument("--dataset", type=str, default="finetuning", choices=["finetuning", "holdout"])  # samples to explain
    ap.add_argument("--output_dir", type=Path, default=None)
    ap.add_argument("--topk", type=int, default=20)
    args = ap.parse_args()

    setup_logger("INFO")

    ridge_dir = Path(args.ridge_dir)
    weights_path = ridge_dir / "ridge_weights.npz"
    if not weights_path.exists():
        raise FileNotFoundError(f"Missing ridge_weights.npz at {weights_path}")
    pack = np.load(weights_path)
    W = pack["W"]  # (D, T)
    x_mean = pack["x_mean"]
    x_std = pack["x_std"]
    alpha = float(pack["alpha"]) if "alpha" in pack else None
    seq_len = int(pack["sequence_length"]) if "sequence_length" in pack else None
    emb_dim = int(pack["embedding_dim"]) if "embedding_dim" in pack else None

    model = FeatureTokenizerTransformer.load_from_saved(str(args.base_model_dir))
    data = create_datasets(use_enriched_cache=True)
    X_tab = data.finetuning.X if args.dataset == "finetuning" else data.holdout.X
    X_dict = X_tab.to_model_input()

    Z = _extract_z(model, X_dict)
    # Linear SHAP for ridge: phi_k = (z_k - mean_k) * w_kj for each output j
    Zc = (Z - x_mean) / x_std
    # For summary, compute mean |phi| per dimension per output
    # Result: (D, T)
    mean_abs_phi = np.mean(np.abs(Zc[:, :, None] * W[None, :, :]), axis=0)

    # Per-token aggregation if we know seq_len and emb_dim
    token_names: List[str] = []
    if seq_len is None or emb_dim is None:
        seq_len = len(model.hyperparameters["cat_cardinalities"]) + model.hyperparameters["continuous_dim"]
        emb_dim = int(model.hyperparameters.get("cat_embedding_dim", Z.shape[1] // max(1, seq_len)))
    # Build token names from columns order
    cat_cols = list(X_tab.cat_cols)
    cont_cols = list(X_tab.cont_cols)
    token_names = cat_cols + cont_cols
    if len(token_names) != seq_len:
        token_names = [f"token_{i}" for i in range(seq_len)]

    # For each output, aggregate
    out_dir = Path(args.output_dir) if args.output_dir else ridge_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    for out_idx in range(W.shape[1]):
        # Sample-wise phi for output out_idx
        phi_z = Zc * W[:, out_idx][None, :]  # (N, D)
        token_mean_abs = _aggregate_token_contrib(phi_z, seq_len, emb_dim)  # (seq_len,)

        df = pd.DataFrame({"token": token_names, "mean_abs_shap": token_mean_abs})
        df = df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        csv_path = out_dir / f"ridge_shap_tokens_out{out_idx}-{args.dataset}.csv"
        df.to_csv(csv_path, index=False)
        logger.info("Wrote %s", csv_path)

        # Bar plot top-k
        topk = max(1, min(args.topk, df.shape[0]))
        top_df = df.head(topk).iloc[::-1]
        plt.figure(figsize=(10, max(4, 0.55 * topk)))
        if args.dataset == "finetuning":
            color = "#4169E1"
            bars =plt.barh(top_df["token"], top_df["mean_abs_shap"], color=color, alpha=0.85)
            for bar in bars:
                bar.set_edgecolor('#404040')
        else:
            color = "#2E8B57"
            bars = plt.barh(top_df["token"], top_df["mean_abs_shap"], color=color, alpha=0.85, hatch='//')
            for bar in bars:
                bar.set_edgecolor('#404040')
        plt.xlabel(r"Token Importance (Mean $|$SHAP$|$)")
        #plt.title(f"Ridge token SHAP (out {out_idx}), alpha={alpha:.2e}" if alpha is not None else f"Ridge token SHAP (out {out_idx})")
        plt.tight_layout()
        png_path = out_dir / f"ridge_shap_tokens_out{out_idx}-{args.dataset}.png"
        plt.savefig(png_path, dpi=300, bbox_inches='tight')
        jpg_path = png_path.with_suffix('.jpg')
        plt.savefig(jpg_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info("Saved %s", png_path)


if __name__ == "__main__":
    main()


