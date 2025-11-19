#!/usr/bin/env python3
# scripts/inspect_model_weights.py

from __future__ import annotations

import argparse
import json
import logging
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Local import
from engine.modeling.ft_transformer import FeatureTokenizerTransformer

logger = logging.getLogger(__name__)


@dataclass
class MatrixStats:
    layer_name: str
    shape: Tuple[int, ...]
    fro_norm: float
    l1_norm: float
    spectral_norm: float
    eff_rank: float  # effective rank via entropy of normalized singular values


def _as_2d(mat: np.ndarray) -> np.ndarray:
    """Return a 2D view suitable for matrix SVD.

    - 0D -> (1, 1)
    - 1D -> (N, 1)
    - 2D -> as-is
    - ND -> flatten leading dims to rows, keep last dim as columns
    """
    if mat.ndim == 0:
        return mat.reshape(1, 1)
    if mat.ndim == 1:
        return mat.reshape(-1, 1)
    if mat.ndim == 2:
        return mat
    # ND: (..., M, N) -> (prod(..., M), N)
    return mat.reshape((-1, mat.shape[-1]))


def _svd_singular_values(mat: np.ndarray, k: Optional[int] = None) -> np.ndarray:
    # For stability on tall/wide matrices; k=None -> full
    # Use numpy svdvals since we don't need U/V
    mat2d = _as_2d(mat)
    s = np.linalg.svd(mat2d, compute_uv=False)
    return s


def _eigvals_xtx_from_s(mat: np.ndarray) -> np.ndarray:
    """Return eigenvalues of X = W^T W via singular values s of W, i.e., λ = s^2.

    Works for any shape by flattening to 2D appropriately.
    """
    s = _svd_singular_values(mat)
    lam = np.square(s.astype(np.float64))
    return lam


def _effective_rank(s: np.ndarray, eps: float = 1e-12) -> float:
    total = np.sum(s)
    if total <= eps:
        return 0.0
    p = s / total
    h = -np.sum(p * (np.log(p + eps)))
    return float(math.exp(h))


def _fro_norm_all(x: np.ndarray) -> float:
    # Frobenius for 2D; for ND: sqrt of sum of squares over all entries
    return float(np.sqrt(np.sum(np.square(x, dtype=np.float64))))


def _l1_norm_all(x: np.ndarray) -> float:
    # Sum of absolute values over all entries
    return float(np.sum(np.abs(x)))


def matrix_stats(mat: np.ndarray, layer_name: str) -> MatrixStats:
    s = _svd_singular_values(mat)
    spec = float(np.max(s)) if s.size > 0 else 0.0
    return MatrixStats(
        layer_name=layer_name,
        shape=tuple(mat.shape),
        fro_norm=_fro_norm_all(mat),
        l1_norm=_l1_norm_all(mat),
        spectral_norm=spec,
        eff_rank=_effective_rank(s),
    )


def _pl_fit_alpha(lam: np.ndarray, xmin_candidates: Optional[np.ndarray] = None, min_count: int = 5) -> Tuple[float, float, float, int]:
    """Fit a truncated continuous power law tail to eigenvalues lam using Clauset-like KS selection of xmin.

    Returns (alpha, xmin, ks, n_tail). If fitting fails, returns (nan, nan, inf, 0).

    Implementation notes:
    - Uses MLE alpha_hat = 1 + n / sum(log(x_i/xmin)) for x_i >= xmin
    - Selects xmin that minimizes KS distance between empirical CDF and model CDF on tail
    - Requires at least min_count samples in tail
    """
    if lam is None or lam.size == 0:
        return float("nan"), float("nan"), float("inf"), 0
    x = lam[np.isfinite(lam) & (lam > 0.0)]
    if x.size < min_count:
        return float("nan"), float("nan"), float("inf"), 0

    x = np.sort(x.astype(np.float64))
    if xmin_candidates is None:
        # Use a grid of candidates from the 20th to 95th percentile over ~30 points
        qs = np.linspace(0.2, 0.95, 30)
        xmin_candidates = np.unique(np.quantile(x, qs))

    best_alpha = float("nan")
    best_xmin = float("nan")
    best_ks = float("inf")
    best_n = 0
    n_total = x.size

    for xm in xmin_candidates:
        tail = x[x >= xm]
        n = tail.size
        if n < min_count:
            continue
        # MLE for continuous power-law: alpha = 1 + n / sum(log(x_i/xmin))
        # Stabilize denominator to avoid zero/negative due to equality/ties
        ratio = np.maximum(tail / xm, 1.0 + 1e-12)
        denom = np.sum(np.log(ratio))
        if denom <= 0.0:
            continue
        alpha = 1.0 + (n / denom)
        # Model CDF for continuous power-law on [xmin, inf): F(x) = 1 - (x/xmin)^{1-alpha}
        # Compute KS distance between empirical CDF and model CDF on sorted tail
        sorted_tail = np.sort(tail)
        ecdf = np.arange(1, n + 1, dtype=np.float64) / n
        model_cdf = 1.0 - np.power(sorted_tail / xm, 1.0 - alpha)
        ks = float(np.max(np.abs(ecdf - model_cdf)))
        if ks < best_ks:
            best_ks = ks
            best_alpha = float(alpha)
            best_xmin = float(xm)
            best_n = int(n)

    if not np.isfinite(best_ks):
        # Fallback: fit on entire sample using xmin slightly below min
        xm = float(np.min(x) * (1.0 - 1e-9))
        tail = x
        n = tail.size
        ratio = np.maximum(tail / xm, 1.0 + 1e-12)
        denom = np.sum(np.log(ratio))
        if denom <= 0.0:
            return float("nan"), float("nan"), float("inf"), 0
        alpha = 1.0 + (n / denom)
        sorted_tail = np.sort(tail)
        ecdf = np.arange(1, n + 1, dtype=np.float64) / n
        model_cdf = 1.0 - np.power(sorted_tail / xm, 1.0 - alpha)
        ks = float(np.max(np.abs(ecdf - model_cdf)))
        return float(alpha), float(xm), ks, int(n)
    return best_alpha, best_xmin, best_ks, best_n


def _pl_layer_stats(mat: np.ndarray) -> Dict[str, float]:
    """Compute PL-based stats for a weight matrix.

    Returns dict with alpha, xmin, lambda_max, ks, n_tail, and log_alpha_norm for this layer.
    log_alpha_norm is computed as log( sum_i lambda_i^{alpha/2} ) using fitted alpha.
    """
    lam = _eigvals_xtx_from_s(mat)
    if lam.size == 0:
        return {"alpha": float("nan"), "xmin": float("nan"), "lambda_max": 0.0, "ks": float("inf"), "n_tail": 0, "log_alpha_norm": float("nan")}
    lam_max = float(np.max(lam))
    alpha, xmin, ks, n_tail = _pl_fit_alpha(lam)
    if np.isfinite(alpha):
        # Use only positive eigenvalues for the sum
        sum_alpha = np.sum(np.power(lam, 0.5 * alpha))
        log_alpha_norm = float(np.log(max(sum_alpha, 1e-300)))
    else:
        log_alpha_norm = float("nan")
    return {
        "alpha": float(alpha),
        "xmin": float(xmin),
        "lambda_max": float(lam_max),
        "ks": float(ks),
        "n_tail": int(n_tail),
        "log_alpha_norm": log_alpha_norm,
    }


def cosine_similarity(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    a_flat = a.reshape(-1)
    b_flat = b.reshape(-1)
    if a_flat.size != b_flat.size:
        n = min(a_flat.size, b_flat.size)
        if n == 0:
            return float("nan")
        a_flat = a_flat[:n]
        b_flat = b_flat[:n]
    na = float(np.linalg.norm(a_flat))
    nb = float(np.linalg.norm(b_flat))
    if na <= eps or nb <= eps:
        return float("nan")
    return float(np.dot(a_flat, b_flat) / (na * nb))


def delta_stats(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    # Compare b (finetuned) vs a (pretrained)
    a_fro = _fro_norm_all(a)
    b_fro = _fro_norm_all(b)
    a_flat = a.reshape(-1)
    b_flat = b.reshape(-1)
    n = min(a_flat.size, b_flat.size)
    if n == 0:
        d_fro = float("nan")
        rel = float("nan")
        cos = float("nan")
    else:
        diff_vec = b_flat[:n] - a_flat[:n]
        d_fro = float(np.linalg.norm(diff_vec))
        rel = d_fro / (a_fro + 1e-12)
        cos = cosine_similarity(a_flat[:n], b_flat[:n])
    return {
        "pre_fro": a_fro,
        "finetune_fro": b_fro,
        "delta_fro": d_fro,
        "relative_delta": rel,
        "cosine_sim": cos,
    }


def get_mha_kernels(layer: tf.keras.layers.MultiHeadAttention) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Return (Wq, Wk, Wv, Wo, bq, bk, bv, bo) via the public get_weights() API.
    Shapes:
      - Wq, Wk, Wv: [embed_dim, num_heads * key_dim]
      - Wo: [num_heads * key_dim, embed_dim]
    Biases may be None if not used.
    """
    weights = layer.get_weights()
    # Common ordering in Keras: [Wq, Wk, Wv, Wo, bq, bk, bv, bo] when biases are present.
    Wq = weights[0]
    Wk = weights[1]
    Wv = weights[2]
    Wo = weights[3]
    bq = weights[4] if len(weights) > 4 else None
    bk = weights[5] if len(weights) > 5 else None
    bv = weights[6] if len(weights) > 6 else None
    bo = weights[7] if len(weights) > 7 else None
    return Wq, Wk, Wv, Wo, bq, bk, bv, bo


def per_head_views(W: np.ndarray, num_heads: int) -> np.ndarray:
    """
    Return view with shape [num_heads, A, B] for per-head analysis.
    Handles both fused 2D kernels and explicit per-head 3D kernels.
    """
    if W.ndim != 2:
        return None  # only support fused 2D kernels reliably
    in_dim, out_dim = W.shape
    if out_dim % num_heads == 0:
        head_dim = out_dim // num_heads
        return W.reshape(in_dim, num_heads, head_dim).transpose(1, 0, 2)
    if in_dim % num_heads == 0:
        head_dim = in_dim // num_heads
        return W.reshape(num_heads, head_dim, out_dim)
    return None


def inspect_single_model(model_dir: Path, out_dir: Path) -> Dict:
    model = FeatureTokenizerTransformer.load_from_saved(str(model_dir))
    hp = model.hyperparameters
    embed_dim: int = int(hp["cat_embedding_dim"])
    num_heads: int = int(hp["n_heads"])
    n_blocks: int = int(hp["n_blocks"])
    cont_dim: int = int(hp["continuous_dim"])
    cat_card: Dict[str, int] = dict(hp["cat_cardinalities"])
    seq_len = len(cat_card) + cont_dim

    results: Dict[str, Dict] = {"hyperparameters": hp, "layers": {}, "mlp_token_importance": {}, "pl": {}}

    # For PL aggregation across depth
    pl_rows: List[Dict] = []
    current_layer_id: int = 0

    # Tokenizer: categorical embeddings
    cat_embed_stats: Dict[str, Dict] = {}
    for feat_name, emb_layer in model.tokenizer.cat_embeddings.items():
        E = emb_layer.embeddings.numpy()
        es = matrix_stats(E, f"embedding_{feat_name}")
        pl_s = _pl_layer_stats(E)
        row_norms = np.linalg.norm(E, axis=1)
        V = int(E.shape[0])
        D = int(E.shape[1])
        rank_cap = float(min(V, D))
        eff_rank_norm = float(es.eff_rank / rank_cap) if rank_cap > 0 else float("nan")
        spectral_norm_norm = float(es.spectral_norm / math.sqrt(max(D, 1)))
        row_norm_rms = float(math.sqrt(float(np.mean(row_norms ** 2)))) if V > 0 else float("nan")
        row_norm_cv = float(np.std(row_norms) / (np.mean(row_norms) + 1e-12)) if V > 0 else float("nan")
        cat_embed_stats[feat_name] = {
            "vocab": V,
            "embed_dim": D,
            "fro_norm": es.fro_norm,
            "mean_row_norm": float(np.mean(row_norms)) if V > 0 else float("nan"),
            "max_row_norm": float(np.max(row_norms)) if V > 0 else float("nan"),
            "spectral_norm": es.spectral_norm,
            "eff_rank": es.eff_rank,
            "rank_cap": rank_cap,
            "eff_rank_norm": eff_rank_norm,
            "spectral_norm_norm": spectral_norm_norm,
            "row_norm_rms": row_norm_rms,
            "row_norm_cv": row_norm_cv,
            "pl_alpha": pl_s.get("alpha"),
            "pl_lambda_max": pl_s.get("lambda_max"),
            "pl_xmin": pl_s.get("xmin"),
            "pl_ks": pl_s.get("ks"),
            "pl_n_tail": pl_s.get("n_tail"),
            "pl_log_alpha_norm": pl_s.get("log_alpha_norm"),
        }
        pl_rows.append({
            "layer_id": current_layer_id,
            "layer": f"embedding:{feat_name}",
            "component": "embedding",
            "alpha": pl_s.get("alpha"),
            "lambda_max": pl_s.get("lambda_max"),
            "log_alpha_norm": pl_s.get("log_alpha_norm"),
        })
        current_layer_id += 1
    results["layers"]["tokenizer_categorical"] = cat_embed_stats

    # Tokenizer: continuous projections (Dense 1->embed_dim each)
    cont_proj_stats: Dict[str, Dict] = {}
    for i, dense in enumerate(model.tokenizer.cont_projections):
        W = dense.kernel.numpy()
        b = dense.bias.numpy() if dense.bias is not None else None
        ms = asdict(matrix_stats(W, f"cont_projection_{i}.kernel"))
        pl_s = _pl_layer_stats(W)
        shape = ms.get("shape", tuple(W.shape))
        embed_d = int(shape[-1]) if len(shape) > 0 else W.shape[-1]
        rank_cap = 1.0
        spectral_norm_norm = float(ms.get("spectral_norm", 0.0) / math.sqrt(max(embed_d, 1)))
        cont_proj_stats[f"cont_projection_{i}"] = {
            **ms,
            "bias_l2": float(np.linalg.norm(b)) if b is not None else 0.0,
            "rank_cap": rank_cap,
            "eff_rank_norm": 1.0,  # 1xD matrix has at most rank 1; eff_rank is 1 → normalized 1
            "spectral_norm_norm": spectral_norm_norm,
            "pl_alpha": pl_s.get("alpha"),
            "pl_lambda_max": pl_s.get("lambda_max"),
            "pl_xmin": pl_s.get("xmin"),
            "pl_ks": pl_s.get("ks"),
            "pl_n_tail": pl_s.get("n_tail"),
            "pl_log_alpha_norm": pl_s.get("log_alpha_norm"),
        }
        pl_rows.append({
            "layer_id": current_layer_id,
            "layer": f"cont_projection:{i}",
            "component": "cont_projection",
            "alpha": pl_s.get("alpha"),
            "lambda_max": pl_s.get("lambda_max"),
            "log_alpha_norm": pl_s.get("log_alpha_norm"),
        })
        current_layer_id += 1
    results["layers"]["tokenizer_continuous"] = cont_proj_stats

    # Transformer blocks: MHA + FFN + LayerNorms
    blocks_summary: List[Dict] = []
    for bi, block in enumerate(model.transformer_blocks):
        Wq, Wk, Wv, Wo, bq, bk, bv, bo = get_mha_kernels(block.att)

        pl_q = _pl_layer_stats(Wq)
        pl_k = _pl_layer_stats(Wk)
        pl_v = _pl_layer_stats(Wv)
        pl_o = _pl_layer_stats(Wo)

        mha_stats = {
            "Wq": {**asdict(matrix_stats(Wq, "Wq")),
                   "pl_alpha": pl_q.get("alpha"), "pl_lambda_max": pl_q.get("lambda_max"), "pl_xmin": pl_q.get("xmin"), "pl_ks": pl_q.get("ks"), "pl_n_tail": pl_q.get("n_tail"), "pl_log_alpha_norm": pl_q.get("log_alpha_norm")},
            "Wk": {**asdict(matrix_stats(Wk, "Wk")),
                   "pl_alpha": pl_k.get("alpha"), "pl_lambda_max": pl_k.get("lambda_max"), "pl_xmin": pl_k.get("xmin"), "pl_ks": pl_k.get("ks"), "pl_n_tail": pl_k.get("n_tail"), "pl_log_alpha_norm": pl_k.get("log_alpha_norm")},
            "Wv": {**asdict(matrix_stats(Wv, "Wv")),
                   "pl_alpha": pl_v.get("alpha"), "pl_lambda_max": pl_v.get("lambda_max"), "pl_xmin": pl_v.get("xmin"), "pl_ks": pl_v.get("ks"), "pl_n_tail": pl_v.get("n_tail"), "pl_log_alpha_norm": pl_v.get("log_alpha_norm")},
            "Wo": {**asdict(matrix_stats(Wo, "Wo")),
                   "pl_alpha": pl_o.get("alpha"), "pl_lambda_max": pl_o.get("lambda_max"), "pl_xmin": pl_o.get("xmin"), "pl_ks": pl_o.get("ks"), "pl_n_tail": pl_o.get("n_tail"), "pl_log_alpha_norm": pl_o.get("log_alpha_norm")},
            "bq_l2": float(np.linalg.norm(bq)) if bq is not None else 0.0,
            "bk_l2": float(np.linalg.norm(bk)) if bk is not None else 0.0,
            "bv_l2": float(np.linalg.norm(bv)) if bv is not None else 0.0,
            "bo_l2": float(np.linalg.norm(bo)) if bo is not None else 0.0,
        }

        # Add PL rows for aggregation
        for tag, pls in [("Wq", pl_q), ("Wk", pl_k), ("Wv", pl_v), ("Wo", pl_o)]:
            pl_rows.append({
                "layer_id": current_layer_id,
                "layer": f"blk{bi}.mha.{tag}",
                "component": "mha",
                "alpha": pls.get("alpha"),
                "lambda_max": pls.get("lambda_max"),
                "log_alpha_norm": pls.get("log_alpha_norm"),
            })
            current_layer_id += 1

        # Per-head norms and Q-K cosine alignment
        Qh = per_head_views(Wq, num_heads)
        Kh = per_head_views(Wk, num_heads)
        Vh = per_head_views(Wv, num_heads)
        per_head = []
        if Qh is not None and Kh is not None and Vh is not None:
            H = min(Qh.shape[0], Kh.shape[0], Vh.shape[0], num_heads)
            for h in range(H):
                qh = Qh[h]
                kh = Kh[h]
                vh = Vh[h]
                per_head.append({
                    "head": h,
                    "q_fro": _fro_norm_all(qh),
                    "k_fro": _fro_norm_all(kh),
                    "v_fro": _fro_norm_all(vh),
                    "qk_cos": cosine_similarity(qh, kh),
                    "qv_cos": cosine_similarity(qh, vh),
                    "kv_cos": cosine_similarity(kh, vh),
                })
            mha_stats["per_head_available"] = True
        else:
            mha_stats["per_head_available"] = False
        mha_stats["per_head"] = per_head

        # FFN stats
        ffn_dense_0: tf.keras.layers.Dense = block.ffn.layers[0]  # Dense(ff_dim, act)
        ffn_dense_1: tf.keras.layers.Dense = block.ffn.layers[1]  # Dense(embed_dim)
        W1 = ffn_dense_0.kernel.numpy()
        W2 = ffn_dense_1.kernel.numpy()
        pl_w1 = _pl_layer_stats(W1)
        pl_w2 = _pl_layer_stats(W2)
        ffn_stats = {
            "W1": {**asdict(matrix_stats(W1, "ffn.W1")),
                   "pl_alpha": pl_w1.get("alpha"), "pl_lambda_max": pl_w1.get("lambda_max"), "pl_xmin": pl_w1.get("xmin"), "pl_ks": pl_w1.get("ks"), "pl_n_tail": pl_w1.get("n_tail"), "pl_log_alpha_norm": pl_w1.get("log_alpha_norm")},
            "b1_l2": float(np.linalg.norm(ffn_dense_0.bias.numpy())) if ffn_dense_0.bias is not None else 0.0,
            "W2": {**asdict(matrix_stats(W2, "ffn.W2")),
                   "pl_alpha": pl_w2.get("alpha"), "pl_lambda_max": pl_w2.get("lambda_max"), "pl_xmin": pl_w2.get("xmin"), "pl_ks": pl_w2.get("ks"), "pl_n_tail": pl_w2.get("n_tail"), "pl_log_alpha_norm": pl_w2.get("log_alpha_norm")},
            "b2_l2": float(np.linalg.norm(ffn_dense_1.bias.numpy())) if ffn_dense_1.bias is not None else 0.0,
        }

        for tag, pls in [("ffn.W1", pl_w1), ("ffn.W2", pl_w2)]:
            pl_rows.append({
                "layer_id": current_layer_id,
                "layer": f"blk{bi}.{tag}",
                "component": "ffn",
                "alpha": pls.get("alpha"),
                "lambda_max": pls.get("lambda_max"),
                "log_alpha_norm": pls.get("log_alpha_norm"),
            })
            current_layer_id += 1

        # LayerNorm stats
        ln1 = block.layernorm1
        ln2 = block.layernorm2
        ln_stats = {
            "ln1_gamma_l2": float(np.linalg.norm(ln1.gamma.numpy())) if ln1.gamma is not None else 0.0,
            "ln1_beta_l2": float(np.linalg.norm(ln1.beta.numpy())) if ln1.beta is not None else 0.0,
            "ln2_gamma_l2": float(np.linalg.norm(ln2.gamma.numpy())) if ln2.gamma is not None else 0.0,
            "ln2_beta_l2": float(np.linalg.norm(ln2.beta.numpy())) if ln2.beta is not None else 0.0,
        }

        blocks_summary.append({"block": bi, "mha": mha_stats, "ffn": ffn_stats, "layernorm": ln_stats})

    results["layers"]["transformer_blocks"] = blocks_summary

    # MLP dense layers (interleaved with Dropout); we only measure Dense layers
    mlp_dense_layers: List[tf.keras.layers.Dense] = [l for l in model.mlp_layers if isinstance(l, tf.keras.layers.Dense)]
    mlp_stats: List[Dict] = []
    for li, dense in enumerate(mlp_dense_layers):
        W = dense.kernel.numpy()
        b = dense.bias.numpy() if dense.bias is not None else None
        pl_s = _pl_layer_stats(W)
        mlp_stats.append({
            "layer_index": li,
            "W": {**asdict(matrix_stats(W, f"mlp.{li}.kernel")),
                  "pl_alpha": pl_s.get("alpha"), "pl_lambda_max": pl_s.get("lambda_max"), "pl_xmin": pl_s.get("xmin"), "pl_ks": pl_s.get("ks"), "pl_n_tail": pl_s.get("n_tail"), "pl_log_alpha_norm": pl_s.get("log_alpha_norm")},
            "b_l2": float(np.linalg.norm(b)) if b is not None else 0.0,
            "activation": getattr(dense, "activation", None).__name__ if getattr(dense, "activation", None) else "linear",
        })
        pl_rows.append({
            "layer_id": current_layer_id,
            "layer": f"mlp.{li}",
            "component": "mlp",
            "alpha": pl_s.get("alpha"),
            "lambda_max": pl_s.get("lambda_max"),
            "log_alpha_norm": pl_s.get("log_alpha_norm"),
        })
        current_layer_id += 1
    results["layers"]["mlp"] = mlp_stats

    # Per-token importance from first MLP layer by slicing rows per token (embed_dim rows per token)
    if mlp_dense_layers:
        W0 = mlp_dense_layers[0].kernel.numpy()  # [seq_len*embed_dim, hidden]
        assert W0.shape[0] == seq_len * embed_dim, "Unexpected MLP input shape; check hyperparameters."
        token_scores = []
        cat_names = list(cat_card.keys())
        for t in range(seq_len):
            r0 = t * embed_dim
            r1 = (t + 1) * embed_dim
            slice_mat = W0[r0:r1, :]  # [embed_dim, hidden]
            score = float(np.linalg.norm(slice_mat, ord="fro"))
            if t < len(cat_names):
                name = f"cat::{cat_names[t]}"
            else:
                name = f"cont::cont_{t - len(cat_names)}"
            token_scores.append({"token_index": t, "name": name, "fro_slice_norm": score})
        results["mlp_token_importance"]["first_dense_token_fro"] = token_scores

    # Output layer
    out_W = model.output_layer.kernel.numpy()
    out_b = model.output_layer.bias.numpy() if model.output_layer.bias is not None else None
    pl_out = _pl_layer_stats(out_W)
    results["layers"]["output"] = {
        "W": {**asdict(matrix_stats(out_W, "output.W")),
              "pl_alpha": pl_out.get("alpha"), "pl_lambda_max": pl_out.get("lambda_max"), "pl_xmin": pl_out.get("xmin"), "pl_ks": pl_out.get("ks"), "pl_n_tail": pl_out.get("n_tail"), "pl_log_alpha_norm": pl_out.get("log_alpha_norm")},
        "b_l2": float(np.linalg.norm(out_b)) if out_b is not None else 0.0,
    }
    pl_rows.append({
        "layer_id": current_layer_id,
        "layer": "output",
        "component": "output",
        "alpha": pl_out.get("alpha"),
        "lambda_max": pl_out.get("lambda_max"),
        "log_alpha_norm": pl_out.get("log_alpha_norm"),
    })
    current_layer_id += 1

    # Aggregate PL metrics
    pl_df = pd.DataFrame(pl_rows)
    results["pl"]["layers"] = pl_rows
    if not pl_df.empty:
        # Weighted Alpha by log(lambda_max)
        lam_log = np.log(np.clip(pl_df["lambda_max"].astype(float).values, 1e-300, np.inf))
        alphas = pl_df["alpha"].astype(float).values
        mask = np.isfinite(lam_log) & np.isfinite(alphas)
        if np.any(mask):
            w = lam_log[mask]
            a = alphas[mask]
            denom = np.sum(w)
            weighted_alpha = float(np.sum(a * w) / denom) if denom > 0 else float("nan")
        else:
            weighted_alpha = float("nan")

        # Mean log alpha-norm across layers
        lan = pl_df["log_alpha_norm"].astype(float).replace([np.inf, -np.inf], np.nan)
        log_alpha_norm_mean = float(lan.mean(skipna=True)) if lan.size > 0 else float("nan")

        # Localized component-wise alpha means for embeddings, FFN, and MLP
        comp_alpha_means: Dict[str, float] = {}
        if "component" in pl_df.columns:
            for comp_key, out_key in [("embedding", "alpha_mean_embedding"), ("ffn", "alpha_mean_ffn"), ("mlp", "alpha_mean_mlp")]:
                comp_series = pd.to_numeric(pl_df.loc[pl_df["component"] == comp_key, "alpha"], errors="coerce")
                comp_series = comp_series.replace([np.inf, -np.inf], np.nan)
                comp_alpha_means[out_key] = float(comp_series.mean(skipna=True)) if not comp_series.empty else float("nan")

        results["pl"]["metrics"] = {
            "weighted_alpha": weighted_alpha,
            "log_alpha_norm_mean": log_alpha_norm_mean,
            "num_layers_with_alpha": int(np.sum(np.isfinite(alphas))),
            **comp_alpha_means,
        }

    # Save artifacts
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "weight_introspection.json", "w") as f:
        json.dump(results, f, indent=2)
    # Also save per-token table as CSV-like TSV
    if "first_dense_token_fro" in results["mlp_token_importance"]:
        lines = ["token_index\tname\tfro_slice_norm"]
        for r in results["mlp_token_importance"]["first_dense_token_fro"]:
            lines.append(f"{r['token_index']}\t{r['name']}\t{r['fro_slice_norm']:.6f}")
        (out_dir / "mlp_token_importance.tsv").write_text("\n".join(lines))

    return results


def compare_models(pretrained_dir: Path, finetuned_dir: Path, out_dir: Path) -> Dict:
    """
    Layer-by-layer deltas to quantify how much moved.
    Also verifies transformer is effectively unchanged if it was frozen.
    """
    pre = FeatureTokenizerTransformer.load_from_saved(str(pretrained_dir))
    fin = FeatureTokenizerTransformer.load_from_saved(str(finetuned_dir))

    deltas: Dict[str, Dict] = {}

    # Tokenizer
    # Categorical embeddings (should be unchanged if fully frozen)
    for feat_name, emb_layer in pre.tokenizer.cat_embeddings.items():
        E_pre = emb_layer.embeddings.numpy()
        E_fin = fin.tokenizer.cat_embeddings[feat_name].embeddings.numpy()
        deltas[f"tokenizer.embedding.{feat_name}"] = delta_stats(E_pre, E_fin)

    # Continuous projections
    for i, dense in enumerate(pre.tokenizer.cont_projections):
        W_pre = dense.kernel.numpy()
        W_fin = fin.tokenizer.cont_projections[i].kernel.numpy()
        deltas[f"tokenizer.cont_projection_{i}.kernel"] = delta_stats(W_pre, W_fin)

    # Transformer blocks
    for bi, (b_pre, b_fin) in enumerate(zip(pre.transformer_blocks, fin.transformer_blocks)):
        for tag, get in {
            "Wq": lambda bl: get_mha_kernels(bl.att)[0],
            "Wk": lambda bl: get_mha_kernels(bl.att)[1],
            "Wv": lambda bl: get_mha_kernels(bl.att)[2],
            "Wo": lambda bl: get_mha_kernels(bl.att)[3],
        }.items():
            A = get(b_pre)
            B = get(b_fin)
            deltas[f"block{bi}.mha.{tag}"] = delta_stats(A, B)

        # FFN
        d0_pre = b_pre.ffn.layers[0]; d1_pre = b_pre.ffn.layers[1]
        d0_fin = b_fin.ffn.layers[0]; d1_fin = b_fin.ffn.layers[1]
        deltas[f"block{bi}.ffn.W1"] = delta_stats(d0_pre.kernel.numpy(), d0_fin.kernel.numpy())
        deltas[f"block{bi}.ffn.W2"] = delta_stats(d1_pre.kernel.numpy(), d1_fin.kernel.numpy())

        # LayerNorm gammas/betas
        for tag, a, b in [
            ("ln1.gamma", b_pre.layernorm1.gamma.numpy(), b_fin.layernorm1.gamma.numpy()),
            ("ln1.beta",  b_pre.layernorm1.beta.numpy(),  b_fin.layernorm1.beta.numpy()),
            ("ln2.gamma", b_pre.layernorm2.gamma.numpy(), b_fin.layernorm2.gamma.numpy()),
            ("ln2.beta",  b_pre.layernorm2.beta.numpy(),  b_fin.layernorm2.beta.numpy()),
        ]:
            deltas[f"block{bi}.{tag}"] = delta_stats(a, b)

    # MLP layers (these should differ)
    pre_mlp = [l for l in pre.mlp_layers if isinstance(l, tf.keras.layers.Dense)]
    fin_mlp = [l for l in fin.mlp_layers if isinstance(l, tf.keras.layers.Dense)]
    for li, (d_pre, d_fin) in enumerate(zip(pre_mlp, fin_mlp)):
        deltas[f"mlp.{li}.kernel"] = delta_stats(d_pre.kernel.numpy(), d_fin.kernel.numpy())
        if d_pre.bias is not None and d_fin.bias is not None:
            deltas[f"mlp.{li}.bias"] = delta_stats(d_pre.bias.numpy(), d_fin.bias.numpy())

    # Output layer
    deltas["output.kernel"] = delta_stats(pre.output_layer.kernel.numpy(), fin.output_layer.kernel.numpy())
    if pre.output_layer.bias is not None and fin.output_layer.bias is not None:
        deltas["output.bias"] = delta_stats(pre.output_layer.bias.numpy(), fin.output_layer.bias.numpy())

    # Save
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "weight_deltas.json", "w") as f:
        json.dump(deltas, f, indent=2)

    return deltas


def _ensure_logging_file(out_dir: Path) -> None:
    fh = logging.FileHandler(out_dir / "inspection.log")
    fh.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    fh.setFormatter(fmt)
    root = logging.getLogger()
    # Avoid duplicate handlers if re-run
    if not any(isinstance(h, logging.FileHandler) and h.baseFilename == fh.baseFilename for h in root.handlers):
        root.addHandler(fh)


def _plot_token_importance(results: Dict, out_dir: Path, top_n: int = 20) -> None:
    tokens = results.get("mlp_token_importance", {}).get("first_dense_token_fro", [])
    if not tokens:
        return
    df = pd.DataFrame(tokens)
    df = df.sort_values("fro_slice_norm", ascending=False).head(top_n)
    plt.figure(figsize=(10, 6))
    sns.barplot(data=df, x="fro_slice_norm", y="name", orient="h")
    plt.xlabel("Frobenius norm of first MLP slice (per token)")
    plt.ylabel("Token")
    plt.title("Top token importance (first MLP layer)")
    plt.tight_layout()
    plt.savefig(out_dir / "token_importance_top.png", dpi=160)
    plt.close()


def _plot_per_head_norms(results: Dict, out_dir: Path) -> None:
    blocks = results.get("layers", {}).get("transformer_blocks", [])
    if not blocks:
        return
    for blk in blocks:
        bi = blk.get("block")
        mha = blk.get("mha", {})
        if not mha.get("per_head_available", False):
            continue
        per_head = mha.get("per_head", [])
        if not per_head:
            continue
        df = pd.DataFrame(per_head)
        dfm = df.melt(id_vars=["head"], value_vars=["q_fro", "k_fro", "v_fro"], var_name="proj", value_name="fro")
        plt.figure(figsize=(10, 5))
        sns.lineplot(data=dfm, x="head", y="fro", hue="proj", marker="o")
        plt.title(f"Block {bi}: per-head projection Frobenius norms")
        plt.tight_layout()
        plt.savefig(out_dir / f"block_{bi}_per_head_fro.png", dpi=160)
        plt.close()


def _collect_layer_compact_rows(results: Dict) -> List[Dict]:
    rows: List[Dict] = []
    # Embeddings
    for name, stats in results.get("layers", {}).get("tokenizer_categorical", {}).items():
        rows.append({"layer": f"emb:{name}", "spectral_norm": stats.get("spectral_norm", np.nan), "eff_rank": stats.get("eff_rank", np.nan)})
    # Continuous projections
    for name, stats in results.get("layers", {}).get("tokenizer_continuous", {}).items():
        w = stats.get("cont_projection_0.kernel") if name == "cont_projection_0" else None
        # Generic extraction from nested dict produced by asdict(MatrixStats)
        ms = stats.get("layer_name")
        msd = stats.get("cont_projection_0.kernel")
    # Transformer blocks
    for blk in results.get("layers", {}).get("transformer_blocks", []):
        bi = blk.get("block")
        for tag in ["Wq", "Wk", "Wv", "Wo"]:
            s = blk.get("mha", {}).get(tag, {})
            rows.append({"layer": f"blk{bi}.mha.{tag}", "spectral_norm": s.get("spectral_norm", np.nan), "eff_rank": s.get("eff_rank", np.nan)})
        for tag in ["W1", "W2"]:
            s = blk.get("ffn", {}).get(tag, {})
            rows.append({"layer": f"blk{bi}.ffn.{tag}", "spectral_norm": s.get("spectral_norm", np.nan), "eff_rank": s.get("eff_rank", np.nan)})
    # MLP layers
    for m in results.get("layers", {}).get("mlp", []):
        s = m.get("W", {})
        li = m.get("layer_index")
        rows.append({"layer": f"mlp.{li}", "spectral_norm": s.get("spectral_norm", np.nan), "eff_rank": s.get("eff_rank", np.nan)})
    # Output layer
    s = results.get("layers", {}).get("output", {}).get("W", {})
    rows.append({"layer": "output", "spectral_norm": s.get("spectral_norm", np.nan), "eff_rank": s.get("eff_rank", np.nan)})
    return rows


def _plot_layer_summaries(results: Dict, out_dir: Path) -> None:
    rows = _collect_layer_compact_rows(results)
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "layer_summaries.csv", index=False)
    # Spectral norms
    plt.figure(figsize=(12, max(4, 0.25 * len(df))))
    sns.barplot(data=df, x="spectral_norm", y="layer", orient="h")
    plt.title("Layer spectral norms")
    plt.tight_layout()
    plt.savefig(out_dir / "layer_spectral_norms.png", dpi=160)
    plt.close()
    # Effective ranks
    plt.figure(figsize=(12, max(4, 0.25 * len(df))))
    sns.barplot(data=df, x="eff_rank", y="layer", orient="h")
    plt.title("Layer effective ranks")
    plt.tight_layout()
    plt.savefig(out_dir / "layer_effective_ranks.png", dpi=160)
    plt.close()


def _plot_deltas(deltas: Dict, out_dir: Path, top_n: int = 40) -> None:
    if not deltas:
        return
    items = []
    for k, v in deltas.items():
        row = {"layer": k}
        row.update(v)
        items.append(row)
    df = pd.DataFrame(items)
    df.to_csv(out_dir / "weight_deltas.csv", index=False)
    # Plot relative deltas
    if "relative_delta" in df.columns:
        dfp = df.sort_values("relative_delta", ascending=False).head(top_n)
        plt.figure(figsize=(12, max(4, 0.4 * len(dfp))))
        sns.barplot(data=dfp, x="relative_delta", y="layer", orient="h")
        plt.title("Top relative Frobenius deltas (finetuned vs pretrained)")
        plt.tight_layout()
        plt.savefig(out_dir / "top_relative_deltas.png", dpi=160)
        plt.close()
    # Cosine similarity
    if "cosine_sim" in df.columns:
        dfc = df.sort_values("cosine_sim", ascending=True).head(top_n)
        plt.figure(figsize=(12, max(4, 0.4 * len(dfc))))
        sns.barplot(data=dfc, x="cosine_sim", y="layer", orient="h")
        plt.title("Lowest cosine similarity layers (more changed)")
        plt.tight_layout()
        plt.savefig(out_dir / "lowest_cosine_layers.png", dpi=160)
        plt.close()


def _write_token_stats_report(results: Dict, out_dir: Path) -> None:
    """Combine per-token MLP slice norms with tokenizer norms/ranks for all tokens."""
    tokens = results.get("mlp_token_importance", {}).get("first_dense_token_fro", [])
    cat_stats = results.get("layers", {}).get("tokenizer_categorical", {})
    cont_stats = results.get("layers", {}).get("tokenizer_continuous", {})

    rows: List[Dict] = []
    for t in tokens:
        name: str = t["name"]
        token_index: int = t["token_index"]
        fro_slice: float = float(t["fro_slice_norm"])
        if name.startswith("cat::"):
            feat = name.split("::", 1)[1]
            cs = cat_stats.get(feat, {})
            rows.append({
                "token_index": token_index,
                "token_name": name,
                "token_type": "categorical",
                "mlp_first_dense_fro_slice": fro_slice,
                "tokenizer_component": "embedding",
                "tokenizer_fro_norm": cs.get("fro_norm", np.nan),
                "tokenizer_spectral_norm": cs.get("spectral_norm", np.nan),
                "tokenizer_eff_rank": cs.get("eff_rank", np.nan),
                "tokenizer_eff_rank_norm": cs.get("eff_rank_norm", np.nan),
                "tokenizer_rank_cap": cs.get("rank_cap", np.nan),
                "tokenizer_spectral_norm_norm": cs.get("spectral_norm_norm", np.nan),
                "tokenizer_mean_row_norm": cs.get("mean_row_norm", np.nan),
                "tokenizer_row_norm_rms": cs.get("row_norm_rms", np.nan),
                "tokenizer_row_norm_cv": cs.get("row_norm_cv", np.nan),
                "tokenizer_max_row_norm": cs.get("max_row_norm", np.nan),
                "tokenizer_vocab": cs.get("vocab", np.nan),
                "tokenizer_embed_dim": cs.get("embed_dim", np.nan),
            })
        elif name.startswith("cont::"):
            try:
                idx = int(name.split("cont_", 1)[1])
            except Exception:
                idx = None
            key = f"cont_projection_{idx}" if idx is not None else None
            cs = cont_stats.get(key, {}) if key is not None else {}
            rows.append({
                "token_index": token_index,
                "token_name": name,
                "token_type": "continuous",
                "mlp_first_dense_fro_slice": fro_slice,
                "tokenizer_component": key or "cont_projection",
                "tokenizer_fro_norm": cs.get("fro_norm", np.nan),
                "tokenizer_spectral_norm": cs.get("spectral_norm", np.nan),
                "tokenizer_eff_rank": cs.get("eff_rank", np.nan),
                "tokenizer_eff_rank_norm": cs.get("eff_rank_norm", np.nan),
                "tokenizer_rank_cap": cs.get("rank_cap", np.nan),
                "tokenizer_spectral_norm_norm": cs.get("spectral_norm_norm", np.nan),
                "tokenizer_mean_row_norm": np.nan,
                "tokenizer_row_norm_rms": np.nan,
                "tokenizer_row_norm_cv": np.nan,
                "tokenizer_max_row_norm": np.nan,
            })
        else:
            rows.append({
                "token_index": token_index,
                "token_name": name,
                "token_type": "unknown",
                "mlp_first_dense_fro_slice": fro_slice,
                "tokenizer_component": "",
                "tokenizer_fro_norm": np.nan,
                "tokenizer_spectral_norm": np.nan,
                "tokenizer_eff_rank": np.nan,
                "tokenizer_eff_rank_norm": np.nan,
                "tokenizer_rank_cap": np.nan,
                "tokenizer_spectral_norm_norm": np.nan,
                "tokenizer_mean_row_norm": np.nan,
                "tokenizer_row_norm_rms": np.nan,
                "tokenizer_row_norm_cv": np.nan,
                "tokenizer_max_row_norm": np.nan,
            })

    if rows:
        df = pd.DataFrame(rows)
        df.sort_values(["token_type", "mlp_first_dense_fro_slice"], ascending=[True, False]).round(4).to_csv(out_dir / "token_stats.csv", index=False)

    # Add a single-line summary for the tokenizer row norm CV dispersion
    tokenizer_row_norm_cv_df = df[df["token_type"] == "categorical"].sort_values("tokenizer_row_norm_cv", ascending=False)
    if not tokenizer_row_norm_cv_df.empty:
        top_cv_tokens = tokenizer_row_norm_cv_df.head(10)
        if not top_cv_tokens.empty:
            top_cv_token_summary = f"Top 10 tokens with highest CV in tokenizer row norms:\n"
            for _, row in top_cv_tokens.iterrows():
                top_cv_token_summary += f"{row['token_name']} (Vocab: {row['tokenizer_vocab']}, Embed Dim: {row['tokenizer_embed_dim']}, CV: {row['tokenizer_row_norm_cv']:.2f})\n"
            (out_dir / "token_stats_short.txt").write_text(top_cv_token_summary)


def _save_pl_tables(results: Dict, out_dir: Path) -> None:
    pl = results.get("pl", {})
    layers = pl.get("layers", [])
    if layers:
        pd.DataFrame(layers).to_csv(out_dir / "pl_layers.csv", index=False)
    metrics = pl.get("metrics")
    if metrics:
        with open(out_dir / "pl_metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)


def _plot_alpha_histogram(results: Dict, out_dir: Path) -> None:
    pl = results.get("pl", {})
    layers = pl.get("layers", [])
    if not layers:
        return
    df = pd.DataFrame(layers)
    if "alpha" not in df.columns:
        return
    al = pd.to_numeric(df["alpha"], errors="coerce")
    al = al[np.isfinite(al)]
    if al.empty:
        return
    plt.figure(figsize=(8, 5))
    sns.histplot(al, bins=30, kde=False)
    plt.xlabel("PL exponent (alpha)")
    plt.ylabel("Count")
    plt.title("Histogram of PL exponents across layers")
    plt.tight_layout()
    plt.savefig(out_dir / "alpha_hist.png", dpi=160)
    plt.close()


def _plot_alpha_vs_depth(results: Dict, out_dir: Path) -> None:
    pl = results.get("pl", {})
    layers = pl.get("layers", [])
    if not layers:
        return
    df = pd.DataFrame(layers)
    if not {"layer_id", "alpha"}.issubset(df.columns):
        return
    df = df.copy()
    df["alpha"] = pd.to_numeric(df["alpha"], errors="coerce")
    df = df[np.isfinite(df["alpha"])].sort_values("layer_id")
    if df.empty:
        return
    plt.figure(figsize=(12, 5))
    ax = sns.lineplot(data=df, x="layer_id", y="alpha", marker="o")
    plt.xlabel("Layer id (depth)")
    plt.ylabel("PL exponent (alpha)")
    plt.title("Alpha vs depth")

    # Overlay localized horizontal mean-alpha lines for selected components
    if "component" in df.columns:
        components_to_plot = [("embedding", "Embeddings"), ("ffn", "FFN"), ("mlp", "MLP")]
        y0, y1 = ax.get_ylim()
        y_off = 0.02 * (y1 - y0)
        for comp_key, comp_label in components_to_plot:
            sub = df[df["component"] == comp_key]
            if not sub.empty:
                avg = float(np.nanmean(sub["alpha"]))
                xmin = float(np.min(sub["layer_id"]))
                xmax = float(np.max(sub["layer_id"]))
                ax.hlines(y=avg, xmin=xmin, xmax=xmax, colors="red", linestyles="--", linewidth=1.5)
                ax.text((xmin + xmax) / 2.0, avg + y_off, f"{comp_label} {avg:.2f}", color="red", ha="center", va="bottom")

    plt.tight_layout()
    plt.savefig(out_dir / "alpha_vs_depth.png", dpi=160)
    plt.close()


def _save_pl_tables(results: Dict, out_dir: Path) -> None:
    pl = results.get("pl", {})
    layers = pl.get("layers", [])
    if layers:
        pd.DataFrame(layers).to_csv(out_dir / "pl_layers.csv", index=False)
    metrics = pl.get("metrics")
    if metrics:
        with open(out_dir / "pl_metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)


def _plot_alpha_histogram(results: Dict, out_dir: Path) -> None:
    pl = results.get("pl", {})
    layers = pl.get("layers", [])
    if not layers:
        return
    df = pd.DataFrame(layers)
    if "alpha" not in df.columns:
        return
    al = pd.to_numeric(df["alpha"], errors="coerce")
    al = al[np.isfinite(al)]
    if al.empty:
        return
    plt.figure(figsize=(8, 5))
    sns.histplot(al, bins=30, kde=False)
    plt.xlabel("PL exponent (alpha)")
    plt.ylabel("Count")
    plt.title("Histogram of PL exponents across layers")
    plt.tight_layout()
    plt.savefig(out_dir / "alpha_hist.png", dpi=160)
    plt.close()


def _plot_alpha_vs_depth(results: Dict, out_dir: Path) -> None:
    pl = results.get("pl", {})
    layers = pl.get("layers", [])
    if not layers:
        return
    df = pd.DataFrame(layers)
    if not {"layer_id", "alpha"}.issubset(df.columns):
        return
    df = df.copy()
    df["alpha"] = pd.to_numeric(df["alpha"], errors="coerce")
    df = df[np.isfinite(df["alpha"])].sort_values("layer_id")
    if df.empty:
        return
    plt.figure(figsize=(12, 5))
    ax = sns.lineplot(data=df, x="layer_id", y="alpha", marker="o")
    plt.xlabel("Layer id (depth)")
    plt.ylabel("PL exponent (alpha)")
    plt.title("Alpha vs depth")
    # Overlay localized horizontal mean-alpha lines for selected components
    if "component" in df.columns:
        components_to_plot = [("embedding", "Embeddings"), ("ffn", "FFN"), ("mlp", "MLP")]
        y0, y1 = ax.get_ylim()
        y_off = 0.02 * (y1 - y0)
        for comp_key, comp_label in components_to_plot:
            sub = df[df["component"] == comp_key]
            if not sub.empty:
                avg = float(np.nanmean(sub["alpha"]))
                xmin = float(np.min(sub["layer_id"]))
                xmax = float(np.max(sub["layer_id"]))
                ax.hlines(y=avg, xmin=xmin, xmax=xmax, colors="red", linestyles="--", linewidth=1.5)
                ax.text((xmin + xmax) / 2.0, avg + y_off, f"{comp_label} {avg:.2f}", color="red", ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig(out_dir / "alpha_vs_depth.png", dpi=160)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect FT-Transformer/MLP weights and optional deltas.")
    parser.add_argument("--model_dir", required=True, type=Path, help="Model to introspect (e.g., finetuned).")
    parser.add_argument("--pretrained_dir", type=Path, default=None, help="Optional base pretrained model for deltas.")
    parser.add_argument("--out_dir", required=True, type=Path, help="Directory to write reports.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _ensure_logging_file(args.out_dir)

    logger.info("Inspecting model: %s", args.model_dir)
    res = inspect_single_model(args.model_dir, args.out_dir)
    # Plots per-model
    _plot_token_importance(res, args.out_dir)
    _plot_per_head_norms(res, args.out_dir)
    _plot_layer_summaries(res, args.out_dir)
    _write_token_stats_report(res, args.out_dir)
    # PL outputs and plots
    _save_pl_tables(res, args.out_dir)
    _plot_alpha_histogram(res, args.out_dir)
    _plot_alpha_vs_depth(res, args.out_dir)

    if args.pretrained_dir is not None:
        logger.info("Comparing to pretrained: %s", args.pretrained_dir)
        deltas = compare_models(args.pretrained_dir, args.model_dir, args.out_dir / "deltas")
        _plot_deltas(deltas, args.out_dir / "deltas")


if __name__ == "__main__":
    main()
