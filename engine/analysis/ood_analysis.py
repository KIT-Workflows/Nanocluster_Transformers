import argparse
import json
import logging
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import RobustScaler

from engine.data.datasets_creation import create_datasets


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


def _setup_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    log_file = output_dir / f"ood_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_file, mode="w")],
    )
    logger.info("Logging to %s", log_file)


# ---------------------------------------------------------------------------
# Statistical distances and drift metrics
# ---------------------------------------------------------------------------


def _ks_statistic(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Two-sample Kolmogorov–Smirnov statistic and asymptotic p-value.

    This implementation avoids SciPy by computing the ECDF difference and using
    the classical asymptotic approximation for the p-value:
    p ≈ 2 ∑_{j=1}^∞ (-1)^{j-1} exp(-2 j^2 λ^2), where λ = sqrt(n*m/(n+m)) * D.
    The series is truncated once terms are negligible.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[~np.isnan(x)]
    y = y[~np.isnan(y)]
    n, m = x.size, y.size
    if n == 0 or m == 0:
        return float("nan"), float("nan")
    x_sorted = np.sort(x)
    y_sorted = np.sort(y)
    data_all = np.concatenate([x_sorted, y_sorted])
    cdf_x = np.searchsorted(x_sorted, data_all, side="right") / n
    cdf_y = np.searchsorted(y_sorted, data_all, side="right") / m
    d_stat = float(np.max(np.abs(cdf_x - cdf_y)))

    # Asymptotic p-value
    en = np.sqrt(n * m / (n + m))
    lam = (en + 0.12 + 0.11 / en) * d_stat
    # Truncated series
    s = 0.0
    for j in range(1, 101):
        term = 2 * ((-1) ** (j - 1)) * np.exp(-2 * (lam ** 2) * (j ** 2))
        s += term
        if abs(term) < 1e-10:
            break
    p_val = float(max(0.0, min(1.0, s)))
    return d_stat, p_val


def _wasserstein_approx(x: np.ndarray, y: np.ndarray, num_q: int = 100) -> float:
    """Approximate 1D 1-Wasserstein distance via uniform quantile grid."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[~np.isnan(x)]
    y = y[~np.isnan(y)]
    if x.size == 0 or y.size == 0:
        return float("nan")
    qs = np.linspace(0.0, 1.0, num_q + 2)[1:-1]  # exclude 0 and 1 for robust quantiles
    xq = np.quantile(x, qs)
    yq = np.quantile(y, qs)
    return float(np.mean(np.abs(xq - yq)))


def _psi_from_probs(p: np.ndarray, q: np.ndarray, eps: float = 1e-8) -> float:
    p = np.asarray(p, dtype=float) + eps
    q = np.asarray(q, dtype=float) + eps
    p /= p.sum()
    q /= q.sum()
    return float(np.sum((q - p) * np.log(q / p)))


def _psi_numeric(ref: np.ndarray, tgt: np.ndarray, num_bins: int = 10) -> float:
    """Population Stability Index for numeric via ref-quantile bins."""
    ref = ref[~np.isnan(ref)]
    tgt = tgt[~np.isnan(tgt)]
    if ref.size == 0 or tgt.size == 0:
        return float("nan")
    try:
        bins = np.quantile(ref, np.linspace(0, 1, num_bins + 1))
        bins = np.unique(bins)
        if bins.size <= 2:
            return 0.0
    except Exception:
        return float("nan")
    ref_hist, _ = np.histogram(ref, bins=bins)
    tgt_hist, _ = np.histogram(tgt, bins=bins)
    return _psi_from_probs(ref_hist, tgt_hist)


def _cat_distribution(series: pd.Series, top_k: int = 100) -> pd.Series:
    vc = series.value_counts(dropna=False)
    if vc.size > top_k:
        top_levels = set(vc.head(top_k).index)
        series = series.where(series.isin(top_levels), other="__OTHER__")
        vc = series.value_counts(dropna=False)
    probs = vc / vc.sum()
    return probs


def _psi_categorical(ref: pd.Series, tgt: pd.Series) -> float:
    p = _cat_distribution(ref)
    q = _cat_distribution(tgt)
    # align categories
    all_idx = p.index.union(q.index)
    p = p.reindex(all_idx, fill_value=0.0)
    q = q.reindex(all_idx, fill_value=0.0)
    return _psi_from_probs(p.values, q.values)


def _tv_distance(p: pd.Series, q: pd.Series) -> float:
    all_idx = p.index.union(q.index)
    p = p.reindex(all_idx, fill_value=0.0)
    q = q.reindex(all_idx, fill_value=0.0)
    return float(0.5 * np.sum(np.abs(p.values - q.values)))


def _js_divergence(p: pd.Series, q: pd.Series, eps: float = 1e-8) -> float:
    all_idx = p.index.union(q.index)
    p = p.reindex(all_idx, fill_value=0.0) + eps
    q = q.reindex(all_idx, fill_value=0.0) + eps
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)
    kl_pm = np.sum(p * np.log(p / m))
    kl_qm = np.sum(q * np.log(q / m))
    return float(0.5 * (kl_pm + kl_qm))


# ---------------------------------------------------------------------------
# Feature matrix for OOD scoring
# ---------------------------------------------------------------------------


def _prepare_ood_matrix(df: pd.DataFrame, cat_cols: List[str], cont_cols: List[str]) -> pd.DataFrame:
    """Build a modeling matrix for OOD scoring.

    - Intersect requested columns with available ones to avoid key errors
    - Bound extreme categorical cardinalities
    - One-hot encode categoricals (let pandas choose prefixes)
    - Keep continuous columns as-is
    """
    safe_df = df.copy()
    avail_cat = [c for c in cat_cols if c in safe_df.columns]
    avail_cont = [c for c in cont_cols if c in safe_df.columns]

    # Bound extreme cardinality only on available categorical columns
    for col in avail_cat:
        vc = safe_df[col].value_counts(dropna=False)
        if vc.size > 100:
            top_levels = set(vc.head(100).index)
            safe_df[col] = safe_df[col].where(safe_df[col].isin(top_levels), other="__OTHER__")

    if len(avail_cat) > 0:
        encoded = pd.get_dummies(safe_df[avail_cat], dummy_na=True)
    else:
        encoded = pd.DataFrame(index=safe_df.index)

    cont = safe_df[avail_cont].copy() if len(avail_cont) > 0 else pd.DataFrame(index=safe_df.index)

    # Robust scale continuous features based on reference later
    mat = pd.concat([encoded, cont], axis=1)
    return mat


def _compute_mahalanobis(ref_cont: np.ndarray, tgt_cont: np.ndarray) -> np.ndarray:
    """Mahalanobis distance of target rows to reference distribution in cont space.

    Uses Ledoit–Wolf shrinkage for stable inverse covariance.
    """
    if ref_cont.shape[1] == 0:
        return np.full((tgt_cont.shape[0],), np.nan, dtype=float)
    lw = LedoitWolf().fit(ref_cont)
    cov_inv = lw.precision_
    mean = lw.location_
    diff = tgt_cont - mean
    d2 = np.einsum("ij,jk,ik->i", diff, cov_inv, diff)
    return np.sqrt(np.maximum(d2, 0.0))


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------


def run_ood_analysis(
    *,
    output_dir: str | Path,
    intervals_csv: str | Path,
    seed: int = 42,
) -> Path:
    """Run drift/OOD analysis and save artifacts.

    - Feature drift between finetuning and holdout (primary)
    - Optional context: pretraining vs finetuning
    - Sample-level OOD scores on holdout and error/coverage vs OOD
    """
    out_dir = Path(output_dir)
    _setup_logging(out_dir)
    rng = np.random.default_rng(seed)

    # Load datasets
    data = create_datasets(use_enriched_cache=True)
    ft_df = data.finetuning.X.data.reset_index(drop=True)
    ho_df = data.holdout.X.data.reset_index(drop=True)
    pre_train_df = data.pretraining["train"].X.data.reset_index(drop=True)

    cat_cols = data.holdout.X.cat_cols
    cont_cols = data.holdout.X.cont_cols

    # 1) Feature drift — numeric
    drift_num_records: List[Dict[str, Any]] = []
    for col in cont_cols:
        x = ft_df[col].to_numpy()
        y = ho_df[col].to_numpy()
        d_ks, p_ks = _ks_statistic(x, y)
        w1 = _wasserstein_approx(x, y)
        psi = _psi_numeric(x, y)
        drift_num_records.append(
            {
                "feature": col,
                "ks_stat": d_ks,
                "ks_pvalue": p_ks,
                "wasserstein_q": w1,
                "psi": psi,
                "mean_ref": float(np.nanmean(x)),
                "mean_tgt": float(np.nanmean(y)),
                "std_ref": float(np.nanstd(x)),
                "std_tgt": float(np.nanstd(y)),
            }
        )
    drift_num = pd.DataFrame(drift_num_records).sort_values(["psi", "ks_stat", "wasserstein_q"], ascending=False)
    drift_num_path = out_dir / "feature_drift_numeric_finetune_vs_holdout.csv"
    drift_num.to_csv(drift_num_path, index=False)

    # 2) Feature drift — categorical
    drift_cat_records: List[Dict[str, Any]] = []
    for col in cat_cols:
        p_ref = _cat_distribution(ft_df[col])
        p_tgt = _cat_distribution(ho_df[col])
        psi = _psi_categorical(ft_df[col], ho_df[col])
        tv = _tv_distance(p_ref, p_tgt)
        js = _js_divergence(p_ref, p_tgt)
        drift_cat_records.append({"feature": col, "psi": psi, "tv": tv, "js": js})
    drift_cat = pd.DataFrame(drift_cat_records).sort_values(["psi", "js", "tv"], ascending=False)
    drift_cat_path = out_dir / "feature_drift_categorical_finetune_vs_holdout.csv"
    drift_cat.to_csv(drift_cat_path, index=False)

    # 2.a) Plots from raw CSVs (top-k bars)
    def _barplot_top(df: pd.DataFrame, metric: str, title: str, out_name: str, top_k: int = 20) -> None:
        top = df[["feature", metric]].dropna().head(top_k)
        plt.figure(figsize=(10, max(4, 0.3 * len(top))))
        sns.barplot(data=top, x=metric, y="feature", orient="h")
        plt.title(title)
        plt.tight_layout()
        plt.savefig(out_dir / out_name)
        plt.close()

    _barplot_top(drift_num, "psi", "Top numeric drift (PSI)", "numeric_top_psi.png")
    _barplot_top(drift_num, "ks_stat", "Top numeric drift (KS statistic)", "numeric_top_ks.png")
    _barplot_top(drift_num, "wasserstein_q", "Top numeric drift (Wasserstein-1 approx)", "numeric_top_wasserstein.png")
    _barplot_top(drift_cat, "psi", "Top categorical drift (PSI)", "categorical_top_psi.png")
    _barplot_top(drift_cat, "js", "Top categorical drift (JS divergence)", "categorical_top_js.png")
    _barplot_top(drift_cat, "tv", "Top categorical drift (Total variation)", "categorical_top_tv.png")

    # 2.b) Distribution overlays for top numeric features (needs original data)
    top_num_features = list(drift_num["feature"].head(6))
    for feat in top_num_features:
        if feat not in ft_df.columns or feat not in ho_df.columns:
            continue
        plt.figure(figsize=(8, 5))
        sns.kdeplot(ft_df[feat], label="finetune", fill=True, alpha=0.3)
        sns.kdeplot(ho_df[feat], label="holdout", fill=True, alpha=0.3)
        plt.xlabel(feat)
        plt.ylabel("Density")
        plt.title(f"Distribution drift — {feat}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / f"numeric_dist_{feat}.png")
        plt.close()

    # 2.c) Category distribution comparison for top categorical features
    top_cat_features = list(drift_cat["feature"].head(6))
    for feat in top_cat_features:
        if feat not in ft_df.columns or feat not in ho_df.columns:
            continue
        p_ref = _cat_distribution(ft_df[feat])
        p_tgt = _cat_distribution(ho_df[feat])
        cats = p_ref.index.union(p_tgt.index)
        p_ref = p_ref.reindex(cats, fill_value=0.0)
        p_tgt = p_tgt.reindex(cats, fill_value=0.0)
        # Plot only top 20 categories by max probability
        cats_top = (
            pd.DataFrame({"ref": p_ref, "tgt": p_tgt})
            .assign(maxp=lambda d: d[["ref", "tgt"]].max(axis=1))
            .sort_values("maxp", ascending=False)
            .head(20)
        )
        plt.figure(figsize=(10, max(4, 0.3 * cats_top.shape[0])))
        idx = np.arange(cats_top.shape[0])
        width = 0.45
        plt.barh(idx - width / 2, cats_top["ref"], height=width, label="finetune")
        plt.barh(idx + width / 2, cats_top["tgt"], height=width, label="holdout")
        plt.yticks(idx, cats_top.index.astype(str))
        plt.xlabel("Probability")
        plt.title(f"Categorical drift — {feat}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / f"categorical_dist_{feat}.png")
        plt.close()

    # 3) Optional context: pretraining vs finetuning (to explain backbone shift)
    ctx_dir = out_dir / "context_pretrain_vs_finetune"
    ctx_dir.mkdir(parents=True, exist_ok=True)
    ctx_num_records: List[Dict[str, Any]] = []
    for col in cont_cols:
        x = pre_train_df[col].to_numpy() if col in pre_train_df.columns else np.array([])
        y = ft_df[col].to_numpy()
        d_ks, p_ks = _ks_statistic(x, y) if x.size and y.size else (np.nan, np.nan)
        w1 = _wasserstein_approx(x, y) if x.size and y.size else np.nan
        psi = _psi_numeric(x, y) if x.size and y.size else np.nan
        ctx_num_records.append({"feature": col, "ks_stat": d_ks, "ks_pvalue": p_ks, "wasserstein_q": w1, "psi": psi})
    pd.DataFrame(ctx_num_records).sort_values("psi", ascending=False).to_csv(
        ctx_dir / "feature_drift_numeric_pretrain_vs_finetune.csv", index=False
    )

    ctx_cat_records: List[Dict[str, Any]] = []
    for col in cat_cols:
        if col in pre_train_df.columns:
            psi = _psi_categorical(pre_train_df[col], ft_df[col])
            p_ref = _cat_distribution(pre_train_df[col])
            p_tgt = _cat_distribution(ft_df[col])
            tv = _tv_distance(p_ref, p_tgt)
            js = _js_divergence(p_ref, p_tgt)
        else:
            psi = np.nan
            tv = np.nan
            js = np.nan
        ctx_cat_records.append({"feature": col, "psi": psi, "tv": tv, "js": js})
    pd.DataFrame(ctx_cat_records).sort_values("psi", ascending=False).to_csv(
        ctx_dir / "feature_drift_categorical_pretrain_vs_finetune.csv", index=False
    )

    # 4) Sample-level OOD scoring on holdout
    # Build matrix (one-hot cats + raw cont); scale cont using ref fit
    mat_ref = _prepare_ood_matrix(ft_df, cat_cols, cont_cols)
    mat_tgt = _prepare_ood_matrix(ho_df, cat_cols, cont_cols)
    # Align columns
    all_cols = mat_ref.columns.union(mat_tgt.columns)
    mat_ref = mat_ref.reindex(columns=all_cols, fill_value=0.0)
    mat_tgt = mat_tgt.reindex(columns=all_cols, fill_value=0.0)

    # Robust-scale continuous part (suffix matches original names); detect cont columns after concat
    cont_mask = np.array([c in cont_cols for c in mat_ref.columns], dtype=bool)
    scaler = RobustScaler()
    if cont_mask.any():
        # If no continuous columns survived, skip scaling
        ref_cont = mat_ref.loc[:, cont_mask]
        tgt_cont = mat_tgt.loc[:, cont_mask]
        if ref_cont.shape[1] > 0:
            scaler.fit(ref_cont)
            mat_ref.loc[:, cont_mask] = scaler.transform(ref_cont)
            mat_tgt.loc[:, cont_mask] = scaler.transform(tgt_cont)

    # IsolationForest on reference, score target
    # Use automatic contamination to allow unsupervised scoring with stable scaling
    iso = IsolationForest(n_estimators=200, contamination='auto', random_state=seed)
    iso.fit(mat_ref)
    # Higher OOD -> larger score; use negative decision function
    ood_iso = -iso.decision_function(mat_tgt)

    # Mahalanobis on continuous features only
    maha = _compute_mahalanobis(mat_ref.loc[:, cont_mask].to_numpy(), mat_tgt.loc[:, cont_mask].to_numpy()) if cont_mask.any() and mat_ref.loc[:, cont_mask].shape[1] > 0 else np.full(mat_tgt.shape[0], np.nan)

    ood_df = pd.DataFrame({"sample_index": np.arange(mat_tgt.shape[0]), "ood_iso": ood_iso, "ood_maha": maha})
    ood_df.to_csv(out_dir / "ood_scores_holdout.csv", index=False)

    # 5) Relate OOD to CP/residuals
    intervals = pd.read_csv(intervals_csv)
    if {"y_true", "y_pred", "lower", "upper", "output_dim", "sample_index"}.issubset(intervals.columns):
        intervals = intervals.copy()
        intervals["residual"] = intervals["y_true"] - intervals["y_pred"]
        intervals["abs_residual"] = np.abs(intervals["residual"])
        intervals["covered"] = (intervals["y_true"] >= intervals["lower"]) & (intervals["y_true"] <= intervals["upper"])  # type: ignore[operator]

        joined = intervals.merge(ood_df, on="sample_index", how="left")
        # Deciles by OOD (use iso score as primary)
        try:
            joined["ood_decile"] = pd.qcut(joined["ood_iso"], 10, labels=False, duplicates="drop")
        except Exception:
            joined["ood_decile"] = pd.cut(joined["ood_iso"], bins=10, labels=False)

        # Aggregate per output and decile
        agg = joined.groupby(["output_dim", "ood_decile"]).agg(
            count=("abs_residual", "size"),
            coverage=("covered", "mean"),
            mae=("abs_residual", "mean"),
            width=("upper", lambda x: float(0)),
        ).reset_index()
        # width: recompute properly
        joined["width"] = joined["upper"] - joined["lower"]
        agg = joined.groupby(["output_dim", "ood_decile"]).agg(
            count=("abs_residual", "size"),
            coverage=("covered", "mean"),
            mae=("abs_residual", "mean"),
            width=("width", "mean"),
        ).reset_index()
        agg.to_csv(out_dir / "cp_residuals_by_ood_decile.csv", index=False)

        # Plots
        plt.figure(figsize=(10, 4))
        for out, df_sub in agg.groupby("output_dim"):
            plt.plot(df_sub["ood_decile"], df_sub["coverage"], marker="o", label=f"out {out}")
        plt.axhline(0.9, color="red", linestyle="--", linewidth=1, label="target 0.9")
        plt.xlabel("OOD decile (IsolationForest)")
        plt.ylabel("Coverage")
        plt.title("Coverage vs OOD decile")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / "coverage_by_ood_decile.png")
        plt.close()

        plt.figure(figsize=(10, 4))
        for out, df_sub in agg.groupby("output_dim"):
            plt.plot(df_sub["ood_decile"], df_sub["mae"], marker="o", label=f"out {out}")
        plt.xlabel("OOD decile (IsolationForest)")
        plt.ylabel("MAE")
        plt.title("MAE vs OOD decile")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / "mae_by_ood_decile.png")
        plt.close()

        plt.figure(figsize=(10, 4))
        for out, df_sub in agg.groupby("output_dim"):
            plt.plot(df_sub["ood_decile"], df_sub["width"], marker="o", label=f"out {out}")
        plt.xlabel("OOD decile (IsolationForest)")
        plt.ylabel("Mean CP width")
        plt.title("Interval width vs OOD decile")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / "width_by_ood_decile.png")
        plt.close()

        # Scatter |residual| vs OOD score
        plt.figure(figsize=(6, 5))
        sns.scatterplot(x=joined["ood_iso"], y=joined["abs_residual"], alpha=0.5, s=14)
        plt.xlabel("OOD score (IsolationForest, higher=worse)")
        plt.ylabel("|Residual|")
        plt.title("|Residual| vs OOD score")
        plt.tight_layout()
        plt.savefig(out_dir / "absres_vs_ood.png")
        plt.close()

    # Save a summary JSON
    summary = {
        "top_numeric_by_psi": drift_num.head(15).to_dict(orient="records"),
        "top_categorical_by_psi": drift_cat.head(15).to_dict(orient="records"),
        "n_finetune": int(ft_df.shape[0]),
        "n_holdout": int(ho_df.shape[0]),
    }
    with (out_dir / "ood_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)
    logger.info("OOD analysis complete. Artifacts at %s", out_dir)
    return out_dir


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run OOD/drift analysis")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--intervals_csv", required=True)
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> None:
    args = _build_arg_parser().parse_args()
    run_ood_analysis(output_dir=args.output_dir, intervals_csv=args.intervals_csv, seed=args.seed)


if __name__ == "__main__":
    main()


