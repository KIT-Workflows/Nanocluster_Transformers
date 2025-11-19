import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
from sklearn.tree import DecisionTreeRegressor

from engine.data.datasets_creation import create_datasets


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def _setup_logging(output_dir: Path) -> None:
    """Configure console and file logging for the analysis run."""
    output_dir.mkdir(parents=True, exist_ok=True)
    log_file = output_dir / f"residual_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, mode="w"),
        ],
    )
    logger.info("Logging to %s", log_file)


def _ensure_columns(df: pd.DataFrame, required: List[str]) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Intervals CSV is missing required columns: {missing}")


def _bootstrap_ci(
    values: np.ndarray,
    rng: np.random.Generator,
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    statistic: str = "mean",
) -> Tuple[float, float]:
    """Percentile bootstrap confidence interval for a statistic.

    Parameters
    ----------
    values : np.ndarray
        1-D array of values.
    rng : np.random.Generator
        RNG for reproducibility.
    n_boot : int
        Number of bootstrap resamples.
    alpha : float
        1 - confidence level (0.05 -> 95% CI).
    statistic : {"mean", "mae"}
        Which statistic to bootstrap.
    """
    if values.size == 0:
        return (float("nan"), float("nan"))

    idx = np.arange(values.shape[0])
    boot_stats: List[float] = []
    for _ in range(n_boot):
        sample_idx = rng.choice(idx, size=idx.shape[0], replace=True)
        sample = values[sample_idx]
        if statistic == "mean":
            boot_stats.append(float(np.mean(sample)))
        elif statistic == "mae":
            boot_stats.append(float(np.mean(np.abs(sample))))
        else:
            raise ValueError("Unsupported statistic for bootstrap_ci")
    lower = float(np.quantile(boot_stats, alpha / 2))
    upper = float(np.quantile(boot_stats, 1 - alpha / 2))
    return lower, upper


def _compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Numerically stable R^2 with edge-case handling."""
    if y_true.ndim != 1:
        y_true = y_true.ravel()
    if y_pred.ndim != 1:
        y_pred = y_pred.ravel()
    # Handle constant target
    denom = np.sum((y_true - np.mean(y_true)) ** 2)
    if denom <= 0:
        return float("nan")
    num = np.sum((y_true - y_pred) ** 2)
    return float(1.0 - num / denom)


@dataclass
class PerOutputSummary:
    n: int
    mae: float
    rmse: float
    r2: float
    mean_residual: float
    std_residual: float
    median_abs_residual: float
    p90_abs_residual: float
    p95_abs_residual: float
    iqr_y_true: Optional[float]
    nmae_iqr: Optional[float]
    nrmse_iqr: Optional[float]
    coverage: float
    mean_width: float
    median_width: float
    mean_residual_ci: Tuple[float, float]
    mae_ci: Tuple[float, float]


# ---------------------------------------------------------------------------
# Core computations
# ---------------------------------------------------------------------------


def _compute_residual_columns(intervals: pd.DataFrame) -> pd.DataFrame:
    df = intervals.copy()
    df["residual"] = df["y_true"] - df["y_pred"]
    df["abs_residual"] = np.abs(df["residual"])
    df["width"] = df["upper"] - df["lower"]
    df["covered"] = (df["y_true"] >= df["lower"]) & (df["y_true"] <= df["upper"])  # type: ignore[operator]
    return df


def _summarize_per_output(df: pd.DataFrame, rng: np.random.Generator) -> Dict[str, PerOutputSummary]:
    summaries: Dict[str, PerOutputSummary] = {}
    for output_id, dfg in df.groupby("output_dim"):
        y_true = dfg["y_true"].to_numpy()
        y_pred = dfg["y_pred"].to_numpy()
        residuals = dfg["residual"].to_numpy()
        abs_res = np.abs(residuals)
        widths = dfg["width"].to_numpy()
        coverage = float(np.mean(dfg["covered"].to_numpy()))

        mae = float(np.mean(abs_res))
        rmse = float(np.sqrt(np.mean(residuals ** 2)))
        r2 = _compute_r2(y_true, y_pred)
        mean_res = float(np.mean(residuals))
        std_res = float(np.std(residuals, ddof=1)) if residuals.size > 1 else float("nan")
        med_abs = float(np.median(abs_res))
        p90 = float(np.quantile(abs_res, 0.90))
        p95 = float(np.quantile(abs_res, 0.95))
        iqr = float(np.subtract(*np.percentile(y_true, [75, 25])))
        nmae = float(mae / iqr) if iqr > 0 else None
        nrmse = float(rmse / iqr) if iqr > 0 else None

        mean_ci = _bootstrap_ci(residuals, rng, statistic="mean")
        mae_ci = _bootstrap_ci(residuals, rng, statistic="mae")

        summaries[str(output_id)] = PerOutputSummary(
            n=int(dfg.shape[0]),
            mae=mae,
            rmse=rmse,
            r2=r2,
            mean_residual=mean_res,
            std_residual=std_res,
            median_abs_residual=med_abs,
            p90_abs_residual=p90,
            p95_abs_residual=p95,
            iqr_y_true=iqr if iqr > 0 else None,
            nmae_iqr=nmae,
            nrmse_iqr=nrmse,
            coverage=coverage,
            mean_width=float(np.mean(widths)),
            median_width=float(np.median(widths)),
            mean_residual_ci=mean_ci,
            mae_ci=mae_ci,
        )
    return summaries


def _macro_average(summaries: Dict[str, PerOutputSummary]) -> Dict[str, Any]:
    if not summaries:
        return {}
    df = pd.DataFrame([asdict(v) for v in summaries.values()])
    # For optional fields like nmae_iqr/nrmse_iqr that can be None, skip NaNs in mean
    macro = {
        "n": int(df["n"].sum()),
        "mae": float(np.average(df["mae"], weights=df["n"])),
        "rmse": float(np.average(df["rmse"], weights=df["n"])),
        "r2": float(np.average(df["r2"], weights=df["n"])),
        "mean_residual": float(np.average(df["mean_residual"], weights=df["n"])),
        "median_abs_residual": float(np.average(df["median_abs_residual"], weights=df["n"])),
        "p90_abs_residual": float(np.average(df["p90_abs_residual"], weights=df["n"])),
        "p95_abs_residual": float(np.average(df["p95_abs_residual"], weights=df["n"])),
        "coverage": float(np.average(df["coverage"], weights=df["n"])),
        "mean_width": float(np.average(df["mean_width"], weights=df["n"])),
        "median_width": float(np.average(df["median_width"], weights=df["n"])),
        "nmae_iqr": float(np.nanmean(df["nmae_iqr"].to_numpy(dtype=float))),
        "nrmse_iqr": float(np.nanmean(df["nrmse_iqr"].to_numpy(dtype=float))),
    }
    return macro


# ---------------------------------------------------------------------------
# Visualizations
# ---------------------------------------------------------------------------


def _plot_residual_hist(df: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(8, 4))
    sns.histplot(df["residual"], bins=40, kde=True)
    plt.axvline(0.0, color="red", linestyle="--", linewidth=1)
    plt.xlabel("Residual (y_true - y_pred)")
    plt.title("Residual distribution")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    logger.info("Saved %s", output_path)


def _plot_residual_vs_pred(df: pd.DataFrame, output_path: Path, sample_frac: float = 0.5) -> None:
    if sample_frac < 1.0 and df.shape[0] > 0:
        df = df.sample(frac=sample_frac, random_state=42)
    plt.figure(figsize=(6, 5))
    plt.scatter(df["y_pred"], df["residual"], alpha=0.5, s=12)
    plt.axhline(0.0, color="red", linestyle="--", linewidth=1)
    plt.xlabel("Predicted value")
    plt.ylabel("Residual")
    plt.title("Residual vs Predicted")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    logger.info("Saved %s", output_path)


def _plot_absres_vs_width(df: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(6, 5))
    sns.scatterplot(x=df["width"], y=df["abs_residual"], alpha=0.5, s=12)
    plt.xlabel("Conformal interval width")
    plt.ylabel("|Residual|")
    plt.title("|Residual| vs Conformal Width")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    logger.info("Saved %s", output_path)


def _plot_decile_curve(x: np.ndarray, y: np.ndarray, output_path: Path, xlabel: str, ylabel: str, title: str) -> None:
    """Plot mean(y) over deciles of x."""
    df = pd.DataFrame({"x": x, "y": y}).dropna()
    if df.shape[0] == 0:
        return
    try:
        df["decile"] = pd.qcut(df["x"], 10, labels=False, duplicates="drop")
    except Exception:
        # Fallback to equal-width bins if qcut fails
        df["decile"] = pd.cut(df["x"], bins=10, labels=False)
    grouped = df.groupby("decile")["y"].mean().reset_index()
    plt.figure(figsize=(6, 4))
    plt.plot(grouped["decile"], grouped["y"], marker="o")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    logger.info("Saved %s", output_path)


# ---------------------------------------------------------------------------
# Subgroup analysis
# ---------------------------------------------------------------------------


def _analyze_categorical_feature(
    name: str,
    feat: pd.Series,
    residuals_df: pd.DataFrame,
    out_dir: Path,
    rng: np.random.Generator,
    *,
    max_categories: int = 50,
) -> None:
    """Compute per-category residual stats and save CSV + bar plot."""
    df = pd.DataFrame({"sample_index": np.arange(len(feat)), name: feat.values})
    merged = residuals_df.merge(df, on="sample_index", how="left")
    # Compute per output dimension to avoid mixing multi-output distributions
    grouped = merged.groupby(["output_dim", name], dropna=False)
    records: List[Dict[str, Any]] = []
    for (output_dim, cat_value), dfg in grouped:
        res = dfg["residual"].to_numpy()
        abs_res = np.abs(res)
        y_true = dfg["y_true"].to_numpy()
        coverage = float(np.mean(dfg["covered"].to_numpy()))
        width = dfg["width"].to_numpy()

        mae = float(np.mean(abs_res)) if dfg.shape[0] > 0 else float("nan")
        rmse = float(np.sqrt(np.mean(res ** 2))) if dfg.shape[0] > 0 else float("nan")
        mean_res = float(np.mean(res)) if dfg.shape[0] > 0 else float("nan")
        iqr = float(np.subtract(*np.percentile(y_true, [75, 25]))) if dfg.shape[0] > 0 else float("nan")
        nmae = float(mae / iqr) if dfg.shape[0] > 0 and iqr > 0 else float("nan")
        mean_ci = _bootstrap_ci(res, rng, statistic="mean") if dfg.shape[0] > 0 else (float("nan"), float("nan"))
        mae_ci = _bootstrap_ci(res, rng, statistic="mae") if dfg.shape[0] > 0 else (float("nan"), float("nan"))

        records.append({
            "output_dim": int(output_dim),
            name: cat_value,
            "count": int(dfg.shape[0]),
            "mae": mae,
            "rmse": rmse,
            "mean_residual": mean_res,
            "nmae_iqr": nmae,
            "coverage": coverage,
            "mean_width": float(np.mean(width)) if dfg.shape[0] > 0 else float("nan"),
            "mean_residual_ci_low": mean_ci[0],
            "mean_residual_ci_high": mean_ci[1],
            "mae_ci_low": mae_ci[0],
            "mae_ci_high": mae_ci[1],
        })

    out_csv = out_dir / f"cat_{name}_summary.csv"
    pd.DataFrame(records).sort_values(["output_dim", "mae"], ascending=[True, False]).to_csv(out_csv, index=False)
    logger.info("Saved %s", out_csv)

    # Plot top categories by MAE (cap number of bars)
    top_df = pd.DataFrame(records).sort_values(["output_dim", "mae"], ascending=[True, False])
    if top_df.shape[0] > max_categories:
        top_df = top_df.head(max_categories)
    plt.figure(figsize=(10, 6))
    sns.barplot(data=top_df, x="mae", y=name, hue="output_dim", orient="h")
    plt.xlabel("MAE")
    plt.ylabel(name)
    plt.title(f"Per-category MAE — {name}")
    plt.tight_layout()
    out_png = out_dir / f"cat_{name}_mae_bar.png"
    plt.savefig(out_png)
    plt.close()
    logger.info("Saved %s", out_png)


def _analyze_numeric_feature(
    name: str,
    feat: pd.Series,
    residuals_df: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Quantile-binned residual profile for a numeric feature."""
    df = pd.DataFrame({"sample_index": np.arange(len(feat)), name: feat.values})
    merged = residuals_df.merge(df, on="sample_index", how="left")
    try:
        merged["bin"] = pd.qcut(merged[name], 10, duplicates="drop")
    except Exception:
        merged["bin"] = pd.cut(merged[name], bins=10)

    grouped = merged.groupby(["output_dim", "bin"])
    profile = grouped.agg(
        count=("residual", "size"),
        mae=("residual", lambda x: float(np.mean(np.abs(x)))),
        mean_residual=("residual", "mean"),
        p90_abs_residual=("residual", lambda x: float(np.quantile(np.abs(x), 0.90))),
        coverage=("covered", "mean"),
        mean_width=("width", "mean"),
    ).reset_index()

    out_csv = out_dir / f"num_{name}_deciles.csv"
    profile.to_csv(out_csv, index=False)
    logger.info("Saved %s", out_csv)

    # Lineplot per output dimension
    plt.figure(figsize=(8, 5))
    for output_dim, p in profile.groupby("output_dim"):
        sns.lineplot(x=np.arange(p.shape[0]), y=p["mae"].to_numpy(), marker="o", label=f"out {output_dim}")
    plt.xlabel("Decile bin index")
    plt.ylabel("MAE")
    plt.title(f"MAE across deciles — {name}")
    plt.tight_layout()
    out_png = out_dir / f"num_{name}_mae_deciles.png"
    plt.savefig(out_png)
    plt.close()
    logger.info("Saved %s", out_png)


# ---------------------------------------------------------------------------
# Residual predictability & simple rule mining
# ---------------------------------------------------------------------------


def _prepare_ml_matrix(features_df: pd.DataFrame, cat_cols: List[str], cont_cols: List[str]) -> pd.DataFrame:
    """One-hot encode categoricals; keep continuous as-is."""
    df = features_df.copy()
    # Limit extremely high-cardinality categoricals by keeping top 100 and grouping others
    safe_df = df.copy()
    for col in cat_cols:
        vc = safe_df[col].value_counts(dropna=False)
        if vc.size > 100:
            top_levels = set(vc.head(100).index)
            safe_df[col] = safe_df[col].where(safe_df[col].isin(top_levels), other="__OTHER__")
    encoded = pd.get_dummies(safe_df[cat_cols], dummy_na=True, prefix=cat_cols)
    return pd.concat([encoded, safe_df[cont_cols]], axis=1)


def _residual_predictability(
    features_df: pd.DataFrame,
    cat_cols: List[str],
    cont_cols: List[str],
    target_abs_residual: np.ndarray,
) -> Dict[str, Any]:
    """Fit a shallow tree to predict |residual|; return CV R^2 and feature importances."""
    X = _prepare_ml_matrix(features_df, cat_cols, cont_cols)
    y = target_abs_residual

    if X.shape[0] < 50 or X.shape[1] == 0:
        return {"cv_r2_mean": float("nan"), "n_samples": int(X.shape[0]), "n_features": int(X.shape[1])}

    model = DecisionTreeRegressor(max_depth=3, min_samples_leaf=max(5, int(0.02 * X.shape[0])), random_state=42)
    kf = KFold(n_splits=3, shuffle=True, random_state=42)
    scores: List[float] = []
    for train_idx, test_idx in kf.split(X):
        model.fit(X.iloc[train_idx], y[train_idx])
        pred = model.predict(X.iloc[test_idx])
        scores.append(r2_score(y[test_idx], pred))

    # Refit on all data to extract importances
    model.fit(X, y)
    importances = (
        pd.Series(model.feature_importances_, index=X.columns)
        .sort_values(ascending=False)
        .head(20)
        .to_dict()
    )
    return {
        "cv_r2_mean": float(np.mean(scores)),
        "cv_r2_std": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "top_feature_importances": importances,
    }


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def run_residual_analysis(
    *,
    intervals_csv: str | Path,
    output_dir: str | Path,
    model_dir: Optional[str | Path] = None,  # reserved for future use
    summary_json: Optional[str | Path] = None,
    seed: int = 42,
    sample_frac: float = 0.5,
) -> Path:
    """Run residual analysis and save artifacts.

    Parameters
    ----------
    intervals_csv : Path
        Path to conformal intervals CSV (with columns: sample_index, output_dim, y_true, y_pred, lower, upper).
    output_dir : Path
        Directory to save residual artifacts.
    model_dir : Path, optional
        Model directory (unused for now; may be used to compute train residuals consistently).
    summary_json : Path, optional
        Conformal summary JSON to extract alpha/coverage target.
    seed : int
        RNG seed for reproducibility in bootstrap and sampling.
    sample_frac : float
        Fraction of points to plot in dense scatter plots for readability.
    """
    out_dir = Path(output_dir)
    _setup_logging(out_dir)

    rng = np.random.default_rng(seed)

    intervals = pd.read_csv(intervals_csv)
    _ensure_columns(intervals, ["sample_index", "output_dim", "y_true", "y_pred", "lower", "upper"])

    df = _compute_residual_columns(intervals)

    # Per-output summaries
    summaries = _summarize_per_output(df, rng)
    macro = _macro_average(summaries)

    # Persist numeric summaries
    summary_payload: Dict[str, Any] = {
        "per_output": {k: asdict(v) for k, v in summaries.items()},
        "macro_average": macro,
        "n_samples": int(df.shape[0]),
    }
    if summary_json is not None and Path(summary_json).exists():
        try:
            with open(summary_json) as f:
                cp_summary = json.load(f)
            summary_payload["alpha"] = cp_summary.get("alpha")
            summary_payload["target_coverage"] = 1 - cp_summary.get("alpha", 0.1)
        except Exception as e:
            logger.warning("Could not read conformal summary: %s", e)

    with (out_dir / "residuals_summary.json").open("w") as f:
        json.dump(summary_payload, f, indent=2)
    logger.info("Saved residuals_summary.json")

    # Visuals (global, aggregated across outputs)
    _plot_residual_hist(df, out_dir / "residual_hist.png")
    _plot_residual_vs_pred(df, out_dir / "residual_vs_pred.png", sample_frac=sample_frac)
    _plot_absres_vs_width(df, out_dir / "absres_vs_width.png")
    _plot_decile_curve(
        x=df["width"].to_numpy(), y=df["abs_residual"].to_numpy(), output_path=out_dir / "absres_by_width_decile.png",
        xlabel="Width decile", ylabel="Mean |residual|", title="|Residual| by conformal width decile",
    )

    # Load features to enable subgroup analysis
    pipeline_data = create_datasets(use_enriched_cache=True)
    holdout_features = pipeline_data.holdout.X.data.copy()
    # Ensure a zero-based positional index for joining
    holdout_features = holdout_features.reset_index(drop=True)
    # Join key is the positional index via 'sample_index'
    df_for_join = df.copy()

    # Subgroup analyses
    groups_dir = out_dir / "groups"
    groups_dir.mkdir(parents=True, exist_ok=True)

    # Categorical features
    for cat in pipeline_data.holdout.X.cat_cols:
        try:
            _analyze_categorical_feature(cat, holdout_features[cat], df_for_join, groups_dir, rng)
        except Exception as e:
            logger.warning("Skipping categorical feature %s due to error: %s", cat, e)

    # Numeric features
    for cont in pipeline_data.holdout.X.cont_cols:
        try:
            _analyze_numeric_feature(cont, holdout_features[cont], df_for_join, groups_dir)
        except Exception as e:
            logger.warning("Skipping numeric feature %s due to error: %s", cont, e)

    # Correlations and predictability
    corr_payload: Dict[str, Any] = {}
    try:
        corr_payload["spearman_absres_vs_width"] = float(pd.Series(df["abs_residual"]).corr(pd.Series(df["width"]), method="spearman"))
        corr_payload["spearman_absres_vs_pred"] = float(pd.Series(df["abs_residual"]).corr(pd.Series(df["y_pred"]), method="spearman"))
    except Exception:
        corr_payload["spearman_absres_vs_width"] = float("nan")
        corr_payload["spearman_absres_vs_pred"] = float("nan")

    # Residual predictability (|r|) via shallow tree
    try:
        rp = _residual_predictability(holdout_features, pipeline_data.holdout.X.cat_cols, pipeline_data.holdout.X.cont_cols, df["abs_residual"].to_numpy())
        corr_payload["residual_predictability"] = rp
    except Exception as e:
        logger.warning("Residual predictability step failed: %s", e)

    with (out_dir / "correlations_predictability.json").open("w") as f:
        json.dump(corr_payload, f, indent=2)
    logger.info("Saved correlations_predictability.json")

    # Outlier table
    outliers = (
        df.sort_values("abs_residual", ascending=False)
        .head(100)
        .loc[:, ["sample_index", "output_dim", "y_true", "y_pred", "residual", "abs_residual", "width", "lower", "upper"]]
    )
    outliers.to_csv(out_dir / "top_outliers.csv", index=False)
    logger.info("Saved top_outliers.csv")

    logger.info("Residual analysis complete. Artifacts at %s", out_dir)
    return out_dir


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run residual analysis from conformal intervals")
    p.add_argument("--intervals_csv", required=True, help="Path to conformal_intervals.csv")
    p.add_argument("--output_dir", required=True, help="Output directory for residual analysis artifacts")
    p.add_argument("--model_dir", required=False, default=None, help="Model directory (optional)")
    p.add_argument("--summary_json", required=False, default=None, help="Path to conformal_summary.json (optional)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sample_frac", type=float, default=0.5)
    return p


def main() -> None:
    args = _build_arg_parser().parse_args()
    run_residual_analysis(
        intervals_csv=args.intervals_csv,
        output_dir=args.output_dir,
        model_dir=args.model_dir,
        summary_json=args.summary_json,
        seed=args.seed,
        sample_frac=args.sample_frac,
    )


if __name__ == "__main__":
    main()


