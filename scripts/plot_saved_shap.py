# scripts/plot_saved_shap.py
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import List, Tuple, Optional, Literal, Dict, Any
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap


logger = logging.getLogger(__name__)

atomic_config = {
    'energy_1': 'in',
    'energy_2': 'out',
}

def _configure_plot_settings(font_size: int, use_latex: bool) -> None:
    """Configures matplotlib plot settings for font size and LaTeX rendering."""
    # Set global Matplotlib parameters for LaTeX style
    plt.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "font.size": font_size,
        "axes.labelsize": 21,
        "axes.linewidth": 1.5,
        "xtick.major.width": 2.5,
        "ytick.major.width": 2.5,
        "xtick.major.size": 5,
        "ytick.major.size": 5,
        "xtick.labelsize": 21,
        "ytick.labelsize": 21,
        "legend.fontsize": 19,
        "figure.titlesize": 21,
        "figure.autolayout": False,    # was True
        "figure.figsize": (10, 6),
        "xtick.direction": "in",
        "ytick.direction": "in",
    })

    if use_latex:
        plt.rcParams.update({
            "text.usetex": True,
            "font.family": "serif",
            "font.serif": ["Computer Modern Roman"],
        })
    logger.info("Configured plot settings: font_size=%d, use_latex=%s", font_size, use_latex)


def _sorted_by_fold(paths: List[Path]) -> List[Path]:
    def _key(p: Path) -> int:
        m = re.search(r"fold(\d+)", p.stem)
        return int(m.group(1)) if m else -1
    return sorted(paths, key=_key)


def _load_feature_names(shap_dir: Path, target: str) -> List[str]:
    csv_path = shap_dir / f"shap_cv_aggregate_target_{target}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Feature-name CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    if "feature" not in df.columns:
        raise ValueError(f"'feature' column missing in {csv_path}")
    return df["feature"].tolist()


def _load_concat_arrays(files: List[Path]) -> np.ndarray:
    if not files:
        raise FileNotFoundError("No files matched the expected pattern.")
    arrays = [np.load(p) for p in _sorted_by_fold(files)]
    try:
        return np.concatenate(arrays, axis=0)
    except ValueError as e:
        raise ValueError(f"Incompatible shapes while concatenating {len(files)} arrays: {e}") from e


def load_shap_and_features(
    shap_dir: Path,
    dataset: Literal["finetune", "holdout"],
    target: str,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    shap_files = list(shap_dir.glob(f"shap_{dataset}_samples_fold*_target_{target}.npy"))
    feat_files = list(shap_dir.glob(f"featvals_{dataset}_fold*.npy"))
    shap_vals = _load_concat_arrays(shap_files)      # shape: (n_samples, n_features)
    feat_vals = _load_concat_arrays(feat_files)      # shape: (n_samples, n_features)
    if shap_vals.shape[0] != feat_vals.shape[0] or shap_vals.shape[1] != feat_vals.shape[1]:
        raise ValueError(
            f"SHAP and feature matrices shape mismatch: shap={shap_vals.shape}, feat={feat_vals.shape}"
        )
    feature_names = _load_feature_names(shap_dir, target)
    if len(feature_names) != shap_vals.shape[1]:
        raise ValueError(
            f"Feature-name count {len(feature_names)} != n_features {shap_vals.shape[1]}"
        )
    return shap_vals, feat_vals, feature_names


def _safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Return Pearson correlation, or NaN if either input has zero variance.

    Both arrays must be 1-D of equal length.
    """
    if x.size == 0 or y.size == 0:
        return float("nan")
    if np.allclose(np.std(x), 0.0) or np.allclose(np.std(y), 0.0):
        return float("nan")
    c = np.corrcoef(x, y)[0, 1]
    return float(c)


def compute_feature_diagnostics(
    shap_values: np.ndarray,
    feature_values: np.ndarray,
    feature_names: List[str],
    *,
    low_color_std_threshold: float = 0.03,
    robust_low: float = 5.0,
    robust_high: float = 95.0,
) -> pd.DataFrame:
    """Compute per-feature distribution and SHAP association diagnostics.

    The "color_std" metric approximates how much color variation the beeswarm will
    show for each feature. We min-max scale each column to its robust range
    [P5, P95] and clip to [0, 1], then report the standard deviation of that
    clipped, per-feature-scaled vector. Values near zero indicate little
    variation (visually uniform color); higher values indicate richer color
    gradients. A boolean flag "near_constant_color" is set using
    `low_color_std_threshold`.
    """
    n_samples, n_features = feature_values.shape
    assert shap_values.shape == feature_values.shape, "Shapes must match"

    percentiles = np.percentile(feature_values, [robust_low, 25.0, 50.0, 75.0, robust_high], axis=0)
    p_low = percentiles[0]
    p25 = percentiles[1]
    p50 = percentiles[2]
    p75 = percentiles[3]
    p_high = percentiles[4]

    col_min = feature_values.min(axis=0)
    col_max = feature_values.max(axis=0)
    col_mean = feature_values.mean(axis=0)
    col_std = feature_values.std(axis=0)
    iqr = p75 - p25
    unique_counts = np.array([len(np.unique(feature_values[:, j])) for j in range(n_features)], dtype=float)
    unique_ratio = unique_counts / float(n_samples)

    # Color variation proxy: robust min-max to [0,1] per feature
    denom = (p_high - p_low)
    denom = np.where(denom == 0.0, 1.0, denom)
    fv_clipped = np.clip((feature_values - p_low) / denom, 0.0, 1.0)
    color_std = fv_clipped.std(axis=0)

    # SHAP statistics
    abs_shap = np.abs(shap_values)
    mean_abs_shap = abs_shap.mean(axis=0)
    std_shap = shap_values.std(axis=0)
    corr_shap_value = np.array([
        _safe_corr(shap_values[:, j], feature_values[:, j]) for j in range(n_features)
    ])
    corr_abs_shap_value = np.array([
        _safe_corr(abs_shap[:, j], feature_values[:, j]) for j in range(n_features)
    ])

    data: Dict[str, Any] = {
        "feature": feature_names,
        "n_samples": np.full(n_features, n_samples, dtype=int),
        "min": col_min,
        "p5": p_low,
        "p25": p25,
        "median": p50,
        "p75": p75,
        "p95": p_high,
        "max": col_max,
        "mean": col_mean,
        "std": col_std,
        "iqr": iqr,
        "unique_count": unique_counts,
        "unique_ratio": unique_ratio,
        "color_std": color_std,
        "near_constant_color": color_std < low_color_std_threshold,
        "mean_abs_shap": mean_abs_shap,
        "std_shap": std_shap,
        "corr_shap_value": corr_shap_value,
        "corr_abs_shap_value": corr_abs_shap_value,
    }

    df = pd.DataFrame(data)
    # Order by mean |SHAP| descending for convenience
    df = df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    return df


def plot_beeswarm(
    shap_values: np.ndarray,
    feature_values: np.ndarray,
    feature_names: List[str],
    *,
    title: Optional[str],
    max_display: int,
    figsize: Tuple[float, float],
    dpi: int,
    out_path: Path,
    target: str,
    dataset: str,
) -> None:
    expl = shap.Explanation(
        values=shap_values,
        base_values=np.zeros(shap_values.shape[0], dtype=float),
        data=feature_values,
        feature_names=feature_names,
    )
    plt.figure(figsize=figsize)
    shap.summary_plot(expl, plot_type="dot", show=False, max_display=max_display)
    
    # Explicitly set font sizes for all elements
    plt.gca().tick_params(axis='both', which='major', labelsize=plt.rcParams['font.size'])
    if title:
        plt.title(title, fontsize=plt.rcParams['font.size'] * 1.2)
    # Set custom x-axis label with LaTeX formatting
    custom_xlabel = f'Impact on E$_{{\mathrm{{form}}}}^{{{atomic_config[target]}}}$ $|$ {dataset}'
    plt.xlabel(custom_xlabel, fontsize=plt.rcParams['font.size'])
    plt.ylabel(plt.gca().get_ylabel(), fontsize=plt.rcParams['font.size'])
    
    # Set colorbar font size
    # Find the colorbar - it should be the last axes object created
    cbar = plt.gcf().axes[-1]
    if cbar:
        cbar.tick_params(length=0, labelsize=plt.rcParams['font.size'])
        # Also set the colorbar label font size if it exists
        if cbar.get_ylabel():
            cbar.set_ylabel(cbar.get_ylabel(), fontsize=plt.rcParams['font.size'])
    
    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    logger.info("Saved beeswarm to %s (dpi=%d)", out_path, dpi)


def main() -> None:
    p = argparse.ArgumentParser(description="Reproduce saved SHAP beeswarm plots from stored numpy artifacts.")
    p.add_argument("--shap_dir", required=True, type=str, help="Directory containing saved SHAP artifacts (e.g., .../shap_results)")
    p.add_argument("--target", required=True, type=str, help="Target name used in filenames (e.g., energy_2)")
    p.add_argument("--dataset", choices=["finetune", "holdout"], required=True, help="Which dataset to plot")
    p.add_argument("--out", type=str, default=None, help="Output PNG path; default saves next to artifacts")
    p.add_argument("--dpi", type=int, default=300, help="Figure DPI")
    p.add_argument("--max_display", type=int, default=25, help="Max features to display")
    p.add_argument("--figsize", type=float, nargs=2, default=(10.0, 8.0), metavar=("W", "H"), help="Figure size in inches")
    p.add_argument("--title", type=str, default=None, help="Optional plot title")
    p.add_argument("--log_level", type=str, default="INFO", help="Logging level")
    p.add_argument("--font_size", type=int, default=21, help="Base font size for plots")
    p.add_argument("--use_latex", action="store_true", help="Use LaTeX for plot text rendering")
    # Diagnostics options
    p.add_argument("--diag_csv", type=str, default=None, help="Optional path to write per-feature diagnostics CSV")
    p.add_argument("--diag_print_k", type=int, default=10, help="Print up to K near-constant-color features")
    p.add_argument(
        "--color_std_threshold",
        type=float,
        default=0.03,
        help="Threshold on color_std below which a feature is flagged near-constant color",
    )
    p.add_argument(
        "--robust_low_high",
        type=float,
        nargs=2,
        default=(5.0, 95.0),
        metavar=("LOW", "HIGH"),
        help="Robust percentile bounds used to approximate SHAP's color normalization",
    )
    args = p.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    _configure_plot_settings(args.font_size, args.use_latex)

    shap_dir = Path(args.shap_dir)
    if not shap_dir.exists():
        raise FileNotFoundError(f"shap_dir not found: {shap_dir}")

    shap_vals, feat_vals, feat_names = load_shap_and_features(shap_dir, args.dataset, args.target)

    if args.out:
        out_path = Path(args.out)
    else:
        out_path = shap_dir / f"custom_beeswarm_{args.dataset}_target_{args.target}.jpg"

    plot_title = args.title or f"SHAP Summary (Beeswarm) - {args.dataset.capitalize()} - {args.target}"
    plot_beeswarm(
        shap_values=shap_vals,
        feature_values=feat_vals,
        feature_names=feat_names,
        title=plot_title,
        max_display=args.max_display,
        figsize=(args.figsize[0], args.figsize[1]),
        dpi=args.dpi,
        out_path=out_path,
        target=args.target,
        dataset=args.dataset,
    )
    # Also save as jpg
    out_path_jpg = out_path.with_suffix(".jpg")
    plot_beeswarm(
        shap_values=shap_vals,
        feature_values=feat_vals,
        feature_names=feat_names,
        title=plot_title,
        max_display=args.max_display,
        figsize=(args.figsize[0], args.figsize[1]),
        dpi=args.dpi,
        out_path=out_path_jpg,
        target=args.target,
        dataset=args.dataset,
    )

    # Diagnostics (computed after successful plot)
    low, high = float(args.robust_low_high[0]), float(args.robust_low_high[1])
    diag_df = compute_feature_diagnostics(
        shap_values=shap_vals,
        feature_values=feat_vals,
        feature_names=feat_names,
        low_color_std_threshold=float(args.color_std_threshold),
        robust_low=low,
        robust_high=high,
    )

    if args.diag_csv:
        diag_path = Path(args.diag_csv)
        diag_df.to_csv(diag_path, index=False)
        logger.info("Saved diagnostics CSV to %s", diag_path)

    # Console summary: near-constant-color features among the top by importance
    near_const = diag_df[diag_df["near_constant_color"]]
    if not near_const.empty and args.diag_print_k > 0:
        preview = near_const.head(int(args.diag_print_k))[[
            "feature", "mean_abs_shap", "std", "iqr", "p5", "p95", "color_std"
        ]]
        with pd.option_context("display.max_colwidth", None):
            logger.info("Near-constant-color features (top %d by |SHAP|):\n%s", args.diag_print_k, preview.to_string(index=False))


if __name__ == "__main__":
    main()
