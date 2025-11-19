# scripts/plot_2d_pdp_pairs.py
from __future__ import annotations

import argparse, logging
from pathlib import Path
from typing import List, Tuple, Optional, Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from engine.data.datasets_creation import create_datasets
from engine.modeling.ft_transformer import FeatureTokenizerTransformer
from math import ceil
from matplotlib import ticker, colors

logger = logging.getLogger(__name__)

# Set global Matplotlib parameters for LaTeX style
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "font.size": 21,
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

atomic_config = {
    0: 'in',
    1: 'out'
}

def _select_top_features(diag_csv: str, k_pairs: int, allowed: Optional[set[str]] = None) -> List[Tuple[str, str]]:
    df = pd.read_csv(diag_csv)
    if "feature" not in df.columns or "mean_abs_shap" not in df.columns:
        raise ValueError("diag_csv must contain 'feature' and 'mean_abs_shap'")
    feats = df.sort_values("mean_abs_shap", ascending=False)["feature"].tolist()
    if allowed is not None:
        feats = [f for f in feats if f in allowed]
    need = 2 * k_pairs
    feats = feats[:need]
    # pair as (1,2), (3,4), ...
    return [(feats[i], feats[i + 1]) for i in range(0, len(feats), 2)]

def _inverse_target_single_output(y: np.ndarray, target_scaler, output_idx: int) -> np.ndarray:
    """Inverse-transform a single-output vector using a multi-output scaler.

    This avoids shape/broadcast issues when the scaler was fit on multiple
    outputs (e.g., 2 dimensions) but we only need to inverse-transform one.
    """
    y = np.asarray(y).reshape(-1)
    n_outputs: int | None = None
    # Try robust ways to detect scaler output dimensionality
    if hasattr(target_scaler, "scale_"):
        try:
            n_outputs = len(getattr(target_scaler, "scale_"))
        except Exception:
            n_outputs = None
    if n_outputs is None and hasattr(target_scaler, "n_features_in_"):
        try:
            n_outputs = int(getattr(target_scaler, "n_features_in_"))
        except Exception:
            n_outputs = None
    if n_outputs is None and hasattr(target_scaler, "mean_"):
        try:
            n_outputs = len(getattr(target_scaler, "mean_"))
        except Exception:
            n_outputs = None
    if n_outputs is None:
        # Conservative fallback to at least include the requested index
        n_outputs = max(output_idx + 1, 2)

    mat = np.zeros((y.shape[0], n_outputs), dtype=float)
    mat[:, output_idx] = y
    inv = target_scaler.inverse_transform(mat)
    return inv[:, output_idx]

def _predict_fn(model: FeatureTokenizerTransformer, X_df: pd.DataFrame, output_idx: int, target_scaler=None, inverse_target: bool = False) -> np.ndarray:
    from engine.data.data_types import TabularData
    # Recreate TabularData so columns are split correctly for the model
    tab = TabularData(
        data=X_df,
        cat_cols=list(X_df.columns[:len(model.hyperparameters["cat_cardinalities"])]),
        cont_cols=list(X_df.columns[len(model.hyperparameters["cat_cardinalities"]):]),
    )
    X_in = tab.to_model_input()
    y = np.asarray(model.predict(X_in, verbose=0))
    y = y if y.ndim == 1 else y[:, output_idx]
    if inverse_target and target_scaler is not None:
        # Handle multi-output scaler safely by inverse-transforming only the
        # requested output dimension
        y = _inverse_target_single_output(y, target_scaler, output_idx)
    return y

def _build_grid(vals: np.ndarray, grid_resolution: int) -> np.ndarray:
    vmin, vmax = np.percentile(vals, [1, 99])
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
        raise ValueError("Degenerate feature range for grid.")
    return np.linspace(vmin, vmax, grid_resolution)

def _inverse_feature_values(
    *,
    scaled_values: np.ndarray,
    feature_name: str,
    cont_cols: List[str],
    feature_scaler,
) -> np.ndarray:
    """Inverse-transform a single continuous feature vector using the fitted scaler.

    RobustScaler expects a full matrix. We place the column in the correct index
    and zeros elsewhere (zeros map to the scaler's learned center after inverse).
    """
    if feature_name not in cont_cols:
        return scaled_values
    col_idx = cont_cols.index(feature_name)
    mat = np.zeros((len(scaled_values), len(cont_cols)), dtype=float)
    mat[:, col_idx] = scaled_values
    inv = feature_scaler.inverse_transform(mat)
    return inv[:, col_idx]

def _units_for_feature(feat: str) -> Optional[str]:
    """Return human-friendly physical unit for a feature name, if known."""
    # Base mappings
    base_units: Dict[str, str] = {
        "MeltingPoint": "K",
        "BoilingPoint": "K",
        "ElectronAffinity": "eV",
        "IonizationEnergy": "eV",
        "AtomicMass": "u",
        "AtomicRadius": "pm",
        "Density": r"g/cm$^3$",
        # Electronegativity is unitless (Pauling scale)
    }
    for base, unit in base_units.items():
        if base in feat:
            return unit
    # Common unitless engineered features
    if "Electronegativity" in feat:
        return None
    if feat.startswith("ElectronConfiguration_") or "electron_" in feat:
        return None
    return None

def _two_way_pdp(
    model: FeatureTokenizerTransformer,
    X_df: pd.DataFrame,
    feat_x: str,
    feat_y: str,
    output_idx: int,
    grid_resolution: int,
    sample_rows: int,
    target_scaler=None,
    inverse_target: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_vals = X_df[feat_x].to_numpy()
    y_vals = X_df[feat_y].to_numpy()
    grid_x = _build_grid(x_vals, grid_resolution)
    grid_y = _build_grid(y_vals, grid_resolution)

    # Subsample rows for PDP averaging
    idx = np.linspace(0, len(X_df) - 1, min(sample_rows, len(X_df))).astype(int)
    base = X_df.iloc[idx].copy()

    Z = np.empty((grid_resolution, grid_resolution), dtype=float)
    for i, gx in enumerate(grid_x):
        tmp_x = base.copy()
        tmp_x[feat_x] = gx
        # Sweep second axis in a vectorized-ish loop
        col = np.empty(grid_resolution, dtype=float)
        for j, gy in enumerate(grid_y):
            tmp = tmp_x.copy()
            tmp[feat_y] = gy
            col[j] = _predict_fn(model, tmp, output_idx, target_scaler, inverse_target).mean()
        Z[i, :] = col
    return grid_x, grid_y, Z  # note: Z[i, j] corresponds to (grid_x[i], grid_y[j])

def plot_2d_pdp_pairs(
    model_dir: str,
    dataset: str,
    pairs: List[Tuple[str, str]],
    output_idx: int,
    out_dir: str,
    grid_resolution: int = 35,
    sample_rows: int = 200,
    inverse_target: bool = False,
    axes_original_units: bool = False,
    target_unit: Optional[str] = None,
    show_high_residuals: bool = False,
    residual_quantile: float = 0.95,
    residual_marker_size: int = 12,
    max_residual_points: int = 400,
    make_grid: bool = False,            # NEW
    grid_cols: int = 2,                 # NEW
) -> Path:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    model = FeatureTokenizerTransformer.load_from_saved(model_dir)
    data = create_datasets(use_enriched_cache=True)
    split = {"finetune": data.finetuning, "holdout": data.holdout}[dataset]
    X_df = split.X.data.copy()
    target_scaler = data.target_scaler if inverse_target else None
    feature_scaler = data.feature_scaler
    cont_cols_ordered: List[str] = list(split.X.cont_cols)

    # Ensure both features are continuous (contours assume continuous axes)
    cont_cols = set(split.X.cont_cols)

    # If overlay is requested, compute residuals once for the entire split in the
    # same target space used for the PDP color scale (scaled vs inverse).
    idx_sel = None
    if show_high_residuals:
        try:
            y_pred_all = _predict_fn(model, X_df, output_idx, target_scaler, inverse_target)
            if inverse_target:
                y_true_all = split.y_unscaled.iloc[:, output_idx].to_numpy()
            else:
                y_true_all = split.y.iloc[:, output_idx].to_numpy()
            residuals_all = np.abs(y_pred_all - y_true_all)
            # Select top residuals by quantile threshold and cap count
            q = float(np.quantile(residuals_all, residual_quantile))
            idx_sel = np.where(residuals_all >= q)[0]
            if idx_sel.size > max_residual_points:
                order = np.argsort(residuals_all[idx_sel])[::-1]
                idx_sel = idx_sel[order[:max_residual_points]]
            logger.info("Selected %d high-residual samples (quantile >= %.3f)", int(idx_sel.size), residual_quantile)
        except Exception as e:
            logger.warning("Failed to compute residuals for overlay: %s", e)
            show_high_residuals = False

    # precompute all panels so we can share scales and lay out a grid deterministically
    panels = []
    zmins, zmaxs = [], []
    for a, b in pairs:
        if a not in X_df.columns or b not in X_df.columns:
            logger.warning("Skipping pair (%s, %s): not in columns.", a, b)
            continue
        if not ({a, b} <= cont_cols):
            logger.warning("Skipping pair (%s, %s): categorical present; need continuous for contours.", a, b)
            continue
        try:
            gx, gy, Z = _two_way_pdp(
                model, X_df, a, b, output_idx, grid_resolution, sample_rows, target_scaler, inverse_target
            )
        except Exception as e:
            logger.warning("Failed PDP for pair (%s, %s): %s", a, b, e)
            continue

        # display axes (optionally inverse-transform to original units), note axes orientation (x=b, y=a)
        disp_x = (
            _inverse_feature_values(
                scaled_values=gy, feature_name=b, cont_cols=cont_cols_ordered, feature_scaler=feature_scaler
            ) if axes_original_units else gy
        )
        disp_y = (
            _inverse_feature_values(
                scaled_values=gx, feature_name=a, cont_cols=cont_cols_ordered, feature_scaler=feature_scaler
            ) if axes_original_units else gx
        )

        panel = {"a": a, "b": b, "x": disp_x, "y": disp_y, "Z": Z}
        # Precompute overlay points for this panel if requested
        if show_high_residuals and idx_sel is not None and idx_sel.size > 0:
            try:
                x_vals = X_df[b].to_numpy()
                y_vals = X_df[a].to_numpy()
                if axes_original_units:
                    x_vals = _inverse_feature_values(
                        scaled_values=x_vals,
                        feature_name=b,
                        cont_cols=cont_cols_ordered,
                        feature_scaler=feature_scaler,
                    )
                    y_vals = _inverse_feature_values(
                        scaled_values=y_vals,
                        feature_name=a,
                        cont_cols=cont_cols_ordered,
                        feature_scaler=feature_scaler,
                    )
                panel["overlay_x"] = x_vals[idx_sel]
                panel["overlay_y"] = y_vals[idx_sel]
            except Exception as e:
                logger.warning("Failed preparing residual overlay for pair (%s, %s): %s", a, b, e)
        panels.append(panel)
        zmins.append(np.nanmin(Z))
        zmaxs.append(np.nanmax(Z))

    if not panels:
        return out_path

    # fixed color scale across all panels to keep colorbar size/labels consistent
    z_vmin, z_vmax = float(np.nanmin(zmins)), float(np.nanmax(zmaxs))
    norm = colors.Normalize(vmin=z_vmin, vmax=z_vmax)

    # helper to render a single panel onto an axis with fixed tick formatting and no layout auto-adjust
    def _render_panel(ax, p, norm=None):
        cf = ax.contourf(p["x"], p["y"], p["Z"], levels=30, cmap="viridis", norm=norm)
        x_unit = _units_for_feature(p["b"])
        y_unit = _units_for_feature(p["a"])
        ax.set_xlabel(p["b"] + (f" [{x_unit}]" if (axes_original_units and x_unit) else ""))
        ax.set_ylabel(p["a"] + (f" [{y_unit}]" if (axes_original_units and y_unit) else ""))
        ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=5))
        ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5))
        ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.1f'))
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.1f'))
        # Optional overlay of high residuals
        if show_high_residuals and "overlay_x" in p and "overlay_y" in p:
            ax.scatter(
                p["overlay_x"],
                p["overlay_y"],
                s=residual_marker_size,
                c="red",
                alpha=0.7,
                edgecolors="white",
                linewidths=0.3,
                zorder=5,
            )
        return cf

    # optional grid figure with fixed distances and a single shared colorbar
    if make_grid:
        n_panels = len(panels)
        n_cols = max(1, grid_cols)
        n_rows = int(ceil(n_panels / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 4.8 * n_rows), constrained_layout=False)
        axes = np.atleast_1d(axes).ravel()
        for k, p in enumerate(panels):
            cf = _render_panel(axes[k], p, norm=norm)
        # hide any unused axes
        for ax in axes[len(panels):]:
            ax.set_visible(False)

        z_suffix = f" [{target_unit}]" if (inverse_target and target_unit) else (" [orig units]" if inverse_target else " [scaled]")
        z_lab = f"Prediction ($\\textit{{\\textbf{{{atomic_config[output_idx]}}}}}$)" + z_suffix

        cbar = fig.colorbar(cf, ax=[ax for ax in axes[:len(panels)]], fraction=0.03, pad=0.02)
        cbar.set_label(z_lab, fontsize=19)
        cbar.ax.tick_params(length=0, labelsize=15)
        cbar.locator = ticker.MaxNLocator(nbins=5)
        cbar.update_ticks()
        cbar.ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))

        # fixed margins and spacing: no tight/constrained layout
        fig.subplots_adjust(left=0.08, right=0.94, bottom=0.08, top=0.96, wspace=0.35, hspace=0.35)

        grid_png = out_path / f"pdp2d_grid_{dataset}_y{output_idx}.png"
        grid_jpg = out_path / f"pdp2d_grid_{dataset}_y{output_idx}.jpg"
        fig.savefig(grid_png, dpi=300)
        fig.savefig(grid_jpg, dpi=300)
        plt.close(fig)
        logger.info("Saved %s", grid_png)

    # save each panel individually with fixed margins and the same color scale, no tight_layout
    for p in panels:
        fig, ax = plt.subplots(figsize=(6, 4.8))
        cf = _render_panel(ax, p)

        z_suffix = f" [{target_unit}]" if (inverse_target and target_unit) else (" [orig units]" if inverse_target else " [scaled]")
        z_lab = f"Prediction ($\\textit{{\\textbf{{{atomic_config[output_idx]}}}}}$)" + z_suffix
        cbar = fig.colorbar(cf, ax=ax)
        cbar.set_label(z_lab, fontsize=19)
        cbar.ax.tick_params(length=0, labelsize=15)
        cbar.locator = ticker.MaxNLocator(nbins=5)
        cbar.update_ticks()
        cbar.ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))

        # fixed, more symmetric margins; leave space for right-side colorbar
        fig.subplots_adjust(left=0.16, right=0.92, bottom=0.14, top=0.96)

        a, b = p["a"], p["b"]
        fout = out_path / f"pdp2d_{dataset}_y{output_idx}_{a}__{b}.png"
        fout_jpg = out_path / f"pdp2d_{dataset}_y{output_idx}_{a}__{b}.jpg"
        fig.savefig(fout, dpi=300)
        fig.savefig(fout_jpg, dpi=300)
        plt.close(fig)
        logger.info("Saved %s", fout)

    return out_path

def main():
    ap = argparse.ArgumentParser(description="2D PDP contour plots for SHAP-top features.")
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--dataset", choices=["finetune", "holdout"], default="finetune")
    ap.add_argument("--output_idx", type=int, default=0)
    ap.add_argument("--diag_csv", type=str, help="Diagnostics CSV with mean_abs_shap to select top features")
    ap.add_argument("--features", type=str, default=None, help="Comma-separated features (even count)")
    ap.add_argument("--top_pairs", type=int, default=4, help="How many pairs (defaults to 4 => top 8 features)")
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--grid_resolution", type=int, default=35)
    ap.add_argument("--sample_rows", type=int, default=200)
    ap.add_argument("--inverse_target", action="store_true", help="Inverse-transform predictions to original units")
    ap.add_argument("--axes_original_units", action="store_true", help="Inverse-transform feature axes to original units")
    ap.add_argument("--target_unit", type=str, default=None, help="Unit label for target, e.g., eV")
    ap.add_argument("--show_high_residuals", action="store_true", help="Overlay high-residual samples as red dots")
    ap.add_argument("--residual_quantile", type=float, default=0.95, help="Quantile threshold for |residual|")
    ap.add_argument("--residual_marker_size", type=int, default=12, help="Marker size for residual dots")
    ap.add_argument("--max_residual_points", type=int, default=400, help="Max number of residual points to overlay")
    ap.add_argument("--make_grid", action="store_true", help="Compose the panels into a single fixed grid figure as well")
    ap.add_argument("--grid_cols", type=int, default=2, help="Number of columns in the grid figure")
    ap.add_argument("--log_level", type=str, default="INFO")
    args = ap.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO))

    data = create_datasets(use_enriched_cache=True)
    split = {"finetune": data.finetuning, "holdout": data.holdout}[args.dataset]
    cont_set = set(split.X.cont_cols)

    if args.features:
        feats = [s.strip() for s in args.features.split(",") if s.strip()]
        if len(feats) % 2 != 0:
            feats = feats[:-1]
        pairs = [(feats[i], feats[i + 1]) for i in range(0, len(feats), 2)]
    else:
        if not args.diag_csv:
            raise ValueError("Provide --diag_csv or --features")
        pairs = _select_top_features(args.diag_csv, args.top_pairs, allowed=cont_set)

    plot_2d_pdp_pairs(
        model_dir=args.model_dir,
        dataset=args.dataset,
        pairs=pairs,
        output_idx=args.output_idx,
        out_dir=args.out_dir,
        grid_resolution=args.grid_resolution,
        sample_rows=args.sample_rows,
        inverse_target=args.inverse_target,
        axes_original_units=args.axes_original_units,
        target_unit=args.target_unit,
        show_high_residuals=args.show_high_residuals,
        residual_quantile=args.residual_quantile,
        residual_marker_size=args.residual_marker_size,
        max_residual_points=args.max_residual_points,
        make_grid=args.make_grid,         # NEW
        grid_cols=args.grid_cols,         # NEW
    )

if __name__ == "__main__":
    main()
