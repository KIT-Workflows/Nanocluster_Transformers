#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from engine.logmaker import setup_logger


logger = logging.getLogger(__name__)



def _setup_plotting_style() -> None:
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
        "legend.fontsize": 15,
        "figure.titlesize": 19,
        "figure.autolayout": True,
        "figure.figsize": (10, 6),
        "xtick.direction": "in",
        "ytick.direction": "in",
    })


def _load_ridge_artifacts(ridge_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    train_csv = ridge_dir / "train.csv"
    hold_csv = ridge_dir / "holdout.csv"
    metrics_json = ridge_dir / "metrics.json"
    if not train_csv.exists() or not hold_csv.exists():
        raise FileNotFoundError("Expected train.csv and holdout.csv in ridge_dir")
    train_df = pd.read_csv(train_csv)
    hold_df = pd.read_csv(hold_csv)
    summary = {}
    if metrics_json.exists():
        with metrics_json.open() as f:
            summary = json.load(f)
    return train_df, hold_df, summary


def _build_series_df(train_df: pd.DataFrame, hold_df: pd.DataFrame, use_scaled: bool = False) -> pd.DataFrame:
    # Infer number of outputs from column names like y_true_0, y_pred_0
    suffix = "_scaled" if use_scaled else ""
    out_cols = [c for c in train_df.columns if c.startswith(f"y_true{suffix}_")]
    if not out_cols:
        # Fallback to non-suffixed columns for backward compatibility
        out_cols = [c for c in train_df.columns if c.startswith("y_true_")]
        suffix = ""
    output_ids = sorted(int(c.split("_")[-1]) for c in out_cols)

    # Train series rows
    n_train = train_df.shape[0]
    train_rows: List[Dict[str, float]] = []
    for idx in range(n_train):
        for j in output_ids:
            train_rows.append({
                "x": idx,
                "output_dim": j,
                "y_true": float(train_df[f"y_true{suffix}_{j}"][idx]),
                "y_pred": float(train_df[f"y_pred{suffix}_{j}"][idx]),
                "segment": "train",
            })

    # Holdout series rows; continue x index after train for visual continuity
    n_hold = hold_df.shape[0]
    hold_rows: List[Dict[str, float]] = []
    for i in range(n_hold):
        xi = n_train + i
        for j in output_ids:
            row: Dict[str, float] = {
                "x": xi,
                "output_dim": j,
                "y_true": float(hold_df[f"y_true{suffix}_{j}"][i]),
                "y_pred": float(hold_df[f"y_pred{suffix}_{j}"][i]),
                "segment": "holdout",
            }
            lower_col = f"lower{suffix}_{j}"
            upper_col = f"upper{suffix}_{j}"
            if lower_col in hold_df.columns and upper_col in hold_df.columns:
                row["lower"] = float(hold_df[lower_col][i])
                row["upper"] = float(hold_df[upper_col][i])
            hold_rows.append(row)

    series_df = pd.DataFrame(train_rows + hold_rows)
    return series_df


def _plot_single_output(
    df: pd.DataFrame,
    output_dim: int,
    *,
    ax: plt.Axes,
    alpha: Optional[float],
    achieved_coverage: Optional[float],
    show_grid: bool,
    show_metrics: bool,
    show_legend: bool,
    show_xlabel: bool,
    use_scaled: bool = False,
) -> None:
    train_df = df[df["segment"] == "train"].copy()
    hold_df = df[df["segment"] == "holdout"].copy()

    # Metrics text
    metrics_text = ""
    if show_metrics:
        train_mae = float(np.mean(np.abs(train_df["y_true"] - train_df["y_pred"]))) if len(train_df) else float("nan")
        hold_mae = float(np.mean(np.abs(hold_df["y_true"] - hold_df["y_pred"]))) if len(hold_df) else float("nan")
        units_label = "[scaled]" if use_scaled else ""
        metrics_text = f"Train MAE: {train_mae:.2f}, Holdout MAE: {hold_mae:.2f} {units_label}"

    style = {
        "train_true": {"color": "#2E8B57", "alpha": 0.8, "linewidth": 1.5, "label": "True"},
        "train_pred": {"color": "#4169E1", "alpha": 0.9, "linewidth": 2, "label": "Train (pred)"},
        "hold_true": {"color": "#2E8B57", "alpha": 0.8, "linewidth": 1.5, "label": ""},
        "hold_pred": {"color": "#FF6347", "alpha": 0.9, "linewidth": 2, "label": "Holdout (pred)"},
        "cp_band": {"color": "#8172b3", "alpha": 0.25, "label": "CP band"},
    }

    # Plot
    ax.plot(train_df["x"], train_df["y_true"], **style["train_true"])
    ax.plot(train_df["x"], train_df["y_pred"], **style["train_pred"])

    if len(hold_df):
        ax.plot(hold_df["x"], hold_df["y_true"], **style["hold_true"])
        ax.plot(hold_df["x"], hold_df["y_pred"], **style["hold_pred"])
        if {"lower", "upper"}.issubset(hold_df.columns):
            ax.fill_between(hold_df["x"], hold_df["lower"], hold_df["upper"], **style["cp_band"])

    # Separator
    if len(train_df) and len(hold_df):
        sep_x = (train_df["x"].max() + hold_df["x"].min()) / 2.0
        ax.axvline(sep_x, color="gray", linestyle="--", linewidth=1, alpha=0.5)

    if show_xlabel:
        ax.set_xlabel("Row Index")
    else:
        ax.set_xlabel("")
        ax.tick_params(axis="x", which="both", labelbottom=False)

    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, p: f"{v:.1f}"))

    atomic_config = {0: "in", 1: "out"}
    units_label = "[scaled]" if use_scaled else "[eV]"
    ax.set_ylabel(f"Target Value E$_{{\\mathrm{{form}}}}^{{{atomic_config.get(output_dim, output_dim)}}}$ {units_label}")

    if metrics_text:
        ax.text(0.02, 0.05, metrics_text, transform=ax.transAxes,
                verticalalignment='bottom', horizontalalignment='left',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    if show_grid:
        ax.grid(True, alpha=0.15)
    if show_legend:
        ax.legend(loc='upper left')


def _plot_lambda_sweep(sweep_csv: Path, out_path: Path, use_scaled: bool = False) -> None:
    if not sweep_csv.exists():
        logger.info("No lambda_sweep.csv found at %s", sweep_csv)
        return
    df = pd.read_csv(sweep_csv)
    # Expect columns: alpha, val_mae_mean, val_mae_std
    if not {"alpha", "val_mae_mean", "val_mae_std"}.issubset(df.columns):
        logger.warning("lambda_sweep.csv missing expected columns; skipping plot")
        return
    _setup_plotting_style()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogx(df["alpha"], df["val_mae_mean"], color="#1f77b4", linewidth=2)
    ax.fill_between(df["alpha"], df["val_mae_mean"] - df["val_mae_std"], df["val_mae_mean"] + df["val_mae_std"],
                    color="#1f77b4", alpha=0.2, label="mean ± std")
    ax.set_xlabel("lambda (alpha)")
    units_label = "[scaled]" if use_scaled else "[eV]"
    ax.set_ylabel(f"Validation MAE {units_label}")
    ax.set_title("Ridge lambda sweep")
    ax.legend(loc="best")
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches='tight', dpi=300)
    out_jpg = out_path.with_suffix('.jpg')
    fig.savefig(out_jpg, bbox_inches='tight', dpi=300)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot ridge train/holdout with CP bands and lambda sweep")
    ap.add_argument("--ridge_dir", type=Path, required=True, help="Directory produced by finetune_ridge.py")
    ap.add_argument("--output_dir", type=Path, default=None, help="Directory to save plots (default: ridge_dir)")
    ap.add_argument("--no_grid", action="store_true")
    ap.add_argument("--no_metrics", action="store_true")
    ap.add_argument("--use_scaled", action="store_true", help="Plot scaled values instead of original units")
    args = ap.parse_args()

    setup_logger("INFO")

    ridge_dir = Path(args.ridge_dir)
    out_dir = Path(args.output_dir) if args.output_dir else ridge_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df, hold_df, summary = _load_ridge_artifacts(ridge_dir)
    series_df = _build_series_df(train_df, hold_df, use_scaled=args.use_scaled)

    # Save combined series for reuse/record
    series_path = out_dir / "train_holdout_series.csv"
    series_df.to_csv(series_path, index=False)
    logger.info("Wrote %s", series_path)

    _setup_plotting_style()

    # Alpha and coverage
    alpha = float(summary.get("cp_alpha")) if "cp_alpha" in summary else None
    coverage_key = "per_output_coverage_scaled" if args.use_scaled else "per_output_coverage_orig"
    coverages = summary.get(coverage_key, summary.get("per_output_coverage_scaled", []))

    # Plot per output dim
    for output_dim in sorted(series_df["output_dim"].unique()):
        df_dim = series_df[series_df["output_dim"] == output_dim]
        fig, ax = plt.subplots(figsize=(10, 6))
        achieved_cov = None
        if isinstance(coverages, list) and output_dim < len(coverages):
            try:
                achieved_cov = float(coverages[output_dim])
            except Exception:
                achieved_cov = None
        _plot_single_output(
            df=df_dim,
            output_dim=int(output_dim),
            ax=ax,
            alpha=alpha,
            achieved_coverage=achieved_cov,
            show_grid=not args.no_grid,
            show_metrics=not args.no_metrics,
            show_legend=True,
            show_xlabel=True,
            use_scaled=args.use_scaled,
        )
        plt.tight_layout()
        out_path = out_dir / f"ridge_train_holdout_cp_{int(output_dim)}.png"
        plt.savefig(out_path, bbox_inches='tight', dpi=300)
        out_jpg = out_path.with_suffix('.jpg')
        plt.savefig(out_jpg, bbox_inches='tight', dpi=300)
        plt.close()
        logger.info("Saved %s and %s", out_path, out_jpg)

    # Lambda sweep plot
    _plot_lambda_sweep(ridge_dir / "lambda_sweep.csv", out_dir / "lambda_sweep.png", use_scaled=args.use_scaled)


if __name__ == "__main__":
    main()


