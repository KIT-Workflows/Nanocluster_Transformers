"""Train + Holdout CP Band Visualization.

This script creates enhanced visualizations of train/holdout predictions with
conformal prediction bands, supporting multiple outputs and various styling options.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger(__name__)


def setup_plotting_style() -> None:
    """Configure matplotlib style for consistent, publication-quality plots with LaTeX."""
    # Set global Matplotlib parameters for LaTeX style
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
        "ytick.direction": "in"
    })

def load_data(
    series_csv: Path,
    summary_json: Optional[Path] = None,
) -> Tuple[pd.DataFrame, Optional[dict]]:
    """Load and validate the train/holdout series data and optional summary."""
    if not series_csv.exists():
        raise FileNotFoundError(f"Series CSV not found: {series_csv}")
    
    df = pd.read_csv(series_csv)
    required_cols = ['x', 'output_dim', 'y_true', 'y_pred', 'segment']
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    
    summary = None
    if summary_json and summary_json.exists():
        with open(summary_json) as f:
            summary = json.load(f)
    
    return df, summary

def plot_train_holdout_cp(
    df: pd.DataFrame,
    output_dim: int,
    *,
    ax: plt.Axes,  # Add ax parameter
    alpha: Optional[float] = None,
    achieved_coverage: Optional[float] = None,
    output_path: Optional[Path] = None,
    show_grid: bool = True,
    show_metrics: bool = True,
    show_legend: bool = True,
    show_xlabel: bool = True,
) -> None:
    """Create enhanced train + holdout visualization with CP bands.
    
    Parameters
    ----------
    df : DataFrame
        Data frame with x, y_true, y_pred, lower, upper, and segment columns
    output_dim : int
        Output dimension being plotted
    ax : plt.Axes
        Matplotlib axes to plot on
    alpha : float, optional
        Target miscoverage rate (e.g., 0.1 for 90% coverage)
    achieved_coverage : float, optional
        Actual achieved coverage rate on holdout set
    output_path : Path, optional
        If provided, save figure to this path
    show_grid : bool
        Whether to show grid lines
    show_metrics : bool
        Whether to show error metrics in textbox
    show_legend : bool
        Whether to show legend
    show_xlabel : bool
        Whether to show x-axis label and ticks
    """
    # Split into train and holdout segments
    train_df = df[df['segment'] == 'train'].copy()
    holdout_df = df[df['segment'] == 'holdout'].copy()
    
    # Compute metrics if requested
    metrics_text = ""
    if show_metrics:
        # Basic metrics
        train_mae = np.mean(np.abs(train_df['y_true'] - train_df['y_pred']))
        holdout_mae = np.mean(np.abs(holdout_df['y_true'] - holdout_df['y_pred'])) if len(holdout_df) > 0 else np.nan
        
        # Interval metrics (if available)
        coverage_text = ""
        mean_width_text = ""
        if 'lower' in holdout_df.columns and 'upper' in holdout_df.columns and len(holdout_df) > 0:
            width = holdout_df['upper'] - holdout_df['lower']
            mean_width = np.mean(width)
            mean_width_text = f"Mean Width: {mean_width:.2f}, "
            if achieved_coverage is not None:
                coverage_text = f"Coverage: {achieved_coverage:.1%}, "
            
        metrics_text = (
            f"Train MAE: {train_mae:.2f}, "
            f"Holdout MAE: {holdout_mae:.2f} [eV]"
            #f"{coverage_text}{mean_width_text}"
        )
    
    # Create figure
    # fig, ax = plt.subplots(figsize=(12, 6)) # This line is removed
    
    # Define style parameters
    style_params= {
        'train_true': {'color': '#2E8B57', 'alpha': 0.8, 'linewidth': 1.5, 'label': 'True'},
        'train_pred': {'color': '#4169E1', 'alpha': 0.9, 'linewidth': 2, 'label': 'Train (pred)'},
        'holdout_true': {'color': '#2E8B57', 'alpha': 0.8, 'linewidth': 1.5, 'label': ''},
        'holdout_pred': {'color': '#FF6347', 'alpha': 0.9, 'linewidth': 2, 'label': 'Holdout (pred)'},
        'cp_band': {'color': '#8172b3', 'alpha': 0.25, 'label': 'CP band'}
    }
#    style_params2 = {
#        'train_true': {'color': '#1a1a1a', 'alpha': 0.8, 'linewidth': 1.5, 'label': 'Train (true)'},
#        'train_pred': {'color': '#0066cc', 'alpha': 0.9, 'linewidth': 2, 'label': 'Train (pred)'},
#        'holdout_true': {'color': '#cc0000', 'linestyle': '--', 'linewidth': 2, 'label': 'Holdout (true)'},
#        'holdout_pred': {'color': '#ff6600', 'alpha': 0.9, 'linewidth': 2, 'label': 'Holdout (pred)'},
#        'cp_band': {'color': '#ff6600', 'alpha': 0.25, 'label': 'CP band'}
#    }
#
#    style_params3 = {
#        'train_true': {'color': '#4a5d7a', 'alpha': 0.7, 'linewidth': 1.5, 'label': 'Train (true)'},
#        'train_pred': {'color': '#2d4a5c', 'alpha': 0.9, 'linewidth': 2, 'label': 'Train (pred)'},
#        'holdout_true': {'color': '#8b4513', 'linestyle': '--', 'linewidth': 2, 'label': 'Holdout (true)'},
#        'holdout_pred': {'color': '#b8860b', 'alpha': 0.9, 'linewidth': 2, 'label': 'Holdout (pred)'},
#        'cp_band': {'color': '#b8860b', 'alpha': 0.25, 'label': 'CP band'}
#    }
#    style_params4 = {
#        'train_true': {'color': '#4c72b0', 'alpha': 0.7, 'linewidth': 1.5, 'marker': 'o', 'markersize': 3, 'label': 'Train (true)'},
#        'train_pred': {'color': '#55a868', 'alpha': 0.9, 'linewidth': 2, 'marker': 's', 'markersize': 3, 'label': 'Train (pred)'},
#        'holdout_true': {'color': '#c44e52', 'linestyle': '--', 'linewidth': 2, 'marker': '^', 'markersize': 4, 'label': 'Holdout (true)'},
#        'holdout_pred': {'color': '#8172b3', 'alpha': 0.9, 'linewidth': 2, 'marker': 'D', 'markersize': 4, 'label': 'Holdout (pred)'},
#        'cp_band': {'color': '#8172b3', 'alpha': 0.25, 'label': 'CP band'}
#    }
#
#    style_params5 = {
#        'train_true': {'color': '#333333', 'alpha': 0.8, 'linewidth': 2, 'linestyle': '-', 'label': 'Train (true)'},
#        'train_pred': {'color': '#333333', 'alpha': 0.9, 'linewidth': 3, 'linestyle': '-', 'label': 'Train (pred)'},
#        'holdout_true': {'color': '#666666', 'linestyle': '--', 'linewidth': 2.5, 'label': 'Holdout (true)'},
#        'holdout_pred': {'color': '#666666', 'alpha': 0.9, 'linewidth': 3, 'linestyle': '-.', 'label': 'Holdout (pred)'},
#        'cp_band': {'color': '#999999', 'alpha': 0.3, 'label': 'CP band'}
#    }
#
#    style_params6 = {
#        'train_true': {'color': '#2980b9', 'alpha': 0.7, 'linewidth': 1.5, 'label': 'True'},
#        'train_pred': {'color': '#3498db', 'alpha': 0.9, 'linewidth': 2, 'label': 'Train (pred)'},
#        'holdout_true': {'color': '#e74c3c', 'linestyle': '--', 'linewidth': 2, 'label': 'True'},
#        'holdout_pred': {'color': '#c0392b', 'alpha': 0.9, 'linewidth': 2, 'label': 'Holdout (pred)'},
#        'cp_band': {'color': '#c0392b', 'alpha': 0.25, 'label': 'CP band'}
#    }
#    
#    style_index = 0 # keep: 1, 3
#    style_params = [style_params1, style_params2, style_params3, style_params4, style_params5, style_params6][style_index]

    # Plot training data
    ax.plot(train_df['x'], train_df['y_true'], **style_params['train_true'])
    ax.plot(train_df['x'], train_df['y_pred'], **style_params['train_pred'])
    
    # Plot holdout with CP band
    if len(holdout_df) > 0:
        ax.plot(holdout_df['x'], holdout_df['y_true'], **style_params['holdout_true'])
        ax.plot(holdout_df['x'], holdout_df['y_pred'], **style_params['holdout_pred'])
        
        if 'lower' in holdout_df.columns and 'upper' in holdout_df.columns:
            ax.fill_between(
                holdout_df['x'],
                holdout_df['lower'],
                holdout_df['upper'],
                **style_params['cp_band']
            )
    
    # Add vertical separator between train/holdout
    if len(train_df) > 0 and len(holdout_df) > 0:
        sep_x = (train_df['x'].max() + holdout_df['x'].min()) / 2
        ax.axvline(sep_x, color='gray', linestyle='--', linewidth=1, alpha=0.5)
    
    # Customize appearance
    if show_xlabel:
        ax.set_xlabel('Row Index')
    else:
        ax.set_xlabel('')
        ax.tick_params(axis='x', which='both', labelbottom=False)
    
    
    
    # Format y-axis to show 1 decimal place
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:.1f}'))
    
    # Set title without metrics
    atomic_config = {
    0: 'in',
    1: 'out'
    }
    title_text = f'E$_{{\\mathrm{{form}}}}^{{{atomic_config[output_dim]}}}$' #f'Train + Holdout with CP Band — Output {output_dim}'
    ax.set_ylabel(f'Target Value {title_text} [eV]')
    #if alpha is not None:
    #    title_text += f' ($\\alpha$={alpha:.2f})'
    
    # Add title as text box at center top
    #ax.text(0.5, 0.95, title_text, transform=ax.transAxes,
    #        horizontalalignment='center', verticalalignment='top')
    
    # Add metrics as textbox if available
    if metrics_text:
        ax.text(0.02, 0.05, metrics_text, transform=ax.transAxes, 
                verticalalignment='bottom', horizontalalignment='left',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    #ax.grid(show_grid, alpha=0.3)
    
    # Show legend only if requested
    if show_legend:
        ax.legend(loc='upper left')
    
    # Remove tight_layout and save/show fig as it will be handled by main
    # plt.tight_layout()
    
    # if output_path:
    #     plt.savefig(output_path, bbox_inches='tight', dpi=150)
    #     logger.info(f"Saved plot to {output_path}")
    # else:
    #     plt.show()
    
    # plt.close()

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create enhanced train + holdout CP visualization",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "series_csv",
        type=str,
        help="Path to train_holdout_series CSV file"
    )
    parser.add_argument(
        "--summary-json",
        type=str,
        default=None,
        help="Optional path to conformal_summary.json for coverage info"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save plots (default: same as input)"
    )
    parser.add_argument(
        "--no-grid",
        action="store_true",
        help="Disable grid lines in plots"
    )
    parser.add_argument(
        "--no-metrics",
        action="store_true",
        help="Disable metrics in plot titles"
    )
    
    args = parser.parse_args()
    
    # Setup paths
    series_path = Path(args.series_csv)
    summary_path = Path(args.summary_json) if args.summary_json else None
    output_dir = Path(args.output_dir) if args.output_dir else series_path.parent
    
    # Ensure output directory exists
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    
    # Load data
    df, summary = load_data(series_path, summary_path)
    
    # Setup plotting style
    setup_plotting_style()
    
    # Get alpha and coverage from summary if available
    alpha = summary.get('alpha') if summary else None
    coverages = summary.get('per_output_coverage', []) if summary else []
    
    # Plot each output dimension separately
    unique_output_dims = sorted(df['output_dim'].unique())
    for output_dim in unique_output_dims:
        df_dim = df[df['output_dim'] == output_dim]
        
        # Create new figure for each output dimension
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Get achieved coverage for this output if available
        achieved_coverage = coverages[output_dim] if output_dim < len(coverages) else None
        
        plot_train_holdout_cp(
            df=df_dim,
            output_dim=output_dim,
            ax=ax,
            alpha=alpha,
            achieved_coverage=achieved_coverage,
            output_path=None,
            show_grid=not args.no_grid,
            show_metrics=not args.no_metrics,
            show_legend=True,
            show_xlabel=True,
        )
        
        # Adjust layout and save individual figure
        plt.tight_layout()
        output_path = output_dir / f"train_holdout_cp_{output_dim}.png"
        plt.savefig(output_path, bbox_inches='tight', dpi=300)
        # jpg
        output_path_jpg = output_path.with_suffix(".jpg")
        plt.savefig(output_path_jpg, bbox_inches='tight', dpi=300)
        logger.info(f"Saved plot for output {output_dim} to {output_path}")
        plt.close()

if __name__ == "__main__":
    main()
