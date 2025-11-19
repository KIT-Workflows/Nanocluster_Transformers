#!/usr/bin/env python3

import json
from math import exp
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set global Matplotlib parameters for LaTeX style (standardized)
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
    "legend.fontsize": 14,
    "figure.titlesize": 19,
    "figure.autolayout": True,
    "xtick.direction": "in",
    "ytick.direction": "in"
})

default_cardinalities = {
  "cat_cardinalities": {
    "ElectronConfiguration_1": 29,
    "ElectronConfiguration_2": 31,
    "GroupBlock_1": 2,
    "GroupBlock_2": 3,
    "OxidationStates_1": 18,
    "OxidationStates_2": 18,
    "StandardState_1": 3,
    "StandardState_2": 3,
    "atomic_number_1": 29,
    "atomic_number_2": 31
  }
}

def load_cardinalities(log_path: str | Path) -> dict:
    """Load categorical cardinalities from pipeline log."""
    with open(log_path) as f:
        content = f.read()
        # Find the JSON block containing cat_cardinalities
        start_marker = '"cat_cardinalities": {'
        start = content.find(start_marker)
        if start == -1:
            return {}
        start = start + len(start_marker) - 1  # Include the opening {
        depth = 0
        for i, c in enumerate(content[start:]):
            if c == '{':
                depth += 1
            elif c == '}':
                depth -= 1
                if depth == 0:
                    end = start + i + 1
                    try:
                        return json.loads(content[start:end])
                    except json.JSONDecodeError:
                        return {}
    return {}

def plot_token_stats(stats_csv: str | Path, log_path: str | Path, out_dir: str | Path):
    """Generate publication plots from token statistics."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    df = pd.read_csv(stats_csv)
    if log_path:
        cardinalities = load_cardinalities(log_path)
    else:
        cardinalities = default_cardinalities
    
    # Add cardinality for categorical tokens
    df['cardinality'] = 1  # default for continuous
    for idx, row in df.iterrows():
        if row['token_type'] == 'categorical':
            name = row['token_name'].split('::', 1)[1]
            df.loc[idx, 'cardinality'] = cardinalities.get(name, 1)
    
    # Filter for categorical tokens and prepare for plotting
    cat_df = df[df['token_type'] == 'categorical'].copy()
    cat_df['token_short'] = cat_df['token_name'].apply(lambda x: x.split('::', 1)[1])

    # Create a new, more insightful plot for categorical tokens
    fig, ax = plt.subplots(figsize=(10, 7))
    
    # Normalize MLP importance for sizing
    size_values = cat_df['tokenizer_vocab'].values #cat_df['mlp_first_dense_fro_slice'].values
    size_min, size_max = size_values.min(), size_values.max()
    normalized_sizes = 100 + 600 * (size_values - size_min) / (size_max - size_min)

    # First layer: face colours = row-norm CV
    sc_face = ax.scatter(
        cat_df['tokenizer_eff_rank_norm'],
        cat_df['tokenizer_spectral_norm_norm'],
        s=normalized_sizes,
        c=cat_df['tokenizer_row_norm_cv'], #tokenizer_row_norm_cv
        cmap='viridis',
        alpha=0.7,
        edgecolors='black',
        linewidths=0.4
    )
    cbar1 = plt.colorbar(sc_face, ax=ax, label='Row Norm CV', shrink=0.7, pad=0.02)
    cbar1.ax.tick_params(labelsize=15, length=0)

    from adjustText import adjust_text
    texts = []
    for i, row in cat_df.iterrows():
        label = f"{row['token_short']}\nMLP0-Fro={row['mlp_first_dense_fro_slice']:.2f}"# $|$ CV={row['tokenizer_row_norm_cv']:.2f}"
        texts.append(ax.text(row['tokenizer_eff_rank_norm'], 
                row['tokenizer_spectral_norm_norm'], 
                label, fontsize=15, alpha=0.9))

    adjust_text(texts,
                arrowprops=dict(arrowstyle='-', color='gray', lw=0.5),
                expand=(2, 2),
                only_move={'texts':'xy'},
                ax=ax)


    # Axes cosmetics
    ax.set_xlabel(r'Normalized Effective Rank')
    ax.set_ylabel(r'Normalized Spectral Norm')
    ax.set_xlim(0.6, 1)
    ax.set_ylim(0, 1)
    # Adjust tick positions to avoid overlap
    ax.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    # Add padding to tick labels
    ax.tick_params(axis='x', pad=8)
    ax.tick_params(axis='y', pad=8)
    plt.tight_layout(pad=1.5)
    plt.savefig(out_dir / 'categorical_embedding_analysis.png',
                dpi=300, bbox_inches='tight')
    plt.close()


    # Save summary tables
    summary_cat = cat_df.sort_values('tokenizer_eff_rank_norm', ascending=False)[
        ['token_short', 'cardinality', 'tokenizer_eff_rank_norm', 
         'tokenizer_spectral_norm_norm', 'tokenizer_row_norm_cv']
    ].round(3)
    summary_cat.to_csv(out_dir / 'categorical_summary.csv', index=False)

def plot_token_stats_legend(stats_csv: str | Path, log_path: str | Path, out_dir: str | Path):
    """Generate categorical plot with numeric annotations and in-plot legend mapping.

    - Each point is annotated with a numeric key 1..N at its location
    - The legend inside the axes maps key -> token text (same text as previous labels)
    - Point colors and sizes are identical to `plot_token_stats`
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    df = pd.read_csv(stats_csv)
    if log_path:
        cardinalities = load_cardinalities(log_path)
    else:
        cardinalities = default_cardinalities

    # Add cardinality for categorical tokens
    df['cardinality'] = 1  # default for continuous
    for idx, row in df.iterrows():
        if row['token_type'] == 'categorical':
            name = row['token_name'].split('::', 1)[1]
            df.loc[idx, 'cardinality'] = cardinalities.get(name, 1)

    # Filter for categorical tokens and prepare for plotting
    cat_df = df[df['token_type'] == 'categorical'].copy()
    cat_df['token_short'] = cat_df['token_name'].apply(lambda x: x.split('::', 1)[1])

    
    fig, ax = plt.subplots(figsize=(10, 7))

    # Normalize sizes (same as original)
    size_values = cat_df['tokenizer_vocab'].values
    size_min, size_max = size_values.min(), size_values.max()
    normalized_sizes = 100 + 600 * (size_values - size_min) / (size_max - size_min)

    # Scatter with identical styling/encoding
    sc_face = ax.scatter(
        cat_df['tokenizer_eff_rank_norm'],
        cat_df['tokenizer_spectral_norm_norm'],
        s=normalized_sizes,
        c=cat_df['tokenizer_row_norm_cv'],
        cmap='viridis',
        alpha=0.7,
        edgecolors='black',
        linewidths=0.4
    )
    cbar1 = plt.colorbar(sc_face, ax=ax, label='Row Norm CV', shrink=0.7, pad=0.02)
    cbar1.ax.tick_params(labelsize=15, length=0)

    # Numeric annotations and legend entries
    from matplotlib.lines import Line2D
    import matplotlib.patheffects as pe
    
    # sort cat_df by token_short
    cat_df = cat_df.sort_values('token_short', key=lambda x: x.str.lower())
    print(cat_df['token_short'])
    legend_handles = []
    for key, (_, row) in enumerate(cat_df.iterrows(), start=1):
        x = row['tokenizer_eff_rank_norm']
        y = row['tokenizer_spectral_norm_norm']
        # Draw numeric key at the point location
        ax.text(
            x - 0.015, y + 0.0, str(key),
            ha='center', va='center', fontsize=17, fontweight='bold', color='k',
            #path_effects=[pe.withStroke(linewidth=2.0, foreground='gray')]
        )

        label_text = f"{row['token_short']} $|$ MLP0-Fro={row['mlp_first_dense_fro_slice']:.2f}"
        legend_handles.append(
            Line2D([0], [0], linestyle='None', marker='None', label=f"{key}: {label_text}")
        )

    # Axes cosmetics (same as original)
    ax.set_xlabel(r'Normalized Effective Rank')
    ax.set_ylabel(r'Normalized Spectral Norm')
    ax.set_xlim(0.6, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(axis='x', pad=8)
    ax.tick_params(axis='y', pad=8)

    # In-plot legend placing
    leg = ax.legend(
        handles=legend_handles,
        loc='upper right',
        bbox_to_anchor=(0.98, 0.98),
        borderaxespad=0.0,
        frameon=True,
        framealpha=0.9,
        handlelength=0,
        handletextpad=0.4,
        title='Features'
    )
    leg._loc = 1  # ensure inside axes area with given anchor

    plt.tight_layout(pad=1.5)
    plt.savefig(out_dir / 'categorical_embedding_analysis_legend.png', dpi=300, bbox_inches='tight')
    # jpg 
    plt.savefig(out_dir / 'categorical_embedding_analysis_legend.jpg', dpi=300, bbox_inches='tight')
    plt.close()

def main():
    import argparse
    parser = argparse.ArgumentParser(description='Generate token statistics plots')
    parser.add_argument('--stats_csv', type=str, required=True,
                      help='Path to token_stats.csv')
    parser.add_argument('--log_path', type=str, required=False,
                      help='Path to pipeline log containing cardinalities')
    parser.add_argument('--out_dir', type=str, required=True,
                      help='Output directory for plots')
    parser.add_argument('--plot_type', type=str, default='legend',
                      choices=['default', 'legend'],
                      help='Type of plot to generate: "default" or "legend"')
    args = parser.parse_args()
    
    if args.plot_type == 'default':
        plot_token_stats(args.stats_csv, args.log_path, args.out_dir)
    elif args.plot_type == 'legend':
        plot_token_stats_legend(args.stats_csv, args.log_path, args.out_dir)

if __name__ == '__main__':
    main()