#!/usr/bin/env python3
"""scripts/analyze_mlp_representation.py

Extract penultimate MLP activations from a saved FeatureTokenizerTransformer model,
reduce them to 2-D with (optional) PCA followed by UMAP, and write the embedding
along with target energies to a CSV for further analysis or plotting.

Usage
-----
python scripts/analyze_mlp_representation.py \
    --model_dir path/to/finetuned_model \
    --data_csv path/to/fine_tuning_data.csv \
    --cat_cols cat1 cat2 cat3 \
    --cont_cols cont1 cont2 cont3 \
    --energy_cols energy1 energy2 \
    --out_csv umap_activations.csv

The script assumes that categorical columns are encoded as integers matching the
vocab indices used during training. Continuous columns are used as-is.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import List, Dict

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.decomposition import PCA
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from umap import UMAP
from matplotlib import ticker
from matplotlib import cm
from matplotlib.colors import ListedColormap

# Set global Matplotlib parameters for LaTeX style
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "font.size": 24,
    "axes.labelsize": 24,
    "axes.linewidth": 1.5,
    "xtick.major.width": 2.5,
    "ytick.major.width": 2.5,
    "xtick.major.size": 5,
    "ytick.major.size": 5,
    "xtick.labelsize": 24,
    "ytick.labelsize": 24,
    "legend.fontsize": 15,
    "figure.titlesize": 24,
    "figure.autolayout": True,
    "figure.figsize": (10, 6),
    "xtick.direction": "in",
    "ytick.direction": "in"
})

from engine.modeling.ft_transformer import FeatureTokenizerTransformer
from engine.config import config as cfg

logger = logging.getLogger(__name__)


def prepare_inputs(df: pd.DataFrame, cat_cols: List[str], cont_cols: List[str]) -> Dict[str, np.ndarray]:
    """Return dict suitable for model call."""
    cat = df[cat_cols].astype(np.int32).to_numpy()
    cont = df[cont_cols].astype(np.float32).to_numpy()
    return {"categorical": cat, "continuous": cont}


def extract_activations(model: FeatureTokenizerTransformer, inputs: Dict[str, np.ndarray]) -> np.ndarray:
    """Return activations of last hidden Dense layer (before output layer) via explicit forward pass.

    Subclassed models do not expose .input; we compute the hidden state directly.
    """
    cat = tf.convert_to_tensor(inputs["categorical"], dtype=tf.int32)
    cont = tf.convert_to_tensor(inputs["continuous"], dtype=tf.float32)
    ds = tf.data.Dataset.from_tensor_slices({"categorical": cat, "continuous": cont}).batch(256)

    collected: List[np.ndarray] = []
    for batch in ds:
        x = model.tokenizer(batch, training=False)
        for tb in model.transformer_blocks:
            x = tb(x, training=False)
        x = model.flatten(x)
        hidden = x
        for lay in model.mlp_layers:
            x = lay(x, training=False)
            if isinstance(lay, tf.keras.layers.Dense):
                hidden = x
        collected.append(hidden.numpy().astype(np.float32))

    return np.concatenate(collected, axis=0)


def build_column_lists_from_config() -> Dict[str, List[str]]:
    """Construct CAT and CONT column lists using the project config."""
    cat_cols = cfg.BASE_CAT_COLS + [f"{prop}_1" for prop in cfg.CAT_PROPS] + [f"{prop}_2" for prop in cfg.CAT_PROPS]
    new_cont: List[str] = []
    for prop in cfg.NUMERIC_PROPS:
        new_cont.extend([f"abs_delta_{prop}", f"avg_{prop}"])
    for prop in cfg.CAT_PROPS:
        new_cont.append(f"same_{prop}")
    for feat in cfg.ELECTRON_CONFIG_FEATURES:
        new_cont.extend([
            f"ElectronConfiguration_1_{feat}",
            f"ElectronConfiguration_2_{feat}",
            f"abs_delta_electron_{feat}",
            f"avg_electron_{feat}",
        ])
    cont_cols = cfg.BASE_CONT_COLS + new_cont
    return {"cat": cat_cols, "cont": cont_cols}


def maybe_inverse_targets(df: pd.DataFrame, energy_cols: List[str], model_dir: Path) -> pd.DataFrame:
    """Return a copy of df with energy columns inverse-transformed to original units if scaler exists.

    Looks for `target_scaler.gz` in `model_dir`. On success, replaces the provided
    energy columns with inverse-transformed values. On failure or missing scaler,
    returns the dataframe unchanged.
    """
    df_out = df.copy()
    try:
        scaler_path = Path(model_dir) / "target_scaler.gz"
        if scaler_path.exists():
            scaler = joblib.load(str(scaler_path))
            y = df_out[energy_cols].to_numpy()
            if y.ndim == 1:
                y = y[:, None]
            y_inv = scaler.inverse_transform(y)
            for j, col in enumerate(energy_cols):
                df_out[col] = y_inv[:, j]
            logger.info("Inverse-transformed target energies using %s", scaler_path)
        else:
            logger.info("No target scaler at %s; leaving energies as-is", scaler_path)
    except Exception as e:
        logger.warning("Could not inverse-transform targets; using energies as-is: %s", e)
    return df_out

def plot_umap_by_energy(z: np.ndarray, df: pd.DataFrame, energy_cols: List[str], out_dir: Path) -> None:
    atomic_config = {
    0: 'in',
    1: 'out'
    }
    # Determine global color limits across all energy columns for consistent colorbar width
    vmin = df[energy_cols].min().min()
    vmax = df[energy_cols].max().max()
    
    for i, col in enumerate(energy_cols):
        fig = plt.figure(figsize=(10, 9), constrained_layout=False)
        gs = fig.add_gridspec(nrows=1, ncols=2, width_ratios=[1.0, 0.06], wspace=0.05)
        ax = fig.add_subplot(gs[0, 0])
        cax = fig.add_subplot(gs[0, 1])
        sc = ax.scatter(z[:, 0], z[:, 1], c=df[col].values, cmap="viridis", s=180, alpha=0.75, vmin=vmin, vmax=vmax)
        ax.set_xlabel(r"UMAP 1")
        ax.set_ylabel(r"UMAP 2")
        # Remove ticks since they don't carry meaningful information
        ax.set_xticks([])
        ax.set_yticks([])
        # Keep the spines for visual boundary
        for spine in ax.spines.values():
            spine.set_linewidth(1.5)

        cbar = fig.colorbar(sc, cax=cax, orientation='vertical', shrink=0.7)
        cbar.set_label(f"E$_{{\\mathrm{{form}}}}^{{{atomic_config[i]}}}$ [eV]", fontweight='bold')
        cbar.ax.tick_params(length=0)
        
        # Force colorbar to show only integer tick labels
        import matplotlib.ticker as ticker
        cbar.ax.yaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        # Save individual plot
        out_path = out_dir / f"umap_by_energy_{col}.png"
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info("Saved %s", out_path)


def plot_umap_by_category(z: np.ndarray, df: pd.DataFrame, cat_col: str, out_dir: Path) -> None:
    if cat_col not in df.columns:
        return
    vals = df[cat_col].values
    fig = plt.figure(figsize=(10, 9), constrained_layout=False)
    gs = fig.add_gridspec(nrows=1, ncols=2, width_ratios=[1.0, 0.06], wspace=0.05)
    ax = fig.add_subplot(gs[0, 0])
    cax = fig.add_subplot(gs[0, 1])

    # Render numeric columns (e.g., atomic_number_*) with continuous colormap; strings as discrete categories
    is_numeric = np.issubdtype(np.asarray(vals).dtype, np.number)
    if is_numeric:
        sc = ax.scatter(z[:, 0], z[:, 1], c=vals, cmap="viridis", s=180, alpha=0.75)
        cbar = fig.colorbar(sc, cax=cax, orientation='vertical', shrink=0.7)
        cbar_label = cat_col.replace("_", r"\_")
        cbar.set_label(cbar_label, fontweight='bold')
        cbar.ax.tick_params(length=0)
    else:
        ser = pd.Series(vals).astype("string").fillna("NA")
        unique_labels = list(pd.unique(ser))
        n_labels = len(unique_labels)
        label_to_idx = {lab: i for i, lab in enumerate(unique_labels)}
        idx_vals = ser.map(label_to_idx).astype(int).to_numpy()

        base_cmap = cm.get_cmap('tab20b', max(n_labels, 1))
        colors = [base_cmap(i) for i in range(max(n_labels, 1))]
        discrete_cmap = ListedColormap(colors)

        sc = ax.scatter(
            z[:, 0], z[:, 1], c=idx_vals, cmap=discrete_cmap, s=180, alpha=0.75,
            vmin=-0.5, vmax=n_labels - 0.5
        )
        cbar = fig.colorbar(sc, cax=cax, orientation='vertical', shrink=0.7)
        cbar.set_ticks(range(n_labels))
        tick_labels = [lab.replace("_", r"\_") for lab in unique_labels]
        if n_labels <= 40:
            cbar.set_ticklabels(tick_labels, fontsize=8)
        else:
            legend_path = out_dir / f"legend_{cat_col}.csv"
            pd.DataFrame({"index": range(n_labels), "label": unique_labels}).to_csv(legend_path, index=False)
            logger.info("Saved category legend for %s to %s", cat_col, legend_path)
        cbar_label = cat_col.replace("_", r"\_")
        cbar.set_label(cbar_label, fontweight='bold')
        cbar.ax.tick_params(length=0)
    ax.set_xlabel(r"UMAP 1")
    ax.set_ylabel(r"UMAP 2")
    # Remove ticks since they don't carry meaningful information
    ax.set_xticks([])
    ax.set_yticks([])
    # Keep the spines for visual boundary
    # Note: spines are the lines forming the border of the plot (top, bottom, left, right edges)
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    # If numeric branch executed, colorbar already set; if categorical branch executed, handled above
    out_path = out_dir / f"umap_by_{cat_col}.png"
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info("Saved %s", out_path)


def plot_umap_energy_paired_stacked(
    z: np.ndarray,
    df: pd.DataFrame,
    energy_cols: List[str],
    out_path: Path,
) -> None:
    """Save a single-row figure with energy_1 and energy_2 side by side,
    each with its own fixed-width colorbar column.
    """
    if len(energy_cols) < 2:
        return

    vmin = df[energy_cols].min().min()
    vmax = df[energy_cols].max().max()

    atomic_config = {0: "in", 1: "out"}

    fig = plt.figure(figsize=(20, 9))
    outer_gs = fig.add_gridspec(nrows=1, ncols=2, wspace=0.25)

    for i, col in enumerate(energy_cols[:2]):
        inner_gs = outer_gs[i].subgridspec(1, 2, width_ratios=[1.0, 0.06], wspace=0.05)
        ax = fig.add_subplot(inner_gs[0])
        cax = fig.add_subplot(inner_gs[1])
        sc = ax.scatter(
            z[:, 0], z[:, 1], c=df[col].values, cmap="viridis", s=180, alpha=0.75, vmin=vmin, vmax=vmax
        )
        ax.set_xlabel(r"UMAP 1")
        ax.set_ylabel(r"UMAP 2")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linewidth(1.5)

        cbar = fig.colorbar(sc, cax=cax, orientation="vertical", shrink=0.7)
        cfg_label = atomic_config.get(i, str(i))
        cbar.set_label(f"E$_{{\\mathrm{{form}}}}^{{{cfg_label}}}$ [eV]", fontweight="bold")
        cbar.ax.tick_params(length=0)
        cbar.ax.yaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    # jpg
    out_path_jpg = out_path.with_suffix(".jpg")
    fig.savefig(out_path_jpg, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out_path)


def plot_umap_categories_paired_stacked(
    z: np.ndarray,
    df: pd.DataFrame,
    category_base_names: List[str],
    out_dir: Path,
) -> None:
    """Save a stacked figure where each row shows base_1 and base_2 side by side.
    Each panel has its own fixed-width colorbar column.
    """
    pairs: List[tuple[str, str]] = []
    for base in category_base_names:
        col1 = f"{base}_1"
        col2 = f"{base}_2"
        if col1 in df.columns and col2 in df.columns:
            pairs.append((col1, col2))

    if len(pairs) == 0:
        return

    n_rows = len(pairs)
    fig = plt.figure(figsize=(20, 9 * n_rows))
    outer_gs = fig.add_gridspec(nrows=n_rows, ncols=2, hspace=0.09, wspace=0.45)

    for row_idx, (col1, col2) in enumerate(pairs):
        for col_idx, cat_col in enumerate([col1, col2]):
            vals = df[cat_col].values
            inner_gs = outer_gs[row_idx, col_idx].subgridspec(1, 2, width_ratios=[1.0, 0.06], wspace=0.05)
            ax = fig.add_subplot(inner_gs[0])
            cax = fig.add_subplot(inner_gs[1])

            is_numeric = np.issubdtype(np.asarray(vals).dtype, np.number)
            if is_numeric:
                sc = ax.scatter(z[:, 0], z[:, 1], c=vals, cmap="viridis", s=180, alpha=0.75)
                cbar = fig.colorbar(sc, cax=cax, orientation="vertical", shrink=0.7)
                cbar_label = cat_col.replace("_", r"\_")
                cbar.set_label(cbar_label, fontweight="bold")
                cbar.ax.tick_params(length=0)
            else:
                ser = pd.Series(vals).astype("string").fillna("NA")
                unique_labels = list(pd.unique(ser))
                n_labels = len(unique_labels)
                label_to_idx = {lab: j for j, lab in enumerate(unique_labels)}
                idx_vals = ser.map(label_to_idx).astype(int).to_numpy()

                base_cmap = cm.get_cmap("tab20b", max(n_labels, 1))
                colors = [base_cmap(j) for j in range(max(n_labels, 1))]
                discrete_cmap = ListedColormap(colors)

                sc = ax.scatter(
                    z[:, 0], z[:, 1], c=idx_vals, cmap=discrete_cmap, s=180, alpha=0.75,
                    vmin=-0.5, vmax=n_labels - 0.5
                )
                cbar = fig.colorbar(sc, cax=cax, orientation="vertical", shrink=0.7)
                cbar.set_ticks(range(n_labels))
                tick_labels = [lab.replace("_", r"\_") for lab in unique_labels]
                if n_labels <= 40:
                    cbar.set_ticklabels(tick_labels, fontsize=21)
                else:
                    legend_path = out_dir / f"legend_{cat_col}.csv"
                    pd.DataFrame({"index": range(n_labels), "label": unique_labels}).to_csv(legend_path, index=False)
                    logger.info("Saved category legend for %s to %s", cat_col, legend_path)
                cbar_label = cat_col.replace("_", r"\_")
                cbar.set_label(cbar_label, fontweight="bold", fontsize=21)
                cbar.ax.tick_params(length=0)

            ax.set_xlabel(r"UMAP 1")
            ax.set_ylabel(r"UMAP 2")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(1.5)

    out_path = out_dir / "umap_categories_paired_stacked.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    # jpg
    out_path_jpg = out_dir / "umap_categories_paired_stacked.jpg"
    fig.savefig(out_path_jpg, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out_path)

def encode_categoricals_like_pipeline(df: pd.DataFrame, cat_cols: List[str]) -> pd.DataFrame:
    """Encode categorical columns to integer codes using union categories from enriched datasets.

    Mirrors the approach in engine/data/datasets_creation.py to maintain consistency.
    """
    try:
        one = pd.read_csv(cfg.ONEMETAL_ENRICHED_FILE)
        bi = pd.read_csv(cfg.BIMETAL_ENRICHED_FILE)
    except Exception as e:
        logger.warning("Could not load enriched caches; encoding categories from provided CSV only: %s", e)
        one = pd.DataFrame(columns=cat_cols)
        bi = df

    df_enc = df.copy()
    for col in cat_cols:
        if col not in df_enc.columns:
            raise ValueError(f"Missing categorical column: {col}")
        combined = pd.concat([one.get(col, pd.Series(dtype=object)), bi.get(col, pd.Series(dtype=object))], ignore_index=True)
        combined_cat = combined.astype("category")
        categories = combined_cat.cat.categories
        cat_type = pd.CategoricalDtype(categories=categories, ordered=True)
        df_enc[col] = df_enc[col].astype(cat_type).cat.codes
    return df_enc


def main() -> None:
    parser = argparse.ArgumentParser(description="UMAP embedding of MLP activations")
    parser.add_argument("--model_dir", type=Path, required=True)
    parser.add_argument("--data_csv", type=Path, required=True)
    parser.add_argument("--cat_cols", nargs="+", required=False, help="Categorical feature columns (int-encoded)")
    parser.add_argument("--cont_cols", nargs="+", required=False, help="Continuous feature columns")
    parser.add_argument("--energy_cols", nargs=2, required=False, help="Two target energy column names")
    parser.add_argument("--out_dir", type=Path, default=Path("analysis_output"))
    parser.add_argument("--out_csv", type=Path, default=Path("analysis_output/umap_activations.csv"))
    parser.add_argument("--use_pca", action="store_true", help="Apply PCA to 50 dims before UMAP")
    parser.add_argument("--random_seed", type=int, default=0)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    logger.info("Loading model from %s", args.model_dir)
    model = FeatureTokenizerTransformer.load_from_saved(str(args.model_dir))

    logger.info("Reading data from %s", args.data_csv)
    df = pd.read_csv(args.data_csv)

    if args.cat_cols is None or args.cont_cols is None:
        lists = build_column_lists_from_config()
        cat_cols = lists["cat"]
        cont_cols = lists["cont"]
        logger.info("Using %d categorical and %d continuous columns from config", len(cat_cols), len(cont_cols))
    else:
        cat_cols = list(args.cat_cols)
        cont_cols = list(args.cont_cols)
        logger.info("Using %d categorical and %d continuous columns from CLI", len(cat_cols), len(cont_cols))

    energy_cols = list(args.energy_cols) if args.energy_cols is not None else list(cfg.TARGET_COLS)
    logger.info("Energy columns: %s", ", ".join(energy_cols))

    missing_cols = [c for c in (cat_cols + cont_cols + energy_cols) if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in data CSV: {missing_cols[:5]}... (total {len(missing_cols)})")

    # Ensure categoricals are integer-encoded as during training
    df_encoded = encode_categoricals_like_pipeline(df, cat_cols)

    inputs = prepare_inputs(df_encoded, cat_cols, cont_cols)

    logger.info("Extracting activations …")
    X = extract_activations(model, inputs)
    logger.info("Got activations shape %s", X.shape)

    if args.use_pca and X.shape[1] > 50:
        logger.info("Running PCA → 50 dims before UMAP")
        X = PCA(n_components=50, random_state=args.random_seed).fit_transform(X)

    logger.info("Running UMAP")
    umap = UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=args.random_seed)
    Z = umap.fit_transform(X)

    # Ensure energies used for plotting/output are in original units when possible
    df_energy_orig = maybe_inverse_targets(df, energy_cols, args.model_dir)

    out_df = pd.DataFrame({
        "umap_x": Z[:, 0],
        "umap_y": Z[:, 1],
        energy_cols[0]: df_energy_orig[energy_cols[0]].values,
        energy_cols[1]: df_energy_orig[energy_cols[1]].values,
    })
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out_csv, index=False)
    logger.info("Wrote %s", args.out_csv)

    # Plots (individual figures, fixed colorbar column width for consistent axes widths)
    plot_umap_by_energy(Z, df_energy_orig, energy_cols, args.out_dir)
    # Paired stacked energy (energy_1 | energy_2)
    plot_umap_energy_paired_stacked(Z, df_energy_orig, energy_cols, args.out_dir / "umap_by_energy_paired.png")

    # Selected categorical overlays (codes) if present
    cat_overlay = [
        "GroupBlock_1", "GroupBlock_2",
        "StandardState_1", "StandardState_2",
        "OxidationStates_1", "OxidationStates_2",
        "ElectronConfiguration_1", "ElectronConfiguration_2",
        "atomic_number_1", "atomic_number_2",
    ]
    for col in cat_overlay:
        # Use original dataframe values (not encoded codes) for color overlays
        if col in df.columns:
            plot_umap_by_category(Z, df, col, args.out_dir)

   # Paired stacked categories: each row shows _1 and _2
    base_names = [
        "atomic_number", "ElectronConfiguration", "OxidationStates"
    ]
    plot_umap_categories_paired_stacked(Z, df, base_names, args.out_dir)


if __name__ == "__main__":
    main()
