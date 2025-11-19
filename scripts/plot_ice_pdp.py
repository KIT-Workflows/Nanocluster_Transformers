# scripts/plot_ice_pdp.py
from __future__ import annotations
import argparse, logging
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from engine.data.datasets_creation import create_datasets
from engine.modeling.ft_transformer import FeatureTokenizerTransformer

logger = logging.getLogger(__name__)

def _select_top_features(diag_csv: Optional[str], top_n: int) -> List[str]:
    if not diag_csv:
        raise ValueError("Provide --diag_csv or --features")
    df = pd.read_csv(diag_csv)
    if "feature" not in df.columns or "mean_abs_shap" not in df.columns:
        raise ValueError("diag_csv must have columns 'feature' and 'mean_abs_shap'")
    return df.sort_values("mean_abs_shap", ascending=False)["feature"].head(top_n).tolist()

def _predict_fn(model: FeatureTokenizerTransformer, X_df: pd.DataFrame, output_idx: int) -> np.ndarray:
    # X_df is in training order of columns (categorical first, then continuous)
    # Convert to model input
    from engine.data.data_types import TabularData
    tab = TabularData(
        data=X_df,
        cat_cols=list(X_df.columns[:len(model.hyperparameters["cat_cardinalities"])]),
        cont_cols=list(X_df.columns[len(model.hyperparameters["cat_cardinalities"]):]),
    )
    X_in = tab.to_model_input()
    y = model.predict(X_in, verbose=0)
    y = np.asarray(y)
    if y.ndim == 1:
        return y
    return y[:, output_idx]

def plot_ice_pdp(
    model_dir: str,
    dataset: str,
    features: List[str],
    output_idx: int,
    out_dir: str,
    grid_resolution: int = 30,
    ice_only: bool = False,
) -> Path:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    model = FeatureTokenizerTransformer.load_from_saved(model_dir)
    data = create_datasets(use_enriched_cache=True)
    split = {"finetune": data.finetuning, "holdout": data.holdout}[dataset]
    X_df = split.X.data.copy()

    def f(X: np.ndarray) -> np.ndarray:
        df = pd.DataFrame(X, columns=X_df.columns)
        return _predict_fn(model, df, output_idx)

    # One figure per feature to keep layout readable
    for feat in features:
        if feat not in X_df.columns:
            logger.warning("Feature %s not in columns; skipping.", feat)
            continue
        x = X_df[feat].to_numpy()
        is_categorical = np.issubdtype(x.dtype, np.integer) and (
            feat in list(X_df.columns[:len(model.hyperparameters["cat_cardinalities"])])
        )

        # Build evaluation grid
        if is_categorical:
            # Use up to 12 most frequent categories to keep plots readable
            counts = pd.Series(x).value_counts().sort_values(ascending=False)
            grid_vals = counts.index.to_numpy()[: min(12, len(counts))]
            grid = grid_vals.astype(float)
        else:
            vmin, vmax = np.percentile(x, [1, 99])
            if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
                logger.warning("Feature %s has degenerate range; skipping.", feat)
                continue
            grid = np.linspace(vmin, vmax, grid_resolution)

        # Subsample rows for ICE
        idx = np.linspace(0, len(X_df) - 1, min(200, len(X_df))).astype(int)
        base = X_df.iloc[idx].copy()

        ice_list: List[np.ndarray] = []
        for g in grid:
            tmp = base.copy()
            tmp[feat] = g
            ice_list.append(f(tmp.to_numpy()))
        ice = np.stack(ice_list, axis=0)  # [G, n_samples]
        pdp = ice.mean(axis=1)

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(grid, pdp, color="black", lw=2, label="PDP")
        if not ice_only:
            ax.plot(grid[:, None], ice, color="steelblue", alpha=0.2)
        ax.set_xlabel(feat)
        ax.set_ylabel(f"Prediction (output {output_idx})")
        ax.legend()
        fig.tight_layout()
        fout = out_path / f"ice_pdp_{dataset}_y{output_idx}_{feat}.png"
        fig.savefig(fout, dpi=300, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved %s", fout)

    return out_path

def main():
    ap = argparse.ArgumentParser(description="Plot ICE/PDP for top-N or specified features.")
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--dataset", choices=["finetune", "holdout"], default="finetune")
    ap.add_argument("--output_idx", type=int, default=0)
    ap.add_argument("--diag_csv", type=str, default=None, help="Diagnostics CSV with mean_abs_shap")
    ap.add_argument("--features", type=str, default=None, help="Comma-separated feature names")
    ap.add_argument("--top_n", type=int, default=10)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--grid_resolution", type=int, default=30)
    ap.add_argument("--ice_only", action="store_true")
    ap.add_argument("--log_level", type=str, default="INFO")
    args = ap.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO))

    if args.features:
        feat_list = [s.strip() for s in args.features.split(",") if s.strip()]
    else:
        feat_list = _select_top_features(args.diag_csv, args.top_n)

    plot_ice_pdp(
        model_dir=args.model_dir,
        dataset=args.dataset,
        features=feat_list,
        output_idx=args.output_idx,
        out_dir=args.out_dir,
        grid_resolution=args.grid_resolution,
        ice_only=args.ice_only,
    )

if __name__ == "__main__":
    main()
