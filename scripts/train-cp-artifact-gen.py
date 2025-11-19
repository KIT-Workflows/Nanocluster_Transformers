from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from engine.data.datasets_creation import create_datasets
from engine.modeling.ft_transformer import FeatureTokenizerTransformer

def export_train_holdout_series(
    run_dir: str,
    output_dim: int = 0,
    seed: int = 42,
    val_frac: float = 0.1,
    out_csv: Optional[str] = None,
) -> Path:
    run_path = Path(run_dir)
    cp_dir = run_path / "conformal_results"
    model_dir = run_path / "finetuned_model"

    intervals = pd.read_csv(cp_dir / "conformal_intervals.csv").sort_values(
        ["output_dim", "sample_index"]
    ).reset_index(drop=True)

    # Filter to one output and build x for holdout (appended after train)
    pipeline_data = create_datasets(use_enriched_cache=True)
    ft_pool = pipeline_data.finetuning
    num_pool = ft_pool.X.shape[0]

    rng = np.random.RandomState(seed)
    perm = rng.permutation(num_pool)
    n_val = int(round(num_pool * val_frac))
    train_idx = perm[n_val:]
    n_train = len(train_idx)

    test_j = intervals[intervals["output_dim"] == output_dim].copy()
    test_j["x"] = np.arange(len(test_j), dtype=int) + n_train
    test_j["segment"] = "holdout"

    # Recompute training true/pred with the saved fine-tuned model
    model = FeatureTokenizerTransformer.load_from_saved(str(model_dir))
    X_train = ft_pool.X.get_subset(train_idx).to_model_input()
    y_train_true = ft_pool.y.iloc[train_idx].to_numpy()
    y_train_pred = model.predict(X_train, verbose=0)
    if y_train_pred.ndim == 1:
        y_train_pred = y_train_pred[:, None]
        y_train_true = y_train_true[:, None]

    # Inverse-transform back to original target units if available
    scaler = pipeline_data.target_scaler
    try:
        y_train_true = scaler.inverse_transform(y_train_true.copy())
        y_train_pred = scaler.inverse_transform(y_train_pred.copy())
    except Exception:
        pass

    train_df = pd.DataFrame({
        "x": np.arange(n_train, dtype=int),
        "output_dim": output_dim,
        "y_true": y_train_true[:, output_dim].astype(float),
        "y_pred": y_train_pred[:, output_dim].astype(float),
        "lower": np.nan,
        "upper": np.nan,
        "segment": "train",
    })

    holdout_df = test_j[["x", "output_dim", "y_true", "y_pred", "lower", "upper"]].copy()
    holdout_df["segment"] = "holdout"

    out_df = pd.concat([train_df, holdout_df], ignore_index=True)

    out_path = Path(out_csv) if out_csv else (cp_dir / f"train_holdout_series_output_{output_dim}.csv")
    out_df.to_csv(out_path, index=False)
    return out_path

# Example:
# export_train_holdout_series("/Users/mosoleymani/VS-MC/genius-aws/tabtransformer/artifacts/runs/<TIMESTAMP>", output_dim=0)