import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from engine.data.datasets_creation import create_datasets
from engine.modeling.ft_transformer import FeatureTokenizerTransformer


logger = logging.getLogger(__name__)


def _setup_logging(output_dir: Path) -> None:
    """Configure console and file logging."""
    output_dir.mkdir(parents=True, exist_ok=True)
    log_file = output_dir / f"conformal_vis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, mode="w"),
        ],
    )
    logger.info("Logging to %s", log_file)


def _plot_coverage(coverages: List[float], alpha: float, output_path: Path) -> None:
    """Bar plot of empirical coverage per output dimension."""
    dims = list(range(len(coverages)))
    plt.figure(figsize=(8, 4))
    sns.barplot(x=dims, y=coverages, palette="viridis")
    plt.axhline(1 - alpha, color="red", linestyle="--", label=f"Target 1 - alpha = {1 - alpha:.2f}")
    plt.ylim(0, 1)
    plt.xlabel("Output dimension")
    plt.ylabel("Empirical coverage")
    plt.title("Conformal coverage per output dimension")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    logger.info("Saved coverage bar plot to %s", output_path)


def _plot_interval_widths(df: pd.DataFrame, output_path: Path) -> None:
    """Histogram of interval widths across outputs."""
    df["width"] = df["upper"] - df["lower"]
    plt.figure(figsize=(8, 4))
    sns.histplot(df["width"], bins=30, kde=True)
    plt.xlabel("Interval width")
    plt.title("Distribution of conformal interval widths")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    logger.info("Saved interval width histogram to %s", output_path)


def _plot_pred_vs_true(df: pd.DataFrame, output_path: Path, sample_frac: float = 0.5) -> None:
    """Scatter plot of predicted vs true with colour indicating width."""
    if sample_frac < 1.0:
        df = df.sample(frac=sample_frac, random_state=42)

    plt.figure(figsize=(6, 6))
    scatter = plt.scatter(
        df["y_true"],
        df["y_pred"],
        c=df["upper"] - df["lower"],
        cmap="viridis",
        alpha=0.7,
    )
    plt.plot([df["y_true"].min(), df["y_true"].max()],
             [df["y_true"].min(), df["y_true"].max()],
             color="red", linestyle="--", label="Ideal")
    plt.colorbar(scatter, label="Interval width")
    plt.xlabel("True value")
    plt.ylabel("Predicted value")
    plt.title("Prediction vs True with Conformal Widths")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    logger.info("Saved prediction scatter plot to %s", output_path)


def _plot_train_holdout_with_cp(
    model_dir: Path,
    intervals_df: pd.DataFrame,
    output_dir: Path,
    seed: int = 42,
    val_frac: float = 0.1,
) -> None:
    """Two plots (one per target) with x=row index, y=target value.

    Left segment: training data (true & predicted). Right segment: holdout test (true & predicted)
    with CP band overlayed on the holdout part.
    """
    logger.info("Loading fine-tuned model from %s", model_dir)
    model = FeatureTokenizerTransformer.load_from_saved(str(model_dir))

    logger.info("Creating datasets for predictions…")
    pipeline_data = create_datasets(use_enriched_cache=True)

    # Finetuning pool → recreate train/val split deterministically without sklearn
    ft_pool = pipeline_data.finetuning
    X_pool = ft_pool.X
    y_pool = ft_pool.y
    num_pool = X_pool.shape[0]

    rng = np.random.RandomState(seed)
    perm = rng.permutation(num_pool)
    num_val = int(round(num_pool * val_frac))
    val_idx = perm[:num_val]
    train_idx = perm[num_val:]

    X_train_tab = X_pool.get_subset(train_idx)
    X_train = X_train_tab.to_model_input()
    y_train_true = y_pool.iloc[train_idx].to_numpy()

    y_train_pred = model.predict(X_train, verbose=0)
    if y_train_pred.ndim == 1:
        y_train_pred = y_train_pred[:, None]
        y_train_true = y_train_true[:, None]

    # Convert training predictions/targets to ORIGINAL units for consistency
    target_scaler = pipeline_data.target_scaler
    try:
        y_train_true_orig = target_scaler.inverse_transform(y_train_true.copy())
        y_train_pred_orig = target_scaler.inverse_transform(y_train_pred.copy())
    except Exception:
        # Fallback: if scaler inverse fails, keep scaled values to avoid crash
        y_train_true_orig = y_train_true
        y_train_pred_orig = y_train_pred

    # Holdout test comes from intervals_df; compute an x-offset to append after training
    n_train = len(train_idx)
    test_df = intervals_df.copy()
    test_df = test_df.sort_values(["output_dim", "sample_index"]).reset_index(drop=True)
    test_df["x"] = test_df.groupby("output_dim").cumcount() + n_train

    # Build training frame with x indices
    n_outputs = y_train_pred.shape[1]
    train_records = []
    for j in range(n_outputs):
        for i in range(n_train):
            train_records.append({
                "x": i,
                "output_dim": j,
                "y_true": float(y_train_true_orig[i, j]),
                "y_pred": float(y_train_pred_orig[i, j]),
            })
    train_df = pd.DataFrame(train_records)

    # Plot per-output
    for j in range(n_outputs):
        train_j = train_df[train_df["output_dim"] == j]
        test_j = test_df[test_df["output_dim"] == j]

        plt.figure(figsize=(12, 5))
        # Training true/pred (original units)
        plt.plot(train_j["x"], train_j["y_true"], label="Train true", color="tab:gray", linewidth=1)
        plt.plot(train_j["x"], train_j["y_pred"], label="Train pred", color="tab:blue", alpha=0.9)

        # Holdout true/pred
        plt.plot(test_j["x"], test_j["y_true"], label="Holdout true", color="black", linewidth=1, linestyle=":")
        plt.plot(test_j["x"], test_j["y_pred"], label="Holdout pred", color="tab:orange", alpha=0.9)

        # CP band on holdout
        plt.fill_between(test_j["x"], test_j["lower"], test_j["upper"], color="tab:orange", alpha=0.2, label="CP band (holdout)")

        # Visual separator between train and holdout segments
        plt.axvline(n_train - 0.5, color="gray", linestyle="--", linewidth=1)

        plt.xlabel("Row index (train followed by holdout)")
        plt.ylabel("Target value")
        plt.title(f"Train + Holdout with CP Band — Output {j}")
        plt.legend()
        plt.tight_layout()
        out_path = output_dir / f"train_holdout_cp_output_{j}.png"
        plt.savefig(out_path)
        plt.close()
        logger.info("Saved train+holdout CP plot for output %s to %s", j, out_path)


def run_conformal_analysis(
    *,
    intervals_csv: str | Path,
    summary_json: str | Path,
    output_dir: str | Path,
    model_dir: str | Path,
    seed: int = 42,
    val_frac: float = 0.1,
    sample_frac: float = 0.5,
) -> Path:
    """Run conformal visualization pipeline and return output directory path."""
    output_dir_path = Path(output_dir)
    _setup_logging(output_dir_path)

    intervals = pd.read_csv(intervals_csv)
    with open(summary_json) as f:
        summary = json.load(f)

    alpha = summary.get("alpha", 0.1)
    coverages = summary.get("per_output_coverage", [])

    _plot_coverage(coverages, alpha, output_dir_path / "coverage_bar.png")
    _plot_interval_widths(intervals, output_dir_path / "interval_width_hist.png")
    _plot_pred_vs_true(intervals, output_dir_path / "pred_vs_true.png", sample_frac=sample_frac)
    _plot_train_holdout_with_cp(
        model_dir=Path(model_dir),
        intervals_df=intervals,
        output_dir=output_dir_path,
        seed=seed,
        val_frac=val_frac,
    )

    logger.info("All visualisations generated in %s", output_dir_path)
    return output_dir_path


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Visualize conformal prediction results")
    p.add_argument("--intervals_csv", required=True, help="CSV file with conformal intervals")
    p.add_argument("--summary_json", required=True, help="JSON summary file")
    p.add_argument("--output_dir", required=True, help="Directory to save visualizations")
    p.add_argument("--model_dir", required=True, help="Fine-tuned model directory for predictions")
    p.add_argument("--sample_frac", type=float, default=0.5, help="Fraction of points for scatter plot")
    p.add_argument("--val_frac", type=float, default=0.1, help="Validation fraction used during fine-tune (repro split)")
    p.add_argument("--seed", type=int, default=42, help="Random seed for reproducible splitting")
    return p


def main() -> None:
    args = _build_arg_parser().parse_args()
    run_conformal_analysis(
        intervals_csv=args.intervals_csv,
        summary_json=args.summary_json,
        output_dir=args.output_dir,
        model_dir=args.model_dir,
        seed=args.seed,
        val_frac=args.val_frac,
        sample_frac=args.sample_frac,
    )


if __name__ == "__main__":
    main()


