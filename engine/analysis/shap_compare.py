import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ShapRun:
    directory: Path
    label: str
    importances: pd.Series


def _read_feature_names(dir_path: Path) -> List[str]:
    names_path = dir_path / "feature_names.txt"
    if not names_path.exists():
        raise FileNotFoundError(f"Missing feature_names.txt in {dir_path}")
    with names_path.open("r") as f:
        names = [line.strip() for line in f if line.strip()]
    return names


def _load_mean_abs_importances(dir_path: Path) -> pd.Series:
    values_path = dir_path / "shap_values.npy"
    if not values_path.exists():
        raise FileNotFoundError(f"Missing shap_values.npy in {dir_path}")
    shap_values = np.load(values_path)
    feature_names = _read_feature_names(dir_path)
    if shap_values.ndim != 2:
        raise ValueError(
            f"Expected feature-level SHAP values with shape (n_samples, n_features); got shape {shap_values.shape}"
        )
    if shap_values.shape[1] != len(feature_names):
        raise ValueError(
            f"Feature count mismatch: shap_values has {shap_values.shape[1]} columns but {len(feature_names)} names"
        )
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    return pd.Series(mean_abs, index=feature_names, name="mean_abs_shap")


def _align_series(a: pd.Series, b: pd.Series) -> Tuple[pd.Series, pd.Series]:
    common = sorted(set(a.index).intersection(b.index))
    if not common:
        raise ValueError("No common feature names between the two SHAP runs")
    return a.loc[common], b.loc[common]


def compute_spearman(a: pd.Series, b: pd.Series) -> float:
    a_aligned, b_aligned = _align_series(a, b)
    return a_aligned.corr(b_aligned, method="spearman")


def compute_topk_overlap(a: pd.Series, b: pd.Series, k: int) -> Dict[str, object]:
    if k <= 0:
        raise ValueError("k must be positive")
    k = int(k)
    top_a = a.sort_values(ascending=False).head(k)
    top_b = b.sort_values(ascending=False).head(k)
    set_a = set(top_a.index)
    set_b = set(top_b.index)
    overlap_features = sorted(set_a.intersection(set_b))
    overlap_count = len(overlap_features)
    ratio = overlap_count / k
    jaccard = overlap_count / len(set_a.union(set_b))
    return {
        "k": k,
        "overlap_count": overlap_count,
        "overlap_ratio": ratio,
        "jaccard_at_k": jaccard,
        "top_a": list(top_a.index),
        "top_b": list(top_b.index),
        "overlap_features": overlap_features,
    }


def build_comparison_frame(a_label: str, a: pd.Series, b_label: str, b: pd.Series) -> pd.DataFrame:
    a_aligned, b_aligned = _align_series(a, b)
    df = pd.DataFrame({a_label: a_aligned, b_label: b_aligned})
    df[f"{a_label}_rank"] = df[a_label].rank(ascending=False, method="average")
    df[f"{b_label}_rank"] = df[b_label].rank(ascending=False, method="average")
    df["rank_diff"] = df[f"{a_label}_rank"] - df[f"{b_label}_rank"]
    df.sort_values(by=b_label, ascending=False, inplace=True)
    return df


def compare_shap_runs(finetune_dir: Path, holdout_dir: Path, k: int) -> Dict[str, object]:
    fin_series = _load_mean_abs_importances(finetune_dir)
    hold_series = _load_mean_abs_importances(holdout_dir)
    spearman = compute_spearman(fin_series, hold_series)
    topk = compute_topk_overlap(fin_series, hold_series, k=k)
    frame = build_comparison_frame("finetune", fin_series, "holdout", hold_series)
    return {
        "spearman": float(spearman) if pd.notnull(spearman) else None,
        "topk": topk,
        "frame": frame,
    }


def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Compare two SHAP runs: Spearman correlation and top-k overlap")
    p.add_argument("--finetune_dir", required=True, help="Directory containing finetuning SHAP artifacts")
    p.add_argument("--holdout_dir", required=True, help="Directory containing holdout SHAP artifacts")
    p.add_argument("--k", type=int, default=20, help="Top-k for overlap computation")
    p.add_argument("--output", type=str, default=None, help="Optional JSON output path for summary stats")
    p.add_argument("--csv", type=str, default=None, help="Optional CSV path for the per-feature comparison table")
    return p


def main() -> None:
    args = _build_cli().parse_args()

    logger.setLevel(logging.INFO)
    logger.addHandler(logging.StreamHandler())

    finetune_dir = Path(args.finetune_dir)
    holdout_dir = Path(args.holdout_dir)
    k = int(args.k)

    logger.info("Loading SHAP runs from\n  finetune=%s\n  holdout=%s", finetune_dir, holdout_dir)
    results = compare_shap_runs(finetune_dir, holdout_dir, k=k)

    spearman = results["spearman"]
    topk: Dict[str, object] = results["topk"]  # type: ignore[assignment]
    frame: pd.DataFrame = results["frame"]  # type: ignore[assignment]

    logger.info("Spearman rank correlation (mean|SHAP| across common features): %.6f", spearman if spearman is not None else float("nan"))
    logger.info(
        "Top-%d overlap: %d shared features (ratio=%.3f, jaccard=%.3f)",
        topk["k"],
        topk["overlap_count"],
        topk["overlap_ratio"],
        topk["jaccard_at_k"],
    )
    logger.info("Top-%d finetune: %s", topk["k"], ", ".join(topk["top_a"]))
    logger.info("Top-%d holdout:  %s", topk["k"], ", ".join(topk["top_b"]))
    logger.info("Overlap features: %s", ", ".join(topk["overlap_features"]))

    if args.csv:
        csv_path = Path(args.csv)
        frame.to_csv(csv_path, index_label="feature")
        logger.info("Wrote per-feature comparison CSV to %s", csv_path)

    if args.output:
        out = {
            "spearman": spearman,
            "topk": topk,
        }
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w") as f:
            json.dump(out, f, indent=2)
        logger.info("Wrote summary JSON to %s", output_path)


if __name__ == "__main__":
    main()


