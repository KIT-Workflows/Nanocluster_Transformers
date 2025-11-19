#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from engine.logmaker import setup_logger


logger = logging.getLogger(__name__)


def _to_intervals_long(hold_df: pd.DataFrame) -> pd.DataFrame:
    # Infer outputs
    out_cols = [c for c in hold_df.columns if c.startswith("y_true_")]
    outputs = sorted(int(c.split("_")[-1]) for c in out_cols)
    rows: List[Dict[str, float]] = []
    for i in range(hold_df.shape[0]):
        for j in outputs:
            row: Dict[str, float] = {
                "sample_index": int(i),
                "output_dim": int(j),
                "y_true": float(hold_df[f"y_true_{j}"][i]),
                "y_pred": float(hold_df[f"y_pred_{j}"][i]),
            }
            low_col = f"lower_{j}"
            up_col = f"upper_{j}"
            if low_col in hold_df.columns and up_col in hold_df.columns:
                row["lower"] = float(hold_df[low_col][i])
                row["upper"] = float(hold_df[up_col][i])
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert ridge holdout.csv to conformal-style intervals.csv and summary.json")
    ap.add_argument("--ridge_dir", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, default=None)
    args = ap.parse_args()

    setup_logger("INFO")

    ridge_dir = Path(args.ridge_dir)
    out_dir = Path(args.out_dir) if args.out_dir else ridge_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    hold_csv = ridge_dir / "holdout.csv"
    metrics_json = ridge_dir / "metrics.json"
    if not hold_csv.exists():
        raise FileNotFoundError(f"Missing holdout.csv at {hold_csv}")
    hold_df = pd.read_csv(hold_csv)

    intervals = _to_intervals_long(hold_df)
    intervals_path = out_dir / "intervals.csv"
    intervals.to_csv(intervals_path, index=False)
    logger.info("Wrote %s", intervals_path)

    # Summary
    coverage_per_output: List[float] = []
    if {"lower", "upper"}.issubset(intervals.columns):
        for j, dfj in intervals.groupby("output_dim"):
            covered = (dfj["y_true"] >= dfj["lower"]) & (dfj["y_true"] <= dfj["upper"])  # type: ignore[operator]
            coverage_per_output.append(float(np.mean(covered)))
    else:
        # No intervals means no coverage info
        unique_outputs = sorted(intervals["output_dim"].unique())
        coverage_per_output = [float("nan")] * len(unique_outputs)

    base = {}
    if metrics_json.exists():
        try:
            with metrics_json.open() as f:
                base = json.load(f)
        except Exception:
            base = {}

    summary = {
        "alpha": base.get("cp_alpha", None),
        "cv_folds": base.get("cv_folds", None),
        "test_size": int(hold_df.shape[0]),
        "per_output_coverage": coverage_per_output,
        "mean_coverage": float(np.nanmean(coverage_per_output)) if coverage_per_output else float("nan"),
    }
    summary_path = out_dir / "conformal_summary.json"
    with summary_path.open("w") as f:
        json.dump(summary, f, indent=2)
    logger.info("Wrote %s", summary_path)


if __name__ == "__main__":
    main()


