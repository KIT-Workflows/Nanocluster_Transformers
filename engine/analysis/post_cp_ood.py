from __future__ import annotations

"""Post-Conformal Prediction Out-of-Distribution (OOD) analysis.

This script performs a targeted OOD analysis on the samples that were identified
as "coverage misses" by the scientific report. It compares the feature
distributions of these failed samples against the training data distribution to
identify which features or feature combinations are causing the model to fail.

The goal is to provide actionable insights for the next round of data collection,
highlighting specific regions of the feature space where the model is weak.

Workflow:
1. Load the sample indices from `escalation_misses.csv`.
2. Load the full dataset splits using the canonical `create_datasets` function.
3. Establish the training data as the reference "in-distribution" data.
4. For each feature, compare the values of the missed samples to the reference.
5. Generate a JSON report detailing every anomaly found.
6. Generate plots for the most anomalous features to visualize the distribution shift.
"""

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Union

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend safe for servers
import matplotlib.pyplot as plt
import seaborn as sns

from engine.data.datasets_creation import create_datasets

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

@dataclass
class NumericalAnomaly:
    """Details of a numerical feature OOD anomaly.

    This structure stores both scaled and original-units (inverse-scaled)
    information to make the report actionable for experiments.
    """
    feature: str
    # Values
    value_scaled: float
    value_raw: float
    # Scaled statistics
    training_mean_scaled: float
    training_std_scaled: float
    z_score_scaled: float
    robust_z_raw: Optional[float]
    # Raw-unit statistics
    training_min_raw: float
    training_max_raw: float
    training_q_low_raw: float
    training_q_high_raw: float
    training_median_raw: float
    # Flags
    is_out_of_range_raw: bool
    is_outside_quantiles_raw: bool
    flags: List[str]
    type: Literal["numerical"] = field(init=False, default="numerical")

@dataclass
class CategoricalAnomaly:
    """Details of a categorical feature OOD anomaly."""
    feature: str
    value: str
    is_novel: bool
    training_frequency: float
    type: Literal["categorical"] = field(init=False, default="categorical")

@dataclass
class MissedSampleSummary:
    """Summary of all anomalies for a single missed sample."""
    sample_index: int
    anomalies: List[Union[NumericalAnomaly, CategoricalAnomaly]]

# ---------------------------------------------------------------------------
# Core Analysis Functions
# ---------------------------------------------------------------------------

def _analyze_numerical_features(
    missed_samples_df_scaled: pd.DataFrame,
    training_df_scaled: pd.DataFrame,
    numerical_cols: List[str],
    *,
    feature_scaler,
    q_low: float,
    q_high: float,
    z_thresh: float,
    robust_z_thresh: float,
) -> Dict[int, List[NumericalAnomaly]]:
    """Analyzes numerical features for OOD values.

    Computes flags using both scaled Z-score and raw-units comparisons
    (range and robust quantiles). Returns anomalies per sample index.
    """
    results: Dict[int, List[NumericalAnomaly]] = {}
    if not numerical_cols:
        return results

    # Extract scaled matrices
    train_scaled = training_df_scaled[numerical_cols].to_numpy()
    miss_scaled = missed_samples_df_scaled[numerical_cols].to_numpy()

    # Inverse-transform to original units
    try:
        train_raw = feature_scaler.inverse_transform(train_scaled)
        miss_raw = feature_scaler.inverse_transform(miss_scaled)
    except Exception as e:
        logger.warning("Failed inverse-transform for original-units analysis: %s", e)
        # Fallback: treat scaled as raw
        train_raw = train_scaled
        miss_raw = miss_scaled

    # Compute raw-unit stats per feature
    train_raw_df = pd.DataFrame(train_raw, columns=numerical_cols)
    train_scaled_df = training_df_scaled[numerical_cols]

    raw_min = train_raw_df.min().to_dict()
    raw_max = train_raw_df.max().to_dict()
    raw_q_low = train_raw_df.quantile(q_low).to_dict()
    raw_q_high = train_raw_df.quantile(q_high).to_dict()
    raw_median = train_raw_df.median().to_dict()
    # Robust MAD for robust z
    raw_mad = (train_raw_df - train_raw_df.median()).abs().median().replace(0.0, np.nan).to_dict()

    # Scaled stats
    scaled_mean = train_scaled_df.mean().to_dict()
    scaled_std = train_scaled_df.std(ddof=0).replace(0.0, np.nan).to_dict()

    # Iterate samples
    for row_i, (idx, row_scaled) in enumerate(missed_samples_df_scaled.iterrows()):
        sample_anomalies: List[NumericalAnomaly] = []
        val_scaled_vec = miss_scaled[row_i, :]
        val_raw_vec = miss_raw[row_i, :]

        for j, col in enumerate(numerical_cols):
            v_scaled = float(val_scaled_vec[j])
            v_raw = float(val_raw_vec[j])
            mean_s = float(scaled_mean[col]) if np.isfinite(scaled_mean[col]) else 0.0
            std_s = float(scaled_std[col]) if np.isfinite(scaled_std[col]) else np.nan
            z = (v_scaled - mean_s) / std_s if np.isfinite(std_s) and std_s > 1e-12 else 0.0

            rmin = float(raw_min[col])
            rmax = float(raw_max[col])
            ql = float(raw_q_low[col])
            qh = float(raw_q_high[col])
            rmed = float(raw_median[col])
            mad = float(raw_mad[col]) if np.isfinite(raw_mad[col]) else np.nan
            robust_z = 0.0 if not np.isfinite(mad) or mad <= 1e-12 else 0.6745 * (v_raw - rmed) / mad

            flag_range = v_raw < rmin or v_raw > rmax
            flag_quant = v_raw < ql or v_raw > qh
            flag_z = abs(z) > z_thresh
            flag_rz = abs(robust_z) > robust_z_thresh if np.isfinite(robust_z) else False

            flags: List[str] = []
            if flag_range:
                flags.append("out_of_training_range")
            if flag_quant:
                flags.append("outside_quantile_band")
            if flag_z:
                flags.append("high_z_scaled")
            if flag_rz:
                flags.append("high_robust_z_raw")

            if flags:
                sample_anomalies.append(NumericalAnomaly(
                    feature=col,
                    value_scaled=v_scaled,
                    value_raw=v_raw,
                    training_mean_scaled=mean_s,
                    training_std_scaled=0.0 if not np.isfinite(std_s) else std_s,
                    z_score_scaled=z,
                    robust_z_raw=robust_z if np.isfinite(robust_z) else None,
                    training_min_raw=rmin,
                    training_max_raw=rmax,
                    training_q_low_raw=ql,
                    training_q_high_raw=qh,
                    training_median_raw=rmed,
                    is_out_of_range_raw=flag_range,
                    is_outside_quantiles_raw=flag_quant,
                    flags=flags,
                ))
        if sample_anomalies:
            results[int(idx)] = sample_anomalies
    return results


def _analyze_categorical_features(
    missed_samples_df: pd.DataFrame,
    training_df: pd.DataFrame,
    categorical_cols: List[str],
    *,
    rare_cat_thresh: float,
) -> Dict[int, List[CategoricalAnomaly]]:
    """Analyzes categorical features for novel or rare values."""
    results: Dict[int, List[CategoricalAnomaly]] = {}
    if not categorical_cols:
        return results

    value_counts = {
        col: training_df[col].value_counts(normalize=True)
        for col in categorical_cols
    }

    for sample_idx, row in missed_samples_df.iterrows():
        sample_anomalies: List[CategoricalAnomaly] = []
        for col in categorical_cols:
            val = row[col]
            counts = value_counts[col]
            is_novel = val not in counts.index
            freq = counts.get(val, 0.0)

            if is_novel or freq < rare_cat_thresh: # Flag if novel or rare
                sample_anomalies.append(CategoricalAnomaly(
                    feature=col,
                    value=str(val),
                    is_novel=is_novel,
                    training_frequency=freq
                ))
        if sample_anomalies:
            results[int(sample_idx)] = sample_anomalies
    return results


def _plot_numerical_distributions(
    anomalies: List[MissedSampleSummary],
    training_df_raw: pd.DataFrame,
    output_dir: Path,
    *,
    top_n: int = 10,
    q_low: float = 0.01,
    q_high: float = 0.99,
) -> None:
    """Plots distributions for the most frequently anomalous numerical features."""
    numerical_anomalies: Dict[str, List[float]] = {}
    for summary in anomalies:
        for anomaly in summary.anomalies:
            if isinstance(anomaly, NumericalAnomaly):
                if anomaly.feature not in numerical_anomalies:
                    numerical_anomalies[anomaly.feature] = []
                # Use raw-unit values for overlay on raw-unit histograms
                numerical_anomalies[anomaly.feature].append(anomaly.value_raw)

    if not numerical_anomalies:
        logger.info("No numerical anomalies to plot.")
        return

    # Sort features by number of anomalous samples
    sorted_features = sorted(
        numerical_anomalies.keys(),
        key=lambda f: len(numerical_anomalies[f]),
        reverse=True
    )

    plot_dir = output_dir / "plots"
    plot_dir.mkdir(exist_ok=True)

    for feature in sorted_features[:top_n]:
        series = training_df_raw[feature]
        # Decide log scale if dynamic range is large and values are positive
        log_scale = False
        finite_vals = series.replace([np.inf, -np.inf], np.nan).dropna()
        if not finite_vals.empty:
            min_v = float(finite_vals.min())
            max_v = float(finite_vals.max())
            if min_v > 0 and max_v / max(min_v, 1e-12) > 100.0:
                log_scale = True

        plt.figure(figsize=(10, 6))
        if log_scale:
            sns.histplot(series[series > 0], kde=False, log_scale=True, color="skyblue")
        else:
            sns.histplot(series, kde=True, stat="density", color="skyblue")

        # Quantile bands
        ql = series.quantile(q_low)
        qh = series.quantile(q_high)
        plt.axvline(ql, color='gray', linestyle=':', label=f"q{int(q_low*100)}")
        plt.axvline(qh, color='gray', linestyle=':', label=f"q{int(q_high*100)}")

        # Missed values (raw units)
        for val in numerical_anomalies[feature]:
            plt.axvline(val, color='r', linestyle='--', label=f"Missed: {val:.3g}")

        # Create a clean legend
        handles, labels = plt.gca().get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        plt.legend(by_label.values(), by_label.keys())

        plt.title(f"Distribution of '{feature}' (training raw units)")
        plt.xlabel(feature)
        plt.ylabel("Count" if log_scale else "Density")
        plt.tight_layout()

        plot_path = plot_dir / f"{feature}_distribution.png"
        plt.savefig(plot_path, dpi=140)
        plt.close()
        logger.info("Saved distribution plot to %s", plot_path)


# ---------------------------------------------------------------------------
# Categorical plotting
# ---------------------------------------------------------------------------

def _plot_categorical_distributions(
    anomalies: List[MissedSampleSummary],
    training_df_cat: pd.DataFrame,
    categorical_cols: List[str],
    output_dir: Path,
    *,
    rare_cat_thresh: float = 0.01,
    top_n: int = 10,
) -> None:
    """Plot training frequency distributions for categorical features.

    Bars represent training relative frequencies per code value. Bars corresponding
    to flagged values (rare in training among the analyzed samples) are highlighted.
    Novel values (not present in training) are listed in the subtitle as they have
    no bars to color.
    """
    # Count anomalies per categorical feature and collect flagged values
    per_feature_flagged: Dict[str, Dict[str, List[str]]] = {}
    feature_counts: Dict[str, int] = {}
    for s in anomalies:
        for a in s.anomalies:
            if isinstance(a, CategoricalAnomaly):
                f = a.feature
                feature_counts[f] = feature_counts.get(f, 0) + 1
                bucket = per_feature_flagged.setdefault(f, {"rare": [], "novel": []})
                if a.is_novel:
                    bucket["novel"].append(a.value)
                else:
                    bucket["rare"].append(a.value)

    if not feature_counts:
        logger.info("No categorical anomalies to plot.")
        return

    sorted_feats = sorted(feature_counts.items(), key=lambda x: x[1], reverse=True)
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(exist_ok=True)

    for feat, _ in sorted_feats[:top_n]:
        if feat not in training_df_cat.columns:
            continue
        vc = training_df_cat[feat].value_counts(normalize=True).sort_index()
        idx_labels = [str(i) for i in vc.index.tolist()]

        # Build color list, highlighting rare flagged codes
        rare_values = set(per_feature_flagged.get(feat, {}).get("rare", []))
        bar_colors = []
        for code in idx_labels:
            # Anomalies store values as strings; compare as strings
            color = "#2c7bb6"  # blue default
            if code in rare_values:
                color = "#d7191c"  # red for flagged
            bar_colors.append(color)

        plt.figure(figsize=(10, 6))
        plt.bar(idx_labels, vc.values, color=bar_colors, edgecolor="black")
        plt.axhline(rare_cat_thresh, color="gray", linestyle=":", label=f"rare_thresh={rare_cat_thresh:.3f}")

        # Novel list in subtitle if any
        novel_vals = per_feature_flagged.get(feat, {}).get("novel", [])
        subtitle = f"novel: {', '.join(sorted(set(novel_vals)))}" if novel_vals else ""

        plt.title(f"Categorical '{feat}' frequency (training)\n{subtitle}")
        plt.xlabel(f"Codes for {feat}")
        plt.ylabel("Relative frequency")
        plt.legend()
        plt.tight_layout()

        plot_path = plot_dir / f"{feat}_categorical_distribution.png"
        plt.savefig(plot_path, dpi=140)
        plt.close()
        logger.info("Saved categorical distribution plot to %s", plot_path)

# ---------------------------------------------------------------------------
# Main Routine
# ---------------------------------------------------------------------------

def run_post_cp_ood_analysis(
    *,
    pipeline_data,
    missed_indices: List[int],
    output_dir: Path,
    z_thresh: float = 3.0,
    rare_cat_thresh: float = 0.01,
    q_low: float = 0.01,
    q_high: float = 0.99,
    robust_z_thresh: float = 3.5,
    label: str = "coverage_miss",
) -> Dict[str, Any]:
    """Run the OOD analysis given a set of escalation indices.

    Returns a dictionary with summary aggregates for programmatic use.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build training reference from existing splits
    pre_train_df = pipeline_data.pretraining["train"].X.data
    pre_val_df = pipeline_data.pretraining["val"].X.data
    finetune_df = pipeline_data.finetuning.X.data
    training_df_scaled = pd.concat([pre_train_df, pre_val_df, finetune_df], ignore_index=True)

    # Holdout (ensure indices align to 0..n-1)
    holdout_df_scaled = pipeline_data.holdout.X.data.reset_index(drop=True)
    valid_idx = [int(i) for i in missed_indices if 0 <= int(i) < holdout_df_scaled.shape[0]]
    if len(valid_idx) != len(missed_indices):
        logger.warning("Some provided indices are out of bounds and will be ignored: %s",
                       sorted(set(missed_indices) - set(valid_idx)))

    missed_samples_df_scaled = holdout_df_scaled.iloc[valid_idx]

    logger.info(
        "Training data shape: %s, %s samples to analyze: %d",
        training_df_scaled.shape,
        label,
        len(missed_samples_df_scaled),
    )

    # Identify feature types
    categorical_cols = pipeline_data.holdout.X.cat_cols
    numerical_cols = pipeline_data.holdout.X.cont_cols

    # Numerical analysis (uses inverse scaling)
    logger.info("Analyzing numerical features (scaled and raw units)…")
    numerical_anomalies = _analyze_numerical_features(
        missed_samples_df_scaled,
        training_df_scaled,
        numerical_cols,
        feature_scaler=pipeline_data.feature_scaler,
        q_low=q_low,
        q_high=q_high,
        z_thresh=z_thresh,
        robust_z_thresh=robust_z_thresh,
    )

    # Categorical analysis
    logger.info("Analyzing categorical features…")
    categorical_anomalies = _analyze_categorical_features(
        missed_samples_df_scaled,
        training_df_scaled,
        categorical_cols,
        rare_cat_thresh=rare_cat_thresh,
    )

    # Aggregate results
    all_anomalies: List[MissedSampleSummary] = []
    for idx in valid_idx:
        summary = MissedSampleSummary(sample_index=int(idx), anomalies=[])
        if idx in numerical_anomalies:
            summary.anomalies.extend(numerical_anomalies[idx])
        if idx in categorical_anomalies:
            summary.anomalies.extend(categorical_anomalies[idx])
        if summary.anomalies:
            all_anomalies.append(summary)

    # Flatten CSV
    csv_rows: List[Dict[str, Any]] = []
    for s in all_anomalies:
        for a in s.anomalies:
            row: Dict[str, Any] = {"sample_index": s.sample_index, "type": getattr(a, "type", None), "feature": None}
            if isinstance(a, NumericalAnomaly):
                row.update({
                    "feature": a.feature,
                    "value_raw": a.value_raw,
                    "value_scaled": a.value_scaled,
                    "z_score_scaled": a.z_score_scaled,
                    "robust_z_raw": a.robust_z_raw,
                    "training_min_raw": a.training_min_raw,
                    "training_max_raw": a.training_max_raw,
                    "training_q_low_raw": a.training_q_low_raw,
                    "training_q_high_raw": a.training_q_high_raw,
                    "flags": ";".join(a.flags),
                    "reason": label,
                })
            else:
                row.update({
                    "feature": a.feature,
                    "value_raw": a.value,
                    "value_scaled": None,
                    "z_score_scaled": None,
                    "robust_z_raw": None,
                    "training_min_raw": None,
                    "training_max_raw": None,
                    "training_q_low_raw": None,
                    "training_q_high_raw": None,
                    "flags": "novel" if a.is_novel else ("rare" if a.training_frequency < rare_cat_thresh else ""),
                    "reason": label,
                })
            csv_rows.append(row)

    anomalies_csv_path = output_dir / f"ood_anomalies_{label}.csv"
    if csv_rows:
        pd.DataFrame(csv_rows).to_csv(anomalies_csv_path, index=False)
        logger.info("Saved flat anomalies CSV to %s", anomalies_csv_path)
    else:
        logger.info("No anomalies to save for %s", label)

    # Summary aggregates
    feature_counts: Dict[str, int] = {}
    for r in csv_rows:
        if r.get("feature"):
            feature_counts[r["feature"]] = feature_counts.get(r["feature"], 0) + 1

    summary_dict: Dict[str, Any] = {
        "label": label,
        "num_samples": len(valid_idx),
        "num_anomalous_samples": len(all_anomalies),
        "num_anomalies": len(csv_rows),
        "top_features": sorted(feature_counts.items(), key=lambda x: x[1], reverse=True)[:20],
        "params": {
            "z_thresh": z_thresh,
            "robust_z_thresh": robust_z_thresh,
            "rare_cat_thresh": rare_cat_thresh,
            "q_low": q_low,
            "q_high": q_high,
        },
    }

    # Encoder for dataclasses and numpy types
    class DataclassEncoder(json.JSONEncoder):
        def default(self, o):
            if hasattr(o, '__dataclass_fields__'):
                return asdict(o)
            import numpy as np
            if isinstance(o, (np.integer,)):
                return int(o)
            if isinstance(o, (np.floating,)):
                return float(o)
            if isinstance(o, (np.bool_,)):
                return bool(o)
            return super().default(o)

    report_path = output_dir / f"ood_summary_{label}.json"
    with open(report_path, "w") as f:
        json.dump({"summary": summary_dict, "anomalies": all_anomalies}, f, indent=2, cls=DataclassEncoder)
    logger.info("Saved OOD summary JSON to %s", report_path)

    # Plots in raw units for numerical features
    # Rebuild training raw for plotting
    train_scaled_mat = training_df_scaled[numerical_cols].to_numpy()
    try:
        train_raw_mat = pipeline_data.feature_scaler.inverse_transform(train_scaled_mat)
    except Exception:
        train_raw_mat = train_scaled_mat
    train_raw_df = pd.DataFrame(train_raw_mat, columns=numerical_cols)

    logger.info("Generating distribution plots for top anomalous features (%s)…", label)
    _plot_numerical_distributions(all_anomalies, train_raw_df, output_dir, q_low=q_low, q_high=q_high)
    
    # Generate categorical distribution plots
    _plot_categorical_distributions(
        all_anomalies, 
        training_df_scaled, 
        categorical_cols, 
        output_dir, 
        rare_cat_thresh=rare_cat_thresh
    )

    return summary_dict


def _setup_logging_for_run(output_dir: Path) -> None:
    """Sets up console and file logging."""
    output_dir.mkdir(parents=True, exist_ok=True)
    log_file = output_dir / "post_cp_ood_analysis.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_file, mode="w")],
    )
    logger.info("Logging to %s", log_file)

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Targeted OOD analysis for samples flagged by conformal prediction.\n"
            "Compares each flagged sample's features against the training distribution\n"
            "(original units and scaled), and reports per-feature anomalies."
        ),
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=(
            "Examples:\n"
            "  # Auto-discover inputs from a run directory and write outputs\n"
            "  python -m engine.analysis.post_cp_ood \\\n+            \n    --run_dir artifacts/run_YYYYMMDD_HHMMSS \\\n+            \n    --output_dir artifacts/run_YYYYMMDD_HHMMSS/post_cp_ood\n\n"
            "  # Explicit inputs and tighter rare-category threshold\n"
            "  python -m engine.analysis.post_cp_ood \\\n+            \n    --escalation_misses_csv path/to/scientific/escalation_misses.csv \\\n+            \n    --escalation_uncertain_csv path/to/scientific/escalation_uncertain.csv \\\n+            \n    --rare_cat_thresh 0.005 \\\n+            \n    --output_dir out/post_cp_ood\n"
        ),
    )
    # Discovery
    p.add_argument(
        "--run_dir",
        type=Path,
        default=None,
        help=(
            "Base run directory that contains the 'scientific' subfolder.\n"
            "If provided, the script auto-discovers 'escalation_misses.csv' and\n"
            "'escalation_uncertain.csv' unless explicitly supplied."
        ),
    )
    # Explicit inputs (override discovery)
    p.add_argument(
        "--escalation_misses_csv",
        type=Path,
        default=None,
        help=(
            "Optional explicit path to 'escalation_misses.csv' produced by the\n"
            "scientific report. Rows must include 'sample_index' relative to the\n"
            "holdout set used in the pipeline."
        ),
    )
    p.add_argument(
        "--escalation_uncertain_csv",
        type=Path,
        default=None,
        help=(
            "Optional explicit path to 'escalation_uncertain.csv' (too-uncertain\n"
            "samples). If provided, the same analysis is performed and saved with\n"
            "label 'uncertainty'."
        ),
    )
    p.add_argument(
        "--output_dir",
        required=False,
        type=Path,
        help=(
            "Directory where reports and plots will be written.\n"
            "Files include 'ood_summary_*.json', 'ood_anomalies_*.csv', and\n"
            "per-feature plots under 'plots/'."
        ),
    )
    # Thresholds
    p.add_argument(
        "--z_thresh",
        type=float,
        default=3.0,
        help=(
            "Threshold on the standard Z-score computed on scaled features.\n"
            "Features with |z| > z_thresh are flagged (default: 3.0)."
        ),
    )
    p.add_argument(
        "--robust_z_thresh",
        type=float,
        default=3.5,
        help=(
            "Threshold on robust Z computed in original units using MAD.\n"
            "Robust to heavy tails; |robust_z| > robust_z_thresh is flagged\n"
            "(default: 3.5)."
        ),
    )
    p.add_argument(
        "--rare_cat_thresh",
        type=float,
        default=0.01,
        help=(
            "Frequency threshold for rare categorical levels relative to the\n"
            "training distribution. Levels with freq < threshold are flagged\n"
            "(default: 0.01 = 1%)."
        ),
    )
    p.add_argument(
        "--q_low",
        type=float,
        default=0.01,
        help=(
            "Lower quantile bound in original units for range checks. Values\n"
            "below q_low are flagged as out-of-typical-range (default: 0.01)."
        ),
    )
    p.add_argument(
        "--q_high",
        type=float,
        default=0.99,
        help=(
            "Upper quantile bound in original units for range checks. Values\n"
            "above q_high are flagged as out-of-typical-range (default: 0.99)."
        ),
    )
    return p


def main() -> None:
    """CLI entry point."""
    args = _build_arg_parser().parse_args()

    # Set output dir based on run_dir if provided
    if args.run_dir is not None:
        output_dir = Path(args.run_dir) / "post_cp_ood"
    else:
        output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    _setup_logging_for_run(output_dir)

    # Discover inputs if run_dir provided
    misses_csv = args.escalation_misses_csv
    unc_csv = args.escalation_uncertain_csv
    if args.run_dir is not None:
        sci_dir = args.run_dir / "scientific"
        if misses_csv is None:
            cand = sci_dir / "escalation_misses.csv"
            misses_csv = cand if cand.exists() else None
        if unc_csv is None:
            cand = sci_dir / "escalation_uncertain.csv"
            unc_csv = cand if cand.exists() else None

    # Load datasets once
    pipeline_data = create_datasets(use_enriched_cache=True)

    # Process coverage misses first (priority)
    if misses_csv is not None and Path(misses_csv).exists():
        df_m = pd.read_csv(misses_csv)
        misses_idx = [int(i) for i in df_m.get("sample_index", [])]
        if len(misses_idx) == 0:
            logger.info("No rows in %s; skipping coverage_miss analysis.", misses_csv)
        else:
            run_post_cp_ood_analysis(
                pipeline_data=pipeline_data,
                missed_indices=misses_idx,
                output_dir=output_dir,
                z_thresh=args.z_thresh,
                robust_z_thresh=args.robust_z_thresh,
                rare_cat_thresh=args.rare_cat_thresh,
                q_low=args.q_low,
                q_high=args.q_high,
                label="coverage_miss",
            )
    else:
        logger.info("No escalation_misses.csv provided or found.")

    # Optionally analyze uncertainty escalations
    if unc_csv is not None and Path(unc_csv).exists():
        df_u = pd.read_csv(unc_csv)
        unc_idx = [int(i) for i in df_u.get("sample_index", [])]
        if len(unc_idx) == 0:
            logger.info("No rows in %s; skipping uncertainty analysis.", unc_csv)
        else:
            run_post_cp_ood_analysis(
                pipeline_data=pipeline_data,
                missed_indices=unc_idx,
                output_dir=output_dir,
                z_thresh=args.z_thresh,
                robust_z_thresh=args.robust_z_thresh,
                rare_cat_thresh=args.rare_cat_thresh,
                q_low=args.q_low,
                q_high=args.q_high,
                label="uncertainty",
            )
    else:
        logger.info("No escalation_uncertain.csv provided or found.")

    logger.info("Post-CP OOD analysis complete.")

if __name__ == "__main__":
    main()
