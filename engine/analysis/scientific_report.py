from __future__ import annotations

"""Scientific report and decision gating for conformal prediction outputs.

This module aggregates artifacts produced by the pipeline (conformal intervals,
summary JSON, residual analysis, OOD analysis) into a compact, machine- and
human-readable report. It also implements an accept/reject decision rule based
on conformal interval width, suitable for triage/abstention in downstream
workflows.

Design goals:
- Correct mathematical handling of coverage and confidence intervals
- Independence: pure functions that consume existing artifacts
- Functional style, explicit typing, and standard logging throughout
"""

import argparse
import json
import logging
import math
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd

# Plotting libraries imported lazily for environments without display
import matplotlib
matplotlib.use("Agg")  # non-interactive backend safe for servers
import matplotlib.pyplot as plt


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class PicpWithCi:
    estimate: float
    ci_low: float
    ci_high: float
    n: int


@dataclass
class DecisionSummary:
    decision_mode: Literal["width_threshold", "accept_fraction"]
    width_threshold: float
    acceptance_rate: float
    n_accept: int
    n_total: int
    coverage_of_accepted: Optional[float]
    file_accept_reject_csv: str
    file_escalation_misses_csv: str
    file_escalation_uncertain_csv: str
    file_gating_curve_csv: str


@dataclass
class ScientificReport:
    alpha: Optional[float]
    cv_folds: Optional[int]
    calibration_size: Optional[int]
    test_size: Optional[int]
    quantile_index_m: Optional[int]
    score: Optional[str]
    # Coverage
    per_output_coverage: Optional[List[float]]
    mean_coverage: Optional[float]
    picp_ci_per_output: Optional[List[PicpWithCi]]
    sample_level_linf_coverage: Optional[PicpWithCi]
    # Widths
    mean_width_per_output: Optional[List[float]]
    median_width_per_output: Optional[List[float]]
    sample_level_width_max_mean: Optional[float]
    sample_level_width_max_median: Optional[float]
    # Conditional coverage
    worst_ood_decile_coverage: Optional[float]
    worst_ood_decile_index: Optional[int]
    worst_ood_decile_count: Optional[int]
    # Efficiency
    spearman_absres_vs_width: Optional[float]
    # Decision gating
    decision: DecisionSummary


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def _setup_logging_for_run(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    log_file = output_dir / "scientific_report.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_file, mode="w")],
    )
    logger.info("Logging to %s", log_file)


def _wilson_interval(k: int, n: int, confidence: float = 0.95) -> Tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    This does not require SciPy and gives good coverage even for small n.
    Returns (low, high), each clamped to [0, 1].
    """
    if n <= 0:
        return (float("nan"), float("nan"))
    z = 1.959963984540054  # approx for 95% CI
    if not math.isclose(confidence, 0.95, rel_tol=1e-6):
        # General z from confidence via inverse normal (approximation without SciPy)
        # Use Abramowitz and Stegun approximation for inverse CDF if needed.
        # For simplicity and reproducibility, support only 95% unless extended.
        logger.warning("Non-95%% CI requested; falling back to 95%% Wilson interval")
    phat = k / n
    denom = 1.0 + (z**2) / n
    centre = phat + (z**2) / (2 * n)
    margin = z * math.sqrt((phat * (1 - phat) + (z**2) / (4 * n)) / n)
    low = (centre - margin) / denom
    high = (centre + margin) / denom
    return (max(0.0, low), min(1.0, high))


def _compute_per_output_counts(intervals: pd.DataFrame) -> Dict[int, int]:
    counts: Dict[int, int] = {}
    for output_dim, dfg in intervals.groupby("output_dim"):
        counts[int(output_dim)] = int(dfg.shape[0])
    return counts


def _ensure_columns(df: pd.DataFrame, required: Iterable[str]) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def _add_basic_columns(intervals: pd.DataFrame) -> pd.DataFrame:
    """Add helper columns to the per-output interval table.

    Columns added
    -------------
    width
        Interval width (``upper - lower``) **rounded to 6 decimal places** to
        suppress insignificant floating-point noise that otherwise produces
        visually different numbers for values that are theoretically the same.
    covered
        Boolean flag indicating whether the true value lies within the interval.
    """
    df = intervals.copy()
    # Compute interval width and round globally to avoid confusing numerical
    # artefacts such as 7.006464004516602 vs 7.006464004516603.
    df["width"] = np.round(df["upper"] - df["lower"], 3)
    logger.info("Rounded interval widths to 3 decimal places (typical scientific precision)")
    df["covered"] = (df["y_true"] >= df["lower"]) & (df["y_true"] <= df["upper"])  # type: ignore[operator]
    return df


def _group_to_sample_level(df: pd.DataFrame) -> pd.DataFrame:
    """Reduce per-output rows to sample-level aggregates for joint decisions.

    - width_max: max width across outputs
    - covered_all: True only if all outputs are covered for the sample
    - outputs: number of outputs per sample
    """
    grouped = df.groupby("sample_index")
    agg = grouped.agg(
        width_max=("width", "max"),
        covered_all=("covered", "all"),
        outputs=("output_dim", "nunique"),
    ).reset_index()
    # Propagate rounding so the sample-level maximum width is also consistent.
    agg["width_max"] = agg["width_max"].round(3)
    logger.info("Rounded width_max to 3 decimal places")
    return agg


def _build_gating_curve(sample_df: pd.DataFrame, num_points: int = 50) -> pd.DataFrame:
    """Compute acceptance vs width threshold curve and coverage of accepted set.

    Returns a DataFrame with columns: threshold, acceptance_rate, coverage_accepted,
    n_accept, n_total.
    """
    df = sample_df.copy()
    df = df.sort_values("width_max").reset_index(drop=True)
    n_total = df.shape[0]
    if n_total == 0:
        return pd.DataFrame(columns=["threshold", "acceptance_rate", "coverage_accepted", "n_accept", "n_total"])
    # Select thresholds on quantiles of width_max
    qs = np.linspace(0.0, 1.0, num_points + 2)[1:-1]
    thresholds = np.unique(np.quantile(df["width_max"].to_numpy(), qs))
    rows: List[Dict[str, Any]] = []
    for t in thresholds:
        mask = df["width_max"] <= t
        n_accept = int(mask.sum())
        acceptance_rate = float(n_accept / n_total)
        cov_acc = float(df.loc[mask, "covered_all"].mean()) if n_accept > 0 else float("nan")
        rows.append({
            "threshold": float(t),
            "acceptance_rate": acceptance_rate,
            "coverage_accepted": cov_acc,
            "n_accept": n_accept,
            "n_total": n_total,
        })
    return pd.DataFrame(rows)


def _auto_threshold_by_accept_fraction(sample_df: pd.DataFrame, target_accept_fraction: float) -> float:
    df = sample_df.sort_values("width_max").reset_index(drop=True)
    n_total = df.shape[0]
    if n_total == 0:
        return float("nan")
    k = max(1, int(math.ceil(target_accept_fraction * n_total)))
    k = min(k, n_total)
    return float(df.loc[k - 1, "width_max"])  # kth smallest width


# ---------------------------------------------------------------------------
# Core routine
# ---------------------------------------------------------------------------


def run_scientific_report(
    *,
    intervals_csv: str | Path,
    summary_json: str | Path,
    residuals_dir: Optional[str | Path] = None,
    ood_deciles_csv: Optional[str | Path] = None,
    output_dir: str | Path,
    decision_mode: Literal["width_threshold", "accept_fraction"] = "width_threshold",
    width_threshold: Optional[float] = None,
    accept_fraction: Optional[float] = None,
) -> Path:
    """Aggregate CP outputs into a scientific report and decisions.

    Parameters
    ----------
    intervals_csv : Path
        CSV with columns [sample_index, output_dim, y_true, y_pred, lower, upper].
    summary_json : Path
        JSON with fields like alpha, cv_folds, calibration_size, test_size, per_output_coverage, score, etc.
    residuals_dir : optional Path
        Directory containing residuals artifacts (e.g., correlations_predictability.json).
    ood_deciles_csv : optional Path
        CSV produced by OOD analysis: cp_residuals_by_ood_decile.csv.
    output_dir : Path
        Where to write report JSON/CSVs.
    decision_mode : {"width_threshold", "accept_fraction"}
        Policy to determine acceptance of predictions.
    width_threshold : float, optional
        If provided and decision_mode == "width_threshold", accept when width_max <= threshold.
    accept_fraction : float, optional
        If provided and decision_mode == "accept_fraction", choose threshold to accept approximately this fraction.
    """
    out_dir = Path(output_dir)
    _setup_logging_for_run(out_dir)

    # Load core artifacts
    intervals = pd.read_csv(intervals_csv)
    _ensure_columns(intervals, ["sample_index", "output_dim", "y_true", "y_pred", "lower", "upper"])
    with open(summary_json) as f:
        summary = json.load(f)

    intervals = _add_basic_columns(intervals)
    per_output_counts = _compute_per_output_counts(intervals)

    # Compute per-output width summaries
    width_stats: Dict[int, Tuple[float, float]] = {}
    for j, dfg in intervals.groupby("output_dim"):
        width_stats[int(j)] = (
            float(np.mean(dfg["width"].to_numpy())),
            float(np.median(dfg["width"].to_numpy())),
        )

    # Sample-level view (for l_inf decisions and joint coverage reporting)
    sample_df = _group_to_sample_level(intervals)

    # PICP CI per output (row coverage)
    picp_ci_per_output: List[PicpWithCi] = []
    for j, dfg in intervals.groupby("output_dim"):
        covered_j = dfg["covered"].to_numpy()
        k = int(np.sum(covered_j))
        n = int(covered_j.size)
        low, high = _wilson_interval(k, n, confidence=0.95)
        picp_ci_per_output.append(PicpWithCi(estimate=float(k / n) if n > 0 else float("nan"), ci_low=low, ci_high=high, n=n))

    # Sample-level l_inf coverage CI
    covered_all = sample_df["covered_all"].to_numpy()
    k_all = int(np.sum(covered_all))
    n_all = int(covered_all.size)
    low_all, high_all = _wilson_interval(k_all, n_all, confidence=0.95)
    sample_level_picp = PicpWithCi(estimate=float(k_all / n_all) if n_all > 0 else float("nan"), ci_low=low_all, ci_high=high_all, n=n_all)

    # Determine decision threshold
    if decision_mode == "width_threshold":
        if width_threshold is None or not np.isfinite(width_threshold):
            # Default: choose median width_max
            width_threshold = float(np.median(sample_df["width_max"].to_numpy())) if sample_df.shape[0] > 0 else float("nan")
    elif decision_mode == "accept_fraction":
        if accept_fraction is None:
            accept_fraction = 0.7  # default target
        width_threshold = _auto_threshold_by_accept_fraction(sample_df, float(accept_fraction))
        # Check if achieved acceptance meets target within 5 % absolute tolerance
        # This guards against the degenerate case where many samples share the
        # same width and the <= threshold rule overshoots the target.
        tmp_mask = sample_df["width_max"] <= width_threshold
        achieved_rate = float(tmp_mask.mean()) if tmp_mask.size > 0 else float("nan")
        if np.isfinite(achieved_rate) and abs(achieved_rate - float(accept_fraction)) > 0.05:
            logger.warning(
                "Target accept_fraction %.3f could not be reached (achieved %.3f)."
                " This is likely because many samples share the same width value.",
                accept_fraction,
                achieved_rate,
            )
    else:
        raise ValueError(f"Unknown decision_mode: {decision_mode}")

    # Build gating curve and save
    gating_curve = _build_gating_curve(sample_df, num_points=50)
    gating_curve_path = out_dir / "gating_curve.csv"
    gating_curve.to_csv(gating_curve_path, index=False)

    # Apply decision
    decision_mask = sample_df["width_max"] <= float(width_threshold) if np.isfinite(float(width_threshold)) else np.zeros(sample_df.shape[0], dtype=bool)
    n_accept = int(decision_mask.sum())
    n_total = int(sample_df.shape[0])
    acceptance_rate = float(n_accept / n_total) if n_total > 0 else float("nan")
    coverage_of_accepted: Optional[float]
    if n_accept > 0:
        coverage_of_accepted = float(sample_df.loc[decision_mask, "covered_all"].mean())
    else:
        coverage_of_accepted = None

    # Persist accept/reject decisions (sample-level)
    decisions_df = sample_df.copy()
    decisions_df["decision"] = np.where(decision_mask, "accept", "reject")
    decisions_path = out_dir / "accept_reject.csv"
    decisions_df.to_csv(decisions_path, index=False)

    # Escalation queues - always create files for API compatibility
    misses_df = sample_df.loc[~sample_df["covered_all"]].copy()
    escalation_misses_file = out_dir / "escalation_misses.csv"
    if misses_df.shape[0] > 0:
        misses_df.sort_values(["covered_all", "width_max"], ascending=[True, True]).to_csv(escalation_misses_file, index=False)
        logger.info("Created escalation_misses.csv with %d samples", misses_df.shape[0])
    else:
        # Create empty file with headers for API compatibility
        empty_misses = pd.DataFrame(columns=["sample_index", "width_max", "covered_all", "outputs"])
        empty_misses.to_csv(escalation_misses_file, index=False)
        logger.info("Created empty escalation_misses.csv (no coverage misses found)")
    misses_path = escalation_misses_file

    uncertain_df = sample_df.loc[~decision_mask].copy()
    escalation_uncertain_file = out_dir / "escalation_uncertain.csv"
    if uncertain_df.shape[0] > 0:
        uncertain_df.sort_values("width_max", ascending=False).to_csv(escalation_uncertain_file, index=False)
        logger.info("Created escalation_uncertain.csv with %d samples", uncertain_df.shape[0])
    else:
        # Create empty file with headers for API compatibility
        empty_uncertain = pd.DataFrame(columns=["sample_index", "width_max", "covered_all", "outputs"])
        empty_uncertain.to_csv(escalation_uncertain_file, index=False)
        logger.info("Created empty escalation_uncertain.csv (all samples were accepted)")
    uncertain_path = escalation_uncertain_file

    # OOD worst decile (if available)
    worst_dec_cov: Optional[float] = None
    worst_dec_idx: Optional[int] = None
    worst_dec_count: Optional[int] = None
    if ood_deciles_csv is not None and Path(ood_deciles_csv).exists():
        try:
            ood_df = pd.read_csv(ood_deciles_csv)
            # Average across outputs per decile for stability
            ood_grouped = (
                ood_df.groupby("ood_decile").agg(count=("count", "sum"), coverage=("coverage", "mean")).reset_index()
            )
            worst_row = ood_grouped.sort_values("coverage", ascending=True).head(1)
            if worst_row.shape[0] > 0:
                worst_dec_cov = float(worst_row.iloc[0]["coverage"])
                worst_dec_idx = int(worst_row.iloc[0]["ood_decile"])
                worst_dec_count = int(worst_row.iloc[0]["count"])
        except Exception as e:
            logger.warning("Could not compute worst OOD decile coverage: %s", e)

    # Efficiency correlation (if available)
    spearman_absres_vs_width: Optional[float] = None
    if residuals_dir is not None:
        try:
            corr_json = Path(residuals_dir) / "correlations_predictability.json"
            if corr_json.exists():
                with corr_json.open() as f:
                    corr_payload = json.load(f)
                spearman_absres_vs_width = float(corr_payload.get("spearman_absres_vs_width", float("nan")))
        except Exception as e:
            logger.warning("Could not read residual correlations: %s", e)

    # Compute quantile index m if alpha and calibration_size available
    alpha = summary.get("alpha")
    calibration_size = summary.get("calibration_size")
    m_idx: Optional[int]
    if isinstance(alpha, (int, float)) and isinstance(calibration_size, int):
        m_idx = int(math.ceil((calibration_size + 1) * (1 - float(alpha))))
    else:
        m_idx = None

    # Build report structure
    # Per-output width summaries in list order by output id
    max_output_id = int(max(per_output_counts.keys())) if per_output_counts else -1
    mean_widths: List[float] = []
    median_widths: List[float] = []
    for j in range(max_output_id + 1):
        if j in width_stats:
            mean_w, median_w = width_stats[j]
        else:
            mean_w, median_w = (float("nan"), float("nan"))
        mean_widths.append(mean_w)
        median_widths.append(median_w)

    decision_summary = DecisionSummary(
        decision_mode=decision_mode,
        width_threshold=float(width_threshold) if width_threshold is not None else float("nan"),
        acceptance_rate=acceptance_rate,
        n_accept=n_accept,
        n_total=n_total,
        coverage_of_accepted=coverage_of_accepted,
        file_accept_reject_csv=str(decisions_path),
        file_escalation_misses_csv=str(misses_path),
        file_escalation_uncertain_csv=str(uncertain_path),
        file_gating_curve_csv=str(gating_curve_path),
    )

    report = ScientificReport(
        alpha=float(alpha) if isinstance(alpha, (int, float)) else None,
        cv_folds=int(summary.get("cv_folds")) if isinstance(summary.get("cv_folds"), (int, float)) else None,
        calibration_size=int(calibration_size) if isinstance(calibration_size, (int, float)) else None,
        test_size=int(summary.get("test_size")) if isinstance(summary.get("test_size"), (int, float)) else None,
        quantile_index_m=m_idx,
        score=str(summary.get("score")) if summary.get("score") is not None else None,
        per_output_coverage=list(summary.get("per_output_coverage", [])) if isinstance(summary.get("per_output_coverage"), list) else None,
        mean_coverage=float(summary.get("mean_coverage")) if isinstance(summary.get("mean_coverage"), (int, float)) else None,
        picp_ci_per_output=picp_ci_per_output,
        sample_level_linf_coverage=sample_level_picp,
        mean_width_per_output=mean_widths if mean_widths else None,
        median_width_per_output=median_widths if median_widths else None,
        sample_level_width_max_mean=float(np.mean(sample_df["width_max"])) if sample_df.shape[0] > 0 else None,
        sample_level_width_max_median=float(np.median(sample_df["width_max"])) if sample_df.shape[0] > 0 else None,
        worst_ood_decile_coverage=worst_dec_cov,
        worst_ood_decile_index=worst_dec_idx,
        worst_ood_decile_count=worst_dec_count,
        spearman_absres_vs_width=spearman_absres_vs_width,
        decision=decision_summary,
    )

    # Persist JSON (with dataclasses serialized)
    def _dataclass_to_dict(obj: Any) -> Any:
        if hasattr(obj, "__dataclass_fields__"):
            return asdict(obj)
        if isinstance(obj, list):
            return [_dataclass_to_dict(x) for x in obj]
        return obj

    def _sanitize_json(value: Any) -> Any:
        if isinstance(value, float):
            return value if math.isfinite(value) else None
        if isinstance(value, dict):
            return {k: _sanitize_json(v) for k, v in value.items()}
        if isinstance(value, list):
            return [_sanitize_json(v) for v in value]
        return value

    report_path = out_dir / "scientific_report.json"
    payload = _sanitize_json(_dataclass_to_dict(report))
    with report_path.open("w") as f:
        json.dump(payload, f, indent=2, allow_nan=False)

    # Generate plots
    try:
        _plot_gating_curve(gating_curve, float(width_threshold), out_dir / "gating_curve.png")
        _plot_width_distribution(sample_df, float(width_threshold), out_dir / "width_distribution.png")
        target_cov = 1 - float(alpha) if isinstance(alpha, (int, float)) else None
        _plot_picp_bar(picp_ci_per_output, target_cov, out_dir / "picp_bar.png")
        
        # New visualization of raw intervals with decisions
        raw_intervals = pd.read_csv(intervals_csv)
        _plot_raw_intervals(
            intervals_df=raw_intervals,
            decisions_df=decisions_df,
            width_threshold=float(width_threshold),
            decision_mode=decision_mode,
            target_accept_fraction=float(accept_fraction) if accept_fraction is not None else None,
            achieved_acceptance_rate=acceptance_rate,
            out_path=out_dir / "raw_intervals.png",
        )
    except Exception as e:
        logger.warning("Plot generation failed: %s", e)

    logger.info("Scientific report saved to %s", report_path)
    logger.info("Accept/reject decisions saved to %s", decisions_path)

    return out_dir

# ---------------------------------------------------------------------------
# Plotting utilities
# ---------------------------------------------------------------------------


def _plot_gating_curve(gating_df: pd.DataFrame, threshold: float, out_path: Path) -> None:
    """Line plot of acceptance rate and coverage vs width threshold."""
    if gating_df.shape[0] == 0:
        logger.warning("Gating curve dataframe empty; skipping plot %s", out_path)
        return
    fig, ax1 = plt.subplots(figsize=(8, 5))

    ax1.set_xlabel("Width threshold")
    ax1.set_ylabel("Acceptance rate", color="tab:blue")
    ax1.plot(gating_df["threshold"], gating_df["acceptance_rate"], color="tab:blue", marker="o", label="Acceptance rate")
    ax1.tick_params(axis="y", labelcolor="tab:blue")

    ax2 = ax1.twinx()
    ax2.set_ylabel("Coverage (accepted)", color="tab:orange")
    ax2.plot(gating_df["threshold"], gating_df["coverage_accepted"], color="tab:orange", marker="s", label="Coverage accepted")
    ax2.tick_params(axis="y", labelcolor="tab:orange")

    # Threshold marker
    ax1.axvline(threshold, color="gray", linestyle="--", linewidth=1)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    logger.info("Saved gating curve to %s", out_path)


def _plot_width_distribution(sample_df: pd.DataFrame, threshold: float, out_path: Path) -> None:
    """Histogram of max width per sample with threshold line."""
    if sample_df.shape[0] == 0:
        logger.warning("Sample dataframe empty; skipping width distribution plot %s", out_path)
        return
    widths = sample_df["width_max"].to_numpy()
    fig, ax = plt.subplots(figsize=(8, 4))

    # Decide on scale: log if range > 100x
    range_ratio = (np.nanmax(widths) / np.nanmin(widths)) if np.nanmin(widths) > 0 else 1.0
    log_scale = range_ratio > 100.0

    bins = 30
    if log_scale:
        ax.set_xscale("log")
        # Log histogram via log-binning
        log_bins = np.logspace(np.log10(np.nanmin(widths)), np.log10(np.nanmax(widths)), bins)
        ax.hist(widths, bins=log_bins, color="tab:gray", alpha=0.7)
    else:
        ax.hist(widths, bins=bins, color="tab:gray", alpha=0.7)

    ax.axvline(threshold, color="red", linestyle="--", linewidth=1, label="Threshold")
    ax.set_xlabel("Max width per sample" + (" (log)" if log_scale else ""))
    ax.set_ylabel("Count")
    ax.set_title("Distribution of max conformal widths")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    logger.info("Saved width distribution plot to %s", out_path)


def _plot_raw_intervals(
    *,
    intervals_df: pd.DataFrame,
    decisions_df: pd.DataFrame,
    width_threshold: float,
    decision_mode: str,
    target_accept_fraction: Optional[float],
    achieved_acceptance_rate: float,
    out_path: Path,
) -> None:
    """Plot conformal prediction results with decision outcomes.

    Creates a scatter plot showing the raw conformal intervals and how the
    decision rule (width threshold) leads to accept/escalate decisions.
    Escalation happens for two reasons:
    1. Coverage miss: true value falls outside the interval for any output
    2. High uncertainty: max width across outputs exceeds the threshold

    Parameters
    ----------
    intervals_df : pd.DataFrame
        Raw conformal intervals from conformal_intervals.csv with columns:
        [sample_index, output_dim, y_true, y_pred, lower, upper]
    decisions_df : pd.DataFrame
        Accept/reject decisions from accept_reject.csv with columns:
        [sample_index, width_max, covered_all, outputs, decision]
    width_threshold : float
        The width threshold used for decisions. If width_max ≤ threshold,
        the prediction is accepted.
    decision_mode : str
        How the threshold was chosen ("width_threshold" or "accept_fraction")
    accept_fraction : float or None
        If decision_mode="accept_fraction", the target acceptance rate
    out_path : Path
        Where to save the plot.
    """
    if intervals_df.shape[0] == 0:
        logger.warning("Empty intervals dataframe; skipping raw intervals plot %s", out_path)
        return

    # Join decisions to intervals
    df = intervals_df.merge(decisions_df[["sample_index", "decision", "covered_all"]], 
                          on="sample_index", how="left")
    
    # Set up the plot grid - one subplot per output dimension
    n_outputs = intervals_df["output_dim"].nunique()
    fig, axes = plt.subplots(1, n_outputs, figsize=(6 * n_outputs, 5))
    if n_outputs == 1:
        axes = [axes]  # Make iterable for consistent indexing
    
    # Add width column to per-output data
    df["width"] = df["upper"] - df["lower"]
    
    # Color scheme - using colorblind-friendly palette
    colors = {
        "accept": "#2c7bb6",        # Blue
        "high_uncertainty": "#fdae61",  # Orange
        "coverage_miss": "#d7191c"   # Red
    }
    
    for j, ax in enumerate(axes):
        mask_j = df["output_dim"] == j
        df_j = df.loc[mask_j]
        
        # Compute mean width for this output
        mean_width_j = df_j["width"].mean()
        
        # Plot intervals as error bars - first accepted, then escalated
        yerr = np.vstack([
            df_j["y_pred"] - df_j["lower"],
            df_j["upper"] - df_j["y_pred"]
        ])
        
        # 1. Accepted predictions (no issues)
        mask_accept = (df_j["decision"] == "accept") & df_j["covered_all"]
        if mask_accept.any():
            ax.errorbar(
                df_j.loc[mask_accept, "y_true"],
                df_j.loc[mask_accept, "y_pred"],
                yerr=yerr[:, mask_accept],
                fmt="o",
                color=colors["accept"],
                alpha=0.7,
                label=f"Accept (n={mask_accept.sum()})",
                capsize=3,
            )
        
        # 2. Escalated due to high uncertainty
        mask_uncertain = (df_j["decision"] == "reject") & df_j["covered_all"]
        if mask_uncertain.any():
            ax.errorbar(
                df_j.loc[mask_uncertain, "y_true"],
                df_j.loc[mask_uncertain, "y_pred"],
                yerr=yerr[:, mask_uncertain],
                fmt="s",  # Square marker
                color=colors["high_uncertainty"],
                alpha=0.7,
                label=f"Escalate (uncertainty) (n={mask_uncertain.sum()})",
                capsize=3,
            )
        
        # 3. Escalated due to coverage miss (on top)
        mask_miss = ~df_j["covered_all"]
        if mask_miss.any():
            ax.errorbar(
                df_j.loc[mask_miss, "y_true"],
                df_j.loc[mask_miss, "y_pred"],
                yerr=yerr[:, mask_miss],
                fmt="x",
                color=colors["coverage_miss"],
                alpha=0.8,
                label=f"Escalate (coverage miss) (n={mask_miss.sum()})",
                capsize=3,
                zorder=10,
            )
        
        # Diagonal reference line
        lims = [
            min(ax.get_xlim()[0], ax.get_ylim()[0]),
            max(ax.get_xlim()[1], ax.get_ylim()[1]),
        ]
        ax.plot(lims, lims, "k--", alpha=0.5, zorder=0)
        
        # Axis labels and title
        ax.set_xlabel("True value")
        ax.set_ylabel("Predicted value" if j == 0 else "")
        
        # Title includes mean width for context
        ax.set_title(f"Output {j}\nMean width: {mean_width_j:.3f}")
        
        if j == n_outputs - 1:
            ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    
    # Add decision rule info to suptitle
    if decision_mode == "accept_fraction":
        rule_info = (
            f"Target accept rate: {target_accept_fraction:.2%}"
            f" → width threshold: {width_threshold:.3f}"
            f" (achieved {achieved_acceptance_rate:.2%})"
        )
    else:
        rule_info = f"Width threshold: {width_threshold:.3f}"
    
    fig.suptitle(
        f"Conformal Prediction Results\n{rule_info}",
        y=1.05
    )
    
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    logger.info("Saved conformal prediction visualization to %s", out_path)


def _plot_picp_bar(picp_list: List[PicpWithCi], target_coverage: Optional[float], out_path: Path) -> None:
    """Bar plot with CI for PICP per output."""
    if not picp_list:
        logger.warning("Empty PICP list; skipping plot %s", out_path)
        return
    estimates = [p.estimate for p in picp_list]
    ci_low = [p.ci_low for p in picp_list]
    ci_high = [p.ci_high for p in picp_list]
    dims = np.arange(len(picp_list))

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(dims, estimates, yerr=[np.array(estimates) - np.array(ci_low), np.array(ci_high) - np.array(estimates)],
           capsize=4, color="tab:cyan", edgecolor="black")
    ax.set_ylim(0, 1)
    ax.set_xlabel("Output dimension")
    ax.set_ylabel("PICP")
    ax.set_title("Empirical coverage per output (95% CI)")
    if target_coverage is not None:
        ax.axhline(target_coverage, color="red", linestyle="--", linewidth=1, label=f"Target {target_coverage:.2f}")
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    logger.info("Saved PICP bar plot to %s", out_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    """CLI with minimal parameters: run_dir and decision mode."""
    p = argparse.ArgumentParser(description="Generate scientific report for a pipeline run directory")
    p.add_argument("run_dir", help="Path to the pipeline run directory (contains conformal_results, residuals, ood_results)")
    p.add_argument("--decision_mode", choices=["width_threshold", "accept_fraction"], default="width_threshold",
                   help="Policy for accept/reject gating")
    p.add_argument("--width_threshold", type=float, default=None,
                   help="Fixed width threshold if decision_mode=width_threshold (e.g. 5.0)")
    p.add_argument("--accept_fraction", type=float, default=None,
                   help="Target acceptance fraction if decision_mode=accept_fraction (e.g. 0.9)")
    return p


def main() -> None:
    args = _build_arg_parser().parse_args()

    run_dir = Path(args.run_dir)

    # Derive standard artifact locations
    cp_dir = run_dir / "conformal_results"
    intervals_csv = cp_dir / "conformal_intervals.csv"
    summary_json = cp_dir / "conformal_summary.json"
    residuals_dir = run_dir / "residuals"
    ood_deciles_csv = run_dir / "ood_results" / "cp_residuals_by_ood_decile.csv"
    output_dir = run_dir / "scientific"

    run_scientific_report(
        intervals_csv=intervals_csv,
        summary_json=summary_json,
        residuals_dir=residuals_dir,
        ood_deciles_csv=ood_deciles_csv,
        output_dir=output_dir,
        decision_mode=args.decision_mode,  # type: ignore[arg-type]
        width_threshold=args.width_threshold,
        accept_fraction=args.accept_fraction,
    )


if __name__ == "__main__":
    main()


