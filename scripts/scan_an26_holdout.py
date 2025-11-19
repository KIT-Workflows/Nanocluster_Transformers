#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import math
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

from engine.logmaker import setup_logger


logger = logging.getLogger(__name__)

plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "font.size": 21,
    "axes.labelsize": 21,
    "axes.linewidth": 1.5,
    "xtick.major.width": 2.5,
    "ytick.major.width": 2.5,
    "xtick.major.size": 5,
    "ytick.major.size": 5,
    "xtick.labelsize": 21,
    "ytick.labelsize": 21,
    "legend.fontsize": 21,
    "figure.titlesize": 21,
    "figure.autolayout": True,
    "figure.figsize": (10, 6),
    "xtick.direction": "in",
    "ytick.direction": "in"
})

atomic_config = {
    0: 'in',
    1: 'out'
}

@dataclass(frozen=True)
class ScanConfig:
	base_model_dir: Path
	output_root: Path
	start: float
	end: float
	step: float
	cv_folds: int
	cp_alpha: float
	score: str
	mode: str
	mondrian: str
	mondrian_bins: int
	mondrian_min_bin_size: int
	mondrian_outputs_ood: Optional[List[int]]
	seed: int
	lambda_min_log10: float
	lambda_max_log10: float
	lambda_num: int
	standardize_z: bool
	verbose: int
	run_plots: bool
	stop_on_error: bool
	reuse_existing: bool


def _generate_fractions(start: float, end: float, step: float) -> List[float]:
	if step <= 0:
		raise ValueError("step must be > 0")
	if end < start:
		raise ValueError("end must be >= start")
	# Compute count via integer math to avoid float drift, include end if aligned
	count = int(round((end - start) / step))
	values = [start + i * step for i in range(count + 1)]
	# Round to 6 decimals for stability and string formatting
	return [float(f"{v:.6f}") for v in values]


def _run_finetune_for_fraction(cfg: ScanConfig, frac: float, run_dir: Path) -> None:
	script_path = Path(__file__).parent / "finetune_ridge.py"
	cmd: List[str] = [
		sys.executable,
		str(script_path),
		"--base_model_dir", str(cfg.base_model_dir),
		"--output_dir", str(run_dir),
		"--cv_folds", str(cfg.cv_folds),
		"--cp_alpha", str(cfg.cp_alpha),
		"--an26_holdout_fraction", str(frac),
		"--score", str(cfg.score),
		"--mode", str(cfg.mode),
		"--mondrian", str(cfg.mondrian),
		"--mondrian_bins", str(cfg.mondrian_bins),
		"--mondrian_min_bin_size", str(cfg.mondrian_min_bin_size),
		"--seed", str(cfg.seed),
		"--lambda_min_log10", str(cfg.lambda_min_log10),
		"--lambda_max_log10", str(cfg.lambda_max_log10),
		"--lambda_num", str(cfg.lambda_num),
		"--verbose", str(cfg.verbose),
	]
	if cfg.mondrian_outputs_ood:
		cmd.extend(["--mondrian_outputs_ood", *[str(i) for i in cfg.mondrian_outputs_ood]])
	if cfg.standardize_z:
		cmd.append("--standardize_z")

	logger.info("Running finetune for fraction=%.2f; output=%s", frac, run_dir)
	run_dir.mkdir(parents=True, exist_ok=True)
	result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
	# Echo child output to our logger for traceability
	if result.stdout:
		for line in result.stdout.splitlines():
			logger.info("[finetune:%.2f] %s", frac, line)
	if result.returncode != 0:
		raise RuntimeError(f"finetune_ridge failed for fraction={frac:.2f} with code {result.returncode}")


def _run_plots_for_fraction(run_dir: Path) -> None:
	script_path = Path(__file__).parent / "plot_ridge_results.py"
	cmd = [
		sys.executable,
		str(script_path),
		"--ridge_dir", str(run_dir),
		"--output_dir", str(run_dir),
	]
	logger.info("Plotting results in %s", run_dir)
	result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
	if result.stdout:
		for line in result.stdout.splitlines():
			logger.info("[plot] %s", line)
	if result.returncode != 0:
		raise RuntimeError(f"plot_ridge_results failed for {run_dir}")


def _load_metrics_json(path: Path) -> Optional[Dict[str, Any]]:
	try:
		if not path.exists():
			return None
		with path.open() as f:
			return json.load(f)
	except Exception as e:
		logger.warning("Failed to read metrics.json at %s: %s", path, e)
		return None


def _flatten_metrics(frac: float, metrics: Dict[str, Any], run_dir: Path) -> Dict[str, Any]:
	row: Dict[str, Any] = {
		"an26_holdout_fraction": float(frac),
		"run_dir": str(run_dir),
	}
	# Top-level known fields
	for k in ("cv_folds", "cp_alpha", "score", "mode", "mondrian", "mondrian_bins", "seed", "dz", "chosen_alpha_global"):
		if k in metrics:
			row[k] = metrics[k]
	
	# Train/Holdout metrics - both scaled and original
	if "train_metrics_scaled" in metrics:
		for mk, mv in metrics["train_metrics_scaled"].items():
			row[f"train_{mk}_scaled"] = mv
	if "holdout_metrics_scaled" in metrics:
		for mk, mv in metrics["holdout_metrics_scaled"].items():
			row[f"holdout_{mk}_scaled"] = mv
	if "train_metrics_orig" in metrics:
		for mk, mv in metrics["train_metrics_orig"].items():
			row[f"train_{mk}"] = mv
	if "holdout_metrics_orig" in metrics:
		for mk, mv in metrics["holdout_metrics_orig"].items():
			row[f"holdout_{mk}"] = mv
	
	# Per-output vectors - both scaled and original
	if "per_output_coverage_scaled" in metrics and isinstance(metrics["per_output_coverage_scaled"], list):
		for j, v in enumerate(metrics["per_output_coverage_scaled"]):
			row[f"coverage_scaled_{j}"] = float(v)
	if "per_output_mean_width_scaled" in metrics and isinstance(metrics["per_output_mean_width_scaled"], list):
		for j, v in enumerate(metrics["per_output_mean_width_scaled"]):
			row[f"width_scaled_{j}"] = float(v)
	if "per_output_coverage_orig" in metrics and isinstance(metrics["per_output_coverage_orig"], list):
		for j, v in enumerate(metrics["per_output_coverage_orig"]):
			row[f"coverage_{atomic_config[j]}"] = float(v)
	if "per_output_mean_width_orig" in metrics and isinstance(metrics["per_output_mean_width_orig"], list):
		for j, v in enumerate(metrics["per_output_mean_width_orig"]):
			row[f"width_{atomic_config[j]}"] = float(v)
	
	# Also include per_fold_alpha as JSON string for reference
	if "per_fold_alpha" in metrics:
		try:
			row["per_fold_alpha"] = json.dumps(metrics["per_fold_alpha"])
		except Exception:
			row["per_fold_alpha"] = str(metrics["per_fold_alpha"])
	return row


def _save_summary_csv(rows: List[Dict[str, Any]], out_csv: Path) -> pd.DataFrame:
	df = pd.DataFrame(rows)
	# Sort by fraction for readability
	if "an26_holdout_fraction" in df.columns:
		df = df.sort_values("an26_holdout_fraction").reset_index(drop=True)
	out_csv.parent.mkdir(parents=True, exist_ok=True)
	df.to_csv(out_csv, index=False)
	logger.info("Wrote summary CSV: %s", out_csv)
	return df


def _plot_metrics_aggregates(df: pd.DataFrame, out_dir: Path) -> None:
	out_dir.mkdir(parents=True, exist_ok=True)
	x = df["an26_holdout_fraction"].to_numpy(dtype=float)

	# Holdout metrics vs fraction (use original units by default)
	fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
	if "holdout_mae" in df.columns:
		axes[0].plot(x, df["holdout_mae"].to_numpy(dtype=float), marker="o", color="#ff7f0e", label="MAE")
		axes[0].set_ylabel("Holdout MAE [eV]")
		axes[0].set_ylim(bottom=0)
		axes[0].yaxis.set_minor_locator(MultipleLocator(1))
		axes[0].tick_params(axis='both', which='minor', width=1.5, length=3)
	if "holdout_r2" in df.columns:
		axes[1].plot(x, df["holdout_r2"].to_numpy(dtype=float), marker="o", color="#2ca02c", label="R2")
		axes[1].set_ylabel("Holdout R2")
		axes[1].set_ylim(top=1)
		axes[1].yaxis.set_minor_locator(MultipleLocator(1))
		axes[1].tick_params(axis='both', which='minor', width=1.5, length=3)
	axes[1].set_xlabel("Fraction of Fe in holdout set")
	# Align y-axis labels across rows to avoid misalignment from differing tick widths (e.g., negatives)
	fig.align_ylabels(axes)
	fig.tight_layout()
	path = out_dir / "holdout_metrics_vs_fraction.png"
	fig.savefig(path, dpi=300, bbox_inches="tight")
	fig.savefig(path.with_suffix(".jpg"), dpi=300, bbox_inches="tight")
	plt.close(fig)
	logger.info("Saved %s", path)

	# Coverage vs fraction (one line per output_j, use non-scaled versions)
	coverage_cols = [c for c in df.columns if c.startswith("coverage_") and "scaled" not in c]
	if coverage_cols:
		plt.figure(figsize=(10, 6))
		# Sort by atomic config order: 'in' before 'out'
		for c in sorted(coverage_cols, key=lambda s: s.split("_")[-1]):
			y = df[c].to_numpy(dtype=float)
			label = c.split("_")[-1]  # Just 'in' or 'out'
			plt.plot(x, y, marker="o", label=label)
		plt.axhline(1.0 - df.get("cp_alpha", pd.Series([np.nan])).iloc[0] if "cp_alpha" in df.columns else 0.9, color="gray", linestyle="--", alpha=0.7, label="1 - alpha")
		plt.xlabel("Fraction of Fe in holdout set")
		plt.ylabel("Coverage of Prediction Interval")
		plt.yaxis.set_minor_locator(MultipleLocator(0.05))
		plt.legend()
		path = out_dir / "coverage_vs_fraction.png"
		plt.tight_layout()
		plt.savefig(path, dpi=300, bbox_inches="tight")
		plt.savefig(path.with_suffix(".jpg"), dpi=300, bbox_inches="tight")
		plt.close()
		logger.info("Saved %s", path)

	# Width vs fraction (one line per output_j, use non-scaled versions)
	width_cols = [c for c in df.columns if c.startswith("width_") and "scaled" not in c]
	if width_cols:
		plt.figure(figsize=(10, 6))
		# Sort by atomic config order: 'in' before 'out'
		for c in sorted(width_cols, key=lambda s: s.split("_")[-1]):
			y = df[c].to_numpy(dtype=float)
			label = c.split("_")[-1]  # Just 'in' or 'out'
			plt.plot(x, y, marker="o", label=label)
		plt.xlabel("Fraction of Fe in holdout set")
		plt.ylabel("Mean Prediction Interval [eV]")
		plt.yaxis.set_minor_locator(MultipleLocator(1))
		plt.legend()
		path = out_dir / "width_vs_fraction.png"
		plt.tight_layout()
		plt.savefig(path, dpi=300, bbox_inches="tight")
		plt.savefig(path.with_suffix(".jpg"), dpi=300, bbox_inches="tight")
		plt.close()
		logger.info("Saved %s", path)


def main() -> None:
	ap = argparse.ArgumentParser(description="Scan an26_holdout_fraction in [start,end] with step and collect finetuning metrics + plots")
	ap.add_argument("--base_model_dir", type=Path, required=True, help="Directory containing saved model (weights + hyperparameters.json)")
	ap.add_argument("--output_root", type=Path, default=None, help="Root directory for the scan (default: analysis_output/an26_scan_<timestamp>)")
	ap.add_argument("--start", type=float, default=0.0)
	ap.add_argument("--end", type=float, default=1.0)
	ap.add_argument("--step", type=float, default=0.05)
	# Pass-through params for finetune
	ap.add_argument("--cv_folds", type=int, default=5)
	ap.add_argument("--cp_alpha", type=float, default=0.1)
	ap.add_argument("--score", type=str, default="per_component", choices=["per_component", "l_inf"])
	ap.add_argument("--mode", type=str, default="fast", choices=["fast", "strict"])
	ap.add_argument("--mondrian", type=str, default="none", choices=["none", "y_pred_decile", "ood_decile", "mixed"])
	ap.add_argument("--mondrian_bins", type=int, default=5)
	ap.add_argument("--mondrian_min_bin_size", type=int, default=10)
	ap.add_argument("--mondrian_outputs_ood", type=int, nargs="*", default=None, help="Output indices to use OOD deciles when mondrian=mixed")
	ap.add_argument("--seed", type=int, default=42)
	ap.add_argument("--lambda_min_log10", type=float, default=-6.0)
	ap.add_argument("--lambda_max_log10", type=float, default=4.0)
	ap.add_argument("--lambda_num", type=int, default=50)
	ap.add_argument("--standardize_z", action="store_true")
	ap.add_argument("--verbose", type=int, default=1)
	# Runner behavior
	ap.add_argument("--no_plots", dest="run_plots", action="store_false")
	ap.add_argument("--stop_on_error", action="store_true")
	ap.add_argument("--reuse_existing", action="store_true", help="Skip fraction if run_dir/metrics.json exists")

	args = ap.parse_args()

	# Logging
	setup_logger("INFO")

	# Resolve output root
	if args.output_root:
		output_root = Path(args.output_root)
	else:
		ts = datetime.now().strftime("%Y%m%d_%H%M%S")
		output_root = Path("analysis_output") / f"an26_holdout_scan_{ts}"
	output_root.mkdir(parents=True, exist_ok=True)

	cfg = ScanConfig(
		base_model_dir=Path(args.base_model_dir),
		output_root=output_root,
		start=float(args.start),
		end=float(args.end),
		step=float(args.step),
		cv_folds=int(args.cv_folds),
		cp_alpha=float(args.cp_alpha),
		score=str(args.score),
		mode=str(args.mode),
		mondrian=str(args.mondrian),
		mondrian_bins=int(args.mondrian_bins),
		mondrian_min_bin_size=int(args.mondrian_min_bin_size),
		mondrian_outputs_ood=[int(i) for i in args.mondrian_outputs_ood] if args.mondrian_outputs_ood else None,
		seed=int(args.seed),
		lambda_min_log10=float(args.lambda_min_log10),
		lambda_max_log10=float(args.lambda_max_log10),
		lambda_num=int(args.lambda_num),
		standardize_z=bool(args.standardize_z),
		verbose=int(args.verbose),
		run_plots=bool(args.run_plots),
		stop_on_error=bool(args.stop_on_error),
		reuse_existing=bool(args.reuse_existing),
	)

	# Persist scan configuration
	with (output_root / "scan_config.json").open("w") as f:
		json.dump(asdict(cfg), f, indent=2, default=lambda o: str(o) if isinstance(o, Path) else o)
	logger.info("Scan output root: %s", output_root)

	fractions = _generate_fractions(cfg.start, cfg.end, cfg.step)
	logger.info("Fractions to scan: %s", ", ".join(f"{f:.2f}" for f in fractions))

	summary_rows: List[Dict[str, Any]] = []
	for frac in fractions:
		run_dir = output_root / f"frac_{frac:.2f}"
		metrics_path = run_dir / "metrics.json"
		try:
			if cfg.reuse_existing and metrics_path.exists():
				logger.info("Reusing existing run at %s", run_dir)
			else:
				_run_finetune_for_fraction(cfg, frac, run_dir)
			if cfg.run_plots:
				try:
					_run_plots_for_fraction(run_dir)
				except Exception as e:
					logger.warning("Plotting failed for %s: %s", run_dir, e)
			metrics = _load_metrics_json(metrics_path)
			if metrics is None:
				logger.warning("Missing metrics.json for fraction=%.2f at %s", frac, metrics_path)
				row = {"an26_holdout_fraction": float(frac), "run_dir": str(run_dir)}
			else:
				row = _flatten_metrics(frac, metrics, run_dir)
			summary_rows.append(row)
		except Exception as e:
			logger.error("Run failed for fraction=%.2f: %s", frac, e)
			if cfg.stop_on_error:
				raise
			# Record failure row for visibility
			summary_rows.append({"an26_holdout_fraction": float(frac), "run_dir": str(run_dir), "error": str(e)})

	# Save aggregate CSV and plots
	summary_csv = output_root / "scan_summary.csv"
	df = _save_summary_csv(summary_rows, summary_csv)
	try:
		_plot_metrics_aggregates(df, output_root)
	except Exception as e:
		logger.warning("Aggregate plotting failed: %s", e)

	logger.info("Completed scan. Artefacts in %s", output_root)


if __name__ == "__main__":
	main()


