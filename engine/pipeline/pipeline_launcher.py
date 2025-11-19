from __future__ import annotations

"""End-to-end pipeline launcher.

Default run sequence (from hyper-parameters):
1. Train full-epoch model from a saved hyper-parameter JSON
2. Fine-tune only the MLP head + CV+ conformal prediction
3. Run SHAP analysis for interpretability

Alternate run sequence (from existing base model directory):
1. Skip full-epoch training (reuse provided base model)
2. Fine-tune only the MLP head + CV+ conformal prediction
3. Run SHAP analysis for interpretability

Each stage reuses the Python functions in ``engine.pipeline`` and existing
``engine.analysis.shap_analysis``.  The launcher handles directory creation,
logging, and minimal error propagation so that a failure stops subsequent
steps.
"""

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import numpy as np

from engine.pipeline.train_from_hparams import train_from_hparams, continue_full_training
from engine.pipeline.finetune_mlp import (
    finetune_mlp,
    finetune_and_cv_plus,
    finetune_cv_cp_shap,
)
from engine.analysis.shap_analysis import run_shap_analysis
from engine.analysis.conformal_analysis import run_conformal_analysis
from engine.analysis.residual_analysis import run_residual_analysis
from engine.analysis.ood_analysis import run_ood_analysis
from engine.analysis.scientific_report import run_scientific_report
from engine.data.datasets_creation import create_datasets
from engine.modeling.ft_transformer import FeatureTokenizerTransformer
from engine.xai.embeddings import compute_embeddings
from engine.xai.knn import build_knn_index, query_knn
from engine.xai.consolidated_report import generate_consolidated_report
from engine.xai.acquisition import compute_priority_scores

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pipeline Stage Configuration
# ---------------------------------------------------------------------------

DEFAULT_STAGES = [
    "conformal_viz",
    "residual_analysis", 
    "ood_analysis",
    "shap_analysis",
    "scientific_report"
]

OPTIONAL_STAGES = [
    "post_cp_ood",
    "embedding_analysis",
    "consolidated_report", 
    "priority_scoring"
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _save_args(args: argparse.Namespace, run_dir: Path) -> None:
    cfg_path = run_dir / "launcher_args.json"
    with cfg_path.open("w") as f:
        json.dump(vars(args), f, indent=2)
    logger.info("Saved launcher arguments to %s", cfg_path)


def _parse_stage_list(stage_str: str) -> List[str]:
    """Parse comma-separated stage names, with validation."""
    if not stage_str.strip():
        return []
    
    stages = [s.strip() for s in stage_str.split(",")]
    valid_stages = set(DEFAULT_STAGES + OPTIONAL_STAGES)
    
    for stage in stages:
        if stage not in valid_stages:
            raise ValueError(f"Invalid stage '{stage}'. Valid stages: {', '.join(sorted(valid_stages))}")
    
    return stages


# ---------------------------------------------------------------------------
# Main launcher routine
# ---------------------------------------------------------------------------

def run_pipeline(
    *,
    hparams_json: str | Path | None = None,
    base_model_dir: str | Path | None = None,
    run_dir: str | Path | None = None,
    full_epochs: int | None = None,
    finetune_epochs: int = 50,
    finetune_lr: float | None = None,
    cv_folds: int = 5,
    cp_alpha: float = 0.1,
    cp_score: str = "per_component",
    seed: int = 42,
    verbose: int = 1,
    mondrian_mode: str = "mixed",
    mondrian_bins: int = 3,
    # Scientific report / decision gating
    decision_mode: str = "width_threshold",  # "width_threshold" | "accept_fraction"
    width_threshold: float | None = None,
    accept_fraction: float | None = None,
    # Pipeline stage control
    skip_stages: List[str] | None = None,
    enable_stages: List[str] | None = None,
    # Post-CP OOD analysis parameters
    post_cp_ood_z_thresh: float = 3.0,
    post_cp_ood_robust_z_thresh: float = 3.5,
    post_cp_ood_rare_cat_thresh: float = 0.01,
    post_cp_ood_q_low: float = 0.01,
    post_cp_ood_q_high: float = 0.99,
    # XAI analysis parameters
    knn_neighbors: int = 10,
    priority_weights: Dict[str, float] | None = None,
) -> Path:
    """Execute configurable training → fine-tune + CV+ CP → analysis pipeline.

    Parameters
    ----------
    hparams_json : Path to the best trial's hyper-parameters (JSON)
    run_dir      : Base directory for artefacts; if None a timestamped directory under ``artifacts/runs`` is used.
    full_epochs  : Epochs for the full model training.
    finetune_epochs : Epochs for MLP fine-tune.
    skip_stages  : List of stages to skip from the default pipeline.
    enable_stages : List of optional stages to enable.
    post_cp_ood_z_thresh : Z-score threshold for post-CP OOD analysis.
    post_cp_ood_robust_z_thresh : Robust Z-score threshold for post-CP OOD analysis.
    post_cp_ood_rare_cat_thresh : Rare category threshold for post-CP OOD analysis.
    post_cp_ood_q_low : Lower quantile for post-CP OOD analysis.
    post_cp_ood_q_high : Upper quantile for post-CP OOD analysis.
    knn_neighbors : Number of nearest neighbors for embedding analysis.
    priority_weights : Weights for priority scoring components.
    """
    # Process stage control
    skip_stages = skip_stages or []
    enable_stages = enable_stages or []
    stages_to_run = set(DEFAULT_STAGES) - set(skip_stages)
    stages_to_run.update(enable_stages)
    
    logger.info("Pipeline stages to run: %s", sorted(stages_to_run))
    if skip_stages:
        logger.info("Skipped stages: %s", skip_stages)
    if enable_stages:
        logger.info("Enabled optional stages: %s", enable_stages)
    
    run_dir = Path(run_dir) if run_dir else Path("artifacts/runs") / _timestamp()
    full_model_dir = run_dir / "full_model"
    ft_model_dir = run_dir / "finetuned_model"
    cp_dir = run_dir / "conformal_results"
    shap_dir = run_dir / "shap_results"
    cp_vis_dir = cp_dir / "plots"
    residuals_dir = run_dir / "residuals"

    run_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Pipeline artefacts will be stored in %s", run_dir)

    # Export raw (pre-scaling) finetune and holdout splits to CSV for downstream use
    try:
        pipeline_data_for_export = create_datasets(use_enriched_cache=True)
        data_dir = run_dir / "data"
        data_dir.mkdir(parents=True, exist_ok=True)

        fin_raw = getattr(pipeline_data_for_export, 'finetuning_raw_df', None)
        hold_raw = getattr(pipeline_data_for_export, 'holdout_raw_df', None)

        if fin_raw is not None and hold_raw is not None:
            fin_path = data_dir / "finetune_raw.csv"
            hold_path = data_dir / "holdout_raw.csv"
            fin_raw.to_csv(fin_path, index=False)
            hold_raw.to_csv(hold_path, index=False)
            logger.info(
                "Saved raw finetune/holdout splits (pre-scaling) to %s and %s",
                fin_path,
                hold_path,
            )
        else:
            logger.warning("Raw finetune/holdout DataFrames not available for export")
    except Exception as e:
        logger.warning("Failed to export raw finetune/holdout splits: %s", e)

    # Stage 1: full training (conditional)
    if base_model_dir is not None:
        if full_epochs is None or full_epochs <= 0:
            full_model_dir = Path(base_model_dir)
            logger.info("=== Stage 1: Skipped (using existing base model at %s) ===", full_model_dir)
        else:
            logger.info("=== Stage 1: Continue full-epoch training from base model ===")
            continue_full_training(
                base_model_dir=base_model_dir,
                output_dir=full_model_dir,
                epochs=full_epochs,
                hparams_json=hparams_json,
                seed=seed,
                verbose=verbose,
            )
    else:
        if hparams_json is None:
            raise ValueError("Either hparams_json or base_model_dir must be provided")
        epochs_to_train = full_epochs if full_epochs is not None else 400
        if epochs_to_train <= 0:
            raise ValueError("full_epochs must be > 0 when training from hparams_json")
        logger.info("=== Stage 1: Full-epoch training ===")
        train_from_hparams(
            hparams_path=hparams_json,
            output_dir=full_model_dir,
            epochs=epochs_to_train,
            seed=seed,
            verbose=verbose,
        )

    # Stage 2+3: Fine-tune + CV+ CP (preferred small-holdout path)
    run_shap_enabled = "shap_analysis" in stages_to_run
    logger.info(
        "=== Stage 2+3: Fine-tuning head with CV+ conformal%s ===",
        " + per-fold SHAP" if run_shap_enabled else " (SHAP skipped)",
    )
    finetune_cv_cp_shap(
        base_model_dir=full_model_dir,
        cp_output_dir=cp_dir,
        shap_output_dir=shap_dir,
        run_shap=run_shap_enabled,
        alpha=cp_alpha,
        cv_folds=cv_folds,
        epochs=finetune_epochs,
        learning_rate=finetune_lr,
        seed=seed,
        verbose=verbose,
        mode="fast",
        score=cp_score,               # "per_component" or "l_inf"
        mondrian=mondrian_mode,
        mondrian_bins=mondrian_bins,
        mondrian_min_bin_size=8,
        mondrian_outputs_ood=[1],
        freeze_backbone=True,
        deploy_model_dir=ft_model_dir,
        background_size=256,
        shap_sample_size=0,
        topk=20,
    )

    # Stage 4: Conformal visualisation (optional)
    if "conformal_viz" in stages_to_run:
        logger.info("=== Stage 4: Conformal visualisation ===")
        run_conformal_analysis(
            intervals_csv=cp_dir / "conformal_intervals.csv",
            summary_json=cp_dir / "conformal_summary.json",
            output_dir=cp_vis_dir,
            model_dir=ft_model_dir,
            seed=seed,
            val_frac=0.1,
            sample_frac=0.5,
        )
    else:
        logger.info("=== Stage 4: Skipped (conformal visualisation) ===")

    # Stage 4.5: Residual analysis (global + subgroup) (optional)
    if "residual_analysis" in stages_to_run:
        logger.info("=== Stage 4.5: Residual analysis ===")
        run_residual_analysis(
            intervals_csv=cp_dir / "conformal_intervals.csv",
            output_dir=residuals_dir,
            model_dir=ft_model_dir,
            summary_json=cp_dir / "conformal_summary.json",
            seed=seed,
            sample_frac=0.5,
        )
    else:
        logger.info("=== Stage 4.5: Skipped (residual analysis) ===")

    # Stage 5: OOD/Drift analysis (optional)
    if "ood_analysis" in stages_to_run:
        logger.info("=== Stage 5: OOD/Drift analysis ===")
        run_ood_analysis(
            output_dir=run_dir / "ood_results",
            intervals_csv=cp_dir / "conformal_intervals.csv",
            seed=seed,
        )
    else:
        logger.info("=== Stage 5: Skipped (OOD/Drift analysis) ===")

    # Stage 6: SHAP analysis step now performed inside Stage 2+3 via finetune_cv_cp_shap
    if "shap_analysis" in stages_to_run:
        logger.info("=== Stage 6: Skipped (legacy SHAP analysis) — SHAP already computed per-fold ===")

    # Stage 7: Scientific report & decision gating (optional)
    scientific_dir = run_dir / "scientific"
    if "scientific_report" in stages_to_run:
        logger.info("=== Stage 7: Scientific report & decision gating ===")
        ood_deciles_csv_path = run_dir / "ood_results" / "cp_residuals_by_ood_decile.csv"
        # Only pass ood_deciles_csv if OOD analysis was run and file exists
        ood_deciles_csv_arg = ood_deciles_csv_path if ("ood_analysis" in stages_to_run and ood_deciles_csv_path.exists()) else None
        
        run_scientific_report(
            intervals_csv=cp_dir / "conformal_intervals.csv",
            summary_json=cp_dir / "conformal_summary.json",
            residuals_dir=residuals_dir if "residual_analysis" in stages_to_run else None,
            ood_deciles_csv=ood_deciles_csv_arg,
            output_dir=scientific_dir,
            decision_mode=decision_mode,  # type: ignore[arg-type]
            width_threshold=width_threshold,
            accept_fraction=accept_fraction,
        )
    else:
        logger.info("=== Stage 7: Skipped (scientific report) ===")

    # Stage 7.5: Embedding analysis and nearest-neighbor search (optional)
    embedding_dir = run_dir / "embeddings"
    if "embedding_analysis" in stages_to_run:
        logger.info("=== Stage 7.5: Embedding analysis and nearest-neighbor search ===")
        embedding_dir.mkdir(parents=True, exist_ok=True)
        
        # Load pipeline data and model
        pipeline_data = create_datasets(use_enriched_cache=True)
        model = FeatureTokenizerTransformer.load_from_saved(str(ft_model_dir))
        
        # Compute embeddings for training (reference) and holdout sets
        logger.info("Computing embeddings for training and holdout sets...")
        train_X = pipeline_data.finetuning.X.to_model_input()
        train_embeddings = compute_embeddings(model, train_X)
        
        holdout_X = pipeline_data.holdout.X.to_model_input()
        holdout_embeddings = compute_embeddings(model, holdout_X)
        
        # Build KNN index on training data
        logger.info("Building k-nearest neighbors index (k=%d)...", knn_neighbors)
        knn_index = build_knn_index(train_embeddings, n_neighbors=knn_neighbors)
        
        # Save embeddings
        np.save(embedding_dir / "train_embeddings.npy", train_embeddings)
        np.save(embedding_dir / "holdout_embeddings.npy", holdout_embeddings)
        logger.info("Saved embeddings to %s", embedding_dir)
        
        # Read escalation indices from scientific report
        escalated_indices = []
        for label, filename in [("coverage_miss", "escalation_misses.csv"), 
                               ("uncertainty", "escalation_uncertain.csv")]:
            csv_path = scientific_dir / filename
            if csv_path.exists():
                df = pd.read_csv(csv_path)
                if len(df) > 0:
                    indices = df["sample_index"].tolist()
                    escalated_indices.extend(indices)
                    logger.info("Found %d escalated samples in %s", len(indices), filename)
        
        all_escalated_idx = list(set(escalated_indices))
        
        if all_escalated_idx:
            logger.info("Computing nearest neighbors for %d escalated samples", len(all_escalated_idx))
            escalated_embeddings = holdout_embeddings[all_escalated_idx]
            distances, neighbor_indices = query_knn(knn_index, escalated_embeddings)
            
            # Save neighbor analysis
            neighbors_data = {
                "escalated_indices": all_escalated_idx,
                "neighbor_distances": distances.tolist(),
                "neighbor_indices": neighbor_indices.tolist(),
                "knn_neighbors": knn_neighbors,
            }
            import json
            with open(embedding_dir / "escalated_neighbors.json", "w") as f:
                json.dump(neighbors_data, f, indent=2)
            logger.info("Saved neighbor analysis for escalated samples to %s", embedding_dir / "escalated_neighbors.json")
        else:
            logger.info("No escalated samples found for neighbor analysis")
    else:
        logger.info("=== Stage 7.5: Skipped (embedding analysis) ===")

    # Stage 7.6: Consolidated per-sample report (optional, depends on scientific_report)
    if "consolidated_report" in stages_to_run:
        if "scientific_report" not in stages_to_run:
            logger.warning("Consolidated report requires scientific_report. Add 'scientific_report' to pipeline or remove 'consolidated_report' from --enable")
        else:
            logger.info("=== Stage 7.6: Consolidated per-sample report ===")
            consolidated_path = run_dir / "consolidated_escalations.csv"
            generate_consolidated_report(
                xai_output_dir=str(run_dir),
                output_path=str(consolidated_path),
            )
            logger.info("Generated consolidated report: %s", consolidated_path)
    else:
        logger.info("=== Stage 7.6: Skipped (consolidated report) ===")

    # Stage 7.7: Priority scoring for escalated samples (optional)
    priority_dir = run_dir / "priority_scores"
    if "priority_scoring" in stages_to_run:
        if "scientific_report" not in stages_to_run:
            logger.warning("Priority scoring requires scientific_report. Add 'scientific_report' to pipeline or remove 'priority_scoring' from --enable")
        else:
            logger.info("=== Stage 7.7: Priority scoring for escalated samples ===")
            priority_dir.mkdir(parents=True, exist_ok=True)
            
            decisions_csv = scientific_dir / "accept_reject.csv"
            ood_deciles_csv = run_dir / "ood_results" / "cp_residuals_by_ood_decile.csv" if ("ood_analysis" in stages_to_run) else None
            
            if decisions_csv.exists():
                # Get neighbor distances for priority scoring
                neighbor_distances = None
                if "embedding_analysis" in stages_to_run:
                    neighbors_file = embedding_dir / "escalated_neighbors.json"
                    if neighbors_file.exists():
                        try:
                            import json
                            with open(neighbors_file) as f:
                                neighbors_data = json.load(f)
                            # Use minimum distance to nearest neighbor for each escalated sample
                            neighbor_distances = np.array([min(dists) for dists in neighbors_data["neighbor_distances"]])
                        except Exception as e:
                            logger.warning("Failed to load neighbor distances for priority scoring: %s", e)
                
                priority_scores = compute_priority_scores(
                    decisions_csv=str(decisions_csv),
                    ood_deciles_csv=str(ood_deciles_csv) if ood_deciles_csv and ood_deciles_csv.exists() else None,
                    neighbor_distances=neighbor_distances,
                    weights=priority_weights,
                )
                
                # Save priority scores
                priority_df = pd.DataFrame({
                    "sample_index": priority_scores.sample_index,
                    "width_z": priority_scores.width_z,
                    "priority_score": priority_scores.score,
                })
                if priority_scores.ood_decile is not None:
                    priority_df["ood_decile"] = priority_scores.ood_decile
                if priority_scores.neighbor_distance_z is not None:
                    priority_df["neighbor_distance_z"] = priority_scores.neighbor_distance_z
                if priority_scores.pred_abs_residual_tree_z is not None:
                    priority_df["pred_abs_residual_tree_z"] = priority_scores.pred_abs_residual_tree_z
                
                priority_output = priority_dir / "priority_scores.csv"
                priority_df.to_csv(priority_output, index=False)
                logger.info("Saved priority scores: %s (%d samples)", priority_output, len(priority_df))
            else:
                logger.warning("Decisions CSV not found for priority scoring: %s", decisions_csv)
    else:
        logger.info("=== Stage 7.7: Skipped (priority scoring) ===")

    # Stage 8: Post-CP OOD analysis (optional, depends on scientific_report)
    if "post_cp_ood" in stages_to_run:
        if "scientific_report" not in stages_to_run:
            logger.warning("Post-CP OOD analysis requires scientific_report. Add 'scientific_report' to pipeline or remove 'post_cp_ood' from --enable")
        else:
            logger.info("=== Stage 8: Post-CP OOD analysis ===")
            from engine.analysis.post_cp_ood import run_post_cp_ood_analysis
            
            # Load pipeline data once
            pipeline_data = create_datasets(use_enriched_cache=True)
            post_cp_ood_dir = run_dir / "post_cp_ood"
            
            # Process both escalation files
            for label, filename in [("coverage_miss", "escalation_misses.csv"), 
                                   ("uncertainty", "escalation_uncertain.csv")]:
                csv_path = scientific_dir / filename
                if csv_path.exists():
                    df = pd.read_csv(csv_path)
                    if len(df) > 0:
                        indices = df["sample_index"].tolist()
                        logger.info("Running post-CP OOD analysis for %s (%d samples)", label, len(indices))
                        run_post_cp_ood_analysis(
                            pipeline_data=pipeline_data,
                            missed_indices=indices,
                            output_dir=post_cp_ood_dir,
                            z_thresh=post_cp_ood_z_thresh,
                            robust_z_thresh=post_cp_ood_robust_z_thresh,
                            rare_cat_thresh=post_cp_ood_rare_cat_thresh,
                            q_low=post_cp_ood_q_low,
                            q_high=post_cp_ood_q_high,
                            label=label,
                        )
                    else:
                        logger.info("No samples found in %s for post-CP OOD analysis", filename)
                else:
                    logger.info("Escalation file %s not found, skipping %s analysis", filename, label)
    else:
        logger.info("=== Stage 8: Skipped (Post-CP OOD analysis) ===")

    logger.info("Pipeline completed successfully. All artefacts at %s", run_dir)
    return run_dir


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run configurable post-Optuna training pipeline",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="""
Stage Control Examples:
  # Run everything (default)
  python -m engine.pipeline.pipeline_launcher --hparams_json best_trial.json
  
  # Skip SHAP and residual analysis  
  python -m engine.pipeline.pipeline_launcher --skip shap_analysis,residual_analysis
  
  # Only run core pipeline + post-CP OOD
  python -m engine.pipeline.pipeline_launcher --skip conformal_viz,ood_analysis,shap_analysis --enable post_cp_ood
  
  # Minimal pipeline (just training + CP + scientific report + post-CP OOD)
  python -m engine.pipeline.pipeline_launcher --skip conformal_viz,residual_analysis,ood_analysis,shap_analysis --enable post_cp_ood
  
  # Full XAI pipeline with embedding analysis and consolidated reporting
  python -m engine.pipeline.pipeline_launcher --enable embedding_analysis,consolidated_report,priority_scoring
  
  # XAI pipeline with custom KNN neighbors and priority weights
  python -m engine.pipeline.pipeline_launcher --enable embedding_analysis,priority_scoring --knn-neighbors 15 --priority-weights '{"width_z": 2.0, "ood_decile": 1.0}'

Available stages:
  Default: conformal_viz, residual_analysis, ood_analysis, shap_analysis, scientific_report
  Optional: post_cp_ood, embedding_analysis, consolidated_report, priority_scoring
""")
    p.add_argument("--hparams_json", required=False, default=None, help="Path to best-trial hyper-parameters JSON")
    p.add_argument("--base_model_dir", required=False, default=None, help="Existing base model directory to skip Stage 1")
    p.add_argument("--run_dir", default=None, help="Base run directory (default: artifacts/runs/<timestamp>)")
    p.add_argument(
        "--full_epochs",
        type=int,
        default=None,
        help=(
            "Epochs for full training. If --base_model_dir is provided and this is omitted or <=0, "
            "the full-training stage is skipped. If --hparams_json is provided and this is omitted, "
            "defaults to 400."
        ),
    )
    p.add_argument("--finetune_epochs", type=int, default=50, help="Epochs for MLP fine-tune")
    p.add_argument("--finetune-lr", type=float, default=None, help="Learning rate for fine-tuning stage")
    p.add_argument("--cv_folds", type=int, default=5, help="Number of folds for CV+ conformal")
    p.add_argument("--cp_alpha", type=float, default=0.1, help="Mis-coverage rate for conformal (0.1→90%% coverage)")
    p.add_argument("--cp_score", choices=["per_component", "l_inf"], default="per_component", help="Residual scoring: per_component or joint l_inf")
    p.add_argument("--mondrian_mode", choices=["none", "y_pred_decile", "ood_decile", "mixed"], default="mixed", help="Mondrian CP grouping strategy passed to fine-tune stage")
    p.add_argument("--mondrian_bins", type=int, default=3, help="Number of bins for Mondrian grouping")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--verbose", type=int, default=1)
    # Scientific report / decision gating options
    p.add_argument("--decision_mode", choices=["width_threshold", "accept_fraction"], default="width_threshold", help="Gating policy for acceptance")
    p.add_argument("--width_threshold", type=float, default=None, help="Accept when max width <= this threshold (if decision_mode=width_threshold)")
    p.add_argument("--accept_fraction", type=float, default=None, help="Target acceptance fraction (if decision_mode=accept_fraction)")
    
    # Pipeline stage control
    p.add_argument(
        "--skip", 
        type=_parse_stage_list,
        default=[],
        help="Comma-separated list of stages to skip (e.g., 'shap_analysis,ood_analysis')"
    )
    p.add_argument(
        "--enable", 
        type=_parse_stage_list,
        default=[],
        help="Comma-separated list of optional stages to enable (e.g., 'post_cp_ood')"
    )
    
    # Post-CP OOD analysis parameters
    p.add_argument(
        "--post-cp-ood-z-thresh", 
        type=float, 
        default=3.0, 
        help="Z-score threshold for post-CP OOD analysis (default: 3.0)"
    )
    p.add_argument(
        "--post-cp-ood-robust-z-thresh", 
        type=float, 
        default=3.5, 
        help="Robust Z-score threshold for post-CP OOD analysis (default: 3.5)"
    )
    p.add_argument(
        "--post-cp-ood-rare-cat-thresh", 
        type=float, 
        default=0.01, 
        help="Rare category threshold for post-CP OOD analysis (default: 0.01)"
    )
    p.add_argument(
        "--post-cp-ood-q-low", 
        type=float, 
        default=0.01, 
        help="Lower quantile threshold for post-CP OOD analysis (default: 0.01)"
    )
    p.add_argument(
        "--post-cp-ood-q-high", 
        type=float, 
        default=0.99, 
        help="Upper quantile threshold for post-CP OOD analysis (default: 0.99)"
    )
    
    # XAI analysis parameters
    p.add_argument(
        "--knn-neighbors", 
        type=int, 
        default=10, 
        help="Number of nearest neighbors for embedding analysis (default: 10)"
    )
    p.add_argument(
        "--priority-weights", 
        type=str, 
        default=None, 
        help="Priority scoring weights as JSON string (e.g., '{\"width_z\": 1.0, \"ood_decile\": 0.5}')"
    )
    
    return p


def main() -> None:
    args = _build_arg_parser().parse_args()

    # Parse priority weights from JSON string
    priority_weights = None
    if args.priority_weights:
        try:
            import json
            priority_weights = json.loads(args.priority_weights)
        except json.JSONDecodeError as e:
            logger.error("Failed to parse priority weights JSON: %s", e)
            raise ValueError(f"Invalid JSON format for priority weights: {args.priority_weights}")

    # Extract timestamp from run_dir if provided, otherwise generate one
    if args.run_dir:
        run_dir_path = Path(args.run_dir)
        # Extract timestamp from the run_dir name (assumes format ends with timestamp)
        timestamp = run_dir_path.name
        if not timestamp or len(timestamp) < 15:  # Basic validation for YYYYMMDD_HHMMSS format
            timestamp = _timestamp()
    else:
        timestamp = _timestamp()
    
    # Create log file with timestamp
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    log_file = log_dir / f"pipeline_{timestamp}.log"
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )

    run_dir = run_pipeline(
        hparams_json=args.hparams_json,
        base_model_dir=args.base_model_dir,
        run_dir=args.run_dir,
        full_epochs=args.full_epochs,
        finetune_epochs=args.finetune_epochs,
        finetune_lr=args.finetune_lr,
        cv_folds=args.cv_folds,
        cp_alpha=args.cp_alpha,
        cp_score=args.cp_score,
        mondrian_mode=args.mondrian_mode,
        mondrian_bins=args.mondrian_bins,
        seed=args.seed,
        verbose=args.verbose,
        decision_mode=args.decision_mode,
        width_threshold=args.width_threshold,
        accept_fraction=args.accept_fraction,
        skip_stages=args.skip,
        enable_stages=args.enable,
        post_cp_ood_z_thresh=getattr(args, 'post_cp_ood_z_thresh'),
        post_cp_ood_robust_z_thresh=getattr(args, 'post_cp_ood_robust_z_thresh'),
        post_cp_ood_rare_cat_thresh=getattr(args, 'post_cp_ood_rare_cat_thresh'),
        post_cp_ood_q_low=getattr(args, 'post_cp_ood_q_low'),
        post_cp_ood_q_high=getattr(args, 'post_cp_ood_q_high'),
        knn_neighbors=getattr(args, 'knn_neighbors'),
        priority_weights=priority_weights,
    )

    _save_args(args, run_dir)


if __name__ == "__main__":
    main()

