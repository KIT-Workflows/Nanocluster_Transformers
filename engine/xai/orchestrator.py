from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from engine.analysis.scientific_report import run_scientific_report
from engine.analysis.residual_analysis import run_residual_analysis
from engine.analysis.ood_analysis import run_ood_analysis
from engine.analysis.post_cp_ood import run_post_cp_ood_analysis
from engine.analysis.shap_analysis import run_shap_analysis
from engine.data.datasets_creation import create_datasets
from engine.modeling.ft_transformer import FeatureTokenizerTransformer
from .embeddings import compute_embeddings
from .knn import build_knn_index, query_knn
from .targeted_shap import explain_specific_indices
from .acquisition import compute_priority_scores
from .consolidated_report import generate_consolidated_report

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------


def _setup_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "xai_orchestrator.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_path, mode="w"),
        ],
    )
    logger.info("Logging to %s", log_path)


def _read_indices_from_csv(csv_path: Path) -> List[int]:
    import pandas as pd

    if not csv_path.exists():
        return []
    df = pd.read_csv(csv_path)
    if "sample_index" not in df.columns:
        return []
    return [int(i) for i in df["sample_index"].astype(int).tolist()]


# ----------------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------------


def run_xai_pipeline(
    *,
    model_dir: str | Path,
    cp_dir: str | Path,
    output_dir: str | Path,
    decision_mode: str = "accept_fraction",
    width_threshold: Optional[float] = None,
    accept_fraction: Optional[float] = 0.7,
    shap_sample_size: int = 1024,
    shap_background_size: int = 256,
) -> Path:
    """Run the post-finetune Explainable AI pipeline end-to-end.

    Parameters
    ----------
    model_dir : Path
        Directory of the fine-tuned (or deploy) model.
    cp_dir : Path
        Directory with CP artifacts: conformal_intervals.csv and conformal_summary.json.
    output_dir : Path
        Where to write the consolidated XAI artifacts.
    decision_mode : {"accept_fraction", "width_threshold"}
        How to form accept/reject decisions in the scientific report.
    width_threshold : float, optional
        Used when decision_mode == "width_threshold".
    accept_fraction : float, optional
        Used when decision_mode == "accept_fraction".
    shap_sample_size : int
        Number of samples to explain in SHAP runs.
    shap_background_size : int
        Size of the SHAP background set.
    """
    out_dir = Path(output_dir)
    _setup_logging(out_dir)

    cp_dir = Path(cp_dir)
    intervals_csv = cp_dir / "conformal_intervals.csv"
    summary_json = cp_dir / "conformal_summary.json"

    if not intervals_csv.exists() or not summary_json.exists():
        raise FileNotFoundError("CP artefacts not found: conformal_intervals.csv or conformal_summary.json")

    logger.info("Starting XAI pipeline → model=%s, cp_dir=%s, out=%s", model_dir, cp_dir, out_dir)

    # 1) Scientific triage (accept/reject, escalation queues)
    sci_dir = out_dir / "scientific"
    run_scientific_report(
        intervals_csv=str(intervals_csv),
        summary_json=str(summary_json),
        residuals_dir=None,
        ood_deciles_csv=None,
        output_dir=str(sci_dir),
        decision_mode=decision_mode,  # type: ignore[arg-type]
        width_threshold=width_threshold,
        accept_fraction=accept_fraction,
    )

    # 2) Residual analysis
    residuals_dir = out_dir / "residuals"
    run_residual_analysis(
        intervals_csv=str(intervals_csv),
        output_dir=str(residuals_dir),
        summary_json=str(summary_json),
    )

    # 3) OOD drift and coupling with CP
    ood_dir = out_dir / "ood_results"
    run_ood_analysis(
        output_dir=str(ood_dir),
        intervals_csv=str(intervals_csv),
    )

    # 4) Post-CP targeted OOD on escalation queues
    pipeline_data = create_datasets(use_enriched_cache=True)
    misses_csv = sci_dir / "escalation_misses.csv"
    unc_csv = sci_dir / "escalation_uncertain.csv"
    miss_idx = _read_indices_from_csv(misses_csv)
    unc_idx = _read_indices_from_csv(unc_csv)

    if miss_idx:
        run_post_cp_ood_analysis(
            pipeline_data=pipeline_data,
            missed_indices=miss_idx,
            output_dir=out_dir / "post_cp_ood_misses",
            label="coverage_miss",
        )
    if unc_idx:
        run_post_cp_ood_analysis(
            pipeline_data=pipeline_data,
            missed_indices=unc_idx,
            output_dir=out_dir / "post_cp_ood_uncertain",
            label="uncertain",
        )

    # 5) SHAP on holdout (global view). Targeted SHAP can be layered later.
    shap_dir = out_dir / "shap_holdout"
    run_shap_analysis(
        model_dir=str(model_dir),
        output_dir=str(shap_dir),
        background_size=shap_background_size,
        sample_size=shap_sample_size,
        dataset="holdout",
        log_n_samples=0,
        force_cpu=False,
    )

    # 6) Embedding extraction and nearest-neighbor analysis
    logger.info("Computing embeddings and nearest-neighbor analysis...")
    model = FeatureTokenizerTransformer.load_from_saved(str(model_dir))
    
    # Training embeddings (reference set)
    train_X = pipeline_data.finetuning.X.to_model_input()
    train_embeddings = compute_embeddings(model, train_X)
    
    # Holdout embeddings 
    holdout_X = pipeline_data.holdout.X.to_model_input()
    holdout_embeddings = compute_embeddings(model, holdout_X)
    
    # Build KNN index on training data
    knn_index = build_knn_index(train_embeddings, n_neighbors=10)
    
    # Save embeddings and index
    embeddings_dir = out_dir / "embeddings"
    embeddings_dir.mkdir(parents=True, exist_ok=True)
    np.save(embeddings_dir / "train_embeddings.npy", train_embeddings)
    np.save(embeddings_dir / "holdout_embeddings.npy", holdout_embeddings)
    
    # 7) Targeted SHAP for escalated samples
    all_escalated_idx = list(set(miss_idx + unc_idx))
    if all_escalated_idx:
        logger.info("Running targeted SHAP on %d escalated samples", len(all_escalated_idx))
        explain_specific_indices(
            model_dir=str(model_dir),
            indices=all_escalated_idx,
            output_dir=str(out_dir / "shap_escalated"),
            dataset="holdout",
            background_size=min(shap_background_size, 128),  # Smaller for targeted
        )
        
        # Nearest neighbors for escalated samples
        escalated_embeddings = holdout_embeddings[all_escalated_idx]
        distances, neighbor_indices = query_knn(knn_index, escalated_embeddings)
        
        # Save neighbor analysis
        neighbors_data = {
            "escalated_indices": all_escalated_idx,
            "neighbor_distances": distances.tolist(),
            "neighbor_indices": neighbor_indices.tolist(),
        }
        import json
        with open(embeddings_dir / "escalated_neighbors.json", "w") as f:
            json.dump(neighbors_data, f, indent=2)

    # 8) Generate consolidated per-sample report
    logger.info("Generating consolidated per-sample report...")
    generate_consolidated_report(
        xai_output_dir=str(out_dir),
        output_path=str(out_dir / "consolidated_escalations.csv"),
    )

    logger.info("XAI pipeline complete. Artifacts in %s", out_dir)
    return out_dir


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run post-finetune Explainable AI pipeline")
    p.add_argument("--model_dir", required=True, help="Path to saved (fine-tuned) model directory")
    p.add_argument("--cp_dir", required=True, help="Directory with conformal_intervals.csv and conformal_summary.json")
    p.add_argument("--output_dir", required=True, help="Where to place the XAI artifacts")
    p.add_argument("--decision_mode", choices=["accept_fraction", "width_threshold"], default="accept_fraction")
    p.add_argument("--width_threshold", type=float, default=None)
    p.add_argument("--accept_fraction", type=float, default=0.7)
    p.add_argument("--shap_sample_size", type=int, default=1024)
    p.add_argument("--shap_background_size", type=int, default=256)
    return p


def main() -> None:
    args = _build_arg_parser().parse_args()
    run_xai_pipeline(
        model_dir=args.model_dir,
        cp_dir=args.cp_dir,
        output_dir=args.output_dir,
        decision_mode=args.decision_mode,
        width_threshold=args.width_threshold,
        accept_fraction=args.accept_fraction,
        shap_sample_size=args.shap_sample_size,
        shap_background_size=args.shap_background_size,
    )


if __name__ == "__main__":
    main()


