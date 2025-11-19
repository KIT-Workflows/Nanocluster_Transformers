from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def generate_consolidated_report(
    *,
    xai_output_dir: str | Path,
    output_path: str | Path,
) -> Path:
    """Generate a consolidated per-sample report combining all XAI analyses.
    
    Merges SHAP explanations, OOD anomalies, nearest neighbors, and CP decisions
    into a unified CSV with one row per escalated sample.
    """
    xai_dir = Path(xai_output_dir)
    output_path = Path(output_path)
    
    logger.info("Generating consolidated report from %s → %s", xai_dir, output_path)
    
    # Load scientific decisions
    decisions_csv = xai_dir / "scientific" / "accept_reject.csv"
    if not decisions_csv.exists():
        raise FileNotFoundError(f"Decisions file not found: {decisions_csv}")
    
    decisions_df = pd.read_csv(decisions_csv)
    
    # Load escalation lists
    misses_csv = xai_dir / "scientific" / "escalation_misses.csv"
    uncertain_csv = xai_dir / "scientific" / "escalation_uncertain.csv"
    
    escalated_indices = set()
    escalation_reasons = {}
    
    if misses_csv.exists():
        misses_df = pd.read_csv(misses_csv)
        for idx in misses_df["sample_index"]:
            escalated_indices.add(int(idx))
            escalation_reasons[int(idx)] = "coverage_miss"
    
    if uncertain_csv.exists():
        uncertain_df = pd.read_csv(uncertain_csv)
        for idx in uncertain_df["sample_index"]:
            escalated_indices.add(int(idx))
            if int(idx) not in escalation_reasons:  # Don't override coverage_miss
                escalation_reasons[int(idx)] = "uncertain"
    
    if not escalated_indices:
        logger.warning("No escalated samples found")
        # Create empty report
        empty_df = pd.DataFrame(columns=["sample_index", "escalation_reason", "decision"])
        empty_df.to_csv(output_path, index=False)
        return output_path
    
    # Initialize report records
    records: List[Dict[str, Any]] = []
    
    for sample_idx in sorted(escalated_indices):
        record = {
            "sample_index": sample_idx,
            "escalation_reason": escalation_reasons.get(sample_idx, "unknown"),
        }
        
        # Add decision info
        decision_row = decisions_df[decisions_df["sample_index"] == sample_idx]
        if not decision_row.empty:
            record["decision"] = decision_row.iloc[0]["decision"]
            record["width_max"] = decision_row.iloc[0]["width_max"]
            record["covered_all"] = decision_row.iloc[0]["covered_all"]
        
        # Add SHAP info if available
        shap_dir = xai_dir / "shap_escalated"
        if shap_dir.exists():
            try:
                shap_values = np.load(shap_dir / "shap_values.npy")
                feature_names_path = shap_dir / "feature_names.txt"
                if feature_names_path.exists():
                    with open(feature_names_path) as f:
                        feature_names = [line.strip() for line in f if line.strip()]
                    
                    # Find this sample's SHAP values (assuming indices match order)
                    escalated_list = sorted(escalated_indices)
                    if sample_idx in escalated_list:
                        shap_idx = escalated_list.index(sample_idx)
                        if shap_idx < shap_values.shape[0]:
                            sample_shap = shap_values[shap_idx]
                            abs_shap = np.abs(sample_shap)
                            top_features_idx = np.argsort(abs_shap)[::-1][:5]
                            
                            record["top_shap_features"] = [
                                f"{feature_names[i] if i < len(feature_names) else f'feature_{i}'}: {sample_shap[i]:.4f}"
                                for i in top_features_idx
                            ]
            except Exception as e:
                logger.warning("Failed to load SHAP data for sample %d: %s", sample_idx, e)
        
        # Add nearest neighbor info
        neighbors_file = xai_dir / "embeddings" / "escalated_neighbors.json"
        if neighbors_file.exists():
            try:
                with open(neighbors_file) as f:
                    neighbors_data = json.load(f)
                
                escalated_list = neighbors_data["escalated_indices"]
                if sample_idx in escalated_list:
                    neighbor_idx = escalated_list.index(sample_idx)
                    distances = neighbors_data["neighbor_distances"][neighbor_idx]
                    indices = neighbors_data["neighbor_indices"][neighbor_idx]
                    
                    record["nearest_neighbor_distances"] = distances[:3]  # Top 3
                    record["nearest_neighbor_indices"] = indices[:3]
                    record["min_neighbor_distance"] = min(distances)
            except Exception as e:
                logger.warning("Failed to load neighbor data for sample %d: %s", sample_idx, e)
        
        records.append(record)
    
    # Create consolidated DataFrame
    consolidated_df = pd.DataFrame(records)
    consolidated_df.to_csv(output_path, index=False)
    
    logger.info("Consolidated report saved: %s (%d samples)", output_path, len(records))
    return output_path


if __name__ == "__main__":
    import argparse
    
    p = argparse.ArgumentParser(description="Generate consolidated XAI report")
    p.add_argument("--xai_output_dir", required=True, help="XAI orchestrator output directory")
    p.add_argument("--output_path", required=True, help="Path for consolidated CSV report")
    args = p.parse_args()
    
    generate_consolidated_report(
        xai_output_dir=args.xai_output_dir,
        output_path=args.output_path,
    )
