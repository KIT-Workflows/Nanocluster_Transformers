from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class AcquisitionScores:
    sample_index: np.ndarray
    width_z: np.ndarray
    ood_decile: Optional[np.ndarray]
    neighbor_distance_z: Optional[np.ndarray]
    pred_abs_residual_tree_z: Optional[np.ndarray]
    score: np.ndarray


def compute_priority_scores(
    *,
    decisions_csv: str | Path,
    ood_deciles_csv: Optional[str | Path] = None,
    neighbor_distances: Optional[np.ndarray] = None,
    pred_abs_residual_tree: Optional[np.ndarray] = None,
    weights: Dict[str, float] | None = None,
) -> AcquisitionScores:
    """Compute a simple acquisition score to prioritize direct calculations.

    Combines z-scored conformal width, OOD decile, neighbor distance, and predicted |residual|.
    """
    df = pd.read_csv(decisions_csv)
    # Expect columns: sample_index, width_max, covered_all, outputs, decision
    x = df.copy()

    # Z-score width
    w = x["width_max"].to_numpy(dtype=float)
    width_z = (w - np.nanmean(w)) / (np.nanstd(w) + 1e-12)

    # OOD deciles
    ood_d = None
    if ood_deciles_csv is not None and Path(ood_deciles_csv).exists():
        od = pd.read_csv(ood_deciles_csv)
        # Check if this has per-sample data (with sample_index) or aggregated data
        if "sample_index" in od.columns:
            # Per-sample OOD data - use as expected
            col = "ood_decile" if "ood_decile" in od.columns else None
            if col is None:
                # fallback to rank by score
                if "ood_score" in od.columns:
                    od = od.sort_values("ood_score").reset_index(drop=True)
                    od["ood_decile"] = pd.qcut(od["ood_score"], 10, labels=False, duplicates="drop")
                    col = "ood_decile"
            if col is not None:
                x = x.merge(od[["sample_index", col]], on="sample_index", how="left")
                ood_d = x[col].to_numpy(dtype=float)
        else:
            # Aggregated OOD data - cannot join per-sample, skip OOD component
            logger.warning("OOD deciles CSV contains aggregated data, not per-sample data. Skipping OOD component in priority scoring.")
            ood_d = None

    # Neighbor distances (already per-sample)
    nd_z = None
    if neighbor_distances is not None and neighbor_distances.size == x.shape[0]:
        nd = neighbor_distances.astype(float)
        nd_z = (nd - np.nanmean(nd)) / (np.nanstd(nd) + 1e-12)

    # Predicted abs residuals (from a meta-model), if provided
    pr_z = None
    if pred_abs_residual_tree is not None and pred_abs_residual_tree.size == x.shape[0]:
        pr = pred_abs_residual_tree.astype(float)
        pr_z = (pr - np.nanmean(pr)) / (np.nanstd(pr) + 1e-12)

    # Weights
    wts = {"width_z": 1.0, "ood_decile": 0.5, "neighbor_distance_z": 0.5, "pred_abs_residual_tree_z": 0.5}
    if weights:
        wts.update(weights)

    # Compose score
    parts: List[np.ndarray] = [wts["width_z"] * width_z]
    if ood_d is not None:
        parts.append(wts["ood_decile"] * (ood_d / 9.0))  # scale decile 0..9 to 0..1
    if nd_z is not None:
        parts.append(wts["neighbor_distance_z"] * nd_z)
    if pr_z is not None:
        parts.append(wts["pred_abs_residual_tree_z"] * pr_z)

    score = np.sum(np.stack(parts, axis=1), axis=1)

    return AcquisitionScores(
        sample_index=x["sample_index"].to_numpy(dtype=int),
        width_z=width_z,
        ood_decile=ood_d,
        neighbor_distance_z=nd_z,
        pred_abs_residual_tree_z=pr_z,
        score=score,
    )


