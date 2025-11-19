from __future__ import annotations

from typing import Optional, Tuple
import numpy as np
import pandas as pd


def make_alloy_groups(
    df: pd.DataFrame,
    element_cols: Tuple[str, str],
    composition_col: Optional[str] = None,
    composition_bin: Optional[float] = None,
) -> np.ndarray:
    """
    Build a group key for a binary alloy row using an order-invariant
    element pair, with an optional coarse composition bin.

    The returned array can be used as `groups` for group-aware splitters.
    """
    e1 = df[element_cols[0]].astype(str).to_numpy()
    e2 = df[element_cols[1]].astype(str).to_numpy()
    pairs = np.array([tuple(sorted((a, b))) for a, b in zip(e1, e2)], dtype=object)

    if composition_col is None or composition_bin is None:
        return np.array([f"{a}__{b}" for a, b in pairs])

    x = df[composition_col].astype(float).to_numpy()
    bins = np.floor_divide(x, composition_bin).astype(int)
    return np.array([f"{a}__{b}__bin{bi}" for (a, b), bi in zip(pairs, bins)])


