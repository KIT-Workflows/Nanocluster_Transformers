from __future__ import annotations

from typing import Tuple

import numpy as np
from sklearn.neighbors import NearestNeighbors


def build_knn_index(embeddings: np.ndarray, n_neighbors: int = 20, metric: str = "euclidean") -> NearestNeighbors:
    """Fit a lightweight KNN index over embeddings."""
    nn = NearestNeighbors(n_neighbors=n_neighbors, metric=metric)
    nn.fit(embeddings)
    return nn


def query_knn(index: NearestNeighbors, query_embeddings: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (distances, indices) for each query embedding."""
    distances, indices = index.kneighbors(query_embeddings, return_distance=True)
    return distances, indices


