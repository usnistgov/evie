"""
Distances between persistence diagrams: Wasserstein and bottleneck.

Uses ``persim`` for Wasserstein distance and ``gudhi`` for bottleneck
distance.  Both are lazy-imported.
"""

from __future__ import annotations

from typing import Callable, List

import numpy as np


def _require_persim():
    try:
        import persim
        return persim
    except ImportError:
        raise ImportError(
            "persim is required for Wasserstein distance.\n"
            "Install with: pip install -e \"python/[tda]\""
        )


def _require_gudhi():
    try:
        import gudhi
        return gudhi
    except ImportError:
        raise ImportError(
            "gudhi is required for bottleneck distance.\n"
            "Install with: pip install -e \"python/[tda]\""
        )


def wasserstein(diag1: np.ndarray, diag2: np.ndarray, order: float = 1.0) -> float:
    """Wasserstein distance between two persistence diagrams.

    Uses ``persim.wasserstein``, which computes W₁ (order-1 Wasserstein).
    The ``order`` parameter is accepted for API symmetry with the
    theoretical definition but must equal 1; other values raise
    ``NotImplementedError`` because ``persim`` does not support them.

    Args:
        diag1, diag2: ``(N, 2)`` arrays of ``(birth, death)`` pairs.
        order:        Wasserstein order.  Only 1 is supported.

    Returns:
        Scalar W₁ Wasserstein distance.
    """
    if order != 1.0:
        raise NotImplementedError(
            f"order={order} is not supported; persim only computes W_1 (order=1). "
            "For higher-order Wasserstein use gudhi.wasserstein.wasserstein_distance directly."
        )
    pm = _require_persim()
    return float(pm.wasserstein(diag1, diag2, matching=False))


def bottleneck(diag1: np.ndarray, diag2: np.ndarray) -> float:
    """Bottleneck distance between two persistence diagrams.

    Args:
        diag1, diag2: ``(N, 2)`` arrays of ``(birth, death)`` pairs.

    Returns:
        Scalar bottleneck distance.

    Notes:
        ``gudhi.bottleneck_distance`` takes ``(N, 2)`` diagrams directly.  An
        earlier version flattened them with ``.ravel()`` and paired every
        resulting scalar with a birth of 0, so it compared two diagrams that
        did not exist -- returning 2.0 where the answer was 0.5.  The error
        was invisible to a self-distance test, because mangling both inputs
        the same way still gives ``d(x, x) == 0``.
    """
    gd = _require_gudhi()
    d1 = np.asarray(diag1, dtype=float).reshape(-1, 2)
    d2 = np.asarray(diag2, dtype=float).reshape(-1, 2)
    return float(gd.bottleneck_distance(d1, d2))


def distance_matrix(
    diagrams: List[np.ndarray],
    metric: Callable = None,
) -> np.ndarray:
    """Pairwise distance matrix over a list of persistence diagrams.

    Args:
        diagrams: List of ``(N_i, 2)`` persistence diagram arrays.
        metric:   Callable ``(diag_a, diag_b) -> float``.
                  Defaults to :func:`wasserstein`.

    Returns:
        ``(M, M)`` symmetric distance matrix.
    """
    if metric is None:
        metric = wasserstein
    n = len(diagrams)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = metric(diagrams[i], diagrams[j])
            D[i, j] = D[j, i] = d
    return D


def cluster_diagrams(
    D: np.ndarray,
    n_clusters: int = 2,
    linkage: str = "average",
) -> np.ndarray:
    """Agglomerative clustering from a precomputed distance matrix.

    Args:
        D:          ``(M, M)`` pairwise distance matrix.
        n_clusters: Number of clusters.
        linkage:    Linkage criterion passed to ``AgglomerativeClustering``.

    Returns:
        Integer label array of length ``M``.
    """
    try:
        from sklearn.cluster import AgglomerativeClustering
    except ImportError:
        raise ImportError(
            "scikit-learn is required for clustering.\n"
            "Install with: pip install -e \"python/[tda]\""
        )
    model = AgglomerativeClustering(
        metric="precomputed", linkage=linkage, n_clusters=n_clusters
    )
    return model.fit_predict(D)
