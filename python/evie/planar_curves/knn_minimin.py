"""
K-nearest neighbor search via minimin curve distance.

Author: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
Python port: Claude Code
"""

import numpy as np
from scipy.spatial import KDTree
from scipy.spatial.distance import cdist

from .minimin_dist import minimin_dist


def knn_minimin(
    curves: np.ndarray,
    k: int,
    strategy: str = "exhaustive",
    dist_method: str = "hull",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Find k-nearest neighboring curves via minimin distance.

    Parameters
    ----------
    curves : ndarray, shape (n_re, 2, N)
        Array of N planar curves, each with n_re landmarks.
    k : int
        Number of nearest neighbors to find.
    strategy : str, optional
        KNN search strategy:
        - ``'exhaustive'`` (default) — O(N^2) pairwise via minimin_dist.
        - ``'direct'`` — O(N^2) pairwise via cdist (Euclidean).
        - ``'centers'`` — Centroid pre-filter via KDTree, then cdist.
    dist_method : str, optional
        Distance algorithm for 'exhaustive' strategy (default ``'hull'``):
        ``'brute'``, ``'hull'``, ``'gabriel'``.
        Ignored for other strategies.

    Returns
    -------
    Cij : ndarray, shape (N, k, 4)
        Nearest landmark coordinates. ``Cij[i, j, :] = [Ci_x, Ci_y, Cj_x, Cj_y]``
        for the j-th neighbor of curve i.
    dists : ndarray, shape (N, k)
        Minimin distances to each neighbor.
    adjacency : ndarray, shape (N, k)
        Indices of the k nearest neighbors for each curve.

    Examples
    --------
    >>> curves = np.random.randn(50, 2, 10)
    >>> Cij, dists, adj = knn_minimin(curves, 3)
    >>> adj.shape
    (10, 3)
    """
    curves = np.asarray(curves, dtype=float)
    if curves.ndim != 3 or curves.shape[1] != 2:
        raise ValueError(f"curves must be (n_re, 2, N), got {curves.shape}")

    N = curves.shape[2]
    if k >= N:
        raise ValueError(f"k={k} must be less than number of curves N={N}.")

    strategy = strategy.lower()
    if strategy == "exhaustive":
        return _knn_exhaustive(curves, k, N, dist_method)
    elif strategy == "direct":
        return _knn_direct(curves, k, N)
    elif strategy == "centers":
        return _knn_centers(curves, k, N)
    else:
        raise ValueError(
            f"Unknown strategy '{strategy}'. Use 'exhaustive', 'direct', or 'centers'."
        )


def _knn_exhaustive(
    curves: np.ndarray, k: int, N: int, dist_method: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """O(N^2) pairwise via minimin_dist."""
    D = np.zeros((N, N))
    C = np.zeros((N, N, 4))

    for i in range(N - 1):
        Si = curves[:, :, i]
        for j in range(i + 1, N):
            Sj = curves[:, :, j]
            d_min, p1, p2, _, _ = minimin_dist(Si, Sj, dist_method)
            C[i, j, :] = [p1[0], p1[1], p2[0], p2[1]]
            D[i, j] = d_min

    D = D + D.T

    dists = np.zeros((N, k))
    Cij = np.zeros((N, k, 4))
    adjacency = np.zeros((N, k), dtype=int)

    # Symmetrize C: for pair (i,j) where j>i, store reversed coords at (j,i)
    for i in range(N - 1):
        for j in range(i + 1, N):
            # C[i,j,:] = [p1_x, p1_y, p2_x, p2_y] where p1 in Si, p2 in Sj
            # C[j,i,:] = [p2_x, p2_y, p1_x, p1_y] (swapped for reverse lookup)
            C[j, i, :] = [C[i, j, 2], C[i, j, 3], C[i, j, 0], C[i, j, 1]]

    for i in range(N):
        idx_ascend = np.argsort(D[i])
        adjacency[i] = idx_ascend[1 : k + 1]
        dists[i] = D[i, adjacency[i]]
        Cij[i] = C[i, adjacency[i], :]

    return Cij, dists, adjacency


def _knn_direct(
    curves: np.ndarray, k: int, N: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """O(N^2) pairwise via cdist on flattened landmark arrays."""
    n_re = curves.shape[0]

    dists = np.zeros((N, k))
    Cij = np.zeros((N, k, 4))
    adjacency = np.zeros((N, k), dtype=int)

    for i in range(N):
        # Build comparison pool: all curves except i
        others = [j for j in range(N) if j != i]
        all_pts = np.vstack([curves[:, :, j] for j in others])  # ((N-1)*n_re, 2)
        curve_ids = np.repeat(others, n_re)
        ldmk_ids = np.tile(np.arange(n_re), N - 1)

        pts_cmp = all_pts.copy()
        ids_cmp = curve_ids.copy()
        ldmk_cmp = ldmk_ids.copy()

        for j in range(k):
            D = cdist(curves[:, :, i], pts_cmp)  # (n_re, M)
            # Find overall minimum
            flat_idx = np.argmin(D)
            idx_i, idx_j = np.unravel_index(flat_idx, D.shape)
            dists[i, j] = D[idx_i, idx_j]

            target = ids_cmp[idx_j]
            adjacency[i, j] = target

            Ci = curves[idx_i, :, i]
            Cj = curves[ldmk_cmp[idx_j], :, target]
            Cij[i, j, :] = [Ci[0], Ci[1], Cj[0], Cj[1]]

            # Remove this target curve from pool
            keep = ids_cmp != target
            pts_cmp = pts_cmp[keep]
            ids_cmp = ids_cmp[keep]
            ldmk_cmp = ldmk_cmp[keep]

    return Cij, dists, adjacency


def _knn_centers(
    curves: np.ndarray, k: int, N: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centroid pre-filter via KDTree, then cdist for actual distances."""
    # Compute centroids
    centroids = np.mean(curves, axis=0).T  # (N, 2)

    # Find k+1 nearest centroids (including self)
    tree = KDTree(centroids)
    _, Idx = tree.query(centroids, k=k + 1)
    Idx = Idx[:, 1:]  # discard self-match

    dists = np.zeros((N, k))
    Cij = np.zeros((N, k, 4))
    adjacency = Idx.copy()

    for i in range(N):
        for j in range(k):
            target = Idx[i, j]
            D = cdist(curves[:, :, i], curves[:, :, target])
            flat_idx = np.argmin(D)
            idx_i, idx_j = np.unravel_index(flat_idx, D.shape)
            dists[i, j] = D[idx_i, idx_j]

            Ci = curves[idx_i, :, i]
            Cj = curves[idx_j, :, target]
            Cij[i, j, :] = [Ci[0], Ci[1], Cj[0], Cj[1]]

    return Cij, dists, adjacency
