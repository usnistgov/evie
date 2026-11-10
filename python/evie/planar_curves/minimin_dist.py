"""
Minimum distance between two finite planar point sets.

Based on algorithms from:
Toussaint & Bhattacharya, "Optimal algorithms for computing the minimum
distance between two finite planar sets," Pattern Recognition Letters, 1983.

Author: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
Python port: Claude Code
"""

import numpy as np
from scipy.spatial import ConvexHull, Delaunay


def minimin_dist(
    S1: np.ndarray,
    S2: np.ndarray,
    method: str = "brute",
) -> tuple[float, np.ndarray, np.ndarray, int, int]:
    """
    Compute the minimum Euclidean distance between two planar point sets.

    Parameters
    ----------
    S1 : ndarray, shape (n1, 2)
        First point set.
    S2 : ndarray, shape (n2, 2)
        Second point set.
    method : str, optional
        Algorithm to use:
        - ``'brute'`` (default) — O(n1*n2) vectorized brute force.
        - ``'hull'`` — Convex hull boundary reduction, then brute force.
        - ``'gabriel'`` — Gabriel graph via Delaunay triangulation.

    Returns
    -------
    d_min : float
        Minimum distance between the two sets.
    p1 : ndarray, shape (2,)
        Point in S1 achieving the minimum.
    p2 : ndarray, shape (2,)
        Point in S2 achieving the minimum.
    idx1 : int
        Index of p1 in S1.
    idx2 : int
        Index of p2 in S2.

    Examples
    --------
    >>> S1 = np.array([[0, 0], [1, 0], [0.5, 0.5]])
    >>> S2 = np.array([[3, 0], [4, 0], [3.5, 0.5]])
    >>> d, p1, p2, i1, i2 = minimin_dist(S1, S2)
    >>> d  # distance from (1,0) to (3,0)
    2.0
    """
    S1 = np.asarray(S1, dtype=float)
    S2 = np.asarray(S2, dtype=float)

    if S1.ndim != 2 or S1.shape[1] != 2:
        raise ValueError(f"S1 must be (n1, 2), got {S1.shape}")
    if S2.ndim != 2 or S2.shape[1] != 2:
        raise ValueError(f"S2 must be (n2, 2), got {S2.shape}")
    if S1.shape[0] == 0 or S2.shape[0] == 0:
        raise ValueError("Point sets cannot be empty")

    method = method.lower()
    if method == "brute":
        return _minimin_brute(S1, S2)
    elif method == "hull":
        return _minimin_hull(S1, S2)
    elif method == "gabriel":
        return _minimin_gabriel(S1, S2)
    else:
        raise ValueError(f"Unknown method '{method}'. Use 'brute', 'hull', or 'gabriel'.")


def _minimin_brute(
    S1: np.ndarray, S2: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray, int, int]:
    """Brute-force vectorized minimum distance. O(n1*n2)."""
    # ||p1 - p2||^2 = ||p1||^2 + ||p2||^2 - 2*p1·p2
    sq1 = np.sum(S1**2, axis=1)  # (n1,)
    sq2 = np.sum(S2**2, axis=1)  # (n2,)
    D_sq = sq1[:, None] + sq2[None, :] - 2.0 * (S1 @ S2.T)
    np.maximum(D_sq, 0.0, out=D_sq)

    flat_idx = np.argmin(D_sq)
    idx1, idx2 = np.unravel_index(flat_idx, D_sq.shape)
    d_min = np.sqrt(D_sq[idx1, idx2])
    return d_min, S1[idx1], S2[idx2], int(idx1), int(idx2)


def _points_on_hull_boundary(
    S: np.ndarray, hull_vertices: np.ndarray, tol: float = 1e-12
) -> np.ndarray:
    """Find indices of all points in S on the convex hull boundary."""
    n_hull = len(hull_vertices)
    on_boundary = np.zeros(S.shape[0], dtype=bool)
    on_boundary[hull_vertices] = True

    for i in range(S.shape[0]):
        if on_boundary[i]:
            continue
        P = S[i]
        for e in range(n_hull):
            A = S[hull_vertices[e]]
            B = S[hull_vertices[(e + 1) % n_hull]]
            if _point_on_segment(P, A, B, tol):
                on_boundary[i] = True
                break

    return np.where(on_boundary)[0]


def _point_on_segment(
    P: np.ndarray, A: np.ndarray, B: np.ndarray, tol: float
) -> bool:
    """Check if point P lies on segment AB."""
    AB = B - A
    AP = P - A
    cross = AB[0] * AP[1] - AB[1] * AP[0]
    len_AB = np.sqrt(AB @ AB)

    if len_AB < tol:
        return np.sqrt(AP @ AP) < tol

    if abs(cross) > tol * len_AB:
        return False

    # Parameter t where P = A + t*AB
    if abs(AB[0]) > abs(AB[1]):
        t = AP[0] / AB[0]
    else:
        t = AP[1] / AB[1]

    return -tol <= t <= 1.0 + tol


def _minimin_hull(
    S1: np.ndarray, S2: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray, int, int]:
    """Convex hull reduction + brute force on boundary points."""
    if S1.shape[0] <= 3 or S2.shape[0] <= 3:
        return _minimin_brute(S1, S2)

    try:
        hull1 = ConvexHull(S1)
        hull2 = ConvexHull(S2)
    except Exception:
        return _minimin_brute(S1, S2)

    b1_idx = _points_on_hull_boundary(S1, hull1.vertices)
    b2_idx = _points_on_hull_boundary(S2, hull2.vertices)

    B1 = S1[b1_idx]
    B2 = S2[b2_idx]

    d_min, _, _, bi1, bi2 = _minimin_brute(B1, B2)
    idx1 = int(b1_idx[bi1])
    idx2 = int(b2_idx[bi2])
    return d_min, S1[idx1], S2[idx2], idx1, idx2


def _minimin_gabriel(
    S1: np.ndarray, S2: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray, int, int]:
    """Gabriel graph based minimum distance via Delaunay triangulation."""
    n1 = S1.shape[0]

    if n1 + S2.shape[0] <= 4:
        return _minimin_brute(S1, S2)

    S = np.vstack([S1, S2])
    n = S.shape[0]

    try:
        tri = Delaunay(S)
    except Exception:
        return _minimin_brute(S1, S2)

    # Extract unique edges from simplices
    simplices = tri.simplices
    edges = np.vstack([
        simplices[:, [0, 1]],
        simplices[:, [1, 2]],
        simplices[:, [0, 2]],
    ])
    edges = np.sort(edges, axis=1)
    edges = np.unique(edges, axis=0)

    # Gabriel filter: edge (i,j) kept iff no point k inside the diametral circle
    gabriel_mask = np.ones(edges.shape[0], dtype=bool)
    for e_idx in range(edges.shape[0]):
        i, j = edges[e_idx]
        center = (S[i] + S[j]) / 2.0
        radius_sq = np.sum((S[i] - S[j]) ** 2) / 4.0

        for k in range(n):
            if k == i or k == j:
                continue
            if np.sum((S[k] - center) ** 2) < radius_sq - 1e-12:
                gabriel_mask[e_idx] = False
                break

    gabriel_edges = edges[gabriel_mask]

    # Cross-set edges: one endpoint in S1 (< n1), other in S2 (>= n1)
    in_S1 = gabriel_edges < n1
    in_S2 = gabriel_edges >= n1
    cross_mask = (in_S1[:, 0] & in_S2[:, 1]) | (in_S2[:, 0] & in_S1[:, 1])
    cross_edges = gabriel_edges[cross_mask]

    if cross_edges.shape[0] == 0:
        return _minimin_brute(S1, S2)

    dists = np.sqrt(np.sum((S[cross_edges[:, 0]] - S[cross_edges[:, 1]]) ** 2, axis=1))
    min_idx = np.argmin(dists)
    d_min = dists[min_idx]
    i_global, j_global = cross_edges[min_idx]

    if i_global < n1:
        idx1, idx2 = int(i_global), int(j_global - n1)
    else:
        idx1, idx2 = int(j_global), int(i_global - n1)

    return d_min, S1[idx1], S2[idx2], idx1, idx2
