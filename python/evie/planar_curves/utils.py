"""
Utility functions for planar curve processing.

Author: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
Python port: Claude Code
"""

import numpy as np
from typing import Optional


def polygon_centroid(curve: np.ndarray) -> np.ndarray:
    """
    Centroid of a closed polygon using the signed shoelace formula.

    This is the area centroid, not the mean of the vertices -- the two differ
    whenever the vertices are unevenly spaced along the boundary, which is the
    normal case for a traced contour.

    Parameters
    ----------
    curve : ndarray, shape (m, 2)
        Closed polygon vertices as (x, y).  The closing vertex may be present
        or absent; ``np.roll`` wraps either way.

    Returns
    -------
    centroid : ndarray, shape (2,)
        Falls back to the vertex mean for a degenerate polygon (``|A| < 1e-12``,
        i.e. collinear or zero-area), where the shoelace centroid is undefined.

    Notes
    -----
    The signed area keeps its sign deliberately: it cancels between numerator
    and denominator, so the result is independent of winding direction and no
    ``abs()`` is needed.

    Promoted from ``notebooks/07_tda_bifiltration.ipynb`` so the notebook and
    ``scripts/rank_ebsd_betti.py`` share one implementation.  Callers working
    from ``evie.ebsd.grain_boundaries`` get **pixel** coordinates -- multiply by
    ``(dx, dy)`` from ``OrientationMap.step`` (which is stored ``(dy, dx)``) to
    reach physical units.
    """
    x, y = curve[:, 0], curve[:, 1]
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    A = 0.5 * cross.sum()
    if abs(A) < 1e-12:
        return curve.mean(axis=0)
    cx = np.sum((x + np.roll(x, -1)) * cross) / (6 * A)
    cy = np.sum((y + np.roll(y, -1)) * cross) / (6 * A)
    return np.array([cx, cy])


def unique_points(P: np.ndarray, tol: float = 1e-10) -> tuple[np.ndarray, int, int]:
    """
    Remove duplicate points from a planar landmark set (all-pairs).

    Streams candidate points against the kept set rather than materializing
    the full M-by-M distance matrix, so memory is O(M*D) instead of O(M^2).
    Time is O(M*K) where K is the final unique count.  See ``unique_lndmk``
    for an O(M) consecutive-only alternative that is preferable for curve
    data.

    Parameters
    ----------
    P : ndarray, shape (M, D)
        Ordered landmarks.
    tol : float, optional
        Absolute Euclidean distance tolerance for duplicate detection.
        Default 1e-10.

    Returns
    -------
    P_unique : ndarray, shape (N, D)
        Unique landmarks (N <= M).
    n : int
        Number of unique landmarks retained.
    n_removed : int
        Number of duplicate landmarks removed.

    Examples
    --------
    >>> P = np.array([[0, 0], [1, 0], [1, 0], [2, 0], [0, 0]])
    >>> P_unique, n, removed = unique_points(P)
    >>> print(n)
    3
    """
    n0 = P.shape[0]
    if n0 <= 1:
        return P.copy(), n0, 0

    # Pre-allocate kept-points buffer at worst-case size.  Cheaper than
    # growing dynamically inside the loop.
    P_kept = np.empty_like(P)
    P_kept[0] = P[0]
    n_kept = 1

    keep = np.zeros(n0, dtype=bool)
    keep[0] = True

    for i in range(1, n0):
        # Distance from P[i] to all previously kept points.  Never a full
        # n0-by-n0 matrix.
        d = np.linalg.norm(P_kept[:n_kept] - P[i], axis=1)
        if d.min() > tol:
            P_kept[n_kept] = P[i]
            n_kept += 1
            keep[i] = True

    P_unique = P[keep]
    return P_unique, int(n_kept), int(n0 - n_kept)


def unique_arc(P: np.ndarray, tol: float) -> tuple[np.ndarray, int, int]:
    """
    Remove landmarks that are too close in arc-length.

    Only consecutive near-duplicates are removed. Non-consecutive
    coincident points are not affected.

    Parameters
    ----------
    P : ndarray, shape (M, D)
        Ordered landmarks (D >= 2; arc-length dedup is dimension-generic).
    tol : float
        Relative tolerance. Segments whose normalized length is <= tol
        are removed.

    Returns
    -------
    P_unique : ndarray, shape (N, D)
        Filtered landmarks (N <= M).
    n_unique : int
        Number of retained landmarks.
    n_removed : int
        Number of removed landmarks.

    Examples
    --------
    >>> P = np.array([[0, 0], [1e-8, 0], [1, 0], [2, 0]])
    >>> P_out, n, removed = unique_arc(P, 1e-6)
    >>> print(n)
    3
    """
    dt0 = np.linalg.norm(np.diff(P, axis=0), axis=1)
    dt = dt0 / dt0.max()
    keep = np.concatenate(([True], dt > tol))
    P_unique = P[keep]
    return P_unique, P_unique.shape[0], int(np.sum(~keep))


def unique_lndmk(
    P: np.ndarray,
    method: str = "arc",
    tol: Optional[float] = None,
) -> tuple[np.ndarray, int, int]:
    """
    Remove duplicate landmarks from an ordered point set.

    The default method is ``'arc'`` (consecutive arc-length filtering,
    O(M) time and memory) — appropriate for 1-D submanifolds (curves),
    which is the primary use case in this codebase.  Use ``'pairwise'``
    only when non-consecutive duplicates must be caught.

    Parameters
    ----------
    P : ndarray, shape (M, D)
        Ordered landmarks.
    method : str, optional
        ``'arc'`` (default) — O(M) consecutive arc-length filtering with
        relative tolerance (default 1e-7).
        ``'pairwise'`` — all-pairs deduplication with absolute Euclidean
        tolerance (default 1e-10).  Memory is O(M*D); see ``unique_points``.
    tol : float, optional
        Tolerance. Default 1e-7 for 'arc'; default 1e-10 for 'pairwise'.

    Returns
    -------
    P_unique : ndarray
        Retained landmarks.
    n_unique : int
        Number of retained landmarks.
    n_removed : int
        Number of removed landmarks.

    Notes
    -----
    Default changed from ``'pairwise'`` to ``'arc'`` in v1.1.1.  The
    previous pairwise default formed an O(M^2) distance matrix and OOMed
    on smaller machines for large landmark counts; ``'pairwise'`` has also
    been rewritten to stream without the full matrix, but ``'arc'`` is
    cheaper and the right semantics for curves regardless.

    Examples
    --------
    >>> P = np.array([[0, 0], [1e-12, 0], [1, 0], [2, 0]])
    >>> P_out, n, removed = unique_lndmk(P)            # arc default
    >>> P_out, n, removed = unique_lndmk(P, 'pairwise')  # all-pairs
    """
    method = method.lower()
    if method == "arc":
        if tol is None:
            tol = 1e-7
        return unique_arc(P, tol)
    elif method == "pairwise":
        if tol is None:
            tol = 1e-10
        return unique_points(P, tol=tol)
    else:
        raise ValueError(f"Unknown method '{method}'. Use 'arc' or 'pairwise'.")


def gauss_legendre(n: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute Gauss-Legendre quadrature nodes and weights on [-1, 1].

    The rule is exact for polynomials of degree up to 2*n - 1.

    Parameters
    ----------
    n : int
        Number of quadrature nodes.

    Returns
    -------
    xi : ndarray, shape (n,)
        Quadrature nodes.
    wi : ndarray, shape (n,)
        Quadrature weights.

    Examples
    --------
    >>> xi, wi = gauss_legendre(5)
    >>> integral = np.sum(wi * np.sin(xi))  # Approximate integral of sin(x) on [-1,1]
    """
    if n <= 0:
        raise ValueError("n must be a positive integer")

    # Build the symmetric tridiagonal Jacobi matrix
    k = np.arange(1, n)
    beta_n = k / np.sqrt(4 * k**2 - 1)
    T_n = np.diag(beta_n, 1) + np.diag(beta_n, -1)

    # Eigenvalues are the nodes, eigenvectors give the weights
    eigenvalues, eigenvectors = np.linalg.eigh(T_n)
    xi = eigenvalues
    wi = 2 * eigenvectors[0, :]**2

    return xi, wi
