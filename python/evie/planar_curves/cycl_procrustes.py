"""
Fast cyclic Procrustes alignment using FFT.

Author: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
Python port: Claude Code
"""

import numpy as np
from dataclasses import dataclass


@dataclass
class CyclProcrustesResult:
    """Result container for cyclic Procrustes alignment."""
    X_match: np.ndarray    # X after optimal shift and rotation
    X_p_star: np.ndarray   # X after optimal shift, before rotation
    p_star: int            # 0-based index of optimal cyclic shift
    O_star: np.ndarray     # Orthogonal rotation matrix
    obj: np.ndarray        # Nuclear-norm objective for every shift


def cycl_procrustes_fft(X: np.ndarray, Y: np.ndarray) -> CyclProcrustesResult:
    """
    Fast cyclic Procrustes alignment using FFT.

    Solves the cyclic Procrustes problem by computing all circular
    cross-correlations via FFT rather than an explicit loop over shifts.
    The algorithm is O(m^2 n log n) and is particularly efficient when
    the column count m is small (2-3) and the row count n is large.

    Parameters
    ----------
    X : ndarray, shape (n, m)
        Matrix whose rows may be cyclically shifted.
    Y : ndarray, shape (n, m)
        Reference matrix (same size as X).

    Returns
    -------
    result : CyclProcrustesResult
        Named tuple containing:
        - X_match: X after optimal shift and rotation
        - X_p_star: X after optimal shift, before rotation
        - p_star: 0-based index of optimal cyclic shift
        - O_star: Orthogonal m-by-m rotation matrix
        - obj: n-by-1 vector of nuclear-norm objectives

    Notes
    -----
    - Works for any m >= 1, but most advantageous when m is small (2-3)
      and n is large (10^4 - 10^6).
    - Circular cross-correlations are evaluated with FFT per column-pair.
    - The nuclear-norm (Schatten-1) objective uses SVD at each shift.

    Examples
    --------
    >>> np.random.seed(1)
    >>> X = np.random.randn(200, 2)
    >>> Y = np.roll(X, 50, axis=0)
    >>> result = cycl_procrustes_fft(X, Y)
    >>> print(f"Optimal shift: {result.p_star}")
    """
    # Input validation
    if X.shape != Y.shape:
        raise ValueError("X and Y must have the same shape")

    n, m = X.shape

    # Compute all circular cross-correlations via FFT
    Xf = np.fft.fft(X, axis=0)  # n-by-m
    Yf = np.fft.fft(Y, axis=0)  # n-by-m

    # Allocate tensor for cross-correlation matrices C(p) = X(p)^T @ Y
    # Shape: (n, m, m) where C[p, j, k] is the (j,k) element for shift p
    C = np.zeros((n, m, m))

    # Fill C by looping over column pairs
    for j in range(m):
        # Element-wise product of j-th column of X with all columns of Y
        prod_jk = Xf[:, j:j+1] * np.conj(Yf)  # n-by-m
        # Inverse FFT gives circular cross-correlation for every shift
        corr_jk = np.real(np.fft.ifft(prod_jk, axis=0))  # n-by-m
        C[:, j, :] = corr_jk

    # Evaluate nuclear-norm objective for each shift
    obj = np.zeros(n)
    for p in range(n):
        Cp = C[p, :, :]  # m-by-m
        s = np.linalg.svd(Cp, compute_uv=False)
        obj[p] = np.sum(s)

    # Find optimal shift (0-based index)
    p_star = np.argmax(obj)

    # Build X shifted by optimal amount
    X_p_star = np.roll(X, -p_star, axis=0)

    # Orthogonal Procrustes for chosen shift
    U, _, Vt = np.linalg.svd(X_p_star.T @ Y)
    O_star = U @ Vt

    # Apply rotation
    X_match = X_p_star @ O_star

    return CyclProcrustesResult(
        X_match=X_match,
        X_p_star=X_p_star,
        p_star=p_star,
        O_star=O_star,
        obj=obj
    )
