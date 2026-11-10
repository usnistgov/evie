"""
Affine standardization of landmark sets using polar decomposition.

Author: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
Python port: Claude Code
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class AffineTransResult:
    """Result container for affine transformation."""
    X_la: np.ndarray       # LA-standardized landmarks
    X_pol: np.ndarray      # Polar-standardized landmarks
    M: np.ndarray          # Linear-affine transformation matrix
    b: np.ndarray          # Center of mass
    P: np.ndarray          # Polar decomposition matrix
    evals: np.ndarray      # Singular values (eigenvalues of covariance)


def affine_trans(X: np.ndarray, w: Optional[np.ndarray] = None) -> AffineTransResult:
    """
    Compute affine standardization of a landmark set.

    Parameters
    ----------
    X : ndarray, shape (n, m)
        Landmark coordinates. Rows are points, columns are coordinates.
    w : ndarray, shape (n,), optional
        Weight vector summing to 1. Default: uniform (1/n)*ones(n).

    Returns
    -------
    result : AffineTransResult
        - X_la: LA-standardized landmarks (V from SVD)
        - X_pol: Polar-standardized landmarks (R^T from polar decomposition)
        - M: Linear-affine transformation matrix
        - b: Weighted center of mass (1-by-m vector)
        - P: Polar decomposition matrix (U @ Sigma @ U^T)
        - evals: Singular values of (weighted) centered data

    Notes
    -----
    - affine_trans(X) is identical to affine_trans(X, (1/n)*ones(n)).
    - The weighted SVD computes svd(diag(sqrt(n*w)) * (X - b)) so that
      uniform weights recover the unweighted SVD exactly.
    - Implements standardization from "Separable Shape Tensors..." (Grey, 2022).

    Examples
    --------
    >>> X = np.random.randn(50, 2)
    >>> result = affine_trans(X)
    >>> # Weighted version (identical for uniform weights):
    >>> result_w = affine_trans(X, (1/50)*np.ones(50))
    """
    n, p = X.shape

    # Default: uniform weights
    if w is None:
        w = np.full(n, 1.0 / n)

    # Weighted centroid
    b = w @ X

    # Center the data
    X_centered = X - b

    # Weighted SVD: svd(sqrt(n*W) * (X - b))
    # Factor sqrt(n*w_i) ensures uniform w=1/n gives identity scaling,
    # recovering the unweighted SVD exactly.
    sqrt_nw = np.sqrt(n * w)
    X_weighted = sqrt_nw[:, np.newaxis] * X_centered

    # Thin SVD of transposed weighted data
    U, Sigma, Vt = np.linalg.svd(X_weighted.T, full_matrices=False)

    # Extract the p-by-p portion
    U = U[:, :p]
    Sigma_diag = Sigma[:p]
    V = Vt[:p, :].T  # n-by-p

    evals = Sigma_diag

    # Compute LA transformation matrix
    M = np.diag(Sigma_diag) @ U.T

    # Compute polar decomposition matrix P = U @ Sigma @ U^T
    P = U @ np.diag(Sigma_diag) @ U.T

    # Rotation matrix R = U @ V^T
    R = U @ Vt[:p, :]

    # LA-standardized landmarks: V (the right singular vectors)
    X_la = V

    # Polar-standardized landmarks: R^T
    X_pol = R.T

    return AffineTransResult(
        X_la=X_la,
        X_pol=X_pol,
        M=M,
        b=b,
        P=P,
        evals=evals
    )
