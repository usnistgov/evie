"""
SPD (Symmetric Positive Definite) manifold operations.

Implements intrinsic mean, PGA, and log/exp maps on the SPD manifold.

Author: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
Python port: Claude Code
"""

import numpy as np
from typing import Optional, Tuple
from dataclasses import dataclass


def _upper_tri_indices(n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Column-major upper-triangular row/col indices for an n-by-n matrix.

    For each column ``c`` (``0..n-1``), emits the rows ``0..c``.  The result
    enumerates ``[(0,0), (0,1), (1,1), (0,2), (1,2), (2,2), ...]`` —
    matching the convention used by :func:`spd_vec`.
    """
    rows = np.concatenate([np.arange(c + 1) for c in range(n)])
    cols = np.concatenate([np.full(c + 1, c) for c in range(n)])
    return rows, cols


def spd_vec(P: np.ndarray) -> np.ndarray:
    """Vectorize a symmetric matrix (or stack of them) along the upper triangle.

    Both single-matrix and batched inputs are supported so the same primitive
    can be used per-sample (e.g. when constructing a single tangent vector for
    :func:`SPD_exp`) and across an SRQD ensemble (inside :func:`SPD_PGA`).

    Parameters
    ----------
    P : ndarray
        Either a single symmetric matrix of shape ``(n, n)`` or a stack of
        them of shape ``(N, n, n)``.

    Returns
    -------
    vec : ndarray
        - If ``P.ndim == 2``: shape ``(n*(n+1)/2,)``.
        - If ``P.ndim == 3``: shape ``(N, n*(n+1)/2)``.

    Notes
    -----
    Order is column-major over the upper triangle:
    ``[P[0,0], P[0,1], P[1,1], P[0,2], P[1,2], P[2,2], ...]``.
    """
    P = np.asarray(P)
    if P.ndim == 2:
        n = P.shape[0]
        rows, cols = _upper_tri_indices(n)
        return P[rows, cols]
    if P.ndim == 3:
        _, n, _ = P.shape
        rows, cols = _upper_tri_indices(n)
        return P[:, rows, cols]
    raise ValueError(
        f"spd_vec expects a 2-D matrix or 3-D batch; got ndim={P.ndim}."
    )


def spd_unvec(vec: np.ndarray, n: int) -> np.ndarray:
    """Reconstruct a symmetric matrix (or stack of them) from vectorized form.

    Inverse of :func:`spd_vec`.  Both per-sample (1-D) and batched (2-D)
    inputs are accepted so external callers that produce normal coordinates
    via :func:`SPD_PGA` can map them back through :func:`SPD_exp`.

    Parameters
    ----------
    vec : ndarray
        Either a single vector of shape ``(n*(n+1)/2,)`` or a stack of them
        of shape ``(N, n*(n+1)/2)``.
    n : int
        Size of the reconstructed matrix.

    Returns
    -------
    P : ndarray
        - If ``vec.ndim == 1``: shape ``(n, n)``.
        - If ``vec.ndim == 2``: shape ``(N, n, n)``.
    """
    vec = np.asarray(vec)
    rows, cols = _upper_tri_indices(n)
    if vec.ndim == 1:
        P = np.zeros((n, n), dtype=vec.dtype)
        P[rows, cols] = vec
        # Symmetrize — mirror upper triangle into the lower
        P[cols, rows] = vec
        return P
    if vec.ndim == 2:
        N = vec.shape[0]
        P = np.zeros((N, n, n), dtype=vec.dtype)
        P[:, rows, cols] = vec
        P[:, cols, rows] = vec
        return P
    raise ValueError(
        f"spd_unvec expects a 1-D vector or 2-D batch; got ndim={vec.ndim}."
    )


def spd_svec(A: np.ndarray) -> np.ndarray:
    """Isometric vectorization of a symmetric matrix (or stack of them).

    Twin of the MATLAB ``spd_svec``.  The same upper-triangle order as
    :func:`spd_vec`, with each off-diagonal entry multiplied by sqrt(2), so
    that ``svec(A) . svec(B) = trace(A B)``: the Euclidean norm of the vector
    is the Frobenius norm of the matrix, which :func:`spd_vec` does not
    preserve.  Applied to a whitened tangent vector at P0 (see
    :func:`SPD_PGA`), this gives normal coordinates for the affine-invariant
    metric.

    Parameters
    ----------
    A : ndarray, shape (n, n) or (N, n, n)

    Returns
    -------
    vec : ndarray, shape (n*(n+1)/2,) or (N, n*(n+1)/2)
    """
    A = np.asarray(A)
    if A.ndim not in (2, 3):
        raise ValueError(
            f"spd_svec expects a 2-D matrix or 3-D batch; got ndim={A.ndim}."
        )
    n = A.shape[-1]
    rows, cols = _upper_tri_indices(n)
    weights = np.where(rows == cols, 1.0, np.sqrt(2.0))
    return A[..., rows, cols] * weights


def SPD_log(P: np.ndarray, D: np.ndarray) -> np.ndarray:
    """
    Logarithm map on the SPD manifold.

    Computes the tangent vector at P pointing towards D.

    Parameters
    ----------
    P : ndarray, shape (n, n)
        Base SPD matrix.
    D : ndarray, shape (n, n)
        Target SPD matrix.

    Returns
    -------
    S : ndarray, shape (n, n)
        Tangent vector at P (symmetric matrix).
    """
    # SVD of base point
    U, Lambda, _ = np.linalg.svd(P)
    G = U @ np.diag(np.sqrt(Lambda))
    G_inv = np.diag(1.0 / np.sqrt(Lambda)) @ U.T

    # Transform target to identity
    Y = G_inv @ D @ G_inv.T

    # Force symmetry
    Y = 0.5 * (Y + Y.T)

    # SVD of transformed target
    V, Sigma, _ = np.linalg.svd(Y)

    # Logarithm
    S0 = (G @ V) @ np.diag(np.log(Sigma)) @ (G @ V).T

    # Force symmetry
    S = 0.5 * (S0 + S0.T)

    return S


def _batched_SPD_log(P0: np.ndarray, D_batch: np.ndarray) -> np.ndarray:
    """
    Batched SPD logarithm: N independent SPD_log evaluations sharing base P0.

    Pulls the SVD of P0 out of the per-sample work (it does not depend on the
    target) and replaces the per-sample LAPACK calls with batched ones.  The
    N (n, n) decompositions are still independent — only Python overhead is
    removed.

    Parameters
    ----------
    P0 : ndarray, shape (n, n)
        Base SPD matrix.
    D_batch : ndarray, shape (N, n, n)
        Batch of target SPD matrices.

    Returns
    -------
    S_batch : ndarray, shape (N, n, n)
        Tangent vectors at P0 pointing toward each D[k], symmetrized.
    """
    # Once-only SVD of P0 (was redundantly recomputed N times in the loop).
    Up, Lam, _ = np.linalg.svd(P0)
    sqrtLam = np.sqrt(Lam)
    G = Up * sqrtLam                                  # (n, n) == Up @ diag(sqrtLam)
    G_inv = (Up / sqrtLam).T                          # (n, n) == diag(1/sqrtLam) @ Up.T

    # Transform every target to the identity:  Y_k = G_inv D_k G_inv.T
    # (n,n) @ (N,n,n) @ (n,n) broadcasts cleanly.
    Y = G_inv @ D_batch @ G_inv.T
    Y = 0.5 * (Y + Y.transpose(0, 2, 1))              # symmetrize

    # Batched SVD of the (N, n, n) transformed targets.
    V, Sigma, _ = np.linalg.svd(Y)                    # V: (N,n,n), Sigma: (N,n)
    log_sigma = np.log(Sigma)                         # (N, n)

    # S0_k = (G V_k) diag(log Sigma_k) (G V_k).T  -- per-sample
    GV = G @ V                                        # (N, n, n) via broadcast on G
    S0 = (GV * log_sigma[:, None, :]) @ GV.transpose(0, 2, 1)
    S = 0.5 * (S0 + S0.transpose(0, 2, 1))            # symmetrize

    return S


def SPD_exp(t: float, P: np.ndarray, S: np.ndarray) -> np.ndarray:
    """
    Exponential map on the SPD manifold.

    Computes the SPD matrix reached by moving from P in direction S.

    Parameters
    ----------
    t : float
        Step size along geodesic.
    P : ndarray, shape (n, n)
        Base SPD matrix.
    S : ndarray, shape (n, n)
        Tangent vector at P (symmetric matrix).

    Returns
    -------
    D : ndarray, shape (n, n)
        Resulting SPD matrix.
    """
    # SVD of base point
    U, Lambda, _ = np.linalg.svd(P)
    G = U @ np.diag(np.sqrt(Lambda))
    G_inv = np.diag(1.0 / np.sqrt(Lambda)) @ U.T

    # Transform tangent to identity
    Y = G_inv @ S @ G_inv.T

    # Force symmetry
    Y = 0.5 * (Y + Y.T)

    # Eigendecomposition (for exp map, eig is more appropriate than svd)
    Sigma, V = np.linalg.eigh(Y)

    # Exponential
    D0 = (G @ V) @ np.diag(np.exp(t * Sigma)) @ (G @ V).T

    # Force symmetry
    D = 0.5 * (D0 + D0.T)

    return D


def dist_SPD(P: np.ndarray, D: np.ndarray) -> np.ndarray:
    """
    Affine-invariant Riemannian distance from one SPD matrix to many.

    Twin of the MATLAB ``dist_SPD``:

        d(P, Q) = || log(P^-1/2 Q P^-1/2) ||_F = sqrt( sum_i log(lambda_i)^2 ),

    with lambda_i the eigenvalues of P^-1/2 Q P^-1/2.  This is the metric the
    SPD log and exp maps here are built on.  It is invariant under any
    congruence Q -> A Q A' applied to both arguments, so it needs no base
    point and no chart.

    Parameters
    ----------
    P : ndarray, shape (n, n)
        Reference SPD matrix.
    D : ndarray, shape (n, n, N) or (n, n)
        SPD matrices, stacked along the LAST axis as ``SRQDResult.P`` is.

    Returns
    -------
    d : ndarray, shape (N,)
        Distances (not squared).

    Raises
    ------
    ValueError
        If a matrix of ``D`` is not positive definite, where a logarithm does
        not exist.
    """
    P = np.asarray(P, dtype=float)
    D = np.asarray(D, dtype=float)
    if D.ndim == 2:
        D = D[:, :, None]
    n = P.shape[0]
    if P.shape != (n, n) or D.ndim != 3 or D.shape[:2] != (n, n):
        raise ValueError(f"dist_SPD needs P (n, n) and D (n, n, N); "
                         f"got {P.shape} and {D.shape}.")

    # Whiten by P once, as MATLAB does: Y_k = G_inv D_k G_inv' has the
    # eigenvalues of P^-1/2 D_k P^-1/2.
    U, lam, _ = np.linalg.svd(P)
    G_inv = (U / np.sqrt(lam)).T                       # diag(1/sqrt(lam)) U'
    Y = G_inv @ np.moveaxis(D, -1, 0) @ G_inv.T        # (N, n, n)
    Y = 0.5 * (Y + Y.transpose(0, 2, 1))
    ev = np.linalg.eigvalsh(Y)                         # (N, n)
    bad = np.flatnonzero(np.any(ev <= 0, axis=1))
    if bad.size:
        raise ValueError(f"dist_SPD: D[:, :, {int(bad[0])}] is not positive "
                         "definite.")
    return np.sqrt(np.sum(np.log(ev) ** 2, axis=1))


def SPD_intrinsicmean(
    X: np.ndarray,
    tol: float = 1e-8,
    max_iter: int = 1000,
    verbose: bool = True
) -> np.ndarray:
    """
    Compute the intrinsic (Karcher) mean of SPD matrices.

    Parameters
    ----------
    X : ndarray, shape (n, n, N)
        Array of SPD matrices.
    tol : float, optional
        Convergence tolerance. Default 1e-8.
    max_iter : int, optional
        Maximum iterations. Default 1000.
    verbose : bool, optional
        Print convergence info. Default True.

    Returns
    -------
    P0 : ndarray, shape (n, n)
        Intrinsic mean SPD matrix.
    """
    n, _, N = X.shape

    # Initialize with identity
    P0 = np.eye(n)

    # Batch axis first for vectorized log maps: (n, n, N) -> (N, n, n).
    X_batch = np.ascontiguousarray(np.moveaxis(X, -1, 0))

    if verbose:
        print("Computing Karcher mean...")
        print("-----||V||_g History-----")

    V_norm = np.inf
    iter_count = 0

    while V_norm >= tol and iter_count < max_iter:
        # Batched log map: replaces a Python for-loop of N SPD_log calls and
        # also amortizes the once-per-iter SVD of P0 across all samples.
        Log_batch = _batched_SPD_log(P0, X_batch)     # (N, n, n)

        # Mean tangent vector (average over the batch axis)
        V = Log_batch.mean(axis=0)

        # Force symmetry
        V = 0.5 * (V + V.T)

        # Update P0 by exponential map
        P0 = SPD_exp(1, P0, V)

        V_norm = np.linalg.norm(V, 'fro')

        if verbose:
            print(f"||V||_g = {V_norm:.6e}")

        iter_count += 1

    if iter_count >= max_iter and verbose:
        print(f"WARNING: Max iterations reached. Tangent norm = {V_norm:.6e}")

    return P0


@dataclass
class SPD_PGAResult:
    """Result container for SPD Principal Geodesic Analysis."""
    U_r: np.ndarray        # Principal directions
    Sigma: np.ndarray      # Singular values
    spd_coords: np.ndarray # SPD normal coordinates l_q (r x N)
    PGA_matrix: np.ndarray # Scaled PGA matrix


def SPD_PGA(
    X0: np.ndarray,
    X: np.ndarray,
    r: int,
    sample_idx: Optional[np.ndarray] = None,
    verbose: bool = True
) -> SPD_PGAResult:
    """
    Principal Geodesic Analysis on the SPD manifold.

    Parameters
    ----------
    X0 : ndarray, shape (n, n)
        Base SPD matrix (intrinsic mean).
    X : ndarray, shape (n, n, N)
        Array of SPD matrices.
    r : int
        Number of principal components to retain.
    sample_idx : ndarray, optional
        Boolean or index array selecting samples for SVD.
    verbose : bool, optional
        Print progress info. Default True.

    Returns
    -------
    result : SPD_PGAResult
        Contains:
        - U_r: Principal directions
        - Sigma: Singular values
        - spd_coords: Normal coordinates (r x N), written l_q in the paper
        - PGA_matrix: Scaled PGA matrix

    Notes
    -----
    The coordinates are normal coordinates at X0 for the affine-invariant
    metric.  Each sample's tangent vector is whitened by the symmetric
    X0^(-1/2), giving ``log(X0^-1/2 X_k X0^-1/2)``, and vectorized
    isometrically by :func:`spd_svec`.  That map is an isometry from the
    tangent space at X0 onto Euclidean space, so with every direction kept
    (``r = n(n+1)/2``) the Euclidean norm of a sample's coordinates is its
    geodesic distance from X0, which is what :func:`dist_SPD` returns.  The
    symmetric root makes the frame canonical: it does not depend on the sign
    conventions of an eigen- or singular-value solver.
    """
    n, _, N = X.shape

    if sample_idx is None:
        sample_idx = np.ones(N, dtype=bool)
    if verbose:
        print(f"Computing SPD tPCA with all {int(np.sum(sample_idx))} samples...")

    # Normal coordinates at X0: whiten, take the matrix log, vectorize
    # isometrically.  (vec_dim, N) so the PGA SVD acts column-wise, as in the
    # MATLAB pipeline.
    X_batch = np.ascontiguousarray(np.moveaxis(X, -1, 0))                 # (N, n, n)
    w0, V0 = np.linalg.eigh(0.5 * (X0 + X0.T))
    isq = (V0 / np.sqrt(w0)) @ V0.T                                       # X0^(-1/2), symmetric
    Z = isq @ X_batch @ isq
    Z = 0.5 * (Z + Z.transpose(0, 2, 1))
    lam, Q = np.linalg.eigh(Z)                                            # (N, n), (N, n, n)
    W = (Q * np.log(lam)[:, None, :]) @ Q.transpose(0, 2, 1)              # log(Z_k)
    Delta = spd_svec(W).T                                                 # (vec_dim, N)

    # Scale factor
    n_selected = np.sum(sample_idx)
    PGA_matrix = Delta[:, sample_idx] / np.sqrt(n_selected - 1)

    # SVD on selected samples
    U, S, _ = np.linalg.svd(PGA_matrix, full_matrices=False)

    # Reduced basis
    U_r = U[:, :r]
    Sigma = S[:r]

    # Normal coordinates for all samples
    T = U_r.T @ Delta

    return SPD_PGAResult(U_r=U_r, Sigma=Sigma, spd_coords=T, PGA_matrix=PGA_matrix)
