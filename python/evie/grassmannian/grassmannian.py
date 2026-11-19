"""
Grassmannian manifold operations for Gr(p, n).

Implements intrinsic mean, PGA, and log/exp maps on the Grassmannian.  The
representative dimension p is the ambient embedding dimension of the curves
(p=2 for planar shapes on Gr(2, n), p=3 for space curves on Gr(3, n)); all
routines are written generically in p.

Author: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
Python port: Claude Code
"""

import warnings

import numpy as np
import scipy.linalg as sla
from typing import List, Optional, Tuple
from dataclasses import dataclass


def procrustes_match(Y: np.ndarray, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Procrustes alignment of Y to X.

    Parameters
    ----------
    Y : ndarray, shape (n, m)
        Matrix to be aligned.
    X : ndarray, shape (n, m)
        Target matrix.

    Returns
    -------
    Y_aligned : ndarray, shape (n, m)
        Y after optimal rotation.
    R : ndarray, shape (m, m)
        Rotation matrix applied.
    """
    # SVD of Y^T @ X
    U, _, Vt = np.linalg.svd(Y.T @ X, full_matrices=False)
    R = U @ Vt
    Y_aligned = Y @ R
    return Y_aligned, R


def Gr_log(X: np.ndarray, Y: np.ndarray, align: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute the logarithm map on the Grassmannian with optional Procrustes alignment.

    Parameters
    ----------
    X : ndarray, shape (n, p)
        Base point on the Grassmannian.
    Y : ndarray, shape (n, p)
        Target point on the Grassmannian.
    align : bool, optional
        If True, align Y to X via Procrustes. Default True.

    Returns
    -------
    H : ndarray, shape (n, p)
        Tangent vector at X pointing towards Y.
    Y_aligned : ndarray, shape (n, p)
        Aligned version of Y (same as Y if align=False).

    Notes
    -----
    The logarithm map computes the tangent vector H at X such that
    Gr_exp(1, X, H) ≈ Y.
    """
    if align:
        Y_aligned, _ = procrustes_match(Y, X)
    else:
        Y_aligned = Y.copy()

    # Projection to horizontal space:
    #   Delta = (I - X X.T) Y = Y - X (X.T Y)
    # The right-hand form keeps the n x n projector implicit, replacing an
    # O(n^2) materialization + (n,n)@(n,p) matmul with two O(n*p^2) matmuls
    # via the Gram-style intermediate X.T @ Y_aligned (p x p, p=2 here).
    Delta = Y_aligned - X @ (X.T @ Y_aligned)

    # SVD of projected difference
    U, S, Vt = np.linalg.svd(Delta, full_matrices=False)

    # Clamp singular values to [-1, 1] for numerical stability
    S = np.clip(S, -1, 1)

    # Tangent vector via arcsin of singular values
    H = U @ np.diag(np.arcsin(S)) @ Vt

    return H, Y_aligned


def _batched_Gr_log(
    X0: np.ndarray,
    Y_batch: np.ndarray,
    align: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Batched Grassmannian logarithm: N independent Gr_log evaluations.

    Replaces a Python ``for i in range(N)`` over ``Gr_log(X0, Y[i])`` with
    NumPy / LAPACK batched primitives (``np.linalg.svd``, ``@``) that loop
    in C over the leading batch axis.  The N samples are still mathematically
    independent — each (n, p) SVD is decomposed separately — only the Python
    interpreter overhead between calls is removed.

    Parameters
    ----------
    X0 : ndarray, shape (n, p)
        Base point on the Grassmannian (Stiefel representative).
    Y_batch : ndarray, shape (N, n, p)
        Batch of target Stiefel representatives.  C-contiguous preferred.
    align : bool, optional
        Apply per-sample Procrustes alignment before the log map.  Default True.

    Returns
    -------
    H_batch : ndarray, shape (N, n, p)
        Tangent vectors at X0 pointing toward each Y[k].
    Y_aligned_batch : ndarray, shape (N, n, p)
        Aligned versions of the inputs (same as ``Y_batch`` if ``align=False``).

    Notes
    -----
    Bit-equivalent to the serial loop modulo possible sign conventions on
    singular vectors, which cancel in the products ``U @ Vt`` (Procrustes
    rotation) and ``U @ diag(arcsin S) @ Vt`` (tangent vector).
    """
    if align:
        # Per-sample Procrustes: SVD of Y_k.T @ X0  -- (N, p, p) batch SVD
        YtX = np.einsum('njk,jl->nkl', Y_batch, X0)
        Up, _, Vtp = np.linalg.svd(YtX, full_matrices=False)
        R = Up @ Vtp                                  # (N, p, p)
        Y_aligned = Y_batch @ R                       # (N, n, p)
    else:
        Y_aligned = Y_batch.copy()

    # Projection to horizontal space, per sample:
    #   Delta_k = Y_k - X0 (X0.T Y_k)
    # X0 (n, p) broadcasts against the (N, p, p) intermediate.
    XtY = np.einsum('jk,njl->nkl', X0, Y_aligned)     # (N, p, p)
    Delta = Y_aligned - X0 @ XtY                      # (N, n, p)

    # Batched (n, p) SVDs -- one LAPACK gufunc call.
    U, S, Vt = np.linalg.svd(Delta, full_matrices=False)
    S = np.clip(S, -1.0, 1.0)

    # H_k = U_k diag(arcsin S_k) Vt_k, vectorized:
    arcsinS = np.arcsin(S)                            # (N, p)
    H = (U * arcsinS[:, None, :]) @ Vt                # (N, n, p)

    return H, Y_aligned


def Gr_exp(t: float, X: np.ndarray, H: np.ndarray) -> np.ndarray:
    """
    Compute the exponential map on the Grassmannian.

    Parameters
    ----------
    t : float
        Step size along the geodesic.
    X : ndarray, shape (n, p)
        Base point on the Grassmannian.
    H : ndarray, shape (n, p)
        Tangent vector at X.

    Returns
    -------
    Y : ndarray, shape (n, p)
        Point on the Grassmannian reached after moving distance t along H.
    """
    # SVD of tangent vector
    U, S, Vt = np.linalg.svd(H, full_matrices=False)
    V = Vt.T

    # Compute exponential
    cos_tS = np.diag(np.cos(t * S))
    sin_tS = np.diag(np.sin(t * S))

    Y = np.hstack([X @ V, U]) @ np.vstack([cos_tS, sin_tS]) @ Vt

    return Y


def dGr_np(P1: np.ndarray, P2: np.ndarray) -> float:
    """
    Geodesic distance between two points on the Grassmannian.

    Twin of the MATLAB ``dGr_np``.  The distance is the two-norm of the
    principal angles between span(P1) and span(P2), whose cosines are the
    singular values of ``P1' P2``.  It needs no base point and no chart, so it
    is the same whichever mean or PGA basis an analysis happens to use.  At a
    PGA's full rank it equals ``PGAResult.dist``, the norm of the log map.

    Parameters
    ----------
    P1, P2 : ndarray, shape (n, p)
        Points on Gr(p, n), each with orthonormal columns (``P' P = I``), as
        ``SRQDResult.Xstnd[:, :, i]`` is.  A warning is issued otherwise, as in
        MATLAB, and the value returned is then not a distance.  For inputs that
        are not orthonormal, orthonormalize first, or use
        :func:`evie.planar_curves.sst_pdist`, which does.

    Returns
    -------
    d : float
        Geodesic distance, in radians.

    Notes
    -----
    Cosines that round to just above 1 are clipped to 1 (MATLAB takes the real
    part of ``acos``; the two agree).  Because ``arccos`` is ill-conditioned
    near 1, angles below about 1e-8 are not resolved: two nearly identical
    shapes can report a distance of that order rather than their true one.
    """
    P1 = np.asarray(P1, dtype=float)
    P2 = np.asarray(P2, dtype=float)
    if P1.ndim != 2 or P1.shape != P2.shape:
        raise ValueError(f"dGr_np needs two (n, p) matrices of the same shape; "
                         f"got {P1.shape} and {P2.shape}.")
    p = P1.shape[1]
    # The same trace test as MATLAB, so the two warn on the same inputs.
    for which, P in (("First", P1), ("Second", P2)):
        if abs(np.trace(P.T @ P) / p - 1) >= 1e-8:
            warnings.warn(f"{which} input does not constitute an element of "
                          "the Grassmannian (columns are not orthonormal).",
                          RuntimeWarning, stacklevel=2)
    s = np.linalg.svd(P1.T @ P2, compute_uv=False)
    return float(np.sqrt(np.sum(np.arccos(np.clip(s, -1.0, 1.0)) ** 2)))


def Gr_parallel_trans(
    t: float, Y: np.ndarray, H: np.ndarray, Delta: np.ndarray
) -> np.ndarray:
    """
    Parallel transport of a tangent vector along a Grassmannian geodesic.

    Transports ``Delta`` (a tangent vector at ``Y``) a distance ``t`` along the
    geodesic emanating from ``Y`` in the direction ``H``, following Edelman,
    Arias & Smith (1998), "The Geometry of Algorithms with Orthogonality
    Constraints," SIAM J. Matrix Anal. Appl. 20(2), Thm. 2.4 (p. 321).

    Parameters
    ----------
    t : float
        Distance traveled along the geodesic.
    Y : ndarray, shape (n, p)
        Base point (Stiefel representative) on Gr(p, n).
    H : ndarray, shape (n, p)
        Tangent vector at Y specifying the geodesic direction.
    Delta : ndarray, shape (n, p)
        Tangent vector at Y to be transported.

    Returns
    -------
    Delta0 : ndarray, shape (n, p)
        The transported tangent vector, now based at ``Gr_exp(t, Y, H)``.

    Notes
    -----
    Parallel transport is a linear isometry between tangent spaces: it
    preserves the Frobenius inner product (hence norms and angles).  With
    ``H = U S V^T`` (thin SVD), the component of ``Delta`` in ``Range(U)`` is
    rotated along the geodesic while its orthogonal complement — the
    ``(I - U U^T)`` term — is left fixed.  The special case ``p = 1``
    recovers great-circle transport on the sphere ``S^{n-1} = Gr(1, n)``
    within the injectivity radius.
    """
    n = H.shape[0]
    U, S, Vt = np.linalg.svd(H, full_matrices=False)
    V = Vt.T
    rot = np.vstack([-np.diag(np.sin(S * t)), np.diag(np.cos(S * t))])
    A = np.hstack([Y @ V, U]) @ rot @ U.T + (np.eye(n) - U @ U.T)
    return A @ Delta


def Gr_intrinsicmean(
    X: np.ndarray,
    tol: float = 1e-8,
    max_iter: int = 1000,
    verbose: bool = True,
    return_history: bool = False,
):
    """
    Compute the intrinsic (Karcher) mean on the Grassmannian.

    Parameters
    ----------
    X : ndarray, shape (n, p, N)
        Array of shape matrices. n landmarks per curve, N curves.
    tol : float, optional
        Convergence tolerance. Default 1e-8.
    max_iter : int, optional
        Maximum iterations. Default 1000.
    verbose : bool, optional
        Print convergence info. Default True.
    return_history : bool, optional
        When True, also return the per-iteration mean-tangent Frobenius norm
        ``‖V‖_F`` (the gradient-descent convergence trace). Default
        False, in which case the numerical path and return value are exactly
        as before (the parity test relies on this). Mirrors the optional
        second output ``[X0, Vhist]`` of the MATLAB ``Gr_intrinsicmean``.

    Returns
    -------
    X0 : ndarray, shape (n, p)
        Intrinsic mean shape.
    history : list of float, optional
        Returned only when ``return_history=True``: ``‖V‖_F`` at each
        iteration, monotone-ish decreasing toward ``tol``.

    Notes
    -----
    Uses iterative log/exp map updates (gradient descent on the manifold).
    """
    n, _, N = X.shape

    # Initialize with first sample
    X0 = X[:, :, 0].copy()

    # Batch axis first for vectorized log maps: (n, p, N) -> (N, n, p).
    # ascontiguousarray ensures the per-iteration einsum/SVD see a clean
    # C-contiguous layout instead of a strided view.
    X_batch = np.ascontiguousarray(np.moveaxis(X, -1, 0))

    if verbose:
        print("Computing Karcher mean...")
        print("-----||V||_F History-----")

    V_norm = np.inf
    iter_count = 0
    history: List[float] = []

    while V_norm >= tol and iter_count < max_iter:
        # Batched log map: replaces a Python for-loop of N Gr_log calls.
        Log_batch, _ = _batched_Gr_log(X0, X_batch, align=True)  # (N, n, p)

        # Mean tangent vector (average over the batch axis)
        V = Log_batch.mean(axis=0)

        # Update X0 by exponential map
        X0 = Gr_exp(1, X0, V)

        V_norm = np.linalg.norm(V, 'fro')
        history.append(float(V_norm))

        if verbose:
            print(f"||V||_F = {V_norm:.6e}")

        iter_count += 1

    if iter_count >= max_iter and verbose:
        print(f"WARNING: Max iterations reached. Tangent norm = {V_norm:.6e}")

    if return_history:
        return X0, history
    return X0


@dataclass
class PGAResult:
    """Result container for Principal Geodesic Analysis."""
    U_r: np.ndarray        # Principal directions (p*n x r; p*n = 2n for planar)
    Sigma: np.ndarray      # Singular values
    gr_coords: np.ndarray  # Grassmannian normal coordinates t_q (r x N)
    SST: Optional[object] = None   # Pruned SSTResult (populated when SST input + cut used)
    X0: Optional[np.ndarray] = None  # Updated intrinsic mean (populated when cut used)
    kept: Optional[np.ndarray] = None
    # Boolean mask over the ORIGINAL samples, True where the shape survived
    # cut-locus removal.  Populated whenever cut=True, in both array and SST
    # mode.  Without it an array-mode caller gets gr_coords with fewer columns
    # than it passed in and no way to tell which inputs they correspond to -- a
    # silent misalignment of exactly the kind the cut locus exists to prevent.
    dist: Optional[np.ndarray] = None
    # Per-sample GEODESIC distance from the intrinsic mean, ||Delta||_F, one
    # entry per column of gr_coords.  Always populated.
    #
    # This is deliberately NOT sqrt(sum(T**2)), where T = gr_coords.
    # T = U_r.T @ Delta keeps only
    # the r retained principal directions, and since U_r has orthonormal
    # columns ||U_r.T @ d|| <= ||d||, with equality only when the tangent lies
    # wholly in span(U_r).  So the norm of T is a PROJECTED norm that
    # underestimates distance-from-mean at reduced rank -- badly at small r.
    # ||Delta||_F is the Frobenius norm of the principal-angle vector, i.e.
    # the exact geodesic distance, and Delta is already computed here, so
    # reporting it costs nothing.


def _pga_svd(M: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Thin SVD of a PGA matrix that survives LAPACK refusing a finite input.

    ``np.linalg.svd`` calls LAPACK's divide-and-conquer ``gesdd``, which can
    stop with "SVD did not converge" on a finite, well-scaled matrix.  A PMD
    rerun hit it on a 256 x 790 tangent matrix (128 landmarks, 790 curves)
    whose six smallest singular values are zero by construction: centering
    with the quadrature weights puts every shape in their orthogonal
    complement, so the tangents at the mean span at most 2(n - 3) dimensions.
    The same matrix decomposes with the QR-iteration driver ``gesvd``, and its
    leading basis matches an eigendecomposition of the Gram matrix to 1e-14.

    Only a matrix that ``gesdd`` refuses takes the fallback, so every other
    result is bit-for-bit what it was.  A non-finite matrix still raises the
    original error: it is a fault upstream, not a solver failure.
    """
    try:
        return np.linalg.svd(M, full_matrices=False)
    except np.linalg.LinAlgError:
        if not np.all(np.isfinite(M)):
            raise
        warnings.warn("LAPACK gesdd did not converge on a finite {} x {} PGA matrix; "
                      "decomposed with gesvd instead".format(*M.shape),
                      RuntimeWarning, stacklevel=3)
        return sla.svd(M, full_matrices=False, lapack_driver="gesvd", check_finite=False)


def Gr_PGA(
    X0: np.ndarray,
    X_or_SST,
    r: int,
    sample_idx: Optional[np.ndarray] = None,
    verbose: bool = True,
    cut: bool = False,
) -> PGAResult:
    """
    Principal Geodesic Analysis on the Grassmannian.

    Performs tangent-space PGA on the set of shapes centered at the
    intrinsic mean X0, retaining r principal directions.

    Supports two input modes (mirroring the MATLAB dual-mode convention):

    **Array mode** — ``X_or_SST`` is an ``(n, p, N)`` ndarray of shape
    matrices.  Returns a ``PGAResult`` with ``U_r``, ``Sigma``,
    ``gr_coords``.

    **SST mode** — ``X_or_SST`` is an ``SSTResult`` object (detected via
    ``hasattr(X_or_SST, 'Xstnd')``).  The standardized shapes are
    extracted automatically.  When ``cut=True``, shapes whose geodesic
    distance from the mean exceeds ``pi/4`` are iteratively removed.  The
    returned ``PGAResult`` then also carries the pruned ``SST`` and
    updated ``X0``.

    Cut threshold (``pi/4``).  The default ``pi/4`` is the *convexity
    radius* of Gr(p, n) under the Frobenius metric — i.e. half the
    injectivity radius.  It is the conservative bound that guarantees
    uniqueness of the Karcher/Frechet mean and a well-behaved tangent-
    space (normal-coordinate) linearization, which is what PGA relies on.
    Geodesic distance here is the Frobenius norm of the principal-angle
    vector, ``sqrt(sum(theta_i**2))`` with ``theta_i in [0, pi/2]`` (see
    ``gr_log``: the tangent's singular values are ``atan(.)`` of the
    principal angles).  This threshold *may* be loosened to the
    *injectivity radius* ``pi/2`` — the actual cut locus, where the
    geodesic to the mean (the log map) first becomes non-unique — if
    Frechet-mean uniqueness and linearization fidelity are not required.
    Past ``pi/4`` the log map is still single-valued (out to ``pi/2``)
    but the tangent-space approximation degrades and the mean is no
    longer provably unique.  Refs: injectivity radius / cut locus —
    Bendokat, Zimmermann & Absil, "A Grassmann Manifold Handbook"
    (arXiv:2011.13699), sec. 5; convexity radius — Dibble, "The convexity
    radius of a Riemannian manifold" (arXiv:1412.0341).

    Parameters
    ----------
    X0 : ndarray, shape (n, p)
        Intrinsic mean shape.
    X_or_SST : ndarray (n, p, N) or SSTResult
        Shape matrices or an SSTResult object.
    r : int
        Number of principal components to retain.
    sample_idx : ndarray, optional
        Boolean or index array selecting samples for SVD.
    verbose : bool, optional
        Print progress info. Default True.
    cut : bool, optional
        Enable iterative cut-locus removal. Default False. Works in **both**
        array and SST mode: shapes whose *geodesic distance* from the mean
        reaches the convexity radius pi/4 are dropped and the mean and PGA
        recomputed, until none remain. Raises ValueError rather than continuing
        if removal would leave fewer than 3 shapes.

        The criterion is ``result.dist`` (= ``||Delta||_F``), **not**
        ``sqrt(sum(T**2))``. The two differ at reduced rank and the difference
        is not small: on Gr(2, 40) with 30 samples, r = 2 flagged **0** shapes
        while **8** were genuinely beyond pi/4. Rank-dependent pruning would
        make the Karcher-uniqueness guarantee that ``cut=True`` advertises
        quietly conditional on ``r``.

        To *report* exceedance instead of pruning, call with ``cut=False`` and
        read ``result.dist`` -- the log map is a radial isometry, so those are
        exact geodesic distances from the mean.

    Returns
    -------
    result : PGAResult
        Contains U_r, Sigma, ``gr_coords`` (the normal coordinates
        T = U_r' Delta, written t_q in the paper) and ``dist`` always; X0 and
        ``kept`` whenever cut-locus removal ran; and SST additionally when the
        input was an SSTResult. ``kept`` is a boolean mask over the *original*
        samples -- needed to map the columns of ``gr_coords`` back to the
        inputs after pruning. ``dist`` is the exact per-sample geodesic
        distance from the mean, one entry per column of ``gr_coords`` (so
        post-pruning when cut ran).
    """
    # Detect SST struct mode
    is_sst = hasattr(X_or_SST, 'Xstnd')
    if is_sst:
        SST = X_or_SST
        X = SST.Xstnd
    else:
        SST = None
        X = X_or_SST

    n, p, N = X.shape

    if sample_idx is None:
        sample_idx = np.ones(N, dtype=bool)
    if verbose:
        print(f"Computing Grassmannian tPCA with all {int(np.sum(sample_idx))} samples...")

    # Batched log map then vec(.) into columns of Delta.
    # column-major flatten of an (n, p) slice ->  (p*n,) with element layout
    # [col0_rows..., col1_rows..., ...].  For a (N, n, p) batch this is a
    # transpose-then-reshape: (N, n, p) -> (N, p, n) -> (N, p*n) -> Delta.T.
    # p is the embedding dimension (2 for planar curves, 3 for space curves).
    X_batch = np.ascontiguousarray(np.moveaxis(X, -1, 0))                 # (N, n, p)
    H_batch, _ = _batched_Gr_log(X0, X_batch, align=True)                 # (N, n, p)
    Delta = H_batch.transpose(0, 2, 1).reshape(N, p * n).T                # (p*n, N)

    # SVD on selected samples
    selected = Delta[:, sample_idx]
    n_selected = selected.shape[1]
    U, S, _ = _pga_svd(selected / np.sqrt(n_selected - 1))

    # Reduced basis
    r_eff = min(r, U.shape[1])
    U_r = U[:, :r_eff]
    Sigma = S[:r_eff]

    # Normal coordinates for all samples
    T = U_r.T @ Delta

    # Exact geodesic distance from the mean, ||Delta||_F per sample.  Kept
    # alongside T because T alone cannot recover it once U_r is truncated.
    dist = np.linalg.norm(Delta, axis=0)

    # Cut-locus removal.  Works in BOTH array and SST mode: the removal itself
    # needs only X and X0, and the SSTResult bookkeeping is the sole part that
    # is genuinely SST-only.  This was previously gated `if cut and is_sst`,
    # which made the flag a silent no-op for every caller reaching PGA through
    # an ndarray -- including sst_tPCA, i.e. the whole MMD pipeline.  A
    # correctness flag that quietly does nothing is worse than one that is off.
    if cut:
        # Track survivors against the ORIGINAL sample indexing so the caller can
        # map T's columns back to what it passed in.
        kept_mask = np.ones(N, dtype=bool)
        # pi/4 = convexity radius (= injectivity_radius/2); may be loosened to
        # the injectivity radius pi/2 with justification -- see docstring.
        cut_radius = np.pi / 4
        while True:
            # TRUE geodesic distance, not the projected norm sqrt(sum(T**2)).
            # T discards everything outside span(U_r), so at reduced rank the
            # projected norm under-reports distance-from-mean and the loop
            # under-prunes -- at small r it can remove nothing while a quarter
            # of the ensemble sits past the convexity radius.  Delta is already
            # in hand, so the exact criterion is free.  See PGAResult.dist.
            i_cut = dist >= cut_radius
            if not np.any(i_cut):
                break
            n_cut = int(np.sum(i_cut))
            if verbose:
                print(f"Cut locus: removing {n_cut} shapes "
                      f"(geodesic distance >= pi/4)")

            keep = ~i_cut
            if int(np.sum(keep)) < 3:
                raise ValueError(
                    "Cut-locus removal would leave fewer than 3 shapes "
                    f"({int(np.sum(keep))} of {N}); the intrinsic mean and PGA "
                    "are not meaningful on that few. Loosen cut_radius toward "
                    "the injectivity radius pi/2, or inspect the ensemble -- a "
                    "removal this aggressive usually means the shapes are not "
                    "a coherent population."
                )
            kept_mask[np.flatnonzero(kept_mask)[i_cut]] = False

            if is_sst:
                SST = SST.subset(keep)
                X = SST.Xstnd
            else:
                X = X[:, :, keep]
            N = X.shape[2]
            r_eff = min(r, N - 1)

            # Recompute mean and PGA (batched log map + vec)
            X0 = Gr_intrinsicmean(X, verbose=False)

            X_batch_cut = np.ascontiguousarray(np.moveaxis(X, -1, 0))
            H_batch_cut, _ = _batched_Gr_log(X0, X_batch_cut, align=True)
            Delta = H_batch_cut.transpose(0, 2, 1).reshape(N, p * n).T
            U_full, S_full, _ = _pga_svd(Delta / np.sqrt(N - 1))
            U_r = U_full[:, :r_eff]
            Sigma = S_full[:r_eff]
            T = U_r.T @ Delta
            dist = np.linalg.norm(Delta, axis=0)

        if verbose:
            print(f"After cut-locus removal: {N} shapes, r = {r_eff}")

        # SST is None in array mode; X0 is the (possibly recomputed) mean in both.
        return PGAResult(U_r=U_r, Sigma=Sigma, gr_coords=T, SST=SST, X0=X0,
                         kept=kept_mask, dist=dist)

    return PGAResult(U_r=U_r, Sigma=Sigma, gr_coords=T, dist=dist)
