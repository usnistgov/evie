"""
SST Approximation - Reconstruct original shapes from low-rank SST representation.

This module provides the sst_approx function that maps low-dimensional
coefficient vectors back to shape space via the Grassmannian exponential map,
aligns the result to the stored standardized shape, and reapplies the
separated scaling and translation.

Author: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
Python port: Claude Code
"""

import numpy as np
from typing import Any, List
from dataclasses import dataclass
from concurrent.futures import ProcessPoolExecutor, as_completed

# Import from sibling modules (relative import for use within package)
import sys
from pathlib import Path

# Ensure Grassmannian module is importable
_parent = Path(__file__).parent.parent
if str(_parent) not in sys.path:
    sys.path.insert(0, str(_parent))

from evie.grassmannian import Gr_exp, procrustes_match


def _approx_single_shape(
    T_i: np.ndarray,
    Xstnd_i: np.ndarray,
    P_i: np.ndarray,
    Xre_i: np.ndarray,
    b_i: np.ndarray,
    X0: np.ndarray,
    U_r: np.ndarray,
    n_re: int,
    idx: int
) -> dict:
    """
    Reconstruct a single shape from its low-rank representation.

    Parameters
    ----------
    T_i : ndarray, shape (r,)
        Normal coordinates for this curve.
    Xstnd_i : ndarray, shape (n_re, p)
        Standardized shape (zero-mean, unit-scale).
    P_i : ndarray, shape (p, p)
        Generalized scaling matrix.
    Xre_i : ndarray, shape (n_re, p)
        Reparameterized, scaled, and rotated landmarks.
    b_i : ndarray, shape (p,)
        Translation vector (curve barycenter * length).
    X0 : ndarray, shape (n_re, p)
        Frechet mean standardized shape on the Grassmannian.
    U_r : ndarray, shape (p*n_re, r)
        Orthonormal basis for the r-dimensional tangent subspace.
    n_re : int
        Number of landmarks.
    idx : int
        Index of this curve.

    Returns
    -------
    dict
        Dictionary with 'idx' and 'Xapprx' fields.
    """
    # Step 1: Low-dimensional to shape-space mapping
    # Embedding dimension recovered from the basis: U_r is (p*n_re, r), so the
    # tangent vector unflattens to (n_re, p).  p=2 for planar, 3 for space.
    p = U_r.shape[0] // n_re
    vec_i = U_r @ T_i
    shape_i = vec_i.reshape((n_re, p), order='F')  # Column-major to match MATLAB

    # Step 2: Exponential map on the Grassmannian
    Xeq = Gr_exp(1, X0, shape_i)

    # Step 3: Match to the stored standardized shape
    Xeq, _ = procrustes_match(Xeq, Xstnd_i)

    # Step 4: Apply separated SRQD scaling and match to physical shape
    Xphys = Xre_i - b_i
    Xop, _ = procrustes_match(Xeq @ P_i, Xphys)

    # Step 5: Translate to original location
    Xapprx = Xop + b_i

    return {'idx': idx, 'Xapprx': Xapprx}


def sst_approx(
    SST: Any,
    X0: np.ndarray,
    U_r: np.ndarray,
    n_jobs: int = 1
) -> Any:
    """
    Reconstruct original shapes from a low-rank SST representation.

    Takes an SST structure (dict or dataclass) produced by SRQD and returns
    the same structure augmented with the Xapprx field containing an
    approximation of each original curve. The reconstruction proceeds by
    mapping the low-dimensional coefficient vector back to shape space via
    the Grassmannian exponential map, aligning the result to the stored
    standardized shape, and then reapplying the separated scaling and
    translation.

    Parameters
    ----------
    (``p`` is the ambient embedding dimension: 2 for planar curves, 3 for
    space curves. It is recovered as ``U_r.shape[0] // n_re``.)

    SST : SSTResult or dict
        Structure containing at least the following fields:

        - Xre   : (n_re, p, N) tensor of reparameterized landmarks
        - Xstnd : (n_re, p, N) tensor of standardized shapes
        - P     : (p, p, N) tensor of generalized scaling matrices
        - b     : (N, p) matrix of translation vectors
        - gr_coords : (r, N) matrix of Grassmannian normal coordinates
          (from PGA); written T below
    X0 : ndarray, shape (n_re, p)
        Frechet mean standardized shape on the Grassmannian.
    U_r : ndarray, shape (p*n_re, r)
        Orthonormal basis for the r-dimensional tangent subspace used to
        approximate the SST data (e.g., the first r principal components).
    n_jobs : int, optional
        Number of parallel jobs. Default 1 (sequential).

    Returns
    -------
    SST : same type as input
        The input structure enriched with Xapprx field:

        - Xapprx : (n_re, p, N) tensor of approximated original shapes,
          reconstructed from the reduced representation.

    Notes
    -----
    For each curve i = 1,...,N the following steps are performed::

        1. Low-dimensional to shape-space mapping:
             vec_i = U_r @ T[:, i]
             shape_i = vec_i.reshape((n_re, p), order='F')
        2. Exponential map on the Riemannian shape manifold:
             Xeq = Gr_exp(1, X0, shape_i)
        3. Match to the stored standardized shape:
             Xeq, _ = procrustes_match(Xeq, Xstnd[:, :, i])
        4. Apply separated SRQD scaling/rotation/reflections:
             Xop, _ = procrustes_match(Xeq @ P[:, :, i], Xre[:, :, i] - b[i, :])
        5. Translate:
             Xapprx[:, :, i] = Xop + b[i, :]

    The routine assumes that T contains normal coordinates obtained by
    projecting the standardized shapes onto U_r.

    Examples
    --------
    >>> SST = sst_approx(SST, X0, U_r)
    >>> import matplotlib.pyplot as plt
    >>> plt.plot(SST.Xapprx[:, 0, 0], SST.Xapprx[:, 1, 0])
    """
    # Handle both dict and dataclass inputs
    is_dict = isinstance(SST, dict)
    if is_dict:
        Xre = SST['Xre']
        Xstnd = SST['Xstnd']
        P = SST['P']
        b = SST['b']
        T = SST['gr_coords']
    else:
        Xre = SST.Xre
        Xstnd = SST.Xstnd
        P = SST.P
        b = SST.b
        T = SST.gr_coords

    N = Xre.shape[2]
    n_re = Xre.shape[0]
    p = U_r.shape[0] // n_re  # embedding dimension (2=planar, 3=space)

    Xapprx = np.zeros((n_re, p, N))

    # Resolve n_jobs: -1 means all cores, None lets ProcessPoolExecutor decide
    if n_jobs is not None and n_jobs < 0:
        import os
        n_jobs = os.cpu_count() or 1

    if n_jobs == 1:
        # Sequential processing
        for i in range(N):
            result = _approx_single_shape(
                T[:, i], Xstnd[:, :, i], P[:, :, i], Xre[:, :, i], b[i, :],
                X0, U_r, n_re, i
            )
            Xapprx[:, :, i] = result['Xapprx']
    else:
        # Parallel processing
        with ProcessPoolExecutor(max_workers=n_jobs) as executor:
            futures = {
                executor.submit(
                    _approx_single_shape,
                    T[:, i], Xstnd[:, :, i], P[:, :, i], Xre[:, :, i], b[i, :],
                    X0, U_r, n_re, i
                ): i for i in range(N)
            }

            for future in as_completed(futures):
                try:
                    result = future.result()
                    idx = result['idx']
                    Xapprx[:, :, idx] = result['Xapprx']
                except Exception as e:
                    print(f"Warning: Error processing shape {futures[future]}: {e}")

    # Assign result back to structure
    if is_dict:
        SST['Xapprx'] = Xapprx
    else:
        SST.Xapprx = Xapprx

    return SST


def compute_reconstruction_errors(
    SST: Any,
    X0: np.ndarray,
    U_r: np.ndarray,
    T: np.ndarray
) -> tuple:
    """
    Compute reconstruction errors for all shapes across dimensionalities.

    Parameters
    ----------
    SST : SSTResult or dict
        SST structure containing Xre, Xstnd, P, b.
    X0 : ndarray, shape (n_re, p)
        Frechet mean standardized shape.
    U_r : ndarray, shape (p*n_re, r)
        Full PGA basis (all r components).
    T : ndarray, shape (r, N)
        Normal coordinates for all shapes.

    Returns
    -------
    err : ndarray, shape (N,)
        Full-dimensional RMSE for each shape.
    err_dim : ndarray, shape (r, N)
        RMSE at each dimensionality (1 to r) for each shape.

    Notes
    -----
    This function computes errors separately from sst_approx to allow
    studying convergence over dimensionality without recomputing full
    reconstructions.
    """
    # Handle both dict and dataclass inputs
    is_dict = isinstance(SST, dict)
    if is_dict:
        Xre = SST['Xre']
        Xstnd = SST['Xstnd']
        P = SST['P']
        b = SST['b']
    else:
        Xre = SST.Xre
        Xstnd = SST.Xstnd
        P = SST.P
        b = SST.b

    N = Xre.shape[2]
    n_re = Xre.shape[0]
    r = U_r.shape[1]
    p = U_r.shape[0] // n_re  # embedding dimension (2=planar, 3=space)

    err = np.zeros(N)
    err_dim = np.zeros((r, N))

    for i in range(N):
        Xphys = Xre[:, :, i] - b[i, :]

        # Full reconstruction
        vec_full = U_r @ T[:, i]
        shape_full = vec_full.reshape((n_re, p), order='F')
        Xgr = Gr_exp(1, X0, shape_full)
        Xgr, _ = procrustes_match(Xgr, Xstnd[:, :, i])
        Xhat, _ = procrustes_match(Xgr @ P[:, :, i], Xphys)

        # RMSE
        rmse = np.sqrt(np.mean(np.sum((Xhat - Xphys)**2, axis=1)))
        err[i] = rmse

        # Errors over dimensionality
        for ir in range(r):
            vec_r = U_r[:, :ir+1] @ T[:ir+1, i]
            shape_r = vec_r.reshape((n_re, p), order='F')
            Xgr = Gr_exp(1, X0, shape_r)
            Xgr, _ = procrustes_match(Xgr, Xstnd[:, :, i])
            Xhat, _ = procrustes_match(Xgr @ P[:, :, i], Xphys)
            rmse = np.sqrt(np.mean(np.sum((Xhat - Xphys)**2, axis=1)))
            err_dim[ir, i] = rmse

    return err, err_dim


@dataclass
class RMSEResult:
    """
    Container for reconstruction error analysis results.

    Attributes
    ----------
    err : ndarray, shape (N,)
        Full-dimensional RMSE for each shape.
    err_dim : ndarray, shape (r, N)
        RMSE at each dimensionality (1..r) for each shape.
    i_chk : int
        Index of the worst-case shape (argmax of err).
    Xphys : ndarray, shape (n_re, p)
        Physical (translated) original of worst-case shape.
    Xhat : ndarray, shape (n_re, p)
        Reconstructed worst-case shape.
    Diff : ndarray, shape (n_re, p)
        Displacement vectors (Xhat - Xphys) for worst case.
    err_chk : float
        Maximum pointwise error on worst-case shape.
    i_err : int
        Landmark index of maximum pointwise error on worst-case shape.
    dims : list of int
        Dimensionalities used for multi-resolution reconstructions.
    Xhat_dims : list of ndarray
        Multi-resolution reconstructions at each entry of *dims*.
    """
    err: np.ndarray
    err_dim: np.ndarray
    i_chk: int
    Xphys: np.ndarray
    Xhat: np.ndarray
    Diff: np.ndarray
    err_chk: float
    i_err: int
    dims: List[int]
    Xhat_dims: List[np.ndarray]


def sst_rmse(
    SST: Any,
    X0: np.ndarray,
    U_r: np.ndarray,
    T: np.ndarray
) -> RMSEResult:
    """
    Compute reconstruction errors and worst-case analysis.

    This is a convenience wrapper around ``compute_reconstruction_errors``
    that also produces worst-case diagnostics and multi-resolution
    reconstructions for visualization.

    Parameters
    ----------
    SST : SSTResult or dict
        SST structure containing Xre, Xstnd, P, b, and optionally Xapprx.
    X0 : ndarray, shape (n_re, p)
        Frechet mean standardized shape.
    U_r : ndarray, shape (p*n_re, r)
        Full PGA basis.
    T : ndarray, shape (r, N)
        Normal coordinates for all shapes.

    Returns
    -------
    result : RMSEResult
        Full error analysis container.
    """
    # Delegate to existing function for err / err_dim
    err, err_dim = compute_reconstruction_errors(SST, X0, U_r, T)

    # Extract fields
    is_dict = isinstance(SST, dict)
    Xre = SST['Xre'] if is_dict else SST.Xre
    Xstnd = SST['Xstnd'] if is_dict else SST.Xstnd
    P = SST['P'] if is_dict else SST.P
    b = SST['b'] if is_dict else SST.b
    Xapprx = SST.get('Xapprx') if is_dict else getattr(SST, 'Xapprx', None)

    n_re = Xre.shape[0]
    r = U_r.shape[1]
    p = U_r.shape[0] // n_re  # embedding dimension (2=planar, 3=space)

    # Worst-case shape
    i_chk = int(np.argmax(err))
    Xphys = Xre[:, :, i_chk] - b[i_chk, :]

    # Use pre-computed approximation if available, otherwise recompute
    if Xapprx is not None:
        Xhat = Xapprx[:, :, i_chk] - b[i_chk, :]
    else:
        vec_full = U_r @ T[:, i_chk]
        shape_full = vec_full.reshape((n_re, p), order='F')
        Xgr = Gr_exp(1, X0, shape_full)
        Xgr, _ = procrustes_match(Xgr, Xstnd[:, :, i_chk])
        Xhat, _ = procrustes_match(Xgr @ P[:, :, i_chk], Xphys)

    Diff = Xhat - Xphys
    pointwise_err = np.sqrt(np.sum(Diff**2, axis=1))
    err_chk = float(np.max(pointwise_err))
    i_err = int(np.argmax(pointwise_err))

    # Multi-resolution reconstructions (r//4, r//2, r) on worst-case shape
    dims = sorted(set([max(1, r // 4), max(1, r // 2), r]))
    Xhat_dims: List[np.ndarray] = []
    for dim in dims:
        vec_r = U_r[:, :dim] @ T[:dim, i_chk]
        shape_r = vec_r.reshape((n_re, p), order='F')
        Xgr = Gr_exp(1, X0, shape_r)
        Xgr, _ = procrustes_match(Xgr, Xstnd[:, :, i_chk])
        Xhat_k, _ = procrustes_match(Xgr @ P[:, :, i_chk], Xphys)
        # Close the curve
        Xhat_dims.append(np.vstack([Xhat_k, Xhat_k[0:1, :]]))

    return RMSEResult(
        err=err,
        err_dim=err_dim,
        i_chk=i_chk,
        Xphys=Xphys,
        Xhat=Xhat,
        Diff=Diff,
        err_chk=err_chk,
        i_err=i_err,
        dims=dims,
        Xhat_dims=Xhat_dims,
    )
