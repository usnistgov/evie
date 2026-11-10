"""
Chart-free pairwise distances between the SST points of two ensembles.

A separable shape tensor puts each curve at a point of Gr(d, n_re) x SPD(d):
the span of its standardized landmarks and its scaling matrix.  This module
measures the geodesic distance between two such points directly, factor by
factor, with no mean, no PGA basis and no normal coordinates in between:

    dGr   principal angles between the two spans (see ``dGr_np``),
    dSPD  the affine-invariant distance between the two scaling matrices
          (see ``dist_SPD``),
    dProd sqrt(a * dGr^2 + b * dSPD^2), the product metric with factor
          weights (a, b).

The radius form ``SST.dProd`` from ``sst_tPCA`` balances its two factors by
their largest values, which is the same product with a = 1/max(dGr)^2 and
b = 1/max(dSPD)^2.  Pass those weights to rank pairs on that scale.

Author: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
Python port: Claude Code
"""

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from evie.spd import dist_SPD

#: Cosine entries per Grassmannian block (8 MB of float64 each, 64 MB total):
#: rows of A are processed in blocks so the (rows, N_B, d, d) array stays
#: bounded whatever the ensemble sizes.
_BLOCK_ELEMS = 1 << 23


@dataclass
class SSTPdist:
    """Pairwise distances from every curve of A (rows) to every curve of B."""
    dGr: np.ndarray        # (N_A, N_B) Grassmannian geodesic distances
    dSPD: np.ndarray       # (N_A, N_B) affine-invariant SPD distances
    dProd: np.ndarray      # (N_A, N_B) sqrt(a dGr^2 + b dSPD^2)
    weights: Tuple[float, float]


def _field(obj, name):
    """``obj.name``, or ``obj[name]`` for a mapping such as a loaded .npz."""
    if hasattr(obj, name):
        return getattr(obj, name)
    try:
        return obj[name]
    except (KeyError, TypeError, IndexError):
        raise TypeError(f"sst_pdist needs an SST with a '{name}' field "
                        f"(SRQDResult, SSTResult, or a mapping); got "
                        f"{type(obj).__name__}.") from None


def _closed(obj):
    for name in ("closed", "clsd_cond"):
        val = getattr(obj, name, None)
        if val is not None:
            return bool(val)
    return None


def sst_pdist(
    A,
    B=None,
    *,
    weights: Tuple[float, float] = (1.0, 1.0),
) -> SSTPdist:
    """
    Pairwise geodesic distances between the SST points of two ensembles.

    Twin of the MATLAB ``sst_pdist``.

    Parameters
    ----------
    A, B : SST
        Anything with ``Xstnd`` (n_re, d, N) and ``P`` (d, d, N): an
        ``SRQDResult``, an ``SSTResult`` such as ``sst_tPCA``'s ``SST1`` or
        ``SST2``, or a mapping with those keys.  ``B=None`` compares A with
        itself; the result is then symmetric with an exactly zero diagonal.
        A and B must share n_re and d, and come from SRQD runs with the SAME
        reference shape (``sst_tPCA``'s ``SST1`` and ``SST2`` do): the
        reference fixes each curve's landmark correspondence, and principal
        angles compare landmark to landmark.
    weights : (a, b), optional
        Factor weights of the product metric, ``dProd = sqrt(a dGr^2 +
        b dSPD^2)``.  Default (1, 1), the unweighted product.

    Returns
    -------
    SSTPdist
        ``dGr``, ``dSPD`` and ``dProd``, each (N_A, N_B), and the weights.

    Raises
    ------
    ValueError
        On mismatched n_re or d, a mix of closed and open curves (they get
        distinct charts, and a distance between the two is not defined here),
        or invalid weights.

    Notes
    -----
    - ``Xstnd`` is orthonormalized (QR) before the principal angles are taken,
      so any full-rank representative of a span gives the same distance.
      ``Xstnd`` from SRQD is already orthonormal; the QR changes nothing there.
    - dGr is the FULL geodesic distance.  ``SST.dGr`` is a rank-r model radius
      from the mean, so the two agree only at full PGA rank.
    - The outputs are dense N_A x N_B matrices.  For large ensembles, pass a
      block of A at a time (``SSTResult.subset``).
    - Angles below about 1e-8 are not resolved (``arccos`` is ill-conditioned
      near 1).  With ``B=None`` the diagonal is set to exactly zero.
    """
    a_w, b_w = (float(w) for w in weights)
    if not (np.isfinite(a_w) and np.isfinite(b_w)) or a_w < 0 or b_w < 0 \
            or a_w + b_w == 0:
        raise ValueError(f"weights must be two finite, non-negative numbers, "
                         f"not both zero; got {weights}.")

    same = B is None
    if same:
        B = A
    XA = np.asarray(_field(A, "Xstnd"), dtype=float)
    XB = np.asarray(_field(B, "Xstnd"), dtype=float)
    PA = np.asarray(_field(A, "P"), dtype=float)
    PB = np.asarray(_field(B, "P"), dtype=float)
    if XA.ndim != 3 or XB.ndim != 3 or XA.shape[:2] != XB.shape[:2]:
        raise ValueError(f"A and B must share n_re and d; Xstnd shapes are "
                         f"{XA.shape} and {XB.shape}.")
    n_re, d, NA = XA.shape
    NB = XB.shape[2]
    if PA.shape != (d, d, NA) or PB.shape != (d, d, NB):
        raise ValueError(f"P must be (d, d, N) matching Xstnd; got {PA.shape} "
                         f"and {PB.shape} for d={d}, N_A={NA}, N_B={NB}.")
    ca, cb = _closed(A), _closed(B)
    if ca is not None and cb is not None and ca != cb:
        raise ValueError("A holds closed curves and B open ones (or the "
                         "reverse); closed and open curves get distinct charts.")

    # ---- Grassmannian: principal angles between orthonormal bases ----------
    QA = np.linalg.qr(np.moveaxis(XA, 2, 0))[0]              # (NA, n_re, d)
    QB = np.linalg.qr(np.moveaxis(XB, 2, 0))[0]              # (NB, n_re, d)
    QB2 = QB.transpose(1, 0, 2).reshape(n_re, NB * d)        # (n_re, NB*d)
    dGr = np.empty((NA, NB))
    # One GEMM per block of A's rows.
    step = max(1, _BLOCK_ELEMS // max(1, NB * d * d))
    for lo in range(0, NA, step):
        hi = min(NA, lo + step)
        C = QA[lo:hi].transpose(0, 2, 1).reshape((hi - lo) * d, n_re) @ QB2
        C = C.reshape(hi - lo, d, NB, d).transpose(0, 2, 1, 3)   # (rows, NB, d, d)
        s = np.linalg.svd(C, compute_uv=False)
        dGr[lo:hi] = np.sqrt(np.sum(np.arccos(np.clip(s, -1.0, 1.0)) ** 2, axis=2))

    # ---- SPD: affine-invariant distance, one reference row at a time -------
    dSPD = np.empty((NA, NB))
    for i in range(NA):
        dSPD[i] = dist_SPD(PA[:, :, i], PB)

    if same:
        # Symmetric by definition; remove rounding asymmetry and the arccos
        # floor on the diagonal.
        dGr = 0.5 * (dGr + dGr.T)
        dSPD = 0.5 * (dSPD + dSPD.T)
        np.fill_diagonal(dGr, 0.0)
        np.fill_diagonal(dSPD, 0.0)

    dProd = np.sqrt(a_w * dGr ** 2 + b_w * dSPD ** 2)
    return SSTPdist(dGr=dGr, dSPD=dSPD, dProd=dProd, weights=(a_w, b_w))
