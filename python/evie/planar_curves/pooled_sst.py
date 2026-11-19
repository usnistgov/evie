"""
Several curve ensembles in ONE shared SST chart.

Comparing per-sample shape distances across ensembles -- scans in a series,
images in a sweep -- needs every ensemble measured from the same place.  Run
separately, each ensemble gets

  * its own SRQD reference shape, which fixes each curve's rotation and, for
    closed curves, its seam, so the ensembles sit in different charts;
  * its own Karcher means ``X0`` / ``P0`` and PGA bases, so a distance is
    "how unusual for THIS ensemble";
  * its own max-normalization of ``dProd``, so ``dProd = 0.5`` means half of
    this ensemble's largest distance, not a fixed amount of shape difference.

:func:`pooled_sst` removes all three: one reference shape for every curve,
one mean and one PGA basis on each factor, computed from the pooled samples,
and one normalization.  It is :func:`evie.mmd.sst_tPCA`'s two-ensemble
construction generalized to any number of ensembles and without the MMD
parameters.

Author: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
Python port: Claude Code
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, Optional, Sequence, Union

import numpy as np

from .arc_length_reparam import arc_length_reparam
from .srqd import SRQDResult, srqd


@dataclass(frozen=True)
class PooledSST:
    """Output of :func:`pooled_sst`.  Sample axes follow the input order:
    all of ensemble 0, then all of ensemble 1, and so on.

    Attributes
    ----------
    srqd : SRQDResult
        SRQD of every curve against the one reference shape.
    group : ndarray of int, shape (N,)
        Ensemble index of each sample.
    ref_shape : ndarray or None
        The reference shape used (None for open curves left at ``srqd``'s
        default, the pool's first curve).
    X0, P0 : ndarray
        Pooled Grassmannian and SPD intrinsic means.
    gr_coords : ndarray, shape (r, N)
        Grassmannian normal coordinates in the pooled basis.
    spd_coords : ndarray, shape (d(d+1)/2, N)
        SPD normal coordinates at ``P0`` (full rank).
    dist : ndarray, shape (N,)
        Full geodesic distance of each shape from ``X0`` (``PGAResult.dist``):
        the quantity to check against the convexity radius pi/4.
    dGr, dSPD : ndarray, shape (N,)
        ``||gr_coords||`` and ``||spd_coords||``: radii in the retained models.
    dProd : ndarray, shape (N,)
        ``sqrt((dGr / max dGr)^2 + (dSPD / max dSPD)^2)`` with both maxima taken
        over the POOL, so one value means the same thing in every ensemble.
    """
    srqd: SRQDResult
    group: np.ndarray
    ref_shape: Optional[np.ndarray]
    X0: np.ndarray
    P0: np.ndarray
    gr_coords: np.ndarray
    spd_coords: np.ndarray
    dist: np.ndarray
    dGr: np.ndarray
    dSPD: np.ndarray
    dProd: np.ndarray

    def mask(self, k: int) -> np.ndarray:
        """Boolean mask selecting ensemble ``k``'s samples."""
        return self.group == k


def pooled_sst(
    ensembles: Sequence[Sequence[np.ndarray]],
    n_re: int,
    r: int,
    *,
    stype: Literal['periodic', 'natural', 'clamped'] = 'periodic',
    ref_shape: Union[np.ndarray, Callable[[int], np.ndarray], None] = None,
    n_jobs: int = -1,
    verbose: bool = False,
    traversal: Literal['either', 'given'] = 'either',
) -> PooledSST:
    """SRQD + Grassmannian/SPD PGA over several ensembles in one shared chart.

    Parameters
    ----------
    ensembles : sequence of sequences of ndarray
        Each element is one ensemble's curves, as ``srqd`` takes them.
    n_re : int
        Landmarks per curve after reparameterization.
    r : int
        Grassmannian PGA rank (capped at what the pooled data supports).
    stype : {'periodic', 'natural', 'clamped'}
        Spline type, as for ``srqd``.
    ref_shape : ndarray or callable, optional
        Procrustes reference for every curve, as ``sst_tPCA``'s ``ref_shape``:
        an array of ``n_re + 1`` points, or a function of ``n_re`` returning
        one (``chiral_reference`` itself can be passed).
        Default: for ``'periodic'``, built from the first curve of the first
        ensemble, so ensemble ORDER chooses the chart; pass a fixed,
        asymmetric template to make it independent of order
        (:func:`chiral_reference` has neither rotational nor mirror
        symmetry).  For open curves the default is ``srqd``'s, likewise the
        first curve.
    n_jobs : int
        SRQD workers (default all cores; ``srqd`` decides when to use them).
    verbose : bool
        Print SRQD, Karcher-mean and PGA progress.
    traversal : {'either', 'given'}
        Forwarded to ``srqd``.  Default ``'either'`` registers each curve in
        whichever direction of traversal fits the reference better, so a
        curve and its mirror image coincide; ``'given'`` reproduces earlier
        outputs bit for bit.

    Returns
    -------
    PooledSST
    """
    from evie.grassmannian import Gr_intrinsicmean, Gr_PGA
    from evie.spd import SPD_intrinsicmean, SPD_PGA

    sizes = [len(e) for e in ensembles]
    if len(sizes) == 0 or min(sizes) == 0:
        raise ValueError(f"every ensemble needs at least one curve; got sizes {sizes}")
    curves = [c for e in ensembles for c in e]
    if len(curves) < 3:
        raise ValueError(f"need at least 3 curves in total; got {len(curves)}")
    group = np.repeat(np.arange(len(sizes)), sizes)

    if callable(ref_shape):
        # A function of n_re, as sst_tPCA takes it (chiral_reference).
        ref_shape = ref_shape(n_re)
    if ref_shape is not None:
        ref_shape = np.asarray(ref_shape, dtype=float)
    elif stype == 'periodic':
        # Same construction as sst_tPCA: the first curve, reparameterized at
        # n_re + 1 points and centered.
        ref_re, _, _, _ = arc_length_reparam(n_re + 1, curves[0], stype)
        C = np.eye(n_re + 1) - np.ones((n_re + 1, n_re + 1)) / (n_re + 1)
        ref_shape = C @ ref_re

    res = srqd(curves, n_re, stype, ref_shape, n_jobs=n_jobs, verbose=verbose,
               traversal=traversal)

    X0 = Gr_intrinsicmean(res.Xstnd, verbose=verbose)
    gr = Gr_PGA(X0, res.Xstnd, r, verbose=verbose)
    d = res.P.shape[0]
    P0 = SPD_intrinsicmean(res.P, verbose=verbose)
    spd = SPD_PGA(P0, res.P, d * (d + 1) // 2, verbose=verbose)

    dGr = np.sqrt(np.sum(gr.gr_coords ** 2, axis=0))
    dSPD = np.sqrt(np.sum(spd.spd_coords ** 2, axis=0))
    dProd = np.sqrt((dGr / max(float(np.max(dGr)), 1e-12)) ** 2
                    + (dSPD / max(float(np.max(dSPD)), 1e-12)) ** 2)

    return PooledSST(
        srqd=res, group=group, ref_shape=ref_shape,
        X0=X0, P0=P0, gr_coords=gr.gr_coords, spd_coords=spd.spd_coords,
        dist=gr.dist,
        dGr=dGr, dSPD=dSPD, dProd=dProd,
    )
