"""
SST Result dataclass for storing shape tensor analysis results.

Author: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
Python port: Claude Code
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class SSTResult:
    """
    Extended SST result with PGA coordinates and distances.

    This dataclass holds the complete results of a Separable Shape Tensor
    analysis, including the original SRQD decomposition, PGA coordinates
    on both Grassmannian and SPD manifolds, and computed distances.

    Attributes
    ----------
    (``d`` is the ambient embedding dimension: 2 for planar curves, 3 for
    space curves. For d=2 each column of ``spd_coords`` has length 3; in
    general it has length d(d+1)/2.)

    Xre : ndarray, shape (n_re, d, N)
        Reparameterized, scaled, and rotated landmarks.
    b : ndarray, shape (N, d)
        Translation vectors (curve barycenters * length).
    Xstnd : ndarray, shape (n_re, d, N)
        Standardized shapes (zero-mean, unit-scale).
    P : ndarray, shape (d, d, N)
        Generalized scaling matrices.
    evals : ndarray, shape (N, d)
        Eigenvalues of covariance matrix for each shape.
    gr_coords : ndarray, shape (r, N), optional
        Grassmannian normal coordinates from PGA (t_q in the paper).
    spd_coords : ndarray, shape (d(d+1)/2, N), optional
        SPD normal coordinates from PGA (l_q in the paper; length 3 for
        planar d=2).
    dGr : ndarray, shape (N,), optional
        Grassmannian distances from intrinsic mean.
    dSPD : ndarray, shape (N,), optional
        SPD distances from intrinsic mean.
    dProd : ndarray, shape (N,), optional
        Product manifold distances (normalized combination of dGr and dSPD).
    Xapprx : ndarray, shape (n_re, d, N), optional
        Reconstructed shapes from reduced representation via sst_approx.
    labels : ndarray of str, shape (N,), optional
        Group label for each shape (e.g. subfolder name from import_and_segment).

    Notes
    -----
    The primary fields (Xre, b, Xstnd, P, evals) come from SRQD decomposition.
    The optional fields (gr_coords, spd_coords, dGr, dSPD, dProd, Xapprx)
    are populated by
    downstream PGA analysis and reconstruction.

    Examples
    --------
    >>> from Planar_Curves import srqd, SSTResult
    >>> srqd_result = srqd(curves, n_re=500, stype='periodic', ref_shp=ref)
    >>> SST = SSTResult(
    ...     Xre=srqd_result.Xre,
    ...     b=srqd_result.b,
    ...     Xstnd=srqd_result.Xstnd,
    ...     P=srqd_result.P,
    ...     evals=srqd_result.evals
    ... )
    """
    Xre: np.ndarray
    b: np.ndarray
    Xstnd: np.ndarray
    P: np.ndarray
    evals: np.ndarray
    gr_coords: Optional[np.ndarray] = None
    spd_coords: Optional[np.ndarray] = None
    dGr: Optional[np.ndarray] = None
    dSPD: Optional[np.ndarray] = None
    dProd: Optional[np.ndarray] = None
    Xapprx: Optional[np.ndarray] = None
    labels: Optional[np.ndarray] = None
    # Border tags (keep_border): per-shape, aligned with the N axis of Xstnd.
    touches_border: Optional[np.ndarray] = None
    frame_frac: Optional[np.ndarray] = None
    # Cut-locus survivors: a boolean mask over the ORIGINAL input curves of this
    # ensemble, set by sst_tPCA when removal dropped any (None = all kept).  It
    # is how a caller maps these rows back to the boundaries it passed in.
    kept: Optional[np.ndarray] = None

    @property
    def N(self) -> int:
        """Number of shapes in the ensemble."""
        return self.Xre.shape[2]

    @property
    def n_re(self) -> int:
        """Number of landmarks per shape."""
        return self.Xre.shape[0]

    def subset(self, indices: np.ndarray) -> 'SSTResult':
        """
        Create a subset of the SST result using given indices.

        Parameters
        ----------
        indices : ndarray
            Boolean or integer array selecting shapes.

        Returns
        -------
        SSTResult
            New SSTResult containing only the selected shapes.
        """
        return SSTResult(
            Xre=self.Xre[:, :, indices],
            b=self.b[indices, :],
            Xstnd=self.Xstnd[:, :, indices],
            P=self.P[:, :, indices],
            evals=self.evals[indices, :],
            gr_coords=(self.gr_coords[:, indices]
                       if self.gr_coords is not None else None),
            spd_coords=(self.spd_coords[:, indices]
                        if self.spd_coords is not None else None),
            dGr=self.dGr[indices] if self.dGr is not None else None,
            dSPD=self.dSPD[indices] if self.dSPD is not None else None,
            dProd=self.dProd[indices] if self.dProd is not None else None,
            Xapprx=self.Xapprx[:, :, indices] if self.Xapprx is not None else None,
            labels=self.labels[indices] if self.labels is not None else None,
            touches_border=self.touches_border[indices] if self.touches_border is not None else None,
            frame_frac=self.frame_frac[indices] if self.frame_frac is not None else None,
        )
