"""
Designed reference shapes for closed-curve registration.

Author: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
Python port: Claude Code
"""

import numpy as np


def chiral_reference(n_re: int, n_dense: int = 16384) -> np.ndarray:
    """
    A closed reference shape with no rotational and no mirror symmetry.

    The curve is ``r(t) = 1 + 0.55 cos 2t + 0.30 sin(3t + pi/4)`` in polar
    form.  Pass it to ``srqd`` (``ref_shp``) or to ``sst_tPCA`` / ``shapemmd``
    / ``shape_gmmd`` / ``pooled_sst`` (``ref_shape``) for a reproducible chart.

    Two symmetries would make SRQD's registration degenerate:

    - **Rotational symmetry** ties the cyclic-Procrustes optimum across shifts,
      so the seam is decided by rounding (a circle is the worst case).  The
      harmonics 2 and 3 share no common factor, so this curve has none.
    - **Mirror symmetry** ties the two traversals under
      ``traversal='either'``: a curve traced backwards is fitted as its mirror
      image, which a mirror-symmetric reference fits exactly as well as the
      curve.  The third harmonic's phase pi/4 sits halfway between its two
      mirror-symmetric values relative to the second (0 and pi/2), as far from
      a mirror axis as this family allows.

    The amplitudes 0.55 and 0.30 set how decisively the seam is chosen; they
    were chosen by the radius profile's cyclic autocorrelation.  That measure
    depends only on the amplitudes, so the phase that removes the mirror
    symmetry leaves it exactly as it is for the mirror-symmetric
    ``1 + 0.55 cos 2t + 0.30 sin 3t``.

    Parameters
    ----------
    n_re : int
        Number of distinct landmarks.  The result has ``n_re + 1`` rows.
    n_dense : int, optional
        Points on the dense polygon whose chord length approximates arc
        length.  Default 16384, at which chord and arc length agree to about
        1e-7 relative.

    Returns
    -------
    ref : ndarray, shape (n_re + 1, 2)
        Landmarks uniform in arc length, traced counterclockwise, with the
        closure point repeated exactly (``ref[-1] == ref[0]``) and centered on
        the mean of the ``n_re`` distinct landmarks.

    Notes
    -----
    Sampled by linear interpolation of the cumulative chord length of the
    dense polygon, rather than by a spline, so the MATLAB twin
    ``chiral_reference.m`` reproduces it to rounding.
    """
    if n_re < 3:
        raise ValueError(f"n_re must be at least 3; got {n_re}")
    t = np.linspace(0.0, 2.0 * np.pi, n_dense + 1)
    rad = 1.0 + 0.55 * np.cos(2.0 * t) + 0.30 * np.sin(3.0 * t + np.pi / 4.0)
    xy = np.column_stack([rad * np.cos(t), rad * np.sin(t)])
    xy[-1] = xy[0]
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    target = np.linspace(0.0, s[-1], n_re + 1)
    ref = np.column_stack([np.interp(target, s, xy[:, 0]), np.interp(target, s, xy[:, 1])])
    ref[-1] = ref[0]
    return ref - ref[:-1].mean(axis=0)
