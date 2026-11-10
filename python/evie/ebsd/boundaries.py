"""
Grain-ID map -> closed boundary curves.

This is the architectural payoff of the whole modality: once grains are
reconstructed, the grain-ID map *is* a labelled image, so the existing
``img_seg`` tail (binary mask -> Gaussian-smoothed 0.5 level set -> closed
curve) applies unchanged.  EBSD therefore inherits ``scale``, ``min_arc``,
``tol_int``, the self-intersection checks and the scale-sweep machinery for
free, and the output is ``bnd`` in exactly the form ``SRQD`` already consumes.

Author: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
"""

from __future__ import annotations

import warnings
from typing import List, Optional

import numpy as np

from ..img_seg.segmentation import SegParams, crit_ensemble, mask_level_set
from .grains import GrainMap
from .io import GRID_HEX, HexGridWarning


def _rasterise_hex(grain_id: np.ndarray) -> np.ndarray:
    """Place a row-staggered hex label map onto a square raster.

    Only the **integer label map** is resampled, never the orientations: grain
    reconstruction has already run on the true 6-neighbour hex topology, so no
    misorientation is ever computed across a resampled point.  Nearest-neighbour
    placement of labels cannot invent an orientation, which is the failure mode
    that makes silent hex-as-square handling wrong.

    The boundary geometry is still approximate at the half-step level, hence the
    warning: a curve traced here is accurate to about half a scan step.
    """
    n_rows, n_cols = grain_id.shape
    out = np.zeros((n_rows, 2 * n_cols), dtype=grain_id.dtype)
    for r in range(n_rows):
        # Odd rows are offset by +half a step (see _neighbour_edges).
        shift = 1 if r % 2 else 0
        cols = 2 * np.arange(n_cols) + shift
        out[r, cols] = grain_id[r]
        # Fill the interleaved gaps from the nearest occupied neighbour so the
        # mask is solid rather than striped.
        gaps = np.setdiff1d(np.arange(2 * n_cols), cols)
        left = np.clip(gaps - 1, 0, 2 * n_cols - 1)
        out[r, gaps] = out[r, left]
    return out


def _enclosed_area(curve: np.ndarray) -> float:
    """Unsigned shoelace area of a closed (x, y) polygon."""
    x, y = curve[:, 0], curve[:, 1]
    return 0.5 * abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))


def grain_boundaries(
    grains: GrainMap,
    params: Optional[SegParams] = None,
    labels: Optional[List[int]] = None,
    return_labels: bool = False,
    outer_only: bool = False,
):
    """Extract one closed curve per grain.

    Parameters
    ----------
    grains : GrainMap
        Output of :func:`evie.ebsd.reconstruct_grains`.
    params : SegParams, optional
        Reuses the grayscale segmentation parameters that are modality-agnostic:
        ``scale`` (level-set smoothing), ``min_arc``, ``tol_int``, ``min_area``
        and ``keep_border``.  Method-specific fields (``seg_type``,
        ``morph_radius``, ``slic_*``, ``canny_sigma``) do not apply and are
        ignored here -- ``import_and_segment`` rejects them up front so the user
        gets an error rather than a silently discarded setting.
    labels : list of int, optional
        Restrict extraction to these grain labels.  Default: all.
    return_labels : bool
        Also return the grain label each curve came from.
    outer_only : bool
        Keep at most ONE curve per grain: the one enclosing the largest area.
        A grain that surrounds an inclusion traces both its outer boundary and
        the boundary of the hole; this keeps the outer one, so every grain is
        one sample.  Default False.

    Returns
    -------
    curves : list of ndarray
        Closed ``(m, 2)`` curves in ``(x, y)`` pixel coordinates -- the same
        ``bnd`` form ``import_and_segment`` returns for images.
    curve_labels : list of int
        Only when ``return_labels``; the grain label per curve.

    Notes
    -----
    A grain can yield more than one contour (an inclusion, or a grain that
    wraps).  By default every contour is kept and tagged with its grain label,
    so a caller can decide; ``outer_only=True`` is that decision made the usual
    way, after the ``min_arc`` / ``tol_int`` / ``min_area`` checks have run.
    """
    params = params or SegParams()
    gid = grains.grain_id

    if grains.grid == GRID_HEX:
        warnings.warn(
            "hexagonal grid rasterised onto a square lattice for boundary "
            "extraction; curve geometry is accurate to about half a scan step. "
            "Grain reconstruction itself used the true 6-neighbour hex "
            "topology, so grain membership is unaffected.",
            HexGridWarning,
            stacklevel=2,
        )
        gid = _rasterise_hex(gid)

    wanted = grains.labels if labels is None else list(labels)
    curves: List[np.ndarray] = []
    curve_labels: List[int] = []

    # Smoothing and tracing cost scales with the array, not the grain, so doing
    # this on the full map once per grain spends ~99.97% of every Gaussian on
    # background (the median grain covers 0.03% of a real scan).  Crop to the
    # grain's bounding box first.
    #
    # The margin is what keeps this EXACT rather than merely close: the Gaussian
    # needs its support inside the crop or the level set moves.  ceil(3*sigma)
    # covers >99.7% of the kernel mass and matches the truncation mask_level_set
    # itself uses; +1 is the closing pad below.  Measured against the uncropped
    # path on a real scan: identical curve count, max coordinate difference 1e-13.
    pad = 1
    margin = (int(np.ceil(3.0 * params.scale)) + pad) if params.scale > 0 else pad
    rows, cols = gid.shape

    for lab in wanted:
        mask = (gid == lab)
        if not mask.any():
            continue

        rr, cc = np.nonzero(mask)
        r0 = max(int(rr.min()) - margin, 0)
        r1 = min(int(rr.max()) + margin + 1, rows)
        c0 = max(int(cc.min()) - margin, 0)
        c1 = min(int(cc.max()) + margin + 1, cols)
        sub = mask[r0:r1, c0:c1]

        # Pad by one so a frame-touching grain traces as a closed loop, then
        # subtract the offset back.  Same trick as _extract_curves' keep_border
        # path -- without it a frame-hugging grain traces as an open arc.
        padded = np.pad(sub, pad, mode='constant', constant_values=False)
        if params.scale > 0:
            traced, _ = mask_level_set(padded, sigma=params.scale)
        else:
            from skimage.measure import find_contours
            traced = [c[:, ::-1] for c in find_contours(padded.astype(float), 0.5)]
        # Back to map coordinates: undo the pad, then the crop.  Curves are
        # (x, y) = (col, row), so the offset order is (c0, r0), not (r0, c0).
        offset = np.array([c0 - pad, r0 - pad], dtype=float)
        traced = [c + offset for c in traced]

        kept = crit_ensemble(
            traced,
            min_arc=params.min_arc,
            tol_int=params.tol_int,
            min_area=params.min_area,
        )
        if outer_only and len(kept) > 1:
            kept = [max(kept, key=_enclosed_area)]
        for c in kept:
            curves.append(c)
            curve_labels.append(lab)

    if return_labels:
        return curves, curve_labels
    return curves
