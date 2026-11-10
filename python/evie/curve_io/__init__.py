"""
Curve ensembles as an input modality.

Named ``curve_io`` rather than ``curves`` on purpose. This package is an
*input modality* -- the third one, alongside :mod:`evie.img_seg` and
:mod:`evie.ebsd`, each of which owns its own reader. It is not a sibling of
:mod:`evie.planar_curves`, which is the *pipeline stage* every modality feeds
into: images, EBSD grains and supplied curves all arrive as the same boundary
form and then go through SRQD, reparameterisation and Procrustes alignment
there. ``curves`` next to ``planar_curves`` read as a subset relationship;
this reads as what it is.

The pipeline could always compute shapes; it could not accept them. This lets
someone arrive with boundary curves already in hand -- from another tool, or
another lab -- and use the SST machinery without adopting our segmentation.

Two formats, differing deliberately in how they treat closure:

* ``.csv`` -- one file per curve, columns ``x,y``. Closure **inferred**.
* ``.npz`` -- packed, for scale. Closure **required and explicit**.

Geometry cannot distinguish a closed polygon missing its seam point from a
genuine arc, so a producer who knows must be able to say so. See
:mod:`evie.curve_io.io` for the reasoning and for why the packed format is
pickle-free.

Closed and open curves cannot share a coordinate chart -- their intrinsic mean
is not a meaningful object -- so use :func:`split_by_closure` before ``srqd``.

Core functions:
    read_curve_csv    - one CSV -> (points, inferred closure)
    read_curves_npz   - packed ensemble -> CurveEnsemble
    write_curves_npz  - write a packed ensemble (closure required)
    infer_closure     - |first - last| <= tol
    split_by_closure  - partition into {'closed': ..., 'open': ...}

Author: Claude Code
"""

from .io import (
    CURVE_EXTS,
    CSV_EXTS,
    PACKED_EXTS,
    PACKED_FORMAT,
    CLOSE_TOL,
    CurveEnsemble,
    CurveFormatError,
    infer_closure,
    read_curve_csv,
    GIS_EXTS,
    GeographicCRSWarning,
    read_curves_npz,
    read_curves_mat,
    read_curves_gis,
    split_by_closure,
    write_curves_npz,
    write_curves_mat,
)

__all__ = [
    'CURVE_EXTS',
    'CSV_EXTS',
    'PACKED_EXTS',
    'PACKED_FORMAT',
    'CLOSE_TOL',
    'CurveEnsemble',
    'CurveFormatError',
    'infer_closure',
    'read_curve_csv',
    'GIS_EXTS',
    'GeographicCRSWarning',
    'read_curves_npz',
    'read_curves_mat',
    'read_curves_gis',
    'split_by_closure',
    'write_curves_npz',
    'write_curves_mat',
]
