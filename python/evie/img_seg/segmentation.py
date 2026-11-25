"""
Image segmentation for extracting shape boundaries.

Uses scikit-image for image processing operations.

Author: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
Python port: Claude Code
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field, replace
import warnings

try:
    from skimage import morphology, filters, segmentation
    from skimage.morphology import disk, erosion
    from skimage.filters import gaussian
    from skimage.segmentation import clear_border
    from skimage.measure import find_contours
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False
    warnings.warn("scikit-image not available. Some functions may not work.")

# All supported segmentation methods
SEG_METHODS = (
    'morph', 'watershed', 'adapt', 'edge', 'mask',
    'chan_vese', 'felzenszwalb', 'slic', 'multi_otsu',
    'musketeer',
)


@dataclass
class SegParams:
    """Parameters for image segmentation.

    Core fields are prompted by EVIE; advanced fields use sensible defaults
    and are accessible via scripting or replay.
    """
    seg_type: str = 'morph'
    sub_reg: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None
    # The single source of these two defaults: default_seg_kw() (and through it
    # the engine, the TUI and the .evierc starter) and the CLI reference scripts
    # read them from here, and a test pins the dashboard form to them.
    scale: float = 2.0          # Gaussian smoothing scale (0 to disable)
    min_arc: float = 5.0        # Minimum arc length
    tol_int: float = 1e-8       # Self-intersection tolerance
    min_area: float = 0.0       # Minimum enclosed area
    check_criteria: bool = True

    # Border handling. keep_border=False (default) keeps the current
    # clear_border behavior, bit-identical. When True, shapes touching the
    # image frame are retained, closed frame-hugging via pad-and-trace, and
    # tagged (touches_border / frame_frac). frame_frac_warn is the on-frame
    # arc-length fraction above which a kept shape triggers a warning.
    keep_border: bool = False
    frame_frac_warn: float = 0.15

    # EBSD modality (.ctf/.ang).  These ride in SegParams rather than a parallel
    # channel because grain reconstruction *is* the segmentation step for an
    # orientation map — so validation, .evierc profiles, session save/load and
    # the dashboard form all apply to them unchanged.  They are inert on the
    # grayscale path, exactly as morph_radius is inert for SLIC.
    # See evie/ebsd/grains.py::EBSDParams.
    misorientation_threshold: float = 10.0   # degrees; grain-boundary cut
    min_pixels: int = 10                     # discard grains smaller than this
    ci_floor: Optional[float] = None         # quality floor; sense is format-aware
    phase: Optional[int] = None              # restrict to one phase id
    two_pass: bool = False                   # re-run after dropping small grains
    drop_irregular: bool = True              # discard size < perimeter/2

    # Advanced: morphological method
    morph_radius: int = 50      # top-hat structuring element radius
    erosion_radius: int = 2     # erosion disk radius

    # Advanced: adaptive thresholding
    adapt_block: int = 35       # local threshold neighborhood size (must be odd)

    # Advanced: Canny edge detection
    canny_sigma: float = 1.0    # Gaussian sigma for Canny filter

    # Advanced: Chan-Vese
    cv_iterations: int = 200    # max iterations for Chan-Vese
    cv_mu: float = 0.25         # edge-length weight (smoothness)

    # Advanced: Felzenszwalb
    fz_scale: float = 100.0     # free parameter; larger = coarser segments
    fz_min_size: int = 50       # min component size (pixels)

    # Advanced: SLIC superpixels
    slic_n_segments: int = 200  # target number of superpixels
    slic_compactness: float = 0.1   # must be low for grayscale (skimage #5093)
    slic_rag_thresh: float = 0.08  # RAG merge threshold (higher = coarser)

    # Advanced: Multi-Otsu
    multi_otsu_classes: int = 3  # number of intensity classes

    # Advanced: Musketeer (multi-method fusion)
    musketeer_methods: Tuple[str, ...] = ()
    musketeer_mode: str = 'union'  # 'union' or 'vote'
    musketeer_overrides: Dict[int, Dict[str, object]] = field(default_factory=dict)


def selfintersect(X: np.ndarray, tol: float = 1e-8, fast: bool = True) -> bool:
    """
    Detect self-intersections in a discrete planar curve.

    Parameters
    ----------
    X : ndarray, shape (n, 2)
        Discrete planar curve. For closed curves, last point should
        duplicate the first.
    tol : float, optional
        Tolerance for intersection detection. Default 1e-8.
    fast : bool, optional
        If True, return after first intersection found. Default True.

    Returns
    -------
    has_intersection : bool
        True if self-intersection or collinear configuration detected.
    """
    n = X.shape[0]
    n_segs = n - 1

    if n_segs < 2:
        return False

    # Segment differences
    diff_X = np.diff(X, axis=0).T  # 2 x n_segs

    # Segment endpoints
    X1 = X[:-1, :]  # start points
    X2 = X[1:, :]   # end points

    # Bounding boxes
    seg_xmin = np.minimum(X1[:, 0], X2[:, 0])
    seg_xmax = np.maximum(X1[:, 0], X2[:, 0])
    seg_ymin = np.minimum(X1[:, 1], X2[:, 1])
    seg_ymax = np.maximum(X1[:, 1], X2[:, 1])

    # Check all non-adjacent segment pairs
    for p in range(n_segs - 1):
        q_start = p + 2  # skip adjacent segment
        if q_start >= n_segs:
            continue

        q_range = np.arange(q_start, n_segs)

        # Bounding box pre-filter
        bb_overlap = ~((seg_xmax[p] < seg_xmin[q_range]) |
                       (seg_xmin[p] > seg_xmax[q_range]) |
                       (seg_ymax[p] < seg_ymin[q_range]) |
                       (seg_ymin[p] > seg_ymax[q_range]))

        if not np.any(bb_overlap):
            continue

        q_test = q_range[bb_overlap]

        # Vectorized intersection test
        dp = diff_X[:, p]  # 2,
        dq = diff_X[:, q_test]  # 2 x n_test

        # Right-hand side
        b1 = X[q_test, 0] - X[p, 0]
        b2 = X[q_test, 1] - X[p, 1]

        # Determinant
        det_A = dp[1] * dq[0, :] - dp[0] * dq[1, :]

        # Skip near-parallel segments
        valid = np.abs(det_A) > 1e-14
        if not np.any(valid):
            continue

        # Solve using Cramer's rule
        t1 = np.zeros(len(q_test))
        t2 = np.zeros(len(q_test))

        t1[valid] = (-dq[1, valid] * b1[valid] + dq[0, valid] * b2[valid]) / det_A[valid]
        t2[valid] = (dp[0] * b2[valid] - dp[1] * b1[valid]) / det_A[valid]

        # Check valid intersections
        intersects = valid & (t1 > tol) & (t1 < 1 - tol) & (t2 > tol) & (t2 < 1 - tol)

        if np.any(intersects):
            return True

    # Check for rank deficiency (collinear points)
    X_cen = X - np.mean(X, axis=0)
    G = X_cen.T @ X_cen
    tr_G = G[0, 0] + G[1, 1]
    det_G = G[0, 0] * G[1, 1] - G[0, 1] * G[1, 0]
    disc = max(0, tr_G**2 - 4 * det_G)
    lambda_min = (tr_G - np.sqrt(disc)) / 2

    if lambda_min <= 1e-6:
        return True

    return False


def mask_level_set(
    mask: np.ndarray,
    sigma: float = 3.0,
    display: bool = False
) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    Compute the 0.5-level set of a Gaussian-smoothed binary mask.

    Mirrors MATLAB maskLevelSet.m: builds a Gaussian kernel with size
    ceil(sigma) (made odd), smooths the binary mask, and extracts the
    0.5 iso-contour.

    Parameters
    ----------
    mask : ndarray
        Binary image (0/1 or boolean).
    sigma : float, optional
        Standard deviation of Gaussian kernel. Default 3.0.
    display : bool, optional
        If True, display the result. Default False.

    Returns
    -------
    curves : list of ndarray
        List of closed curves (each n x 2 array).
    phi : ndarray
        Gaussian-smoothed image.
    """
    if not HAS_SKIMAGE:
        raise ImportError("scikit-image required for mask_level_set")

    # Ensure binary double
    mask = (mask > 0.5).astype(float)

    # Match MATLAB kernel size: ksz = ceil(sigma), made odd
    ksz = int(np.ceil(sigma))
    if ksz % 2 == 0:
        ksz += 1

    # Compute truncate value to achieve MATLAB-equivalent kernel size
    if sigma > 0:
        truncate = max((ksz - 1) / (2 * sigma), 0.1)
    else:
        truncate = 4.0

    # Gaussian smoothing with MATLAB-equivalent kernel size
    phi = gaussian(mask, sigma=sigma, mode='nearest', truncate=truncate)

    # Extract 0.5 iso-contour
    contours = find_contours(phi, level=0.5)

    # Convert to (x, y) format (skimage returns (row, col) = (y, x))
    curves = [contour[:, ::-1].copy() for contour in contours]

    if display:
        try:
            import matplotlib.pyplot as plt
            plt.figure()
            plt.imshow(phi, cmap='gray', origin='upper')
            for curve in curves:
                plt.plot(curve[:, 0], curve[:, 1], 'r-', linewidth=2)
            plt.axis('image')
            plt.axis('off')
            plt.show()
        except ImportError:
            pass

    return curves, phi


def crit_ensemble(
    contours: List[np.ndarray],
    min_arc: float = 5.0,
    tol_int: float = 1e-8,
    min_area: float = 0.0,
    verbose: bool = False,
) -> List[np.ndarray]:
    """
    Filter contour ensembles based on geometric criteria.

    Parameters
    ----------
    contours : list of ndarray
        List of contours (each M x 2 array of (x, y) points).
    min_arc : float, optional
        Minimum arc length. Default 5.0, matching ``SegParams.min_arc``.
    tol_int : float, optional
        Tolerance for self-intersection detection. Default 1e-8.
    min_area : float, optional
        Minimum enclosed area. Default 0.0.
    verbose : bool, optional
        When True, print per-image extraction/filter counts.  Default
        False — these prints used to fire once per source image and
        flooded the terminal during multi-hundred-image runs.

    Returns
    -------
    filtered : list of ndarray
        Contours that satisfy all criteria.
    """
    if verbose:
        print(f"{len(contours)} contours extracted.")

    filtered = []

    for contour in contours:
        if contour is None or len(contour) < 3:
            continue

        # Check if closed
        if np.linalg.norm(contour[0] - contour[-1]) > 1e-10:
            # Not closed, try to close it
            contour = np.vstack([contour, contour[0:1]])

        # Check arc length
        arc_length = np.sum(np.linalg.norm(np.diff(contour, axis=0), axis=1))
        if arc_length <= min_arc:
            continue

        # Check for self-intersection
        if selfintersect(contour, tol_int, fast=True):
            continue

        # Check area (shoelace formula)
        x = contour[:, 0]
        y = contour[:, 1]
        area = 0.5 * np.abs(np.dot(x[:-1], y[1:]) - np.dot(x[1:], y[:-1]) +
                           x[-1] * y[0] - x[0] * y[-1])
        if area <= min_area:
            continue

        filtered.append(contour)

    if verbose:
        print(f"{len(filtered)} contours are closed, sufficient length, "
              f"& not self-intersecting.")
    return filtered


# ---------------------------------------------------------------------------
# Per-image method resolution
# ---------------------------------------------------------------------------

def resolve_method_for_image(
    img: np.ndarray, params: SegParams
) -> Tuple[SegParams, str]:
    """Resolve the segmentation method for a specific image.

    Returns ``(effective_params, actual_method)``.  Today only one rule
    fires: ``multi_otsu`` on a binary image (≤ 2 unique intensity levels)
    falls back to ``mask`` because ``threshold_multiotsu`` requires more
    levels than classes and would otherwise raise.

    Common parameters (scale, min_arc, tol_int, sub_reg, etc.) survive
    the swap because ``dataclasses.replace`` copies every field except
    ``seg_type``.

    Parameters
    ----------
    img : ndarray
        Raw 2-D image *before* cropping or float-normalization.  We need
        the raw pixel values to count unique levels.
    params : SegParams
        User-requested segmentation parameters.

    Returns
    -------
    effective_params : SegParams
        Parameters to actually pass to ``grey_seg`` for this image.
    actual_method : str
        Segmentation method that will be applied.  Equal to
        ``params.seg_type`` unless a fallback fired.
    """
    # Count the levels in the region that will actually be thresholded:
    # grey_seg crops to sub_reg first, and a crop can drop intensity levels.
    counted = img
    if params.sub_reg is not None:
        (row_start, row_end), (col_start, col_end) = params.sub_reg
        counted = img[row_start:row_end, col_start:col_end]
    if params.seg_type == 'multi_otsu' and np.unique(counted).size <= 2:
        return replace(params, seg_type='mask'), 'mask'
    return params, params.seg_type


# ---------------------------------------------------------------------------
# Musketeer helpers
# ---------------------------------------------------------------------------

def _build_sub_params(parent: SegParams, method: str, idx: int = 0) -> SegParams:
    """Create a SegParams for *method*, inheriting common params from *parent*.

    Per-method overrides from ``parent.musketeer_overrides`` are applied,
    keyed by position *idx* in the methods list.  Cropping is disabled
    (already done by the caller) and ``check_criteria`` is False (filtering
    is deferred to the musketeer's final step).
    """
    overrides = parent.musketeer_overrides.get(idx, {})
    kw = {
        'seg_type': method,
        'scale': parent.scale,
        'min_arc': parent.min_arc,
        'tol_int': parent.tol_int,
        'min_area': parent.min_area,
        'sub_reg': None,          # cropping already applied
        'check_criteria': False,  # defer to musketeer's final filter
        'keep_border': parent.keep_border,  # propagate so sub-masks skip clear_border too
    }
    kw.update(overrides)
    return SegParams(**kw)


# ---------------------------------------------------------------------------
# Border handling (keep_border): gating, frame-hugging trace, and tags
# ---------------------------------------------------------------------------

@dataclass
class BoundaryMeta:
    """Per-boundary border tags, parallel to a list of boundary curves.

    touches_border : bool ndarray — whether each curve has any point on the frame.
    frame_frac     : float ndarray — fraction of each curve's arc length on the frame.
    closed         : bool ndarray or None — per-curve closure, set only by the
        curve-ensemble modality. ``None`` for image and EBSD input, where every
        boundary is closed by construction and the flag would be noise.

        It lives here because closure is *sample-indexed*, like the other two,
        and because ``srqd`` needs it to enforce that an ensemble is one chart:
        closed and open curves have no meaningful common intrinsic mean, so a
        mixed set must be split before it reaches the pipeline.
    """
    touches_border: np.ndarray
    frame_frac: np.ndarray
    closed: Optional[np.ndarray] = None


class FrameFractionWarning(UserWarning):
    """Kept shapes have a large fraction of their boundary on the image frame.

    Emitted by :func:`grey_seg` / :func:`_boundary_meta` when ``keep_border`` is
    set and a kept shape's on-frame arc fraction exceeds ``frame_frac_warn``
    (the frame-following segment is synthetic, not true silhouette geometry).

    A subclass of :class:`UserWarning` so non-EVIE callers see ordinary warning
    behavior, while the EVIE TUI can catch *this* type specifically and render an
    aggregated message instead of a raw per-image dump. Instances carry
    ``n_shapes`` (shapes over threshold in that image) and ``threshold``.
    """

    def __init__(self, message, *, n_shapes=0, threshold=0.0):
        super().__init__(message)
        self.n_shapes = n_shapes
        self.threshold = threshold


# px tolerance for "on the image frame" — covers the ~0.5-px inset of the
# 0.5 iso-contour and the 1-px pad offset.
_FRAME_EDGE_TOL = 1.0


def _maybe_clear_border(arr, params):
    """Apply skimage ``clear_border`` unless ``keep_border`` is set."""
    return arr if params.keep_border else clear_border(arr)


def _extract_curves(BW, params):
    """Trace boundary curves (returned in (x, y)) from a binary mask.

    When ``keep_border`` is set, pad the mask with a 1-px background ring so a
    frame-touching object traces as a closed, frame-hugging loop; the pad
    offset is then subtracted back so coordinates align with the original image.
    """
    pad = 1 if params.keep_border else 0
    if pad:
        BW = np.pad(BW, pad, mode='constant', constant_values=0)
    if params.scale > 0:
        curves, _ = mask_level_set(BW, sigma=params.scale)
    else:
        contours = find_contours(BW.astype(float), level=0.5)
        curves = [c[:, ::-1] for c in contours]  # (row,col) → (x,y)
    if pad:
        curves = [c - float(pad) for c in curves]
    return curves


# ---------------------------------------------------------------------------
# Mask caching for scale sweeps
#
# ``scale`` enters grey_seg in exactly ONE place: _extract_curves smooths the
# FINAL BINARY MASK with a Gaussian and takes the 0.5 level set (mirroring
# MATLAB maskLevelSet.m).  Everything upstream — I/O, cropping, thresholding,
# morphology, every method — is scale-independent, so the mask is identical
# at every swept scale.  A sweep can therefore segment once, cache the masks,
# and replay only the extraction tail per scale: bit-identical results at a
# fraction of the cost.
# ---------------------------------------------------------------------------

def _pack_mask(BW, params):
    """One cached mask entry: bit-packed (~8x smaller than bool) + the
    exact params _extract_curves would have received."""
    b = np.ascontiguousarray(BW != 0)
    return (np.packbits(b), b.shape, params)


def _unpack_mask(bits, shape):
    n = int(shape[0]) * int(shape[1])
    return np.unpackbits(bits, count=n).reshape(shape).astype(bool)


def boundaries_from_masks(mask_entries, params, scale):
    """Replay grey_seg's scale-dependent tail from cached masks at *scale*.

    ``mask_entries`` come from ``grey_seg(..., mask_out=...)`` — the final
    binary mask(s) of one grey_seg call (one entry per _extract_curves site:
    a singleton for every normal method, one per sub-method for
    musketeer-union).  Applies the Gaussian level-set extraction at the new
    scale and the same ``crit_ensemble`` filters; bit-identical to a full
    re-segmentation at that scale.
    """
    curves = []
    for bits, shape, p in mask_entries:
        BW = _unpack_mask(bits, shape)
        curves.extend(_extract_curves(BW, replace(p, scale=float(scale))))
    if params.check_criteria:
        return crit_ensemble(curves, params.min_arc, params.tol_int,
                             params.min_area)
    return curves


def _frame_metrics(contour, shape, tol=_FRAME_EDGE_TOL):
    """Return ``(touches_border, frame_frac)`` for one contour.

    ``shape`` is ``(H, W)`` of the (cropped) image; a point is "on the frame"
    when within ``tol`` of any of the four image edges. ``frame_frac`` is the
    fraction of total arc length whose segments lie entirely on the frame.
    """
    H, W = shape[0], shape[1]
    x = contour[:, 0]
    y = contour[:, 1]
    on = (x <= tol) | (x >= W - 1 - tol) | (y <= tol) | (y >= H - 1 - tol)
    if not on.any():
        return False, 0.0
    seg = np.linalg.norm(np.diff(contour, axis=0), axis=1)
    total = float(seg.sum())
    if total <= 0.0:
        return True, 0.0
    frame_arc = float(seg[on[:-1] & on[1:]].sum())
    return True, frame_arc / total


def _boundary_meta(boundaries, shape, params):
    """Compute ``BoundaryMeta`` for *boundaries* and emit a frame-fraction warning."""
    n = len(boundaries)
    touches = np.zeros(n, dtype=bool)
    fracs = np.zeros(n, dtype=float)
    for i, b in enumerate(boundaries):
        touches[i], fracs[i] = _frame_metrics(b, shape)
    if params.keep_border:
        heavy = int(np.count_nonzero(fracs > params.frame_frac_warn))
        if heavy:
            warnings.warn(
                FrameFractionWarning(
                    f"{heavy} kept shape(s) have more than "
                    f"{params.frame_frac_warn:.0%} of their boundary on the image "
                    f"frame (synthetic edge, not true silhouette geometry).",
                    n_shapes=heavy,
                    threshold=params.frame_frac_warn,
                ),
                stacklevel=2,
            )
    return BoundaryMeta(touches_border=touches, frame_frac=fracs)


# ---------------------------------------------------------------------------
# grey_seg — main segmentation dispatcher
# ---------------------------------------------------------------------------

def grey_seg(
    img: np.ndarray,
    params: Optional[SegParams] = None,
    return_meta: bool = False,
    mask_out: Optional[list] = None,
):
    """
    Segment a grayscale image using configurable methods.

    Parameters
    ----------
    img : ndarray
        2-D grayscale image.
    params : SegParams, optional
        Segmentation parameters. If None, uses defaults.
    return_meta : bool, optional
        When True, also return a ``BoundaryMeta`` (per-boundary
        ``touches_border`` / ``frame_frac`` tags) as a 4th element. Default
        False preserves the ``(boundaries, diff_x, diff_y)`` signature.
    mask_out : list, optional
        When given, the scale-INDEPENDENT binary mask(s) feeding boundary
        extraction are appended as packed entries (see ``_pack_mask``), so a
        scale sweep can replay only the extraction tail via
        ``boundaries_from_masks`` instead of re-segmenting.

    Returns
    -------
    boundaries : list of ndarray
        List of boundary curves (each n x 2 array).
    diff_x : float
        Horizontal offset from cropping.
    diff_y : float
        Vertical offset from cropping.
    meta : BoundaryMeta, optional
        Returned only when ``return_meta=True``.
    """
    if not HAS_SKIMAGE:
        raise ImportError("scikit-image required for grey_seg")

    if params is None:
        params = SegParams()

    if params.seg_type not in SEG_METHODS:
        raise ValueError(
            f"Unknown segmentation type: {params.seg_type!r}. "
            f"Choose from: {', '.join(SEG_METHODS)}"
        )

    diff_x = 0.0
    diff_y = 0.0

    # Optional cropping
    if params.sub_reg is not None:
        (row_start, row_end), (col_start, col_end) = params.sub_reg
        img = img[row_start:row_end, col_start:col_end]
        diff_x = img.shape[1] / 2 - (col_start + col_end) / 2
        diff_y = img.shape[0] / 2 - (row_start + row_end) / 2

    # Normalize to float [0, 1] for methods that need it
    img_f = img.astype(float)
    if img_f.max() > 0:
        img_f = img_f / img_f.max()

    img_shape = img.shape  # (cropped) frame extent for border tagging

    def _result(boundaries):
        # Default path stays zero-overhead and bit-identical.
        if not return_meta and not params.keep_border:
            return boundaries, diff_x, diff_y
        meta = _boundary_meta(boundaries, img_shape, params)  # also emits frame warning
        if return_meta:
            return boundaries, diff_x, diff_y, meta
        return boundaries, diff_x, diff_y

    # --- Musketeer: multi-method fusion ---
    if params.seg_type == 'musketeer':
        methods = params.musketeer_methods
        if len(methods) < 2:
            raise ValueError(
                "Musketeer requires at least 2 methods, "
                f"got {len(methods)}: {methods!r}"
            )

        if params.musketeer_mode == 'union':
            all_curves: List[np.ndarray] = []
            for idx, method in enumerate(methods):
                sub_params = _build_sub_params(params, method, idx)
                sub_BW = _segment(img, img_f, sub_params)
                if mask_out is not None:
                    mask_out.append(_pack_mask(sub_BW, sub_params))
                all_curves.extend(_extract_curves(sub_BW, sub_params))
            if params.check_criteria:
                boundaries = crit_ensemble(
                    all_curves, params.min_arc, params.tol_int, params.min_area
                )
            else:
                boundaries = all_curves
            return _result(boundaries)

        elif params.musketeer_mode == 'vote':
            masks = []
            for idx, method in enumerate(methods):
                sub_params = _build_sub_params(params, method, idx)
                sub_BW = _segment(img, img_f, sub_params)
                masks.append(sub_BW.astype(float))
            votes = np.sum(masks, axis=0)
            BW = votes > len(methods) / 2
            # Fall through to normal boundary extraction below
        else:
            raise ValueError(
                f"Unknown musketeer mode: {params.musketeer_mode!r}. "
                "Choose 'union' or 'vote'."
            )
    else:
        # --- Dispatch to segmentation method ---
        BW = _segment(img, img_f, params)

    # Smooth with Gaussian level-set or extract boundaries directly
    # (pads + offset-corrects when keep_border is set, for frame-hugging closure)
    if mask_out is not None:
        mask_out.append(_pack_mask(BW, params))
    curves = _extract_curves(BW, params)

    # Filter by criteria
    if params.check_criteria:
        boundaries = crit_ensemble(curves, params.min_arc, params.tol_int, params.min_area)
    else:
        boundaries = curves

    return _result(boundaries)


def _segment(img: np.ndarray, img_f: np.ndarray, params: SegParams) -> np.ndarray:
    """Dispatch to the selected segmentation method. Returns a binary mask."""

    seg = params.seg_type

    # -- Morphological top-hat + erosion (MATLAB: imtophat + imerode) --
    if seg == 'morph':
        gimg = morphology.white_tophat(img, disk(params.morph_radius))
        gimg = erosion(gimg, disk(params.erosion_radius))
        gimg = (gimg - gimg.min()) / (gimg.max() - gimg.min() + 1e-10)
        BW = gimg > filters.threshold_otsu(gimg)
        return _maybe_clear_border(BW, params)

    # -- Watershed on complement (MATLAB: watershed(imcomplement(img))) --
    if seg == 'watershed':
        from skimage.segmentation import watershed as sk_watershed
        complement = 1.0 - img_f
        labels = sk_watershed(complement)
        # Clear border-touching regions before extracting boundaries;
        # clear_border on the boundary mask itself removes the entire
        # connected boundary network.
        labels = _maybe_clear_border(labels, params)
        BW = segmentation.find_boundaries(labels, mode='thick')
        return BW

    # -- Adaptive thresholding (MATLAB: adaptthresh(imcomplement(img))) --
    if seg == 'adapt':
        complement = 1.0 - img_f  # match MATLAB imcomplement
        block = params.adapt_block
        if block % 2 == 0:
            block += 1  # must be odd
        thresh = filters.threshold_local(complement, block_size=block)
        BW = complement > thresh
        return _maybe_clear_border(BW, params)

    # -- Canny edge detection --
    if seg == 'edge':
        from skimage.feature import canny
        BW = canny(img_f, sigma=params.canny_sigma)
        return _maybe_clear_border(BW, params)

    # -- Direct mask input (binary images only) --
    if seg == 'mask':
        unique_vals = np.unique(img_f)
        # Allow binary images: at most two distinct intensity levels
        if len(unique_vals) > 2:
            raise ValueError(
                "mask segmentation requires a binary image (at most 2 intensity "
                f"levels), but the image has {len(unique_vals)} distinct levels. "
                "Use a different segmentation method for grayscale images."
            )
        BW = img_f > 0.5
        return _maybe_clear_border(BW, params)

    # -- Chan-Vese (region-based active contour) --
    if seg == 'chan_vese':
        cv = segmentation.chan_vese(
            img_f,
            mu=params.cv_mu,
            max_num_iter=params.cv_iterations,
        )
        # chan_vese returns the segmentation directly (bool array)
        return _maybe_clear_border(cv, params)

    # -- Felzenszwalb graph-based segmentation --
    if seg == 'felzenszwalb':
        # felzenszwalb needs a 3-channel or 2-d float image
        labels = segmentation.felzenszwalb(
            img_f,
            scale=params.fz_scale,
            min_size=params.fz_min_size,
        )
        labels = _maybe_clear_border(labels, params)
        BW = segmentation.find_boundaries(labels, mode='thick')
        return BW

    # -- SLIC superpixels (Python-only for now; see docs/modules.md) --
    # Raw SLIC produces spatially regular tiles; merge similar neighbors
    # via a Region Adjacency Graph so boundaries follow intensity edges.
    if seg == 'slic':
        try:
            from skimage.graph import rag_mean_color, cut_threshold
        except ImportError:
            from skimage.future.graph import rag_mean_color, cut_threshold

        labels = segmentation.slic(
            img_f,
            n_segments=params.slic_n_segments,
            compactness=params.slic_compactness,
            channel_axis=None,  # grayscale
            start_label=0,
        )
        # Build RAG on mean intensity and merge similar neighbors
        rag = rag_mean_color(img_f, labels)
        labels = cut_threshold(labels, rag, thresh=params.slic_rag_thresh)
        labels = _maybe_clear_border(labels, params)
        BW = segmentation.find_boundaries(labels, mode='thick')
        return BW

    # -- Multi-Otsu thresholding --
    if seg == 'multi_otsu':
        # Defensive guard: if a binary image slips through here (e.g. via
        # musketeer composition), fall back to mask logic instead of
        # raising in skimage.  The top-level resolve_method_for_image
        # catches the common case earlier; this covers nested dispatch.
        if np.unique(img).size <= 2:
            BW = img_f > 0.5
            return _maybe_clear_border(BW, params)
        # No more classes than the (cropped) image has levels:
        # threshold_multiotsu refuses to split N levels into more than N.
        classes = min(params.multi_otsu_classes, int(np.unique(img).size))
        if classes < 2:
            BW = img_f > 0.5
            return _maybe_clear_border(BW, params)
        thresholds = filters.threshold_multiotsu(img, classes=classes)
        # Use highest threshold to isolate brightest class
        BW = img > thresholds[-1]
        return _maybe_clear_border(BW, params)

    raise ValueError(f"Unknown segmentation type: {seg!r}")
