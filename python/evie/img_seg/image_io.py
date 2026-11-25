"""
Image I/O utilities for loading images from files.

Author: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
Python port: Claude Code
"""

import numpy as np
from typing import TYPE_CHECKING, Callable, List, Optional, Tuple, Union
from pathlib import Path
from dataclasses import dataclass

if TYPE_CHECKING:          # for the 'SegParams' annotation; no runtime import
    from evie.img_seg.segmentation import SegParams

# Optional imports for image loading
try:
    from skimage import io as skio
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


def load_image(
    path: Union[str, Path],
    as_gray: bool = True,
    normalize: bool = True
) -> np.ndarray:
    """
    Load an image from file.

    Parameters
    ----------
    path : str or Path
        Path to the image file.
    as_gray : bool, optional
        If True, convert to grayscale. Default True.
    normalize : bool, optional
        If True, normalize to 0-255 uint8 range. Default True.

    Returns
    -------
    img : ndarray
        Loaded image as numpy array.

    Raises
    ------
    ImportError
        If neither scikit-image nor PIL is available.
    FileNotFoundError
        If the image file does not exist.

    Notes
    -----
    Prefers scikit-image if available, falls back to PIL.
    For grayscale images, returns 2D array.
    For color images with as_gray=False, returns 3D array (H, W, C).

    Examples
    --------
    >>> img = load_image('image.tif')
    >>> print(img.shape, img.dtype)
    (512, 512) uint8

    >>> img_color = load_image('image.png', as_gray=False)
    >>> print(img_color.shape)
    (512, 512, 3)
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")
    # Size and declared dimensions, from the header, before any decode: every
    # caller (workflows, engine, dashboard previews, library users) gets it.
    from evie.validation import validate_image_file
    validate_image_file(path)

    if HAS_SKIMAGE:
        if as_gray:
            img = skio.imread(str(path), as_gray=True)
        else:
            img = skio.imread(str(path))

        # Normalize to 0-255 range if needed
        if normalize and img.max() <= 1.0 and img.dtype in (np.float32, np.float64):
            img = (img * 255).astype(np.uint8)
        elif normalize and img.dtype != np.uint8:
            img = ((img - img.min()) / (img.max() - img.min() + 1e-10) * 255).astype(np.uint8)

    elif HAS_PIL:
        pil_img = Image.open(str(path))
        if as_gray:
            pil_img = pil_img.convert('L')
        else:
            pil_img = pil_img.convert('RGB')
        img = np.array(pil_img)

    else:
        raise ImportError(
            "Either scikit-image or PIL required for image loading. "
            "Install with: pip install scikit-image pillow"
        )

    return img


def load_tiff_volume(
    path: Union[str, Path],
    slices: Optional[range] = None
) -> np.ndarray:
    """
    Load a multi-page TIFF as a 3D volume.

    Parameters
    ----------
    path : str or Path
        Path to the TIFF file.
    slices : range, optional
        Subset of slices to load. If None, loads all.

    Returns
    -------
    volume : ndarray, shape (D, H, W) or (H, W, D)
        3D volume array.

    Notes
    -----
    For large volumes, consider using slices parameter to load
    only a subset of the data.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"TIFF file not found: {path}")
    from evie.validation import validate_image_file
    validate_image_file(path)              # header only; volumes have their own cap

    # Prefer imageio (installed with scikit-image) for multi-page TIFFs
    try:
        import imageio.v3 as iio
        vol = iio.imread(str(path))
        if slices is not None:
            vol = vol[slices]
        return vol
    except ImportError:
        pass

    if HAS_PIL:
        from PIL import Image
        img = Image.open(str(path))
        frames = []
        try:
            while True:
                frames.append(np.array(img))
                img.seek(img.tell() + 1)
        except EOFError:
            pass
        vol = np.stack(frames, axis=0)
        if slices is not None:
            vol = vol[slices]
        return vol
    else:
        raise ImportError("scikit-image or PIL required for TIFF loading")


# Supported image extensions
_IMG_EXTS = {'.tif', '.tiff', '.png', '.jpg', '.jpeg', '.bmp'}

# EBSD orientation maps are a second *modality*, not another image format: they
# carry a crystal orientation per point rather than an intensity, so none of the
# grayscale segmentation methods apply to them.  Mirrored from the canonical
# definition in ``evie.ebsd.io.EBSD_EXTS`` -- duplicated deliberately rather
# than imported, because importing evie.ebsd here would create a cycle
# (evie.ebsd.boundaries imports evie.img_seg.segmentation).  The two sets are
# pinned together by ``test_ebsd_gating.py::test_extension_sets_agree``.
_EBSD_EXTS = {'.ctf', '.ang'}

# Everything file discovery will pick up, either modality.
#: Curve-ensemble files -- shapes supplied directly rather than computed.
#  Duplicated from evie.curve_io.io.CURVE_EXTS for the same reason _EBSD_EXTS is
#  duplicated from evie.ebsd.io: importing the modality package here would
#  cycle.  test_curve_input.py::test_extension_sets_agree pins them together.
_CURVE_EXTS = {'.csv', '.npz', '.mat', '.shp', '.geojson', '.gpkg'}


def _is_curve_file(path) -> bool:
    """Is this file actually a curve ensemble?

    ``.ctf`` and ``.ang`` name a modality; ``.npz`` does not -- it is a generic
    container, and **evie writes its own saved results as .npz**.  Claiming the
    extension outright made a results file sitting beside a dataset look like
    an input and raised a spurious MixedModalityError.  So a ``.npz`` is
    admitted only if it says it is a curve ensemble, by carrying the ``format``
    key that :func:`evie.curve_io.write_curves_npz` writes.

    ``.csv`` is claimed on extension: it has no header to inspect, and a CSV in
    a data directory is not plausibly anything else.
    """
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == '.csv':
        return True
    if suffix == '.npz':
        try:
            # numpy allocates what an array's header declares before reading
            # it, so a crafted 'format' could declare gigabytes.  A format tag
            # is a short string: look at the header first.
            from evie.validation import npz_member_bytes
            declared = npz_member_bytes(p)
            if declared.get('format', 0) > 4096:
                return False
            with np.load(p, allow_pickle=False) as z:
                return ('format' in z.files
                        and str(z['format']).startswith('evie-curves'))
        except Exception:
            return False        # unreadable: not our input, and discovery is
    if suffix == '.mat':        # not the place to raise about it
        try:
            from scipy.io import whosmat
            return any(name == 'format' for name, _, _ in whosmat(str(p)))
        except Exception:
            return False
    # Geospatial vector formats name a modality the way .ctf does -- a .shp is
    # not plausibly anything but geometry -- so claim them on extension and let
    # the reader raise if the [gis] extra is missing.  Inspecting would mean
    # importing geopandas during discovery, which is the cost the lazy import
    # exists to avoid.
    return suffix in {'.shp', '.geojson', '.gpkg'}


_ALL_EXTS = _IMG_EXTS | _EBSD_EXTS | _CURVE_EXTS


def _is_input_file(path) -> bool:
    """Should file discovery pick this file up at all?

    Extension is enough for images and orientation maps.  ``.npz`` needs its
    contents checked -- see :func:`_is_curve_file`.
    """
    suffix = Path(path).suffix.lower()
    if suffix in _CURVE_EXTS:
        return _is_curve_file(path)
    return suffix in _ALL_EXTS


class MixedModalityError(ValueError):
    """Raised when one dataset mixes orientation maps and ordinary images.

    An ensemble that is half photographs and half orientation maps is not a
    coherent comparison, so this refuses rather than guessing which the user
    meant.
    """


#: Grayscale segmentation fields that have no meaning for an orientation map.
#: Passing one alongside EBSD input is a user error worth reporting, not a
#: setting to accept and silently discard.
_GRAYSCALE_ONLY_FIELDS = (
    'seg_type', 'morph_radius', 'erosion_radius', 'adapt_block',
    'canny_sigma', 'cv_iterations',
)


def _apply_index_selection(file_label_pairs, indices, exclude_indices):
    """Positional subsetting of a discovered file list.

    Shared by both modality arms so ``indices`` / ``exclude_indices`` cannot
    come to mean subtly different things on EBSD than on images.
    """
    if indices is not None:
        return [file_label_pairs[i] for i in indices]
    if exclude_indices is not None:
        exclude_set = set(exclude_indices)
        return [p for i, p in enumerate(file_label_pairs) if i not in exclude_set]
    return list(file_label_pairs)


def _classify_modality(file_label_pairs) -> str:
    """``'grayscale'`` or ``'ebsd'`` for a discovered file list.

    Raises
    ------
    MixedModalityError
        If both modalities are present.
    """
    suffixes = {Path(f).suffix.lower() for f, _ in file_label_pairs}
    present = {
        'ebsd': sorted(suffixes & _EBSD_EXTS),
        'grayscale': sorted(suffixes & _IMG_EXTS),
        'curves': sorted(suffixes & _CURVE_EXTS),
    }
    found = {k: v for k, v in present.items() if v}
    if len(found) > 1:
        detail = '; '.join(f"{k} ({', '.join(v)})" for k, v in found.items())
        raise MixedModalityError(
            f"this dataset mixes modalities: {detail}. They are different "
            "kinds of input and cannot form one coherent ensemble — split "
            "them into separate directories."
        )
    return next(iter(found), 'grayscale')


def _reject_grayscale_params(params) -> None:
    """Refuse grayscale-only settings on an EBSD run, naming each one."""
    from .segmentation import SegParams
    defaults = SegParams()
    offending = [
        f for f in _GRAYSCALE_ONLY_FIELDS
        if getattr(params, f, None) != getattr(defaults, f, None)
    ]
    if offending:
        raise ValueError(
            "these segmentation settings do not apply to EBSD orientation "
            f"maps and were not silently ignored: {', '.join(sorted(offending))}. "
            "EBSD uses misorientation_threshold / min_pixels / ci_floor / phase "
            "instead; scale, min_arc, tol_int, sub_reg and keep_border are shared."
        )


def _import_and_segment_curves(
    file_label_pairs, params, *, indices=None, exclude_indices=None,
    progress_callback=None, return_meta=False,
):
    """Curve-ensemble arm of :func:`import_and_segment`.

    Nothing is segmented here -- the shapes arrive already traced. The arm
    exists so that supplying curves is an *input modality* like any other and
    everything downstream (SRQD, PGA, MMD, the dashboard) is unchanged.

    Closure travels in ``BoundaryMeta.closed``. When the directory yields a
    **mixed** ensemble and the caller did not ask for meta, this raises rather
    than returning: closed and open curves cannot share a coordinate chart, and
    a caller holding only ``(bnd, labels, img_info)`` has no way to learn which
    is which. It would then hit ``srqd``'s default ``stype='periodic'`` and
    every open curve would be silently closed -- pi to 5.5598 on a unit
    semicircle, and every downstream number computed on a shape nobody
    supplied. Refusing is the only honest option; ``return_meta=True`` gets the
    flags and ``evie.curve_io.split_by_closure`` does the partition.
    """
    from evie.curve_io import (CSV_EXTS, GIS_EXTS, read_curve_csv, read_curves_gis,
                             read_curves_mat, read_curves_npz)
    from .segmentation import BoundaryMeta

    _reject_grayscale_params(params)
    selected = _apply_index_selection(file_label_pairs, indices, exclude_indices)

    from evie.validation import validate_curve_file
    boundaries, labels, closed, img_info = [], [], [], []
    for n, (path, label) in enumerate(selected):
        suffix = Path(path).suffix.lower()
        validate_curve_file(Path(path))     # sizes, declared ones included, first
        if suffix in CSV_EXTS:
            pts, is_closed = read_curve_csv(path)
            curves, flags = [pts], [is_closed]
            file_labels = None
        else:
            if suffix in GIS_EXTS:
                ens = read_curves_gis(path)
            elif suffix == '.mat':
                ens = read_curves_mat(path)
            else:
                ens = read_curves_npz(path)
            curves, flags = ens.curves, list(ens.closed)
            # A packed file may carry its own labels; the directory label wins
            # only when the file does not say.  Keeping the file's labels lets
            # one .npz hold both groups of a two-sample test.
            if any(l != 'curves' for l in ens.labels):
                label = None
                file_labels = ens.labels
            else:
                file_labels = None

        for k, (c, f) in enumerate(zip(curves, flags)):
            boundaries.append(np.asarray(c, dtype=float))
            closed.append(bool(f))
            if suffix in CSV_EXTS or file_labels is None:
                labels.append(label if label is not None else Path(path).stem)
            else:
                labels.append(file_labels[k])

        img_info.append(ImageInfo(
            img=None, boundaries=curves, dx=0.0, dy=0.0,
            label=label if label is not None else Path(path).stem,
            name=Path(path).stem, method_used='curves',
        ))
        if progress_callback is not None:
            progress_callback(1)        # one per file, as for images

    closed_arr = np.array(closed, dtype=bool)
    labels_arr = np.array(labels, dtype=object)

    if not return_meta and closed_arr.any() and not closed_arr.all():
        n_c = int(closed_arr.sum())
        raise MixedModalityError(
            f"this curve ensemble is mixed: {n_c} closed and "
            f"{len(closed_arr) - n_c} open curves. Closed and open curves are "
            "different objects under different constraints -- their intrinsic "
            "mean is not meaningful and they cannot share a coordinate chart, "
            "so they must be analysed separately.\n"
            "  Call import_and_segment(..., return_meta=True) to receive the "
            "per-curve flags in BoundaryMeta.closed, then split with "
            "evie.curve_io.split_by_closure and run the pipeline on each part."
        )

    if return_meta:
        return boundaries, labels_arr, img_info, BoundaryMeta(
            touches_border=np.zeros(len(boundaries), dtype=bool),
            frame_frac=np.zeros(len(boundaries), dtype=float),
            closed=closed_arr,
        )
    return boundaries, labels_arr, img_info


def _import_and_segment_ebsd(
    file_label_pairs, params, *, indices=None, exclude_indices=None,
    progress_callback=None, return_meta=False,
):
    """EBSD arm of :func:`import_and_segment`.

    Produces exactly what the grayscale arm produces -- ``bnd``, ``labels``,
    ``img_info`` -- so every downstream consumer (SRQD, PGA, MMD, the dashboard)
    is unchanged.  One *grain* becomes one boundary, i.e. one **sample**.
    """
    from evie.ebsd import EBSDParams, grain_boundaries, load_ebsd, reconstruct_grains
    from .segmentation import BoundaryMeta

    _reject_grayscale_params(params)

    selected = _apply_index_selection(file_label_pairs, indices, exclude_indices)

    ebsd_params = EBSDParams(
        misorientation_threshold=params.misorientation_threshold,
        min_pixels=params.min_pixels,
        ci_floor=params.ci_floor,
        phase=params.phase,
        two_pass=params.two_pass,
        drop_irregular=params.drop_irregular,
        keep_border=params.keep_border,
    )

    from evie.validation import validate_ebsd_file
    boundaries, labels, img_info = [], [], []
    touches, fracs = [], []
    for n, (path, label) in enumerate(selected):
        validate_ebsd_file(Path(path))      # every map, not a sample of them
        omap = load_ebsd(path)
        grains = reconstruct_grains(omap, ebsd_params)
        curves, curve_labels = grain_boundaries(
            grains, params, return_labels=True
        )
        for c, lab in zip(curves, curve_labels):
            boundaries.append(c)
            labels.append(label)
            touches.append(bool(grains.touches_border.get(lab, False)))
            fracs.append(0.0)
        img_info.append(ImageInfo(
            img=grains.grain_id, boundaries=curves, dx=0.0, dy=0.0,
            label=label, name=Path(path).stem, method_used='ebsd',
        ))
        if progress_callback is not None:
            progress_callback(1)        # one per file, as for images

    labels_arr = np.array(labels, dtype=object)
    if return_meta:
        return boundaries, labels_arr, img_info, BoundaryMeta(
            touches_border=np.array(touches, dtype=bool),
            frame_frac=np.array(fracs, dtype=float),
        )
    return boundaries, labels_arr, img_info


@dataclass
class ImageInfo:
    """
    Per-source-image metadata for visualization.

    Mirrors the MATLAB img_info struct returned by import_and_segment.

    Attributes
    ----------
    img : ndarray
        Preprocessed grayscale image (before grey_seg cropping).
    boundaries : list of ndarray
        Boundaries extracted from this image.
    dx : float
        Horizontal crop offset from grey_seg for overlay alignment.
    dy : float
        Vertical crop offset from grey_seg for overlay alignment.
    label : str
        Group name (subfolder name or directory name).
    name : str
        Source filename (stem, no extension).
    method_used : str
        Segmentation method actually applied to this image.  Usually
        equals the user-requested method, but differs when a per-image
        fallback fired (e.g. multi_otsu → mask on a binary image).
        Empty string when not tracked (legacy callers).
    """
    img: np.ndarray
    boundaries: List[np.ndarray]
    dx: float
    dy: float
    label: str
    name: str
    method_used: str = ''


#: Label given to loose top-level images when subdirectories also exist.
#: Not a designed ensemble — see :func:`discover_groups`.
ROOT_LABEL = 'root'


def discover_groups(img_dir: Union[str, Path]) -> List[str]:
    """Candidate ensemble labels for *img_dir*, in discovery order.

    Derived from :func:`_discover_file_label_pairs` rather than re-deriving the
    layout rules, so the groups offered for selection are exactly the labels a
    run will produce — the same single-source-of-truth guarantee that already
    binds preview ordering to run ordering.

    A label appears only if it actually owns images.  In particular ``'root'``
    is present only when loose top-level images exist alongside subdirectories:
    that combination silently became the second ensemble of a two-sample test
    before groups were selected explicitly, so surfacing it
    here is what lets the caller refuse to guess.

    Parameters
    ----------
    img_dir : str or Path
        Root image directory.

    Returns
    -------
    groups : list of str
        Unique labels, ordered as discovered (subdirectories sorted, then
        ``'root'`` when present).
    """
    pairs = _discover_file_label_pairs(img_dir)
    return list(dict.fromkeys(label for _, label in pairs))


def _discover_file_label_pairs(
    img_dir: Union[str, Path],
) -> List[Tuple[Path, str]]:
    """Discover ``(file_path, label)`` pairs from an image directory.

    Subdirectory names become group labels; top-level files get ``'root'``
    (when subdirectories exist) or the directory name (flat layout).
    Hidden directories (names starting with ``'.'``) are skipped.

    Parameters
    ----------
    img_dir : str or Path
        Root image directory.

    Returns
    -------
    file_label_pairs : list of (Path, str)
        Deterministically ordered pairs suitable for indexing by position.
    """
    img_dir = Path(img_dir)
    if not img_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {img_dir}")

    # A saved custom-ensemble set is a directory holding a manifest instead of
    # images.  Resolving it here — the single place every consumer derives its
    # file/label list from — is what lets group selection, per-ensemble
    # segmentation, the preview browser, index subsetting and session save/load
    # treat a hand-built set exactly like a directory of subfolders.
    from evie.ensembles import is_ensemble_dir
    if is_ensemble_dir(img_dir):
        from evie.ensembles import resolve as _resolve_ensembles
        return _resolve_ensembles(img_dir)

    subdirs = sorted([
        d for d in img_dir.iterdir()
        if d.is_dir() and not d.name.startswith(".")
    ])
    top_files = sorted([
        f for f in img_dir.iterdir()
        if f.is_file() and _is_input_file(f)
    ])

    file_label_pairs: List[Tuple[Path, str]] = []

    if subdirs:
        for sd in subdirs:
            files = sorted([
                f for f in sd.iterdir()
                if f.is_file() and _is_input_file(f)
            ])
            for f in files:
                file_label_pairs.append((f, sd.name))
        for f in top_files:
            file_label_pairs.append((f, ROOT_LABEL))
    else:
        dir_label = img_dir.name
        for f in top_files:
            file_label_pairs.append((f, dir_label))

    return file_label_pairs


def _discover_subdir_labels(img_dir: Union[str, Path]) -> List[str]:
    """Return the names of immediate subdirectories of *img_dir*.

    Used by the mmd workflow's per-subdirectory-methods branch to enumerate
    candidate ensembles before prompting for per-subdir segmentation params.
    Hidden directories (names starting with ``'.'``) are skipped.  Returns
    an empty list for flat directories.

    Parameters
    ----------
    img_dir : str or Path
        Root image directory.

    Returns
    -------
    labels : list of str
        Subdirectory names in sorted order.
    """
    img_dir = Path(img_dir)
    if not img_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {img_dir}")

    return sorted([
        d.name for d in img_dir.iterdir()
        if d.is_dir() and not d.name.startswith(".")
    ])


def import_and_segment(
    img_dir: Union[str, Path],
    params: 'SegParams',
    rgb2gray: bool = True,
    complement: bool = False,
    vol_skip: int = 1,
    vol_range: Optional[Tuple[int, int]] = None,
    indices: Optional[List[int]] = None,
    exclude_indices: Optional[List[int]] = None,
    progress_callback: Optional[Callable[[int], None]] = None,
    return_meta: bool = False,
    mask_out: Optional[list] = None,
):
    """
    Scan a directory for images, segment each, and collect boundaries.

    Mirrors the MATLAB ``import_and_segment.m`` function.  Subdirectory
    names become ensemble labels for downstream two-sample tests.

    Parameters
    ----------
    img_dir : str or Path
        Root image directory.  If it contains subfolders with images,
        each subfolder name is used as the group label.  If the
        directory is flat (images only), all boundaries share the
        directory name as label.
    params : SegParams
        Segmentation parameters forwarded to ``grey_seg``.
    rgb2gray : bool, optional
        Convert color images to grayscale. Default True.
    complement : bool, optional
        Invert the image before segmentation. Default False.
    vol_skip : int, optional
        Slice stride for 3-D TIFF volumes. Default 1.
    vol_range : (int, int), optional
        ``(start, stop)`` slice range for 3-D TIFF volumes.
    indices : list of int, optional
        If provided, only segment files at these positions in the
        discovery order.  Mutually exclusive with *exclude_indices*.
    exclude_indices : list of int, optional
        If provided, skip files at these positions.  Mutually exclusive
        with *indices*.

    Returns
    -------
    boundaries : list of ndarray
        All extracted boundaries across every image.
    labels : ndarray of str, shape (N,)
        Group label for each boundary.
    img_info : list of ImageInfo
        Per-source-image structs for visualization.
    return_meta : bool, optional
        When True, also return a ``BoundaryMeta`` (per-boundary
        ``touches_border`` / ``frame_frac`` tags, aligned with *boundaries*) as
        a 4th element. Default False preserves the 3-tuple signature.
    mask_out : list, optional
        When given, one ``(label, mask_entries, eff_params)`` tuple per
        grey_seg call (image or volume slice, discovery order) is appended:
        the scale-independent binary masks a scale sweep replays via
        ``boundaries_from_masks`` instead of re-segmenting.
    """
    from .segmentation import (  # local to avoid circular import
        grey_seg, resolve_method_for_image, BoundaryMeta,
    )

    file_label_pairs = _discover_file_label_pairs(img_dir)

    # Modality gate.  EBSD orientation maps carry an orientation per point
    # rather than an intensity, so the grayscale methods are meaningless on
    # them.  Dispatch here -- the one place every consumer derives its file list
    # from -- so preview, subsetting and session replay all agree on modality.
    modality = _classify_modality(file_label_pairs)
    if modality == 'ebsd':
        return _import_and_segment_ebsd(
            file_label_pairs, params,
            indices=indices, exclude_indices=exclude_indices,
            progress_callback=progress_callback, return_meta=return_meta,
        )
    if modality == 'curves':
        return _import_and_segment_curves(
            file_label_pairs, params,
            indices=indices, exclude_indices=exclude_indices,
            progress_callback=progress_callback, return_meta=return_meta,
        )

    # Apply index filtering
    file_label_pairs = _apply_index_selection(
        file_label_pairs, indices, exclude_indices
    )

    if not file_label_pairs:
        print(f"Warning: no supported images found in {img_dir}")
        empty = [], np.array([], dtype=str), []
        if return_meta:
            return (*empty, BoundaryMeta(
                touches_border=np.array([], dtype=bool),
                frame_frac=np.array([], dtype=float),
            ))
        return empty

    all_boundaries: List[np.ndarray] = []
    all_labels: List[str] = []
    all_img_info: List[ImageInfo] = []
    all_touches: List[bool] = []
    all_fracs: List[float] = []

    from evie.validation import validate_image_file
    for fpath, label in file_label_pairs:
        # A volume is a TIFF with more than one page, read from its header, as
        # MATLAB's imfinfo counts it.  This used to decode every TIFF in full
        # (before any size check) and call it a volume when the array was 3-D
        # with more than one entry on its first axis, which made a single-page
        # RGB TIFF, shape (h, w, 3), a "volume" of h one-row slices.
        is_volume = False
        if fpath.suffix.lower() in ('.tif', '.tiff'):
            is_volume = validate_image_file(fpath) > 1
            if is_volume:
                vol = load_tiff_volume(fpath)
                if vol.ndim != 3:
                    raise ValueError(
                        f"{fpath.name}: a multi-page TIFF decoded to shape "
                        f"{vol.shape}; volumes must be single-channel pages")

        if is_volume:
            # 3-D volume: iterate over slices
            if vol_range is not None:
                sl = range(vol_range[0], vol_range[1], vol_skip)
            else:
                sl = range(0, vol.shape[0], vol_skip)

            for si in sl:
                frame = vol[si]
                if complement:
                    frame = 255 - frame if frame.max() > 1 else 1.0 - frame
                eff_params, actual_method = resolve_method_for_image(frame, params)
                entries = [] if mask_out is not None else None
                if return_meta:
                    bnd, dx, dy, meta = grey_seg(frame, eff_params,
                                                 return_meta=True,
                                                 mask_out=entries)
                else:
                    bnd, dx, dy = grey_seg(frame, eff_params, mask_out=entries)
                    meta = None
                if mask_out is not None:
                    mask_out.append((label, entries, eff_params))
                for j, b in enumerate(bnd):
                    all_boundaries.append(b)
                    all_labels.append(label)
                    if meta is not None:
                        all_touches.append(bool(meta.touches_border[j]))
                        all_fracs.append(float(meta.frame_frac[j]))
                all_img_info.append(ImageInfo(
                    img=frame, boundaries=bnd, dx=dx, dy=dy,
                    label=label, name=f"{fpath.stem}_s{si}",
                    method_used=actual_method,
                ))
        else:
            # Single image
            img = load_image(fpath, as_gray=rgb2gray)
            if complement:
                img = 255 - img if img.max() > 1 else 1.0 - img

            eff_params, actual_method = resolve_method_for_image(img, params)
            entries = [] if mask_out is not None else None
            if return_meta:
                bnd, dx, dy, meta = grey_seg(img, eff_params, return_meta=True,
                                             mask_out=entries)
            else:
                bnd, dx, dy = grey_seg(img, eff_params, mask_out=entries)
                meta = None
            if mask_out is not None:
                mask_out.append((label, entries, eff_params))
            for j, b in enumerate(bnd):
                all_boundaries.append(b)
                all_labels.append(label)
                if meta is not None:
                    all_touches.append(bool(meta.touches_border[j]))
                    all_fracs.append(float(meta.frame_frac[j]))
            all_img_info.append(ImageInfo(
                img=img, boundaries=bnd, dx=dx, dy=dy,
                label=label, name=fpath.stem,
                method_used=actual_method,
            ))

        if progress_callback is not None:
            progress_callback(1)

    labels_arr = np.array(all_labels, dtype=str)
    print(f"import_and_segment: {len(all_boundaries)} boundaries from "
          f"{len(all_img_info)} images ({len(set(all_labels))} groups)")

    if return_meta:
        meta = BoundaryMeta(
            touches_border=np.array(all_touches, dtype=bool),
            frame_frac=np.array(all_fracs, dtype=float),
        )
        return all_boundaries, labels_arr, all_img_info, meta
    return all_boundaries, labels_arr, all_img_info

