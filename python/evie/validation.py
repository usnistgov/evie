"""Input validation utilities for EVIE.

This module centralizes validation of user-supplied paths, segmentation
parameters, pipeline parameters and image files. The functions raise
``ValueError`` with clear messages when a validation check fails.
"""

import contextvars
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Optional, Tuple

# ---------------------------------------------------------------------------
# Path validation
# ---------------------------------------------------------------------------

def _project_root() -> Path:
    """Return the repository root directory.

    The repository root is assumed to be two levels up from this file:
    ``.../python/evie/validation.py`` -> ``.../``.
    """
    return Path(__file__).resolve().parents[2]


def _data_root() -> Path:
    """Return the default data directory used by EVIE.

    By convention EVIE stores data under ``<repo_root>/data``. All user-supplied
    image directories are required to be descendants of this directory.
    """
    return _project_root() / "data"


def validate_path(path_str: str, *, allow_external: bool = False) -> str:
    """Validate a user-supplied path.

    * The path is expanded (``~``) and resolved to an absolute path.
    * Unless *allow_external* is True, it must be inside the EVIE data root.
      This is checked first, so a path outside the root gets the same answer
      whether or not it exists.
    * It must exist and be a directory.

    Parameters
    ----------
    path_str : str
        The raw path supplied by the user.
    allow_external : bool
        If True, skip the data-root containment check.  The path is still
        resolved and verified to exist as a directory.

    Returns
    -------
    str
        The validated absolute path as a string.

    Raises
    ------
    ValueError
        If any validation rule is violated.
    """
    if not allow_external:
        _refuse_network_location(path_str)      # before anything opens it
    # Expand user home and resolve symlinks
    path = Path(os.path.expanduser(path_str)).resolve()
    # Ensure the path is under the data root to prevent traversal attacks.
    # Before the existence test, so the answer for an outside path does not
    # reveal whether it exists.
    if not allow_external:
        try:
            path.relative_to(_data_root())
        except Exception:
            raise ValueError(
                f"Path {path} is outside the allowed data directory {_data_root()}"
            )
    if not path.is_dir():
        raise ValueError(f"Path does not exist or is not a directory: {path}")
    return str(path)


def _is_network_form(path_str: str, os_name: Optional[str] = None) -> bool:
    r"""On Windows, does *path_str* begin with two separators?

    That is a UNC share (``\\server\share``) or a device path (``\\?\``,
    ``\\.\``).  Merely asking whether a UNC path exists makes Windows connect
    to the server it names and offer it the user's credentials, so these are
    recognized from the text alone.  Elsewhere a leading ``//`` is an ordinary
    local path, and this is always False.  (*os_name* is for tests; it
    defaults to this machine's.)
    """
    return ((os_name or os.name) == "nt" and len(path_str) >= 2
            and path_str[0] in "\\/" and path_str[1] in "\\/")


def _refuse_network_location(path_str: str) -> None:
    """Raise for a network location, without opening it.

    The one exception is a location on the share that holds the data root
    itself (a clone kept on a network drive), which then goes through the
    ordinary containment check.
    """
    import ntpath
    expanded = os.path.expanduser(str(path_str))
    if not _is_network_form(expanded):
        return
    drive = ntpath.splitdrive(ntpath.normpath(expanded))[0].lower()
    root_drive = ntpath.splitdrive(ntpath.normpath(str(_data_root())))[0].lower()
    if drive and drive == root_drive:
        return
    raise ValueError(
        f"Network path {path_str} is outside the allowed data directory "
        f"{_data_root()} (it was not opened)")


def inside_data_root(path_str: str) -> bool:
    """Is *path_str* inside the data root?  It need not exist.

    A network location (see :func:`_is_network_form`) is answered False from
    its text, without being opened.
    """
    try:
        _refuse_network_location(path_str)
        Path(os.path.expanduser(str(path_str))).resolve().relative_to(_data_root())
    except (ValueError, OSError):
        return False
    return True


def validate_saved_file(path_str: str, *, suffix: str,
                        allow_external: bool = False,
                        must_exist: bool = False) -> Path:
    r"""Validate the path of a file the dashboard saves or loads.

    Those files are saved sessions (``.npz``) and run configurations
    (``.evierc``).  Their paths arrive in requests, so they get the rules an
    image directory gets, in this order:

    * on Windows a network location is refused from its text, before anything
      opens it: asking whether ``\\server\share\x.npz`` exists already makes
      Windows connect to that server and offer it the user's credentials;
    * the name must end in *suffix* (any case), so no other kind of file can
      be written or read;
    * the file must lie in evie's own folders, the results folder
      (:func:`evie.save.results_dir`) or the data root.

    *allow_external* (the dashboard's ``--allow-external``) lifts the two
    location rules, as it does for image directories.  It never lifts the
    rule on the kind of file.  With *must_exist*, a missing file raises
    FileNotFoundError (a load); otherwise the file need not exist yet.

    Returns the resolved path.  Raises ValueError for a refused path.
    """
    text = str(path_str or "").strip()
    if not text:
        raise ValueError("a file path is required")
    if not allow_external:
        _refuse_network_location(text)          # before anything opens it
    name = Path(text).name
    if not name.lower().endswith(suffix.lower()):
        raise ValueError(f"the file name must end in {suffix}: {name!r}")
    path = Path(os.path.expanduser(text)).resolve()
    if not allow_external:
        from evie.save import results_dir
        roots = (results_dir().expanduser().resolve(), _data_root().resolve())
        if not any(path.is_relative_to(root) for root in roots):
            raise ValueError(
                f"{path} is outside evie's folders ({roots[0]} and "
                f"{roots[1]}); launch the dashboard with --allow-external "
                f"to use another folder")
    if must_exist and not path.is_file():
        raise FileNotFoundError(f"no such file: {path}")
    return path


# ---------------------------------------------------------------------------
# Saved-set sources: one rule, enforced where the sources are opened
# ---------------------------------------------------------------------------
#
# ``evie.ensembles.resolve`` is the one function that opens the directories a
# saved set's manifest names, so that is where the data-root rule is enforced:
# it refuses a source outside the data root unless external sources have been
# allowed FOR THE WORK IN PROGRESS.  The default is refusal, so a caller that
# knows nothing about this -- a new route, a script, the command-line recipes
# -- is confined without having to remember anything.
#
# "Allowed for the work in progress" is the scope below.  Each launcher opens
# it once, from the flag the user gave it:
#
#     dashboard   every route that lists or loads images, from --allow-external
#     engine      executor._drive, from RunSpec.allow_external (the spec is
#                 what reaches a run's thread or child process; the scope
#                 itself does not cross either boundary)
#     terminal UI the two workflow ``run`` functions, from --allow-external-paths
#     overlays    evie.load, once the user has agreed to the path shown
#
# A context variable rather than a parameter, deliberately.  The parameter
# would have to pass through some thirty-five calls of import_and_segment and
# its relatives, and the one that forgot it would be found by a user.  Here a
# forgotten scope fails closed: the set is refused, loudly, and nothing is
# opened.

_EXTERNAL_SOURCES: contextvars.ContextVar = contextvars.ContextVar(
    "evie_external_sources", default=False)


@contextmanager
def allowing_external_sources(allowed: bool = True):
    """Scope in which saved ensemble sets may name sources outside the data root.

    ``with allowing_external_sources(flag): ...`` -- pass the user's own
    allow-external choice, so the scope can be opened unconditionally and
    still refuses when the answer was no.  Scopes nest, and the innermost
    decides.  The setting is restored on exit, including on an exception.

    It does not reach a thread or process started inside it; those begin
    refused.  Calling the library yourself with a set whose sources you
    trust::

        with evie.validation.allowing_external_sources():
            bnd, labels, info = import_and_segment(my_set, params)
    """
    token = _EXTERNAL_SOURCES.set(bool(allowed))
    try:
        yield
    finally:
        _EXTERNAL_SOURCES.reset(token)


def external_sources_allowed() -> bool:
    """Whether the enclosing scope allows sources outside the data root.

    False outside any :func:`allowing_external_sources` scope.
    """
    return bool(_EXTERNAL_SOURCES.get())


def scoped_external_sources(fn):
    """Decorator: run *fn* inside :func:`allowing_external_sources`, taking
    the answer from its own ``allow_external`` keyword (default False).

    For entry points that already receive the user's flag, so everything they
    go on to do -- prompts, previews, recovery paths, sweeps -- is covered at
    once.
    """
    import functools

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with allowing_external_sources(bool(kwargs.get("allow_external", False))):
            return fn(*args, **kwargs)
    return wrapper


def validate_ensemble_sources(set_dir: str, *, allow_external: bool = False,
                              _seen: frozenset = frozenset()) -> None:
    """Hold a saved ensemble set's source directories to the same rule.

    A saved set (``<name>.ensemble/manifest.json``) lists the directories its
    images come from.  The set directory passing :func:`validate_path` says
    nothing about those: a manifest is a file, it can be edited or handed
    over by someone else, and it can name any path at all.  Unless
    *allow_external* is True, every directory it names must lie inside the
    data root, exactly as a directory typed in directly would have to.

    :func:`evie.ensembles.resolve` enforces the same rule when it opens the
    sources, so nothing depends on this having been called.  It exists to
    refuse EARLY and by name -- before a run is built, a preview is drawn, or a
    request is half served -- with a message about the set rather than about
    the first source that failed.

    Only *where* a source lies is checked here.  One that has gone missing is
    reported by ``resolve``, which says what to do about it, as is a manifest
    that cannot be read.  A source that is itself a saved set is checked in
    turn.  Does nothing for a directory that is not a saved set.

    Raises
    ------
    ValueError
        Naming the set and the source that is not allowed.
    """
    from evie.ensembles import (EnsembleManifestError, is_ensemble_dir,
                                source_dirs)
    if allow_external or not is_ensemble_dir(set_dir):
        return
    here = str(Path(set_dir).resolve())
    if here in _seen:                 # a loop of sets: resolve() reports it
        return
    try:
        sources = source_dirs(set_dir)
    except EnsembleManifestError:     # unreadable: resolve() reports it
        return
    for raw in sources:
        if not inside_data_root(raw):
            raise ValueError(
                f"saved set {Path(set_dir).name!r} names a source directory "
                f"outside the allowed data directory {_data_root()}: {raw}")
        validate_ensemble_sources(raw, allow_external=allow_external,
                                  _seen=_seen | {here})


def validate_input_dir(path_str: str, *, allow_external: bool = False) -> str:
    """Validate a directory about to be read as a dataset.

    :func:`validate_path`, then :func:`validate_ensemble_sources` when the
    directory is a saved ensemble set.  This is the check for anything that
    will go on to list or load a dataset's images; :func:`validate_path`
    alone is enough for code that only touches the directory itself.
    """
    path = validate_path(path_str, allow_external=allow_external)
    validate_ensemble_sources(path, allow_external=allow_external)
    return path

# ---------------------------------------------------------------------------
# Segmentation parameter validation
# ---------------------------------------------------------------------------

#: Valid ranges of the scalar parameters the validators below enforce, stated
#: as data so the help pages can show them (``help scale``) without a second,
#: hand-typed copy.  ``(low, high, low_open, high_open)``; ``None`` = unbounded.
#: The validators still carry their own checks and messages;
#: ``tests/test_help_corpus.py`` probes both at every bound, so the table and
#: the enforcement cannot disagree silently.
PARAM_RANGES = {
    "scale":                    (0.0, 20.0, False, False),
    "min_arc":                  (0.0, None, False, False),
    "tol_int":                  (0.0, None, True, False),
    "frame_frac_warn":          (0.0, 1.0, False, False),
    "misorientation_threshold": (0.0, 180.0, True, True),
    "min_pixels":               (1, None, False, False),
    "phase":                    (1, None, False, False),
    "r":                        (1, 500, False, False),
    "n_re":                     (10, 2000, False, False),
    # enforced in evie.engine.spec.RunSpec.create
    "alpha":                    (0.0, 1.0, True, True),
    "shuff":                    (1, None, False, False),
}

#: Parameters that take one of a fixed set of values.
PARAM_CHOICES = {
    "seg_type": ("morph", "watershed", "edge", "adapt", "mask", "chan_vese",
                 "felzenszwalb", "slic", "multi_otsu", "musketeer"),
    "musketeer_mode": ("union", "vote"),
    "stype": ("periodic", "natural", "clamped"),
    "test": ("gr", "spd", "both"),
}


def validate_seg_params(params: Dict) -> Dict:
    """Validate segmentation parameters.

    Expected keys (all optional):
        - ``seg_type`` (str) -- segmentation method name.
        - ``scale`` (float) -- Gaussian smoothing scale. Must be between 0 and 20 (0 disables smoothing).
        - ``min_arc`` (float) -- minimum arc-length. Must be >= 0.
        - ``tol_int`` (float) -- self-intersection tolerance. Must be > 0.
        - ``sub_reg`` (list of two coordinate pairs) -- optional cropping region.

    The ranges are also stated as data in :data:`PARAM_RANGES`.
    The original dictionary is returned unchanged when validation passes.
    """
    # Valid segmentation method names (mirrors Img_Seg.segmentation.SEG_METHODS)
    _VALID_SEG_TYPES = set(PARAM_CHOICES["seg_type"])

    def _get(key, default=None):
        return params.get(key, default)

    seg_type = _get("seg_type")
    if seg_type is not None and seg_type not in _VALID_SEG_TYPES:
        raise ValueError(
            f"Unknown segmentation method '{seg_type}'. "
            f"Valid methods: {', '.join(sorted(_VALID_SEG_TYPES))}"
        )

    scale = _get("scale")
    if scale is not None:
        if not isinstance(scale, (int, float)):
            raise ValueError("seg_params.scale must be a number")
        if not (0.0 <= float(scale) <= 20):
            raise ValueError("seg_params.scale must be within [0, 20]")

    min_arc = _get("min_arc")
    if min_arc is not None:
        if not isinstance(min_arc, (int, float)):
            raise ValueError("seg_params.min_arc must be a number")
        if min_arc < 0:
            raise ValueError("seg_params.min_arc must be >= 0")

    tol_int = _get("tol_int")
    if tol_int is not None:
        if not isinstance(tol_int, (int, float)):
            raise ValueError("seg_params.tol_int must be a number")
        if float(tol_int) <= 0:
            raise ValueError("seg_params.tol_int must be > 0")

    sub_reg = _get("sub_reg")
    if sub_reg is not None:
        if not (isinstance(sub_reg, (list, tuple)) and len(sub_reg) == 2):
            raise ValueError("seg_params.sub_reg must be a list of two coordinate pairs")
        for corner in sub_reg:
            if not (isinstance(corner, (list, tuple)) and len(corner) == 2):
                raise ValueError("Each corner in sub_reg must be a pair of numbers")
            if not all(isinstance(v, (int, float)) for v in corner):
                raise ValueError("sub_reg coordinates must be numeric")

    keep_border = _get("keep_border")
    if keep_border is not None and not isinstance(keep_border, bool):
        raise ValueError("seg_params.keep_border must be a boolean")

    frame_frac_warn = _get("frame_frac_warn")
    if frame_frac_warn is not None:
        if not isinstance(frame_frac_warn, (int, float)) or isinstance(frame_frac_warn, bool):
            raise ValueError("seg_params.frame_frac_warn must be a number")
        if not (0.0 <= float(frame_frac_warn) <= 1.0):
            raise ValueError("seg_params.frame_frac_warn must be within [0, 1]")

    # --- EBSD modality parameters (inert on the grayscale path) ---
    misor = _get("misorientation_threshold")
    if misor is not None:
        if not isinstance(misor, (int, float)) or isinstance(misor, bool):
            raise ValueError("seg_params.misorientation_threshold must be a number")
        if not (0.0 < float(misor) < 180.0):
            raise ValueError(
                "seg_params.misorientation_threshold must lie in (0, 180) degrees")

    min_pixels = _get("min_pixels")
    if min_pixels is not None:
        if not isinstance(min_pixels, int) or isinstance(min_pixels, bool):
            raise ValueError("seg_params.min_pixels must be an integer")
        if min_pixels < 1:
            raise ValueError("seg_params.min_pixels must be >= 1")

    ci_floor = _get("ci_floor")
    if ci_floor is not None:
        if not isinstance(ci_floor, (int, float)) or isinstance(ci_floor, bool):
            raise ValueError("seg_params.ci_floor must be a number or null")

    phase = _get("phase")
    if phase is not None:
        if not isinstance(phase, int) or isinstance(phase, bool):
            raise ValueError("seg_params.phase must be an integer or null")
        if phase < 1:
            raise ValueError("seg_params.phase must be >= 1 (0 means non-indexed)")

    for flag in ("two_pass", "drop_irregular"):
        val = _get(flag)
        if val is not None and not isinstance(val, bool):
            raise ValueError(f"seg_params.{flag} must be a boolean")

    # --- Method-specific parameters ---
    _validate_method_params(params)

    # --- Musketeer-specific validation ---
    if seg_type == "musketeer":
        _validate_musketeer_params(params, _VALID_SEG_TYPES)

    return params


# Per-method parameter constraints: (type, min, max)
_METHOD_PARAM_RULES = {
    "morph_radius":       (int,   1,    500),
    "erosion_radius":     (int,   1,    100),
    "adapt_block":        (int,   3,    999),
    "canny_sigma":        (float, 0.01, 50.0),
    "cv_mu":              (float, 0.0,  10.0),
    "cv_iterations":      (int,   1,    10000),
    "fz_scale":           (float, 0.1,  10000.0),
    "fz_min_size":        (int,   1,    100000),
    "slic_n_segments":    (int,   2,    10000),
    "slic_compactness":   (float, 0.001, 100.0),
    "slic_rag_thresh":    (float, 0.001, 1.0),
    # multi_otsu_classes capped at 5: skimage's threshold_multiotsu does an
    # exhaustive combinatorial search over histogram bins.  At nbins=256 the
    # cost scales as ~O(256^(C-1)) — C=5 is ~4B combinations (slow but
    # tractable), C=6 is ~1T (hours), C=10 hangs effectively forever.  Most
    # foreground/background separation tasks use 3-4 classes anyway.
    "multi_otsu_classes": (int,   2,    5),
}


def _validate_method_params(params: Dict) -> None:
    """Validate method-specific segmentation parameters if present."""
    for key, (typ, lo, hi) in _METHOD_PARAM_RULES.items():
        val = params.get(key)
        if val is None:
            continue
        if not isinstance(val, (int, float)):
            raise ValueError(f"seg_params.{key} must be a number")
        if typ is int and not isinstance(val, int):
            raise ValueError(f"seg_params.{key} must be an integer")
        if not (lo <= val <= hi):
            raise ValueError(
                f"seg_params.{key} must be within [{lo}, {hi}], got {val}"
            )
    # adapt_block must be odd
    adapt_block = params.get("adapt_block")
    if adapt_block is not None and adapt_block % 2 == 0:
        raise ValueError(
            f"seg_params.adapt_block must be odd, got {adapt_block}"
        )



def _validate_musketeer_params(params: Dict, valid_types: set) -> None:
    """Validate musketeer-specific parameters."""
    # Methods that cannot participate in musketeer fusion
    _EXCLUDED = {"musketeer", "mask"}
    _eligible = valid_types - _EXCLUDED

    methods = params.get("musketeer_methods")
    if methods is None or (isinstance(methods, (list, tuple)) and len(methods) == 0):
        raise ValueError(
            "musketeer requires 'musketeer_methods' with at least 2 methods"
        )
    if not isinstance(methods, (list, tuple)):
        raise ValueError("musketeer_methods must be a list or tuple")
    if len(methods) < 2:
        raise ValueError(
            f"musketeer requires at least 2 methods, got {len(methods)}"
        )
    for m in methods:
        if m not in _eligible:
            raise ValueError(
                f"Invalid musketeer sub-method: {m!r}. "
                f"Eligible methods: {', '.join(sorted(_eligible))}"
            )

    mode = params.get("musketeer_mode", "union")
    if mode not in ("union", "vote"):
        raise ValueError(
            f"musketeer_mode must be 'union' or 'vote', got {mode!r}"
        )

    overrides = params.get("musketeer_overrides")
    if overrides is not None:
        if not isinstance(overrides, dict):
            raise ValueError("musketeer_overrides must be a dict")
        for key, val in overrides.items():
            if not isinstance(key, int) or key < 0 or key >= len(methods):
                raise ValueError(
                    f"musketeer_overrides key {key!r} must be an int index "
                    f"in range [0, {len(methods)})"
                )
            if isinstance(val, dict):
                _validate_method_params(val)


# ---------------------------------------------------------------------------
# Pipeline parameter validation
# ---------------------------------------------------------------------------

#: Upper limits of ``r`` and ``n_re``. A one-ensemble run checks them here;
#: ``RunSpec`` holds every value of a two-sample grid (``r_vals``, ``nre_vals``)
#: to the same limits.
R_MAX = 500
N_RE_MAX = 2000
#: Most values one grid or sweep list (``r_vals``, ``nre_vals``, ``scales``) may
#: hold, as text or as a list. No integer grid needs more: ``n_re``, the widest
#: axis, has 2000 allowed values.
MAX_SWEEP_VALUES = 2000
#: Most label permutations per test (``shuff``); the default is 200.
SHUFF_MAX = 10_000


def validate_pipeline_params(r: int, n_re: int, cut: bool) -> Tuple[int, int, bool]:
    """Validate high-level pipeline parameters.

    * ``r`` -- reduced-basis dimension. Must be an integer between 1 and 500.
    * ``n_re`` -- number of re-parameterization landmarks. Must be between 10 and 2000.
    * ``cut`` -- boolean flag for cut-locus handling.
    """
    if not isinstance(r, int):
        raise ValueError("Parameter r must be an integer")
    if not (1 <= r <= R_MAX):
        raise ValueError(f"Parameter r must be in the range [1, {R_MAX}]")

    if not isinstance(n_re, int):
        raise ValueError("Parameter n_re must be an integer")
    if not (10 <= n_re <= N_RE_MAX):
        raise ValueError(f"Parameter n_re must be in the range [10, {N_RE_MAX}]")

    if not isinstance(cut, bool):
        raise ValueError("Parameter cut must be a boolean")

    return r, n_re, cut

# ---------------------------------------------------------------------------
# Image file validation
# ---------------------------------------------------------------------------

def validate_ebsd_file(file_path: Path) -> None:
    """Validate an EBSD orientation map before loading.

    Deliberately **separate** from :func:`validate_image_file` rather than a
    loosened version of it.  The two have different threat models and different
    legitimate sizes, and merging them would have meant raising the image limit
    — which exists to blunt decompression bombs — for every ordinary photograph.

    Checks performed:
        * File exists and is a regular file.
        * Extension is ``.ctf`` or ``.ang``.
        * File size does not exceed the configurable limit (default 512 MiB).

    No Pillow header check: these are scan files, not images, so there is no
    image header to verify and no pixel count to bound.  The size cap is the
    control that matters — an orientation map is parsed into memory, so an
    oversized file is a memory-exhaustion risk rather than a decode risk.

    The default is 512 MiB because real published scans are genuinely this
    large: the reference ice dataset (doi:10.6084/m9.figshare.13456550) runs
    from 26 MB to 487 MB per file.  Override with ``EVIE_MAX_EBSD_BYTES``.
    """
    if not file_path.is_file():
        raise ValueError(f"EBSD file not found: {file_path}")

    allowed_exts = {".ctf", ".ang"}
    if file_path.suffix.lower() not in allowed_exts:
        raise ValueError(f"Unsupported EBSD extension: {file_path.suffix}")

    max_file_bytes = int(os.getenv("EVIE_MAX_EBSD_BYTES", str(512 * 1024 * 1024)))
    if file_path.stat().st_size > max_file_bytes:
        raise ValueError(
            f"EBSD file {file_path.name} exceeds size limit of "
            f"{max_file_bytes // (1024 * 1024)} MiB "
            "(raise EVIE_MAX_EBSD_BYTES if this scan is legitimately larger)"
        )


#: Curve-ensemble extensions, duplicated from ``evie.curve_io.CURVE_EXTS``
#: (importing it here would pull the reader into every validation import);
#: ``test_evie_validation.py`` pins the two together.
_CURVE_FILE_EXTS = frozenset({".csv", ".npz", ".mat", ".shp", ".geojson", ".gpkg"})


def npz_member_bytes(file_path) -> Dict[str, int]:
    """Declared size in bytes of each array in an ``.npz``, from headers alone.

    numpy allocates whatever an array's header declares before it reads the
    data, and a compressed member can declare far more than the file holds,
    so the size has to be known before anything is loaded.  Each member is
    opened and only its ``.npy`` header read; no data is decompressed.
    Raises ``ValueError`` for anything that is not a readable ``.npz``.
    """
    import math
    import zipfile
    from numpy.lib import format as npy_format

    sizes: Dict[str, int] = {}
    try:
        with zipfile.ZipFile(file_path) as zf:
            for info in zf.infolist():
                if not info.filename.endswith(".npy"):
                    continue
                with zf.open(info) as fh:
                    version = npy_format.read_magic(fh)
                    reader = (npy_format.read_array_header_1_0 if version == (1, 0)
                              else npy_format.read_array_header_2_0)
                    shape, _fortran, dtype = reader(fh)
                sizes[info.filename[:-4]] = math.prod(int(s) for s in shape) * dtype.itemsize
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        raise ValueError(f"{Path(file_path).name}: not a readable .npz ({exc})")
    return sizes


def validate_curve_file(file_path: Path) -> None:
    """Validate a curve-ensemble file before it is read.

    Called by the curve arm of ``import_and_segment`` for every file, and by
    the workflows' up-front check.  Checks performed:
        * File exists, is a regular file, and has a curve extension.
        * File size does not exceed ``EVIE_MAX_CURVE_BYTES`` (default 512 MiB).
        * For ``.npz`` and ``.mat``, the arrays' DECLARED size, read from
          their headers before anything is loaded, does not exceed
          ``EVIE_MAX_CURVE_DECODED_BYTES`` (default 4 GiB).  Both are
          compressed containers, so a small file can declare enormous arrays.

    For ``.mat`` the declared size counts each variable's elements at eight
    bytes; the contents of a cell array (the labels) are not visible before
    loading, so the file-size cap is what bounds those.  Text and geometry
    formats (``.csv``, ``.shp``, ``.geojson``, ``.gpkg``) are bounded by the
    file-size cap alone.
    """
    if not file_path.is_file():
        raise ValueError(f"Curve file not found: {file_path}")
    suffix = file_path.suffix.lower()
    if suffix not in _CURVE_FILE_EXTS:
        raise ValueError(f"Unsupported curve extension: {file_path.suffix}")

    max_file_bytes = int(os.getenv("EVIE_MAX_CURVE_BYTES", str(512 * 1024 * 1024)))
    if file_path.stat().st_size > max_file_bytes:
        raise ValueError(
            f"Curve file {file_path.name} exceeds size limit of "
            f"{max_file_bytes // (1024 * 1024)} MiB "
            "(raise EVIE_MAX_CURVE_BYTES if it is legitimately larger)")

    if suffix == ".npz":
        declared = sum(npz_member_bytes(file_path).values())
    elif suffix == ".mat":
        import math
        try:
            from scipy.io import whosmat
            declared = sum(math.prod(int(s) for s in shape) * 8
                           for _name, shape, _cls in whosmat(str(file_path)))
        except Exception as exc:                                  # noqa: BLE001
            raise ValueError(f"{file_path.name}: not a readable .mat ({exc})")
    else:
        return
    max_decoded = int(os.getenv("EVIE_MAX_CURVE_DECODED_BYTES", str(4 * 1024 ** 3)))
    if declared > max_decoded:
        raise ValueError(
            f"Curve file {file_path.name} declares {declared} bytes of arrays, "
            f"over the limit of {max_decoded} "
            "(raise EVIE_MAX_CURVE_DECODED_BYTES if it is legitimately larger)")


#: The formats evie decodes, by Pillow's names.  Pillow chooses a decoder from a
#: file's CONTENT, not its name, so without this list a file named ``scan.png``
#: that holds EPS, WebP or JPEG 2000 would reach that decoder, and EPS makes
#: Pillow start Ghostscript where it is installed.  With it, any other content
#: is refused before a decoder runs.  The list applies across the formats, not
#: per extension: a JPEG saved as ``.png`` still opens, as it always has.
#: Only names Pillow registers an opener for belong here (a camera JPEG holding
#: several pictures, "MPO", opens through "JPEG"; listing "MPO" raises KeyError).
_IMAGE_FORMATS = ("PNG", "JPEG", "TIFF", "BMP", "GIF")


def validate_image_file(file_path: Path) -> int:
    """Validate an individual image file before it is decoded.

    ``evie.img_seg.image_io.load_image`` and ``load_tiff_volume`` call this
    themselves, so every image any path decodes is checked.  Until 2026-11-18
    only the first five files of a dataset were (``discover_and_validate_
    images``), the rest were decoded unchecked, and every TIFF was decoded in
    full just to learn whether it held several pages.

    Checks performed:
        * File exists and is a regular file.
        * Extension is one of the supported image types.
        * File size does not exceed the configurable limit (default 20 MiB).
        * The content is a PNG, JPEG, TIFF, BMP or GIF image, whatever the
          file's name says (``_IMAGE_FORMATS``).
        * Pillow header verification succeeds.
        * Pixel counts from the header, before any decode: each page below
          ``EVIE_MAX_PIXELS`` (default 100 MP), and all pages of a multi-page
          file (a TIFF volume) below ``EVIE_MAX_VOLUME_PIXELS`` (default
          2e9).  A small compressed file can declare enormous dimensions,
          which is what a decompression bomb is.

    Uses Pillow only -- no scikit-image decode -- so images are not read twice.
    Returns the number of pages (1 for an ordinary image), so a caller can
    tell a volume from an image without decoding it.
    """
    if not file_path.is_file():
        raise ValueError(f"Image file not found: {file_path}")

    # Supported extensions
    allowed_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif"}
    if file_path.suffix.lower() not in allowed_exts:
        raise ValueError(f"Unsupported image extension: {file_path.suffix}")

    # Size limits -- can be overridden via environment variables.
    max_file_bytes = int(os.getenv("EVIE_MAX_FILE_BYTES", str(20 * 1024 * 1024)))  # 20 MiB
    if file_path.stat().st_size > max_file_bytes:
        raise ValueError(
            f"Image file {file_path.name} exceeds size limit of {max_file_bytes // (1024 * 1024)} MiB"
        )

    # Header check + dimension read using Pillow only (no scikit-image decode).
    # Read size before verify() since verify() can invalidate the image object.
    # Only the formats evie reads may open: see _IMAGE_FORMATS.
    from PIL import Image, UnidentifiedImageError
    try:
        with Image.open(file_path, formats=_IMAGE_FORMATS) as img:
            width, height = img.size
            # Pillow counts pages by walking the page chain; it stops on a
            # chain that loops back on itself (checked 2026-11-18).
            pages = int(getattr(img, "n_frames", 1) or 1)
            if pages > 1:
                img.seek(0)
            img.verify()
    except UnidentifiedImageError:
        raise ValueError(
            f"Unable to read image header for {file_path}: it is not a PNG, JPEG, "
            "TIFF, BMP or GIF image, whatever its name says; evie decodes only "
            "those formats") from None
    except Exception as exc:
        raise ValueError(f"Unable to read image header for {file_path}: {exc}")

    # Pixel counts from header dimensions -- no full decode needed.
    max_pixels = int(os.getenv("EVIE_MAX_PIXELS", str(100_000_000)))  # 100 MP default
    pixel_count = width * height
    if pixel_count > max_pixels:
        raise ValueError(
            f"Image {file_path.name} has {pixel_count} pixels, exceeding the limit of {max_pixels}"
        )
    if pages > 1:
        max_volume = int(os.getenv("EVIE_MAX_VOLUME_PIXELS", str(2_000_000_000)))
        if pixel_count * pages > max_volume:
            raise ValueError(
                f"Image {file_path.name} has {pages} pages of {pixel_count} pixels "
                f"({pixel_count * pages} in all), exceeding the limit of {max_volume} "
                "(raise EVIE_MAX_VOLUME_PIXELS if this volume is legitimately larger)")
    return pages
