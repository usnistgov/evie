"""
Read indexed EBSD orientation maps (.ctf / .ang) into a plain-NumPy container.

``orix`` supplies the file parsing and the crystal-symmetry algebra -- the one
part of this modality where a trusted implementation genuinely matters -- but it
is **lazy-imported** and never escapes this module.  ``OrientationMap`` is
deliberately not an orix type so the rest of the pipeline (grains, boundaries,
SRQD, PGA) never imports orix and the ``[ebsd]`` extra stays optional.

Lazy import is not a style preference here: ``from orix.quaternion import
Rotation`` pulls ~1150 modules in ~1.1 s, eagerly including dask, matplotlib and
numba.  Importing it at module scope would tax every EVIE startup.

Author: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np

# File extensions this module claims.  Kept here rather than in img_seg so the
# modality owns its own extension list; image_io imports it.
EBSD_EXTS = frozenset({'.ctf', '.ang'})

# Grid kinds.  'hex' is real -- .ang files from EDAX are commonly hexagonal --
# and must never be silently treated as square: it distorts every boundary.
GRID_SQUARE = 'square'
GRID_HEX = 'hex'


class EBSDImportError(RuntimeError):
    """Raised when an orientation map cannot be read or is not usable."""


class HexGridWarning(UserWarning):
    """Raised when a hexagonal grid is rasterised onto a square lattice."""


def _require_orix():
    """Import orix on demand, with an actionable message when it is absent."""
    try:
        from orix import io as orix_io  # noqa: F401
        from orix.quaternion import Misorientation, Orientation, Rotation, symmetry  # noqa: F401
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            "Reading EBSD orientation maps requires the optional 'ebsd' extra.\n"
            '    pip install -e "python/[ebsd]"      # from the repo root\n'
            '    pip install -e ".[ebsd]"            # from python/\n'
            "The rest of EVIE works without it."
        ) from exc
    from orix import io as orix_io
    from orix.quaternion import symmetry
    return orix_io, symmetry


@dataclass
class OrientationMap:
    """An indexed EBSD scan, as plain NumPy.

    Attributes
    ----------
    quaternions : ndarray, shape (n_rows, n_cols, 4)
        Unit quaternions (w, x, y, z) per map point.  Non-indexed points hold
        NaN; use :attr:`indexed` rather than testing for NaN by hand.
    step : tuple of float
        ``(dy, dx)`` scan step from the file header, in the file's own units.
    phase_id : ndarray, shape (n_rows, n_cols), int
        Phase label per point.  ``0`` means non-indexed, matching the .ang/.ctf
        convention.
    phase_symmetry : dict
        ``phase_id -> point-group symbol`` (e.g. ``{1: 'm-3m'}``).  Symbols are
        resolved back to orix symmetry objects only inside ``grains.py``.
    ci : ndarray or None
        Confidence index (.ang) or mean angular deviation (.ctf), when the
        format carries one **and the file header actually declares it**.  Higher
        is better for CI; **lower** is better for MAD -- see :attr:`ci_is_error`.
    ci_is_error : bool
        True when ``ci`` is an error metric (MAD, .ctf) rather than a
        confidence (CI, .ang).  Filtering must respect the direction.
    vendor_grain_id : ndarray or None
        Grain labels written by the acquisition software, when the file carries
        a ``grainId`` column.  Never used by :func:`reconstruct_grains` -- it is
        a *reference* to compare against, not an input.
    grid : str
        ``'square'`` or ``'hex'``.
    source : str or None
        Originating file path, for provenance and error messages.
    """

    quaternions: np.ndarray
    step: Tuple[float, float]
    phase_id: np.ndarray
    phase_symmetry: Dict[int, str] = field(default_factory=dict)
    ci: Optional[np.ndarray] = None
    ci_is_error: bool = False
    vendor_grain_id: Optional[np.ndarray] = None
    grid: str = GRID_SQUARE
    source: Optional[str] = None

    def __post_init__(self):
        q = np.asarray(self.quaternions, dtype=float)
        if q.ndim != 3 or q.shape[2] != 4:
            raise ValueError(
                f"quaternions must have shape (n_rows, n_cols, 4); got {q.shape}"
            )
        self.quaternions = q
        self.phase_id = np.asarray(self.phase_id, dtype=int)
        if self.phase_id.shape != q.shape[:2]:
            raise ValueError(
                f"phase_id shape {self.phase_id.shape} does not match map shape {q.shape[:2]}"
            )
        if self.ci is not None:
            self.ci = np.asarray(self.ci, dtype=float)
            if self.ci.shape != q.shape[:2]:
                raise ValueError(
                    f"ci shape {self.ci.shape} does not match map shape {q.shape[:2]}"
                )
        if self.grid not in (GRID_SQUARE, GRID_HEX):
            raise ValueError(f"grid must be '{GRID_SQUARE}' or '{GRID_HEX}'; got {self.grid!r}")

    @property
    def shape(self) -> Tuple[int, int]:
        """Map shape ``(n_rows, n_cols)``."""
        return self.quaternions.shape[:2]

    @property
    def indexed(self) -> np.ndarray:
        """Boolean mask of points that carry a usable orientation."""
        return (self.phase_id > 0) & np.isfinite(self.quaternions).all(axis=2)

    def phase_symbol(self, pid: int) -> str:
        """Point-group symbol for *pid*, or raise with a useful message."""
        try:
            return self.phase_symmetry[pid]
        except KeyError:
            known = sorted(self.phase_symmetry)
            raise EBSDImportError(
                f"no point group recorded for phase {pid} (known phases: {known}). "
                "The file header may not declare it; pass `phase_symmetry=` explicitly."
            ) from None

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        n_ok = int(self.indexed.sum())
        n_tot = int(np.prod(self.shape))
        pct = 100.0 * n_ok / n_tot if n_tot else 0.0
        return (
            f"OrientationMap(shape={self.shape}, grid={self.grid!r}, "
            f"indexed={n_ok}/{n_tot} ({pct:.1f}%), phases={sorted(self.phase_symmetry)})"
        )


def _detect_grid(xmap) -> str:
    """Square or hex, decided from the scan coordinates rather than assumed.

    A hexagonal scan offsets alternate rows by half a step, so the set of
    distinct x-coordinates within a row shifts row to row.  Square scans repeat
    exactly.  Deciding this from the data avoids trusting a header field that
    several vendors write inconsistently.
    """
    x = np.asarray(xmap.x, dtype=float)
    y = np.asarray(xmap.y, dtype=float)
    if x.size == 0:
        raise EBSDImportError("scan contains no points")

    rows = np.unique(y)
    if rows.size < 2:
        return GRID_SQUARE

    # Compare the x-offset of the first two rows.  Hex staggers by ~half a step.
    x0 = np.sort(np.unique(x[y == rows[0]]))
    x1 = np.sort(np.unique(x[y == rows[1]]))
    if x0.size < 2 or x1.size == 0:
        return GRID_SQUARE
    step_x = float(np.min(np.diff(x0)))
    if step_x <= 0:
        return GRID_SQUARE
    offset = abs(float(x1[0] - x0[0]))
    # Fold the offset into [0, step) and ask whether it sits near the half-step.
    frac = (offset / step_x) % 1.0
    return GRID_HEX if 0.25 < frac < 0.75 else GRID_SQUARE


def _ctf_column_names(path: Path, max_header_lines: int = 100):
    """Column names from a ``.ctf`` header, or ``None`` if not found.

    The data table is preceded by a tab-separated header row beginning with
    ``Phase``.  Reading it lets us verify what a column actually *is* rather
    than trusting a positional guess -- see the note in :func:`load_ebsd`.
    """
    try:
        with path.open('r', encoding='latin-1', errors='replace') as fh:
            for _ in range(max_header_lines):
                line = fh.readline()
                if not line:
                    return None
                parts = line.rstrip('\n').split('\t')
                if parts and parts[0].strip() == 'Phase' and len(parts) >= 8:
                    return [p.strip() for p in parts]
    except OSError:
        return None
    return None


def load_ebsd(
    path: Union[str, Path],
    phase_symmetry: Optional[Dict[int, str]] = None,
) -> OrientationMap:
    """Read a ``.ctf`` or ``.ang`` file into an :class:`OrientationMap`.

    Parameters
    ----------
    path : str or Path
        Orientation-map file.  Extension decides the reader.
    phase_symmetry : dict, optional
        ``phase_id -> point-group symbol`` override, for files whose header
        omits or misdeclares the point group.  Merged over what orix reports.

    Returns
    -------
    OrientationMap

    Notes
    -----
    **Reference frame.** orix applies its own spatial/Euler frame convention on
    load.  MTEX's ``importEBSD.m`` route applies
    ``convertSpatial2EulerReferenceFrame``.  These are not guaranteed to agree,
    and a silent mismatch rotates every boundary.  This is flagged for the EBSD
    collaborators; until it is confirmed
    against a real file, treat absolute orientations as convention-dependent.
    Misorientation *angles* -- which is all the grain reconstruction uses -- are
    invariant to a global frame change, so grain boundaries are unaffected.
    """
    path = Path(path)
    if path.suffix.lower() not in EBSD_EXTS:
        raise EBSDImportError(
            f"{path.name}: not an EBSD orientation map "
            f"(expected one of {sorted(EBSD_EXTS)})"
        )
    if not path.is_file():
        raise EBSDImportError(f"{path}: file not found")

    orix_io, _ = _require_orix()
    try:
        xmap = orix_io.load(str(path))
    except Exception as exc:
        raise EBSDImportError(f"{path.name}: orix could not read this file ({exc})") from exc

    grid = _detect_grid(xmap)

    # Reshape the flat scan into (n_rows, n_cols).  orix stores the scan
    # row-major over its own coordinate arrays; recover the raster from the
    # distinct y values rather than trusting a header.
    y = np.asarray(xmap.y, dtype=float)
    x = np.asarray(xmap.x, dtype=float)
    rows = np.unique(y)
    n_rows = rows.size
    n_cols = int(np.round(x.size / n_rows)) if n_rows else 0
    if n_rows * n_cols != x.size:
        raise EBSDImportError(
            f"{path.name}: scan is not a complete raster "
            f"({x.size} points do not fill {n_rows} x {n_cols}). "
            "Cropped or irregular scans are not supported yet."
        )

    quats = np.asarray(xmap.rotations.data, dtype=float).reshape(n_rows, n_cols, 4)
    phases = np.asarray(xmap.phase_id, dtype=int).reshape(n_rows, n_cols)
    # orix marks non-indexed points with phase id -1; the file convention is 0.
    phases = np.where(phases < 0, 0, phases)

    step_y = float(np.min(np.diff(rows))) if n_rows > 1 else 1.0
    xs = np.sort(np.unique(x))
    step_x = float(np.min(np.diff(xs))) if xs.size > 1 else 1.0

    # Quality metric: .ang carries CI (higher better), .ctf carries MAD (lower
    # better).  Record which, so the floor is applied in the right direction.
    #
    # DO NOT TRUST THE READER'S COLUMN NAMES BLINDLY.  orix maps .ctf columns by
    # *position* against the standard layout
    # (Phase X Y Bands Error Euler1-3 MAD BC BS).  Real files deviate: the
    # published ice dataset (doi:10.6084/m9.figshare.13456550) writes `grainId`
    # in slot 9, which orix duly reports as "MAD".  Those values are integer
    # grain labels running into the thousands, so a `ci_floor` would have
    # silently filtered on grain IDs and looked like it worked.  Cross-check
    # against the header's own column names before believing the label.
    props = getattr(xmap, 'prop', {}) or {}
    header_cols = _ctf_column_names(path) if path.suffix.lower() == '.ctf' else None

    ci, ci_is_error = None, False
    for key, is_err in (('ci', False), ('CI', False), ('mad', True), ('MAD', True)):
        if key not in props:
            continue
        if header_cols is not None and not any(c.lower() == 'mad' for c in header_cols):
            # The reader called it MAD; the file never did.
            break
        ci = np.asarray(props[key], dtype=float).reshape(n_rows, n_cols)
        ci_is_error = is_err
        break

    # A vendor grain segmentation, when present, is a free reference to compare
    # our reconstruction against -- never an input to it.
    vendor_grain_id = None
    if header_cols is not None:
        for i, name in enumerate(header_cols):
            if name.strip().lower() == 'grainid':
                # orix exposes columns positionally; slot 9 of the standard
                # layout is the one it labels MAD.
                if 'MAD' in props and i == 8:
                    vendor_grain_id = (
                        np.asarray(props['MAD'], dtype=float)
                        .reshape(n_rows, n_cols).astype(np.int64)
                    )
                break

    # Point groups per phase.  ``xmap.phases`` iterates as ``(id, Phase)``
    # TUPLES, not Phase objects -- getting that wrong silently yields an empty
    # symmetry map, and the failure only surfaces much later as a confusing
    # "no point group recorded" from deep inside grain reconstruction.  Hence
    # the index-based access and the warning below rather than a bare except.
    symmap: Dict[int, str] = {}
    for pid in getattr(xmap.phases, 'ids', []):
        pid = int(pid)
        if pid <= 0:
            continue                      # -1 / 0 are the not-indexed sentinels
        pg = getattr(xmap.phases[pid], 'point_group', None)
        if pg is not None and getattr(pg, 'name', None):
            symmap[pid] = str(pg.name)

    if phase_symmetry:
        symmap.update({int(k): str(v) for k, v in phase_symmetry.items()})

    if not symmap and (phases > 0).any():
        warnings.warn(
            f"{path.name}: the header declares indexed points but no phase "
            "point group could be read. Misorientation cannot be computed "
            "until you pass phase_symmetry={<phase id>: '<point group>'} "
            "(e.g. {1: '6/mmm'} for ice Ih).",
            RuntimeWarning,
            stacklevel=2,
        )

    return OrientationMap(
        quaternions=quats,
        step=(step_y, step_x),
        phase_id=phases,
        phase_symmetry=symmap,
        ci=ci,
        ci_is_error=ci_is_error,
        vendor_grain_id=vendor_grain_id,
        grid=grid,
        source=str(path),
    )
