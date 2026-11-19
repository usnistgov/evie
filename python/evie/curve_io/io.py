"""
Curve ensembles as a first-class input modality.

The pipeline could always *compute* shapes -- segment an image, reconstruct
grains -- but never *accept* them. Anyone arriving with boundary curves already
in hand, from another tool or another lab, had no way in. This is that way in:
``.csv`` for interoperability, ``.npz`` for scale.

Closure is the whole difficulty
--------------------------------
Closed and open curves are different objects under different constraints, and
their intrinsic mean is not a meaningful object, so an ensemble is one closure
type or it is not one ensemble (see :func:`evie.planar_curves.srqd`). A loader
therefore has to *know* the closure, not guess it, and geometry alone cannot
tell a polygon whose seam point is missing from a genuine arc.

So the two formats differ deliberately:

* **CSV** -- closure is **inferred** from ``|first - last| <= tol``. A file
  written by some other tool carries no metadata, and inference is the honest
  best available. A closed polygon written without its repeated seam point will
  read as open, which is correct behavior: we genuinely cannot tell.
* **NPZ** -- closure is **required and explicit**. A producer who knows states
  it, and the file is authoritative.

Either way the flags land in :attr:`CurveEnsemble.closed`, and
:func:`split_by_closure` partitions before anything reaches ``srqd``.

Why the packed format is not an object array
---------------------------------------------
The obvious way to store ragged curves in an ``.npz`` is an object array, which
requires ``allow_pickle=True`` to read back. **Loading a pickled array executes
arbitrary code**, so that would turn "open this ensemble someone sent me" into
remote code execution -- exactly the class of thing ``evie.validation`` exists
to prevent. The format is therefore a flat ``(M, 2)`` point array plus an
offsets vector, which is pickle-free, reads with ``allow_pickle=False``, and
scales better besides.

Author: Claude Code
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

#: Extensions this modality claims.
CSV_EXTS = frozenset({'.csv'})
#: ``.npz`` is the Python-native packed form; ``.mat`` is the MATLAB twin's,
#: and Python reads and writes both so an ensemble crosses between the languages without
#: conversion.  MATLAB does **not** read ``.npz`` -- unzipping and parsing
#: ``.npy`` from Octave is a liability nobody needs when ``.mat`` already
#: works both ways.
PACKED_EXTS = frozenset({'.npz', '.mat'})
#: Geospatial vector formats.  A polygon *is* a closed curve, so a shapefile is
#: already a curve ensemble; this is a reader, not a new pipeline.  Requires
#: the ``[gis]`` extra, lazy-imported.
GIS_EXTS = frozenset({'.shp', '.geojson', '.gpkg'})
CURVE_EXTS = CSV_EXTS | PACKED_EXTS | GIS_EXTS

#: Written into every packed file so a reader can refuse what it does not know.
PACKED_FORMAT = 'evie-curves-1'

#: Closure tolerance. Matches CLOSE_TOL in arc_length_reparam / planar_reparam.
CLOSE_TOL = 1e-10


class CurveFormatError(ValueError):
    """A file does not carry a curve ensemble in a form we can read."""


@dataclass(frozen=True)
class CurveEnsemble:
    """Curves plus the metadata the pipeline needs to treat them correctly.

    Attributes
    ----------
    curves : list of ndarray
        ``(m_i, d)`` polylines. ``d`` is 2 for planar curves, 3 for space
        curves; it must be consistent across the ensemble.
    labels : list of str
        Ensemble label per curve -- the subdirectory convention, so MMD's two
        groups keep working unchanged.
    closed : ndarray of bool, shape (N,)
        **Per curve.** Inferred for CSV, authoritative for NPZ.
    source : list of str
        Where each curve came from, for provenance in errors and reports.
    """
    curves: List[np.ndarray]
    labels: List[str]
    closed: np.ndarray
    source: List[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.curves)

    @property
    def d(self) -> int:
        return int(self.curves[0].shape[1]) if self.curves else 0

    @property
    def is_mixed(self) -> bool:
        """True when both closure types are present -- so it is two ensembles."""
        return bool(self.closed.any() and not self.closed.all())

    def summary(self) -> str:
        n_c = int(self.closed.sum())
        pts = [len(c) for c in self.curves]
        return (
            f"{len(self)} curves (d={self.d}): {n_c} closed, {len(self) - n_c} "
            f"open | points/curve min {min(pts)} median "
            f"{int(np.median(pts))} max {max(pts)} | "
            f"{len(set(self.labels))} label(s)"
        )

    def subset(self, mask) -> 'CurveEnsemble':
        mask = np.asarray(mask, dtype=bool)
        idx = np.flatnonzero(mask)
        return CurveEnsemble(
            curves=[self.curves[i] for i in idx],
            labels=[self.labels[i] for i in idx],
            closed=self.closed[mask],
            source=[self.source[i] for i in idx] if self.source else [],
        )


def infer_closure(curve: np.ndarray, tol: float = CLOSE_TOL) -> bool:
    """``True`` when a curve's last point repeats its first.

    This is inference, not knowledge. A closed polygon stored without its
    repeated seam point is indistinguishable from an arc, and reads as open.
    That is why NPZ requires the flag rather than inferring it.
    """
    c = np.asarray(curve, dtype=float)
    return bool(c.shape[0] > 1 and np.linalg.norm(c[0] - c[-1]) <= tol)


def split_by_closure(ens: CurveEnsemble) -> Dict[str, CurveEnsemble]:
    """Partition into ``{'closed': ..., 'open': ...}``, omitting empty parts.

    The remedy ``srqd`` names when it refuses a mixed ensemble. Each part is
    homogeneous and gets its own chart -- its own reference, Karcher mean and
    PGA basis -- because averaging across the closure boundary is not a
    meaningful operation.
    """
    out: Dict[str, CurveEnsemble] = {}
    if ens.closed.any():
        out['closed'] = ens.subset(ens.closed)
    if not ens.closed.all():
        out['open'] = ens.subset(~ens.closed)
    return out


# ---------------------------------------------------------------------------
# CSV -- one file per curve
# ---------------------------------------------------------------------------

def read_curve_csv(path: Union[str, Path], tol: float = CLOSE_TOL
                   ) -> Tuple[np.ndarray, bool]:
    """One CSV -> ``(points, closed)``.

    Columns are coordinates, one row per point. A single header row is
    detected and skipped. Closure is inferred; see :func:`infer_closure`.
    """
    path = Path(path)
    try:
        arr = np.loadtxt(path, delimiter=',', ndmin=2)
    except ValueError:
        # A header row is the overwhelmingly likely cause; retry once.
        try:
            arr = np.loadtxt(path, delimiter=',', skiprows=1, ndmin=2)
        except ValueError as exc:
            raise CurveFormatError(
                f"{path.name}: could not read as comma-separated numeric "
                f"columns ({exc}). Expected one row per point, columns x,y."
            ) from exc

    if arr.ndim != 2 or arr.shape[1] < 2:
        raise CurveFormatError(
            f"{path.name}: expected at least 2 columns (x, y); got shape "
            f"{arr.shape}."
        )
    if arr.shape[0] < 3:
        raise CurveFormatError(
            f"{path.name}: {arr.shape[0]} point(s) is not a curve; at least 3 "
            "are needed to reparameterize."
        )
    return arr, infer_closure(arr, tol)


# ---------------------------------------------------------------------------
# NPZ -- flat points + offsets, pickle-free
# ---------------------------------------------------------------------------

def write_curves_npz(
    path: Union[str, Path],
    curves: Sequence[np.ndarray],
    closed: Sequence[bool],
    labels: Optional[Sequence[str]] = None,
    meta: Optional[dict] = None,
) -> None:
    """Write a packed curve ensemble.

    Layout -- deliberately pickle-free, see the module docstring::

        format  : str            'evie-curves-1'
        xy      : (M, d) float64 every point, concatenated
        offsets : (N+1,) int64   curve i is xy[offsets[i]:offsets[i+1]]
        closed  : (N,) bool      REQUIRED; this file is authoritative
        labels  : (N,) <U        ensemble label per curve
        meta    : str            free-form JSON (units, provenance, tool)
    """
    curves = [np.asarray(c, dtype=float) for c in curves]
    if not curves:
        raise ValueError("refusing to write an empty ensemble")
    d = curves[0].shape[1]
    if any(c.ndim != 2 or c.shape[1] != d for c in curves):
        raise ValueError(
            f"every curve must be (m, {d}); got "
            f"{sorted({c.shape[1:] for c in curves})}"
        )
    closed = np.asarray(closed, dtype=bool)
    if closed.shape != (len(curves),):
        raise ValueError(
            f"closed must carry one flag per curve: {closed.shape} vs "
            f"{len(curves)} curves. It is required -- a packed file states "
            "closure rather than leaving it to be guessed."
        )
    if labels is None:
        labels = ['curves'] * len(curves)
    if len(labels) != len(curves):
        raise ValueError(f"{len(labels)} labels for {len(curves)} curves")

    offsets = np.zeros(len(curves) + 1, dtype=np.int64)
    np.cumsum([len(c) for c in curves], out=offsets[1:])
    np.savez_compressed(
        Path(path),
        format=np.array(PACKED_FORMAT),
        xy=np.concatenate(curves, axis=0),
        offsets=offsets,
        closed=closed,
        labels=np.asarray(labels, dtype=str),
        meta=np.array(json.dumps(meta or {})),
    )


def read_curves_npz(path: Union[str, Path]) -> CurveEnsemble:
    """Read a packed curve ensemble. Never unpickles."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        keys = set(z.files)
        if 'format' not in keys or str(z['format']) != PACKED_FORMAT:
            raise CurveFormatError(
                f"{path.name}: not an evie curve ensemble (expected a "
                f"'format' key reading {PACKED_FORMAT!r}, found keys "
                f"{sorted(keys)}). A .npz is a generic container -- this one "
                "holds something else."
            )
        missing = {'xy', 'offsets', 'closed'} - keys
        if missing:
            raise CurveFormatError(
                f"{path.name}: packed ensemble missing {sorted(missing)}"
            )
        xy = z['xy']
        offsets = z['offsets']
        closed = z['closed'].astype(bool)
        labels = ([str(s) for s in z['labels']] if 'labels' in keys
                  else ['curves'] * (len(offsets) - 1))

    n = len(offsets) - 1
    if closed.shape != (n,):
        raise CurveFormatError(
            f"{path.name}: {closed.shape[0]} closure flags for {n} curves"
        )
    curves = [np.asarray(xy[offsets[i]:offsets[i + 1]], dtype=float)
              for i in range(n)]
    return _finish(path, curves, closed, labels, n)


def write_curves_mat(
    path: Union[str, Path],
    curves: Sequence[np.ndarray],
    closed: Sequence[bool],
    labels: Optional[Sequence[str]] = None,
    meta: Optional[dict] = None,
) -> None:
    """Write the MATLAB twin's packed form -- same layout, ``.mat`` container.

    Offsets are **0-based on disk** in both languages; ``read_curves_mat.m``
    adds the 1 for MATLAB indexing. Storing 1-based offsets would make one
    file mean two different things, which is exactly what parity exists to
    prevent.
    """
    from scipy.io import savemat

    curves = [np.asarray(c, dtype=float) for c in curves]
    if not curves:
        raise ValueError("refusing to write an empty ensemble")
    closed = np.asarray(closed, dtype=bool)
    if closed.shape != (len(curves),):
        raise ValueError(
            f"closed must carry one flag per curve: {closed.shape} vs "
            f"{len(curves)} curves"
        )
    if labels is None:
        labels = ['curves'] * len(curves)

    offsets = np.zeros(len(curves) + 1, dtype=np.int64)
    np.cumsum([len(c) for c in curves], out=offsets[1:])
    savemat(str(Path(path)), {
        'format': PACKED_FORMAT,
        'xy': np.concatenate(curves, axis=0),
        'offsets': offsets.reshape(-1, 1),
        'closed': closed.reshape(-1, 1),
        'labels': np.array(list(labels), dtype=object).reshape(-1, 1),
        'meta': meta or {},
    }, do_compression=True)


def read_curves_mat(path: Union[str, Path]) -> CurveEnsemble:
    """Read the MATLAB twin's packed form."""
    from scipy.io import loadmat

    path = Path(path)
    # Only the variables the packed form defines: anything else in the file
    # (written by someone else's tool, or crafted) is never decompressed.
    d = loadmat(str(path), squeeze_me=True, struct_as_record=False,
                variable_names=['format', 'xy', 'offsets', 'closed', 'labels'])
    fmt = str(d.get('format', ''))
    if not fmt.startswith('evie-curves'):
        raise CurveFormatError(
            f"{path.name}: not an evie curve ensemble (expected a 'format' "
            f"field reading {PACKED_FORMAT!r}, found "
            f"{sorted(k for k in d if not k.startswith('__'))}). A .mat is a "
            "generic container -- this one holds something else."
        )
    missing = {'xy', 'offsets', 'closed'} - set(d)
    if missing:
        raise CurveFormatError(
            f"{path.name}: packed ensemble missing {sorted(missing)}"
        )

    xy = np.atleast_2d(d['xy'])
    offsets = np.atleast_1d(d['offsets']).astype(np.int64).ravel()
    closed = np.atleast_1d(d['closed']).astype(bool).ravel()
    n = len(offsets) - 1
    labels = ([str(s).strip() for s in np.atleast_1d(d['labels']).ravel()]
              if 'labels' in d else ['curves'] * n)

    curves = [np.asarray(xy[offsets[i]:offsets[i + 1]], dtype=float)
              for i in range(n)]
    return _finish(path, curves, closed, labels, n)


class GeographicCRSWarning(UserWarning):
    """Coordinates are longitude/latitude, which are not a metric space.

    Shape analysis on unprojected degrees measures the wrong thing: a degree of
    longitude is ~111 km at the equator and ~0 at the poles, so an SST computed
    on lat/lon is fitted to the map projection as much as to the shape. Reproject
    to an equal-area or local projection first.
    """


#: What each GIS format's file starts with.  GDAL, which reads these, chooses a
#: driver from a file's CONTENT, not its name, and some of its drivers follow
#: paths written inside the file: a VRT document names its source files.  So a
#: ``.geojson`` that is really a VRT would make GDAL open whatever path it
#: names, a network share included.  Checking the first bytes keeps GDAL to the
#: format the extension promises.
_GIS_SIGNATURES = {
    '.shp': b'\x00\x00\x27\x0a',        # the shapefile header's file code, 9994
    '.gpkg': b'SQLite format 3\x00',    # a GeoPackage is an SQLite database
}
_GIS_NAMES = {'.shp': 'a shapefile', '.geojson': 'GeoJSON',
              '.gpkg': 'a GeoPackage'}


def _check_gis_content(path: Path) -> None:
    """Refuse a GIS file whose first bytes are not its extension's format."""
    ext = path.suffix.lower()
    with open(path, 'rb') as fh:
        head = fh.read(64)
    if ext == '.geojson':
        # GeoJSON is a JSON object: optional UTF-8 byte-order mark, optional
        # whitespace, then '{'.
        ok = head.removeprefix(b'\xef\xbb\xbf').lstrip().startswith(b'{')
    else:
        ok = ext in _GIS_SIGNATURES and head.startswith(_GIS_SIGNATURES[ext])
    if not ok:
        what = _GIS_NAMES.get(ext, f'a {ext} file')
        raise CurveFormatError(
            f"{path.name}: the content is not {what}, whatever its name says; "
            "refusing to let GDAL guess the format")


def read_curves_gis(
    path: Union[str, Path],
    label_field: Optional[str] = None,
    include_holes: bool = False,
) -> CurveEnsemble:
    """Read a shapefile / GeoJSON / GeoPackage as a curve ensemble.

    A polygon **is** a closed curve, so a geospatial vector file is already an
    ensemble of shapes -- this reader just says so. Requires the ``[gis]``
    extra.

    Closure comes from the geometry *type*, which is stronger evidence than the
    coordinates:

    * ``Polygon`` / ``MultiPolygon`` -- **closed**. A ring is closed by
      definition; the format guarantees the repeated first vertex, so this is
      knowledge rather than inference.
    * ``LineString`` / ``MultiLineString`` -- closure **inferred** from
      ``|first - last|``, exactly as for CSV. A line string is usually open,
      but a closed one is legal and means what it says.

    Parameters
    ----------
    path : str or Path
    label_field : str, optional
        Attribute column to use as the ensemble label. Default: the first of
        ``LABEL``, ``label``, ``NAME``, ``name``, ``DN`` present, else the
        file stem. (``LABEL``/``DN`` are what NOAA SPC outlooks carry.)
    include_holes : bool, optional
        Also emit interior rings as separate closed curves. Default False --
        a hole is a distinct shape from the polygon containing it, and mixing
        the two into one ensemble is rarely what anyone means.

    Warns
    -----
    GeographicCRSWarning
        When the file's CRS is geographic (degrees). See the warning class.

    Notes
    -----
    MATLAB has no twin for this reader. Shapefile support on the MATLAB side
    means the Mapping Toolbox, which is proprietary, and Octave has no
    equivalent -- so requiring one would put a paid toolbox on the critical
    path for an input format. Convert to CSV or packed instead; both languages
    read those. This is the same reasoning as the ``evie.ebsd`` parity
    exception: removing a proprietary dependency, not displacing a primitive.
    """
    path = Path(path)
    _check_gis_content(path)         # before GDAL sees the file at all
    try:
        import geopandas as gpd
        from shapely.geometry.base import BaseGeometry  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "reading GIS curve files needs the [gis] extra:\n"
            '    pip install -e "python/[gis]"'
        ) from exc

    gdf = gpd.read_file(path)
    if len(gdf) == 0:
        raise CurveFormatError(f"{path.name}: no features")

    crs = gdf.crs
    if crs is not None and getattr(crs, 'is_geographic', False):
        import warnings
        warnings.warn(
            f"{path.name}: coordinates are geographic ({crs.name}), i.e. "
            "degrees. Shape analysis on unprojected lat/lon measures the map "
            "projection as much as the shape -- a degree of longitude spans "
            "~111 km at the equator and ~0 at the poles. Reproject first, "
            "e.g. gdf.to_crs(<equal-area EPSG>), then re-export.",
            GeographicCRSWarning,
            stacklevel=2,
        )

    if label_field is None:
        for cand in ("LABEL", "label", "NAME", "name", "DN"):
            if cand in gdf.columns:
                label_field = cand
                break

    curves: List[np.ndarray] = []
    closed: List[bool] = []
    labels: List[str] = []
    source: List[str] = []

    for idx, row in gdf.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        lab = (str(row[label_field]) if label_field is not None
               else path.stem)

        for part, ring_kind in _iter_rings(geom, include_holes):
            xy = np.asarray(part, dtype=float)[:, :2]
            if xy.shape[0] < 3:
                continue
            curves.append(xy)
            # Rings are closed by definition; line strings are inferred.
            closed.append(True if ring_kind == 'ring' else infer_closure(xy))
            labels.append(lab)
            source.append(f"{path.name}#{idx}:{ring_kind}")

    if not curves:
        raise CurveFormatError(
            f"{path.name}: no usable geometry (features were empty, or every "
            "ring had fewer than 3 vertices)"
        )
    return _finish(path, curves, np.array(closed, dtype=bool), labels,
                   len(curves), source=source)


def _iter_rings(geom, include_holes: bool):
    """Yield ``(coords, kind)`` for every ring or line in a geometry."""
    gtype = geom.geom_type
    if gtype == 'Polygon':
        yield list(geom.exterior.coords), 'ring'
        if include_holes:
            for interior in geom.interiors:
                yield list(interior.coords), 'ring'
    elif gtype == 'LineString':
        yield list(geom.coords), 'line'
    elif gtype == 'LinearRing':
        yield list(geom.coords), 'ring'
    elif gtype.startswith('Multi') or gtype == 'GeometryCollection':
        for part in geom.geoms:
            for item in _iter_rings(part, include_holes):
                yield item
    # Points and anything else carry no curve; silently skipped.


def _finish(path, curves, closed, labels, n, source=None) -> CurveEnsemble:
    """Shared tail for both packed readers: validate, warn, wrap."""
    if closed.shape != (n,):
        raise CurveFormatError(
            f"{path.name}: {closed.shape[0]} closure flags for {n} curves"
        )

    # Degenerate curves are legitimate in the file and fatal downstream, so
    # say so on the way in rather than letting SRQD raise 4,000 curves later.
    # Real data produces them: a grain-boundary segment between two adjacent
    # triple points can be a single scan step, and PIL176's segment set has a
    # minimum of 2 points.  A cubic spline needs at least 3.
    short = [i for i, c in enumerate(curves) if len(c) < 3]
    if short:
        import warnings
        warnings.warn(
            f"{path.name}: {len(short)} of {n} curves have fewer than 3 points "
            f"(indices {short[:8]}{', ...' if len(short) > 8 else ''}) and "
            "cannot be reparameterized. Filter them before srqd -- e.g. "
            "ens.subset([len(c) >= 3 for c in ens.curves]).",
            UserWarning,
            stacklevel=2,
        )

    return CurveEnsemble(
        curves=curves,
        labels=labels,
        closed=closed,
        source=source if source is not None
        else [f"{path.name}#{i}" for i in range(n)],
    )
