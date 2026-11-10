"""
Grain reconstruction by misorientation-threshold connected components.

This mirrors ``calcGrains(ebsd, 'angle', threshold)`` in spirit, not in output:
the standard is *scientific* equivalence, not MTEX parity.  The algorithm is the
community definition of a grain -- neighbouring points joined when their
symmetry-reduced misorientation falls below a threshold -- which keeps results
comparable with everyone else's and has no compactness prior, no seeding and no
iteration.

Everything is vectorised over the edge list.  Production maps are large; there
are no per-pixel Python loops here.

Author: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .io import GRID_HEX, GRID_SQUARE, OrientationMap, _require_orix

# Chunk size for the misorientation reduction.  Each edge is expanded against
# every symmetry operator (48 for cubic), so a 2M-edge map would materialise
# ~100M quaternions at once.  Chunking bounds peak memory without changing a
# single result.
_MISO_CHUNK = 200_000


@dataclass
class EBSDParams:
    """Grain-reconstruction parameters.

    Defaults follow ``matlab/G2Grains/importEBSD.m`` where one exists.  Values
    marked COLLABORATOR DECISION are our guesses pending the EBSD collaborator
    conversation.
    """

    # COLLABORATOR DECISION: 10 deg matches importEBSD.m and is the usual
    # high-angle grain-boundary convention, but it is a choice, not a constant.
    misorientation_threshold: float = 10.0   # degrees

    # COLLABORATOR DECISION: mirrors the MATLAB heuristics (10 first pass,
    # 5 when a phase is selected).
    min_pixels: int = 10

    # COLLABORATOR DECISION: no quality floor by default.  A CI/MAD floor
    # discards poorly-indexed points, which is usually wanted but silently
    # changes grain areas, so it is opt-in.
    ci_floor: Optional[float] = None

    phase: Optional[int] = None      # restrict to one phase id
    two_pass: bool = False           # re-run after dropping sub-threshold grains
    drop_irregular: bool = True      # grainSize < boundarySize / 2
    keep_border: bool = False        # keep grains touching the map frame

    def __post_init__(self):
        if not 0 < self.misorientation_threshold < 180:
            raise ValueError(
                f"misorientation_threshold must lie in (0, 180) degrees; "
                f"got {self.misorientation_threshold}"
            )
        if self.min_pixels < 1:
            raise ValueError(f"min_pixels must be >= 1; got {self.min_pixels}")


@dataclass
class GrainMap:
    """Result of a reconstruction.

    Attributes
    ----------
    grain_id : ndarray, shape (n_rows, n_cols), int
        Grain label per map point; ``0`` means "not part of any kept grain"
        (non-indexed, filtered out, or below the quality floor).
    sizes : dict
        ``grain_id -> pixel count``.
    phases : dict
        ``grain_id -> phase id``.
    mean_orientation : dict
        ``grain_id -> (4,) unit quaternion``, the arithmetic-mean quaternion of
        the grain's points, sign-aligned and renormalised.  This is a cheap
        proxy, not a symmetry-aware Karcher mean on SO(3)/G -- adequate for
        labelling and display, and explicitly not used for any distance.
    touches_border : dict
        ``grain_id -> bool``, whether the grain touches the map frame.  Mirrors
        the ``keep_border`` tagging on the grayscale path.
    grid : str
        Inherited from the source map.
    step : tuple of float
        Inherited from the source map.
    """

    grain_id: np.ndarray
    sizes: Dict[int, int] = field(default_factory=dict)
    phases: Dict[int, int] = field(default_factory=dict)
    mean_orientation: Dict[int, np.ndarray] = field(default_factory=dict)
    touches_border: Dict[int, bool] = field(default_factory=dict)
    grid: str = GRID_SQUARE
    step: Tuple[float, float] = (1.0, 1.0)

    @property
    def n_grains(self) -> int:
        return len(self.sizes)

    @property
    def labels(self) -> List[int]:
        """Grain labels in a deterministic order (ascending)."""
        return sorted(self.sizes)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"GrainMap(shape={self.grain_id.shape}, n_grains={self.n_grains}, "
            f"grid={self.grid!r})"
        )


def _symmetry_from_symbol(symbol: str):
    """Resolve a point-group symbol (e.g. ``'m-3m'``) to an orix Symmetry.

    orix exposes its point groups as module-level singletons; match on the
    published ``.name`` rather than hard-coding Schoenflies variable names,
    which are an internal detail.
    """
    _, osym = _require_orix()
    wanted = str(symbol).strip()
    candidates = {}
    for attr in dir(osym):
        obj = getattr(osym, attr)
        name = getattr(obj, 'name', None)
        if isinstance(name, str) and hasattr(obj, 'size'):
            candidates.setdefault(name, obj)
    if wanted in candidates:
        return candidates[wanted]
    # Tolerate common spelling variants before giving up.
    norm = wanted.replace('_', '').replace(' ', '').lower()
    for name, obj in candidates.items():
        if name.replace('_', '').replace(' ', '').lower() == norm:
            return obj
    raise ValueError(
        f"unknown point group {symbol!r}. Known: {sorted(candidates)}"
    )


def _neighbour_edges(shape: Tuple[int, int], grid: str) -> np.ndarray:
    """Edge list ``(n_edges, 2)`` of flat indices for the pixel neighbour graph.

    Square grids use 4-neighbour connectivity; hexagonal grids use the true
    6-neighbour connectivity of a row-staggered lattice.  Treating a hex scan as
    square would connect the wrong points and distort every boundary, so the two
    are handled separately rather than approximated by one.
    """
    n_rows, n_cols = shape
    idx = np.arange(n_rows * n_cols).reshape(n_rows, n_cols)
    edges = []

    # Horizontal neighbours exist on both lattices.
    if n_cols > 1:
        edges.append(np.stack([idx[:, :-1].ravel(), idx[:, 1:].ravel()], axis=1))

    if n_rows > 1:
        if grid == GRID_SQUARE:
            edges.append(np.stack([idx[:-1, :].ravel(), idx[1:, :].ravel()], axis=1))
        elif grid == GRID_HEX:
            # COLLABORATOR DECISION: odd rows are taken to be offset by +half a
            # step (the EDAX convention).  Under that stagger, a point on an
            # even row sits between columns c-1 and c of the row below; a point
            # on an odd row sits between columns c and c+1.
            for r in range(n_rows - 1):
                upper, lower = idx[r], idx[r + 1]
                if r % 2 == 0:
                    edges.append(np.stack([upper, lower], axis=1))
                    edges.append(np.stack([upper[1:], lower[:-1]], axis=1))
                else:
                    edges.append(np.stack([upper, lower], axis=1))
                    edges.append(np.stack([upper[:-1], lower[1:]], axis=1))
        else:  # pragma: no cover - guarded by OrientationMap.__post_init__
            raise ValueError(f"unknown grid {grid!r}")

    if not edges:
        return np.zeros((0, 2), dtype=int)
    return np.concatenate(edges, axis=0)


def misorientation_angles(
    q_a: np.ndarray,
    q_b: np.ndarray,
    symbol: str,
    degrees: bool = True,
) -> np.ndarray:
    """Symmetry-reduced misorientation angle between paired orientations.

    Parameters
    ----------
    q_a, q_b : ndarray, shape (n, 4)
        Unit quaternions.
    symbol : str
        Point-group symbol shared by both sets (e.g. ``'m-3m'``).
    degrees : bool
        Return degrees (default) or radians.

    Notes
    -----
    **This function exists to make one trap unreachable.**  In orix,
    ``(~o1) * o2`` on two ``Orientation`` objects returns an object whose
    symmetry has been silently reset to the trivial group ``1``.  Reducing that
    is a no-op, and the resulting "misorientation" angles run up to 180 deg
    instead of the Laue-class maximum -- wrong by roughly a factor of three,
    with no error and no warning.  Here the symmetry is attached *explicitly*
    when the ``Misorientation`` is constructed, and
    :func:`laue_max_angle` gives tests something to assert against.
    """
    _, _ = _require_orix()
    from orix.quaternion import Misorientation, Rotation

    q_a = np.atleast_2d(np.asarray(q_a, dtype=float))
    q_b = np.atleast_2d(np.asarray(q_b, dtype=float))
    if q_a.shape != q_b.shape:
        raise ValueError(f"shape mismatch: {q_a.shape} vs {q_b.shape}")
    if q_a.shape[0] == 0:
        return np.zeros(0)

    sym = _symmetry_from_symbol(symbol)
    out = np.empty(q_a.shape[0], dtype=float)
    for lo in range(0, q_a.shape[0], _MISO_CHUNK):
        hi = min(lo + _MISO_CHUNK, q_a.shape[0])
        ra = Rotation(q_a[lo:hi])
        rb = Rotation(q_b[lo:hi])
        mis = Misorientation((~ra) * rb, symmetry=(sym, sym))
        out[lo:hi] = np.asarray(mis.reduce().angle, dtype=float).ravel()
    return np.rad2deg(out) if degrees else out


def raw_misorientation_angles(
    q_a: np.ndarray, q_b: np.ndarray, degrees: bool = True
) -> np.ndarray:
    """Misorientation angle **ignoring crystal symmetry** (identity operator only).

    This is not a physically meaningful misorientation on its own -- it depends
    on which symmetry-equivalent representative the indexing software happened to
    write.  It exists because it is an **upper bound** on the reduced angle, and
    a very cheap one: a single dot product per pair against 576 quaternion
    products for the reduced version.  See :func:`below_threshold`.
    """
    q_a = np.atleast_2d(np.asarray(q_a, dtype=float))
    q_b = np.atleast_2d(np.asarray(q_b, dtype=float))
    # |dot| because q and -q are the same rotation (quaternion double cover);
    # without the abs, half the pairs would report ~360 deg minus the true angle.
    dot = np.abs(np.einsum('ij,ij->i', q_a, q_b))
    ang = 2.0 * np.arccos(np.clip(dot, 0.0, 1.0))
    return np.rad2deg(ang) if degrees else ang


def below_threshold(
    q_a: np.ndarray, q_b: np.ndarray, symbol: str, threshold_deg: float
) -> np.ndarray:
    """Is the symmetry-reduced misorientation at or below *threshold_deg*?

    **Exact** -- this returns precisely what
    ``misorientation_angles(...) <= threshold_deg`` returns, and is ~20x faster
    on real scans.  It is not an approximation and must never become one.

    The reduced angle is a minimum over the symmetry group, and the identity is
    a member of that group, so

        reduced_angle <= raw_angle          (always)

    Hence ``raw <= threshold`` already proves ``reduced <= threshold``, and the
    expensive reduction can be skipped for those pairs.  On a real ice scan
    **95% of edges** are interior to a grain and clear this bound immediately;
    only the remaining ~5% near actual boundaries need the full search.

    The converse does not hold, so pairs failing the raw test get the real
    reduction -- no shortcut, no tolerance.

    Kept separate from :func:`misorientation_angles` on purpose: the shortcut is
    a property of the *threshold test*, not of the angle.  A caller that wants
    the angle itself must still pay for it, and folding this in would have
    silently returned upper bounds to such a caller.
    """
    q_a = np.atleast_2d(np.asarray(q_a, dtype=float))
    q_b = np.atleast_2d(np.asarray(q_b, dtype=float))
    n = q_a.shape[0]
    if n == 0:
        return np.zeros(0, dtype=bool)

    out = np.zeros(n, dtype=bool)
    raw = raw_misorientation_angles(q_a, q_b)
    accepted = raw <= threshold_deg
    out[accepted] = True

    undecided = ~accepted
    if undecided.any():
        reduced = misorientation_angles(q_a[undecided], q_b[undecided], symbol)
        out[undecided] = reduced <= threshold_deg
    return out


def laue_max_angle(symbol: str) -> float:
    """Largest possible reduced misorientation angle (degrees) for a point group.

    Used as a correctness assertion: any reduction that exceeds this bound has
    lost its symmetry somewhere.  Values are the standard maxima of the
    misorientation fundamental zone.
    """
    table = {
        'm-3m': 62.80, '432': 62.80, 'm-3': 62.80, '23': 62.80, '-43m': 62.80,
        '6/mmm': 93.84, '622': 93.84, '6/m': 93.84, '6': 93.84,
        '4/mmm': 98.42, '422': 98.42, '4/m': 98.42, '4': 98.42,
        '-3m': 104.5, '32': 104.5, '-3': 104.5, '3': 120.0,
        'mmm': 120.0, '222': 120.0,
        '2/m': 180.0, '2': 180.0, '-1': 180.0, '1': 180.0,
    }
    key = str(symbol).strip()
    if key not in table:
        raise ValueError(f"no tabulated maximum for point group {key!r}")
    return table[key]


def _grain_boundary_lengths(grain_id: np.ndarray, grid: str) -> Dict[int, int]:
    """Per-grain count of lattice edges crossing out of the grain.

    Used only for the irregularity filter (``grainSize < boundarySize / 2``),
    which mirrors the MATLAB heuristic for discarding stringy artefacts.
    """
    flat = grain_id.ravel()
    edges = _neighbour_edges(grain_id.shape, grid)
    if edges.size == 0:
        return {}
    a, b = flat[edges[:, 0]], flat[edges[:, 1]]
    differing = a != b
    counts: Dict[int, int] = {}
    for side in (a[differing], b[differing]):
        lab, cnt = np.unique(side[side > 0], return_counts=True)
        for k, v in zip(lab.tolist(), cnt.tolist()):
            counts[k] = counts.get(k, 0) + v
    # Points on the map frame have missing neighbours; count those too so a
    # frame-hugging grain is not scored as suspiciously smooth.
    border = np.zeros_like(grain_id, dtype=bool)
    border[0, :] = border[-1, :] = True
    border[:, 0] = border[:, -1] = True
    lab, cnt = np.unique(grain_id[border & (grain_id > 0)], return_counts=True)
    for k, v in zip(lab.tolist(), cnt.tolist()):
        counts[k] = counts.get(k, 0) + v
    return counts


def _connected_components(n_nodes: int, edges: np.ndarray) -> np.ndarray:
    """Label connected components over an undirected edge list.

    ``scipy.sparse.csgraph`` already implements this efficiently and is an
    existing dependency, so there is no reason to hand-roll union-find.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components as _cc

    if edges.size == 0:
        return np.arange(n_nodes)
    data = np.ones(edges.shape[0], dtype=np.int8)
    graph = coo_matrix(
        (data, (edges[:, 0], edges[:, 1])), shape=(n_nodes, n_nodes)
    )
    _, labels = _cc(graph, directed=False)
    return labels


def _valid_point_mask(omap: OrientationMap, params: EBSDParams) -> np.ndarray:
    """Points eligible to belong to a grain."""
    ok = omap.indexed.copy()
    if params.phase is not None:
        ok &= (omap.phase_id == params.phase)
    if params.ci_floor is not None:
        if omap.ci is None:
            warnings.warn(
                "ci_floor was set but this map carries no quality metric; "
                "the floor is ignored.",
                RuntimeWarning,
                stacklevel=3,
            )
        else:
            # MAD (.ctf) is an error: low is good.  CI (.ang) is a confidence:
            # high is good.  Applying one rule to both would silently invert
            # the filter on half the file formats.
            ok &= (omap.ci <= params.ci_floor) if omap.ci_is_error else (omap.ci >= params.ci_floor)
    return ok


def _reconstruct_once(
    omap: OrientationMap, params: EBSDParams, valid: np.ndarray
) -> np.ndarray:
    """One reconstruction pass; returns raw component labels (0 = excluded)."""
    n_rows, n_cols = omap.shape
    flat_valid = valid.ravel()
    edges = _neighbour_edges(omap.shape, omap.grid)
    if edges.size == 0:
        return np.zeros(omap.shape, dtype=int)

    quats = omap.quaternions.reshape(-1, 4)
    phases = omap.phase_id.ravel()

    # Drop edges touching an excluded point or crossing a phase boundary.
    keep = flat_valid[edges[:, 0]] & flat_valid[edges[:, 1]]
    keep &= phases[edges[:, 0]] == phases[edges[:, 1]]
    edges = edges[keep]

    surviving = []
    if edges.size:
        # Symmetry differs per phase, so reduce per phase rather than assuming
        # one point group for the whole map.
        edge_phase = phases[edges[:, 0]]
        for pid in np.unique(edge_phase):
            sel = edge_phase == pid
            sub = edges[sel]
            # below_threshold, not misorientation_angles(...) <= t: identical
            # decisions, ~20x faster, because the bulk of edges sit inside a
            # grain and clear the raw-angle bound without any symmetry search.
            joins = below_threshold(
                quats[sub[:, 0]], quats[sub[:, 1]],
                omap.phase_symbol(int(pid)), params.misorientation_threshold,
            )
            surviving.append(sub[joins])
    edges = (
        np.concatenate(surviving, axis=0) if surviving
        else np.zeros((0, 2), dtype=int)
    )

    labels = _connected_components(n_rows * n_cols, edges)
    labels = labels.reshape(omap.shape)
    # Excluded points belong to no grain; relabel them to 0 and compact the rest.
    out = np.zeros(omap.shape, dtype=int)
    out[valid] = labels[valid] + 1
    return out


def _compact_and_filter(
    grain_id: np.ndarray, omap: OrientationMap, params: EBSDParams
) -> GrainMap:
    """Apply the size / border / irregularity filters and relabel 1..N."""
    labels, counts = np.unique(grain_id[grain_id > 0], return_counts=True)
    size_of = dict(zip(labels.tolist(), counts.tolist()))

    border_mask = np.zeros_like(grain_id, dtype=bool)
    border_mask[0, :] = border_mask[-1, :] = True
    border_mask[:, 0] = border_mask[:, -1] = True
    on_border = set(np.unique(grain_id[border_mask & (grain_id > 0)]).tolist())

    perim = _grain_boundary_lengths(grain_id, omap.grid) if params.drop_irregular else {}

    keep = []
    for lab in labels.tolist():
        if size_of[lab] < params.min_pixels:
            continue
        if not params.keep_border and lab in on_border:
            continue
        if params.drop_irregular and size_of[lab] < perim.get(lab, 0) / 2:
            continue
        keep.append(lab)

    remap = np.zeros(int(grain_id.max()) + 1, dtype=int)
    for new, old in enumerate(sorted(keep), start=1):
        remap[old] = new
    relabelled = remap[grain_id]

    quats = omap.quaternions
    sizes, phases_out, means, touches = {}, {}, {}, {}
    for new, old in enumerate(sorted(keep), start=1):
        sel = grain_id == old
        sizes[new] = int(sel.sum())
        phases_out[new] = int(np.bincount(omap.phase_id[sel]).argmax())
        touches[new] = old in on_border
        q = quats[sel]
        # Sign-align before averaging: q and -q are the same rotation, so a raw
        # mean over mixed signs collapses towards zero.
        ref = q[0]
        q = np.where((q @ ref)[:, None] < 0, -q, q)
        m = q.mean(axis=0)
        n = np.linalg.norm(m)
        means[new] = m / n if n > 0 else ref
    return GrainMap(
        grain_id=relabelled,
        sizes=sizes,
        phases=phases_out,
        mean_orientation=means,
        touches_border=touches,
        grid=omap.grid,
        step=omap.step,
    )


def reconstruct_grains(
    omap: OrientationMap, params: Optional[EBSDParams] = None
) -> GrainMap:
    """Reconstruct grains from an orientation map.

    Parameters
    ----------
    omap : OrientationMap
    params : EBSDParams, optional

    Returns
    -------
    GrainMap

    Notes
    -----
    Steps: build the pixel neighbour graph, drop edges touching non-indexed or
    sub-quality points or crossing a phase boundary, compute the
    symmetry-reduced misorientation on the survivors, cut edges above the
    threshold, take connected components, then filter by size, frame contact and
    irregularity.  With ``two_pass``, the surviving points are re-run once after
    sub-threshold grains are removed, matching the MATLAB
    "interpolate non-indexed space" behaviour.
    """
    params = params or EBSDParams()
    valid = _valid_point_mask(omap, params)

    raw = _reconstruct_once(omap, params, valid)
    result = _compact_and_filter(raw, omap, params)

    if params.two_pass:
        valid2 = valid & (result.grain_id > 0)
        raw2 = _reconstruct_once(omap, params, valid2)
        result = _compact_and_filter(raw2, omap, params)
    return result
