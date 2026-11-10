"""
Grain-ID map -> the boundary network: triple points and the segments between them.

The complement to :mod:`evie.ebsd.boundaries`. That module answers "what shape
is each grain?" and returns one **closed** curve per grain. This one answers
"what does the boundary network look like?" and returns one **open** curve per
wall, cut at the triple junctions where three or more grains meet.

Why both
--------
``grain_boundaries`` traces each grain independently -- mask, smooth, take the
0.5 level set -- so a wall between two grains is traced **twice**, once from
each side, and the two traces are not identical because each is the level set
of its own smoothed mask. On a three-grain test map the traced perimeters sum
to 410 against a true network length of 330 (1.24x); on a real polycrystal,
where nearly every wall is internal, the factor approaches **2**. In SST terms
those duplicate traces are two near-identical samples of one physical object,
which inflates N and correlates the ensemble.

The segment representation traces each wall exactly once and carries the
junction topology explicitly, so it describes the *pattern* the grains make
rather than the grains themselves.

⚠ THE TWO REPRESENTATIONS ARE NOT GEOMETRICALLY CONSISTENT
-----------------------------------------------------------
Segments here are walked on the raw label lattice; ``grain_boundaries`` returns
a Gaussian-smoothed level set. **A grain's closed curve is therefore NOT the
concatenation of its segments** -- they differ by roughly the smoothing kernel,
and corners are rounded in one and sharp in the other. They are complementary
descriptions of the same microstructure, not composable pieces.

This is a deliberate first cut (owner decision 2026-08-28): tracing the network
once and deriving *both* representations from it would make them exactly
consistent and remove the duplication, but it would change the existing grain
shapes and invalidate the AZtec comparison the modality was validated against
(1172 grains vs 1087, purity 0.986/0.953). A ``mode='network'`` option can add
that later, once there is real segment output to judge it against.

The ensemble is mixed, and not only when combined with grains
--------------------------------------------------------------
A grain enclosed entirely by one neighbour -- an island -- has a boundary loop
with **no triple point on it**. That segment is closed. So even the segment set
on its own contains both open and closed curves, and any consumer has to handle
per-curve closure rather than assuming one flag for the ensemble.

Author: Claude Code
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .boundaries import _rasterise_hex
from .grains import GrainMap
from .io import GRID_HEX, HexGridWarning

BACKGROUND = 0


@dataclass(frozen=True)
class TriplePoints:
    """Junctions of the grain-boundary network.

    Attributes
    ----------
    coords : ndarray, shape (T, 2)
        Junction positions as ``(x, y) = (col, row)`` in **pixel** coordinates,
        matching ``grain_boundaries``. Junctions sit on pixel *corners*, so
        coordinates are half-integers. Multiply by ``(dx, dy)`` from
        ``OrientationMap.step`` for physical units.
    grains : list of frozenset, length T
        The grain labels meeting at each junction.
    order : ndarray, shape (T,)
        How many distinct grains meet -- 3 for a true triple point, 4 for a
        quadruple point.
    """
    coords: np.ndarray
    grains: List[frozenset]
    order: np.ndarray

    @property
    def n_quadruple(self) -> int:
        """Junctions of order >= 4.

        On a square lattice these are usually a **discretisation artifact**: two
        triple points closer together than one scan step collapse onto a shared
        corner. Genuine quadruple junctions are thermodynamically unstable in
        most polycrystals, so a large count here means the scan is
        under-resolved relative to the microstructure, not that the material is
        unusual.
        """
        return int(np.count_nonzero(self.order >= 4))


@dataclass(frozen=True)
class SegmentSet:
    """Boundary segments between junctions.

    Attributes
    ----------
    curves : list of ndarray
        ``(m, 2)`` polylines in ``(x, y)`` pixel coordinates.
    closed : ndarray, shape (S,) of bool
        **Per curve.** True for island loops carrying no junction. This is why
        the loader contract is per-curve rather than per-ensemble.
    pair : list of tuple
        ``(label_a, label_b)`` the two grains each segment separates, sorted.
        ``BACKGROUND`` (0) appears for walls against unindexed points or the
        map frame.
    endpoints : ndarray, shape (S, 2)
        Indices into the companion ``TriplePoints.coords``; ``-1`` for a closed
        segment, which has no endpoints.
    """
    curves: List[np.ndarray]
    closed: np.ndarray
    pair: List[Tuple[int, int]]
    endpoints: np.ndarray

    def __len__(self) -> int:
        return len(self.curves)

    @property
    def n_open(self) -> int:
        return int(np.count_nonzero(~self.closed))

    @property
    def n_closed(self) -> int:
        return int(np.count_nonzero(self.closed))


def fill_background(
    grain_id: np.ndarray,
    max_component: Optional[int] = None,
) -> np.ndarray:
    """Absorb unindexed pixels into the nearest grain.

    **Required for real scans, and the reason is quantitative.** PIL176 is
    22.9% unindexed after reconstruction (raw non-solutions plus grains dropped
    by ``min_pixels``), spread over 34,581 connected components of which 22,826
    are a *single pixel*. Traced raw, every one of those becomes its own closed
    boundary loop: 44,202 segments, 19,745 of them closed, median length 2 px --
    all noise, and the genuine grain|grain network collapses to 14,471 px
    because the grains mostly do not touch each other.

    After filling: 2,562 segments, 21 closed, median 17 px, network 62,228 px.
    That passes an independent check -- a planar tessellation of 871 grains
    should have about 2N junctions and 3N edges, and we measure 1,689 and 2,562
    against 1,742 and 2,613 expected.

    ``grain_boundaries`` never hits this because its Gaussian smoothing at
    ``scale=5`` swallows isolated pixels; a raw label walk cannot.

    Parameters
    ----------
    grain_id : ndarray
        Label map; 0 is unindexed.
    max_component : int, optional
        Only absorb background components of at most this many pixels. ``None``
        (default) fills everything.

        **Consider setting this.** Filling without a limit extends grains across
        *genuinely* unindexed regions -- PIL176's largest such component is
        102,491 px, an eighth of the map -- inventing walls through a hole in
        the data. A limit keeps the noise fill (which is what you want) while
        leaving real voids as background, so walls against them are excluded
        from the grain|grain network rather than fabricated.

    Returns
    -------
    ndarray
        Label map with background absorbed. Pixels in components larger than
        ``max_component`` keep label 0.
    """
    bg = grain_id == BACKGROUND
    if not bg.any():
        return grain_id

    from scipy import ndimage

    target = bg
    if max_component is not None:
        comp, n_comp = ndimage.label(bg)
        if n_comp:
            sizes = np.bincount(comp.ravel())
            too_big = np.nonzero(sizes > max_component)[0]
            too_big = too_big[too_big != 0]
            target = bg & ~np.isin(comp, too_big)
        if not target.any():
            return grain_id

    # Nearest *labelled* pixel for every pixel we intend to fill.
    _, idx = ndimage.distance_transform_edt(bg, return_indices=True)
    nearest = grain_id[tuple(idx)]
    out = grain_id.copy()
    out[target] = nearest[target]
    return out


def _padded_labels(
    grains: GrainMap,
    fill: bool = True,
    max_fill_component: Optional[int] = None,
) -> np.ndarray:
    """Label map, optionally background-filled, with a one-pixel BACKGROUND border.

    The border is what makes the frame a real boundary: a grain running off the
    edge of the scan then has a wall against background rather than a dangling
    chain, so every edge chain terminates at a junction or closes on itself.
    """
    gid = grains.grain_id
    if grains.grid == GRID_HEX:
        warnings.warn(
            "hexagonal grid rasterised onto a square lattice for boundary-"
            "network extraction; junction positions are accurate to about half "
            "a scan step. Grain reconstruction itself used the true 6-neighbour "
            "hex topology, so grain membership is unaffected.",
            HexGridWarning,
            stacklevel=3,
        )
        gid = _rasterise_hex(gid)
    if fill:
        gid = fill_background(gid, max_component=max_fill_component)
    return np.pad(gid, 1, mode="constant", constant_values=BACKGROUND)


def _network_edges(L: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Boolean edge lattices for the boundary network.

    Vertices index pixel corners: vertex ``(i, j)`` lies at pixel coordinate
    ``(x, y) = (j - 0.5, i - 0.5)``.

    * ``vedge[i, j]`` -- vertical edge ``(i, j) -> (i+1, j)``, separating the
      pixel to its left from the pixel to its right.
    * ``hedge[i, j]`` -- horizontal edge ``(i, j) -> (i, j+1)``, separating the
      pixel above from the pixel below.
    """
    # L is padded, so L[i+1, j+1] is unpadded pixel (i, j).
    n_i, n_j = L.shape[0] - 1, L.shape[1] - 1        # vertex lattice extent
    vedge = L[1:n_i + 1, 0:n_j] != L[1:n_i + 1, 1:n_j + 1]
    hedge = L[0:n_i, 1:n_j + 1] != L[1:n_i + 1, 1:n_j + 1]
    return vedge, hedge


def _vertex_degree(vedge: np.ndarray, hedge: np.ndarray) -> np.ndarray:
    """Number of boundary edges incident on each vertex."""
    n_i, n_j = vedge.shape
    deg = np.zeros((n_i + 1, n_j + 1), dtype=np.int8)
    deg[:n_i, :n_j] += vedge          # edge going down from (i, j)
    deg[1:, :n_j] += vedge            # ...arrives at (i+1, j)
    deg[:n_i, :n_j] += hedge          # edge going right from (i, j)
    deg[:n_i, 1:] += hedge            # ...arrives at (i, j+1)
    return deg


def triple_points(
    grains: GrainMap,
    *,
    fill: bool = True,
    max_fill_component: Optional[int] = None,
) -> TriplePoints:
    """Locate the junctions of the grain-boundary network.

    A junction is a pixel corner where three or more distinct grains meet,
    found by scanning the four pixels around each corner. Unindexed points
    (label 0) count as one "grain" for adjacency, so a wall between a grain and
    an unindexed region terminates properly rather than dangling.

    Parameters
    ----------
    grains : GrainMap
    fill, max_fill_component :
        See :func:`fill_background`. Defaults match
        :func:`boundary_segments` so the two agree when called separately --
        on raw PIL176 this is the difference between 15,055 junctions (mostly
        noise-pixel corners) and 1,689 real ones.

    Returns
    -------
    TriplePoints

    Examples
    --------
    Three grains meeting at one corner of a 60x60 map::

        >>> tp = triple_points(gm)          # doctest: +SKIP
        >>> len(tp.coords), tp.order        # doctest: +SKIP
        (1, array([3]))
    """
    L = _padded_labels(grains, fill=fill, max_fill_component=max_fill_component)
    # Four pixels around vertex (i, j): padded L[i, j], L[i, j+1],
    # L[i+1, j], L[i+1, j+1].
    a, b = L[:-1, :-1], L[:-1, 1:]
    c, d = L[1:, :-1], L[1:, 1:]

    # Count distinct values among the four without a Python loop: a corner has
    # >= 3 distinct labels iff at least 3 of the 4 pairwise-equality classes
    # are singletons.  Cheaper and clearer to just sort the 4 and count changes.
    stack = np.stack([a, b, c, d], axis=-1)
    stack_sorted = np.sort(stack, axis=-1)
    n_distinct = 1 + np.count_nonzero(np.diff(stack_sorted, axis=-1), axis=-1)

    ii, jj = np.nonzero(n_distinct >= 3)
    coords = np.column_stack([jj.astype(float) - 0.5, ii.astype(float) - 0.5])

    grains_at = [frozenset(np.unique(stack[i, j])) for i, j in zip(ii, jj)]
    order = n_distinct[ii, jj].astype(int)
    return TriplePoints(coords=coords, grains=grains_at, order=order)


def boundary_segments(
    grains: GrainMap,
    *,
    min_points: int = 2,
    fill: bool = True,
    max_fill_component: Optional[int] = None,
    grain_grain_only: bool = True,
) -> Tuple[SegmentSet, TriplePoints]:
    """Cut the boundary network at its junctions into one curve per wall.

    Each returned curve is the wall between exactly two grains, running from
    one junction to the next. Island loops -- a grain fully enclosed by a
    single neighbour, so its boundary carries no junction -- come back
    **closed**, which is why ``SegmentSet.closed`` is per curve.

    Parameters
    ----------
    grains : GrainMap
    min_points : int, optional
        Drop segments shorter than this many points. Default 2 (keep
        everything traceable). Note segments are legitimately short -- a wall
        may be a handful of scan steps -- so the ``min_arc`` filtering used for
        whole grains is **not** applied here; it would discard real walls.
    fill : bool, optional
        Absorb unindexed pixels into the nearest grain first. **Default True,
        and you almost certainly want it** -- see :func:`fill_background` for
        the measurements. ``False`` traces the raw label map and is for
        diagnosing indexing quality, not for analysis.
    max_fill_component : int, optional
        Passed to :func:`fill_background`; limits filling to background
        components of at most this size so genuine voids are not paved over.
    grain_grain_only : bool, optional
        Return only walls between two identified grains. Default True. A wall
        against unindexed space or the map frame is the edge of the *data*, not
        a grain boundary, and including it puts an artifact in the ensemble.
        Set False to get those too (they carry ``BACKGROUND`` in ``pair``).

    Returns
    -------
    segments : SegmentSet
    junctions : TriplePoints
        Returned alongside so ``SegmentSet.endpoints`` can be resolved. Note
        junctions are computed on the same (possibly filled) label map, so they
        line up with the segments.

    Notes
    -----
    Coordinates are **pixel** units matching ``grain_boundaries``; multiply by
    ``(dx, dy)`` from ``OrientationMap.step`` for microns.

    See the module docstring for why these do not compose with the closed
    curves from ``grain_boundaries``.
    """
    L = _padded_labels(grains, fill=fill, max_fill_component=max_fill_component)
    vedge, hedge = _network_edges(L)
    deg = _vertex_degree(vedge, hedge)
    n_i, n_j = vedge.shape

    junctions = triple_points(grains, fill=fill,
                              max_fill_component=max_fill_component)
    is_junction = np.zeros(deg.shape, dtype=bool)
    if len(junctions.coords):
        jj = (junctions.coords[:, 0] + 0.5).astype(int)
        ii = (junctions.coords[:, 1] + 0.5).astype(int)
        is_junction[ii, jj] = True
        junction_index = {(int(i), int(j)): k for k, (i, j) in enumerate(zip(ii, jj))}
    else:
        junction_index = {}

    # Incident edges of a vertex, as (kind, i, j, next_i, next_j).
    def _incident(i: int, j: int):
        out = []
        if i < n_i and vedge[i, j]:
            out.append(("v", i, j, i + 1, j))
        if i > 0 and vedge[i - 1, j]:
            out.append(("v", i - 1, j, i - 1, j))
        if j < n_j and hedge[i, j]:
            out.append(("h", i, j, i, j + 1))
        if j > 0 and hedge[i, j - 1]:
            out.append(("h", i, j - 1, i, j - 1))
        return out

    v_used = np.zeros_like(vedge)
    h_used = np.zeros_like(hedge)

    def _mark(kind, i, j):
        if kind == "v":
            v_used[i, j] = True
        else:
            h_used[i, j] = True

    def _is_used(kind, i, j):
        return v_used[i, j] if kind == "v" else h_used[i, j]

    def _other_end(kind, i, j, frm):
        """The vertex at the far end of edge (kind, i, j) from vertex `frm`."""
        if kind == "v":
            ends = ((i, j), (i + 1, j))
        else:
            ends = ((i, j), (i, j + 1))
        return ends[1] if ends[0] == frm else ends[0]

    def _pair_of(kind, i, j) -> Tuple[int, int]:
        """The two grain labels an edge separates."""
        if kind == "v":                       # left | right of a vertical edge
            u, w = L[i + 1, j], L[i + 1, j + 1]
        else:                                 # above | below a horizontal edge
            u, w = L[i, j + 1], L[i + 1, j + 1]
        return (int(min(u, w)), int(max(u, w)))

    def _vertex_xy(i: int, j: int) -> Tuple[float, float]:
        return (float(j) - 0.5, float(i) - 0.5)

    curves: List[np.ndarray] = []
    closed_flags: List[bool] = []
    pairs: List[Tuple[int, int]] = []
    endpoints: List[Tuple[int, int]] = []

    # ---- open segments: walk junction -> junction ------------------------
    for (ji, jjx), start_k in junction_index.items():
        for kind, ei, ej, _, _ in _incident(ji, jjx):
            if _is_used(kind, ei, ej):
                continue
            pair = _pair_of(kind, ei, ej)
            path = [(ji, jjx)]
            cur = (ji, jjx)
            ck, ci, cj = kind, ei, ej
            while True:
                _mark(ck, ci, cj)
                nxt = _other_end(ck, ci, cj, cur)
                path.append(nxt)
                if is_junction[nxt]:
                    break
                # Degree-2 interior vertex: continue along the one unused edge.
                nxt_edges = [e for e in _incident(*nxt) if not _is_used(e[0], e[1], e[2])]
                if not nxt_edges:
                    break                      # dead end (should not occur)
                ck, ci, cj = nxt_edges[0][0], nxt_edges[0][1], nxt_edges[0][2]
                cur = nxt
            if len(path) < min_points:
                continue
            curves.append(np.array([_vertex_xy(i, j) for i, j in path]))
            closed_flags.append(False)
            pairs.append(pair)
            end_k = junction_index.get(path[-1], -1)
            endpoints.append((start_k, end_k))

    # ---- closed segments: whatever is left forms island loops ------------
    # A grain enclosed by a single neighbour has no junction on its boundary,
    # so the walk above never reaches those edges.
    for kind, used, arr in (("v", v_used, vedge), ("h", h_used, hedge)):
        rem_i, rem_j = np.nonzero(arr & ~used)
        for si, sj in zip(rem_i, rem_j):
            if _is_used(kind, si, sj):
                continue
            pair = _pair_of(kind, si, sj)
            start = (int(si), int(sj)) if kind == "v" else (int(si), int(sj))
            cur = start
            ck, ci, cj = kind, int(si), int(sj)
            path = [cur]
            while True:
                _mark(ck, ci, cj)
                nxt = _other_end(ck, ci, cj, cur)
                path.append(nxt)
                if nxt == start:
                    break
                nxt_edges = [e for e in _incident(*nxt) if not _is_used(e[0], e[1], e[2])]
                if not nxt_edges:
                    break
                ck, ci, cj = nxt_edges[0][0], nxt_edges[0][1], nxt_edges[0][2]
                cur = nxt
            if len(path) < max(min_points, 4):
                continue
            curves.append(np.array([_vertex_xy(i, j) for i, j in path]))
            closed_flags.append(True)
            pairs.append(pair)
            endpoints.append((-1, -1))

    if grain_grain_only:
        keep = [k for k, pr in enumerate(pairs) if BACKGROUND not in pr]
        curves = [curves[k] for k in keep]
        closed_flags = [closed_flags[k] for k in keep]
        pairs = [pairs[k] for k in keep]
        endpoints = [endpoints[k] for k in keep]

    return (
        SegmentSet(
            curves=curves,
            closed=np.array(closed_flags, dtype=bool),
            pair=pairs,
            endpoints=np.array(endpoints, dtype=int).reshape(-1, 2),
        ),
        junctions,
    )
