"""
Two-parameter bifiltration: Betti count surface over (sublevel, Rips-radius).

Implements a two-parameter grain-topology sweep developed by Zach Grey and
Jeanie Schreiber (unpublished).

The method combines SST shape-distance sublevels with Vietoris-Rips
persistence to produce a 2-D surface β₁(sublevel, ε) — the number of
live H₁ (1-cycle) classes as a function of both the shape-distance
threshold used to select grains and the Rips filtration radius.

Algorithm
---------
Given:
  - centroids : (N, 2) grain centroid coordinates
  - dProd     : (N,)  product-manifold shape distances (from Gr + SPD PGA)
  - lvls      : (L,)  sublevel thresholds  (default: L equally-spaced
                      values from percentile_lo to percentile_hi of dProd)
  - eps       : (H,)  Rips radii grid

For each sublevel i:
  1. Select centroids where dProd <= lvls[i].
  2. Compute Vietoris-Rips persistence on those centroids (gudhi, dim=1).
  3. Extract H₁ intervals (birth, death), KEEPING right-infinite bars.
  4. Vectorise the counting: alive[j] = #{(b,d) : b <= eps[j] <= d}.

Stack counts into (H, L) matrix → betti_surface.

Right-infinite bars are truncation artifacts, not features
-----------------------------------------------------------
The Rips complex is truncated at ``max_edge_length = eps[-1]`` so that large
point sets stay tractable.  A 1-cycle that has not closed by that radius is
therefore reported with ``death = inf``.  That bar is *genuinely alive* on
``[birth, eps[-1]]`` — the entire queried window — so it must be counted.

There is no such thing as an essential H₁ class here to discard: in an
UNtruncated Rips filtration on a finite point cloud the complex eventually
becomes a full simplex and every 1-cycle dies.  Right-infinite H₁ bars arise
*only* from the truncation.  Dropping them therefore deletes real cycles and
undercounts β₁ across the upper part of every ε grid — it never removes noise.
``drop_infinite=True`` reproduces that undercount and exists only so the cost
of the choice can be shown.

A bar is counted alive iff ``eps >= birth and eps <= death``, with an
unclosed cycle carried as ``[birth, inf]`` — see :func:`_count_alive`.

Parameterisation
----------------
- The sublevel grid is percentile-controlled; there is no fixed offset.
- The Betti cap is a parameter, so saturation is visible rather than silent.
- Counting is numpy broadcasting, O(H × K) per level.
- Matrix orientation matches ``matplotlib.contourf(lvls, eps, Z)`` directly.

Evie reuse
----------
- Calls ``gudhi.RipsComplex`` (same backend as ``evie.tda.persistence``)
  with ``max_edge_length`` truncation.
- ``dProd`` is accepted directly from ``SSTResult.dProd`` — pass
  ``sst.dProd`` as the ``dProd`` argument; no recomputation needed.

Author: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

# np.trapz was renamed np.trapezoid in NumPy 2.0 and the old name deprecated.
# The declared floor is numpy 1.x (see pyproject), so bind whichever this
# install has.
_trapezoid = getattr(np, "trapezoid", None) or np.trapz


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BifiltrationResult:
    """Output of :func:`betti_count_surface`.

    Attributes
    ----------
    betti_surface : ndarray, shape (n_eps, n_lvls)
        β₁ count at each (ε, sublevel) grid point.  Axis 0 is the Rips
        radius; axis 1 is the sublevel threshold.  Matches matplotlib
        ``contourf(lvls, eps, betti_surface)`` directly.
    lvls : ndarray, shape (n_lvls,)
        Sublevel thresholds used (product-manifold shape distances).
    eps : ndarray, shape (n_eps,)
        Rips filtration radii used.
    n_grains : ndarray, shape (n_lvls,)
        Number of grain centroids included at each sublevel.
    intervals : list of ndarray, length n_lvls
        Per-sublevel H₁ persistence intervals, shape (K_i, 2).  A death of
        ``inf`` means the cycle had not closed by ``max_filtration`` and is
        alive throughout the computed window (right-infinite bars are
        excluded only when ``drop_infinite=True``, which undercounts).
        Kept for reuse — change ``eps`` or ``betti_cap`` without rerunning
        persistence via :func:`betti_surface_from_intervals`.
    max_filtration : float
        Rips radius the intervals were actually computed at.  This is the
        **validity domain**: the intervals carry no information beyond it,
        so :func:`betti_surface_from_intervals` refuses an ``eps`` grid that
        extends past it.  Stored explicitly rather than re-derived from
        ``eps[-1]``, because that function replaces ``eps`` and a second
        chained call would otherwise compare against the wrong ceiling.
    """
    betti_surface: np.ndarray
    lvls: np.ndarray
    eps: np.ndarray
    n_grains: np.ndarray
    intervals: List[np.ndarray]
    max_filtration: float


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _require_gudhi():
    try:
        import gudhi
        return gudhi
    except ImportError:
        raise ImportError(
            "gudhi is required for bifiltration.\n"
            "Install with: pip install -e \"python/[tda]\""
        )


def _h1_intervals(
    centroids: np.ndarray,
    max_filtration: float,
    drop_infinite: bool = False,
) -> np.ndarray:
    """Rips persistence on a centroid set → H₁ intervals.

    Args:
        centroids:       (K, 2) point cloud.
        max_filtration:  Maximum Rips radius (sets the truncation).
        drop_infinite:   Drop right-infinite bars (death == inf).  These are
                         truncation artifacts representing cycles still alive
                         at ``max_filtration``, so dropping them undercounts.
                         Default False; see the module docstring.

    Returns:
        (M, 2) array of (birth, death) pairs.  Empty array if K < 3
        (no 1-cycle can form with fewer than 3 points).
    """
    if len(centroids) < 3:
        return np.empty((0, 2))

    gd = _require_gudhi()

    # gudhi RipsComplex truncates at max_edge_length.  Setting it to
    # max_filtration avoids building a dense complex for large point sets.
    rc = gd.RipsComplex(points=centroids, max_edge_length=max_filtration)
    st = rc.create_simplex_tree(max_dimension=2)
    st.compute_persistence()

    h1 = np.array(
        [[b, d] for (dim, (b, d)) in st.persistence() if dim == 1],
        dtype=float,
    )
    if h1.size == 0:
        return np.empty((0, 2))

    if drop_infinite:
        h1 = h1[np.isfinite(h1[:, 1])]

    return h1


def _count_alive(intervals: np.ndarray, eps: np.ndarray) -> np.ndarray:
    """Count intervals alive at each ε value.

    Vectorised: no Python loops over intervals or ε values.

    Args:
        intervals: (K, 2) array of (birth, death) pairs.
        eps:       (H,) array of query radii.

    Returns:
        (H,) integer array — number of intervals alive at each ε.
    """
    if intervals.shape[0] == 0:
        return np.zeros(len(eps), dtype=int)

    # Broadcasting: (K, 1) vs (H,) → (K, H) boolean, sum over K
    born  = intervals[:, 0:1] <= eps[np.newaxis, :]   # (K, H)
    alive = born & (eps[np.newaxis, :] <= intervals[:, 1:2])
    return alive.sum(axis=0).astype(int)               # (H,)


def _default_lvls(dProd: np.ndarray, n_lvls: int, lo: float, hi: float) -> np.ndarray:
    """Build a sublevel grid from percentiles of dProd."""
    return np.linspace(
        np.percentile(dProd, lo * 100),
        np.percentile(dProd, hi * 100),
        n_lvls,
    )


def _default_eps(centroids: np.ndarray, n_eps: int, max_filtration: Optional[float]) -> np.ndarray:
    """Build a Rips radius grid.

    If max_filtration is None, estimate it as the 95th percentile of all
    pairwise distances — a reasonable upper bound that avoids an expensive
    full pairwise matrix for large point sets by sampling.
    """
    if max_filtration is not None:
        return np.linspace(0.0, max_filtration, n_eps)

    # Estimate from a subsample (≤ 500 points) to keep cost O(1)
    rng = np.random.default_rng(0)
    pts = centroids
    if len(pts) > 500:
        idx = rng.choice(len(pts), 500, replace=False)
        pts = pts[idx]
    from scipy.spatial.distance import pdist
    max_dist = float(np.percentile(pdist(pts), 95))
    return np.linspace(0.0, max_dist, n_eps)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def betti_count_surface(
    centroids: np.ndarray,
    dProd: np.ndarray,
    *,
    lvls: Optional[np.ndarray] = None,
    eps: Optional[np.ndarray] = None,
    n_lvls: int = 12,
    n_eps: int = 50,
    percentile_lo: float = 0.05,
    percentile_hi: float = 0.50,
    max_filtration: Optional[float] = None,
    drop_infinite: bool = False,
    betti_cap: Optional[int] = None,
) -> BifiltrationResult:
    """Compute the Betti₁ count surface over a (sublevel, ε) parameter grid.

    Parameters
    ----------
    centroids : ndarray, shape (N, 2)
        Grain centroid coordinates.
    dProd : ndarray, shape (N,)
        Product-manifold shape distances (normalised combination of
        Grassmannian and SPD distances from SST analysis).  Must align
        with ``centroids`` row-for-row.
    lvls : ndarray, shape (n_lvls,), optional
        Explicit sublevel threshold values.  If None, generated from
        the ``percentile_lo`` / ``percentile_hi`` / ``n_lvls`` parameters.
    eps : ndarray, shape (n_eps,), optional
        Explicit Rips filtration radii.  If None, estimated from the
        centroid pairwise distances and ``max_filtration`` / ``n_eps``.
    n_lvls : int
        Number of sublevel thresholds when ``lvls`` is None. Default 12.
    n_eps : int
        Number of ε grid points when ``eps`` is None. Default 50.
    percentile_lo : float
        Lower percentile of dProd for the sublevel grid. Default 0.05
        (avoids degenerate 1- or 2-point subsets at the very bottom).
    percentile_hi : float
        Upper percentile of dProd for the sublevel grid. Default 0.50
        (sweep up to the median — covers the bulk without the outlier tail).
    max_filtration : float, optional
        Upper Rips radius.  If None, estimated as the 95th-percentile
        pairwise distance among a subsample of centroids.
    drop_infinite : bool
        Drop right-infinite H₁ bars before counting. Default **False**.
        A right-infinite bar means the cycle had not closed by the Rips
        truncation radius (``eps[-1]``), so it is alive across the whole
        queried window and counting it is correct.  Such bars are artifacts
        of the truncation, not essential classes — an untruncated Rips
        filtration on a finite cloud has none.  Setting this True therefore
        **undercounts β₁** at large ε; it is retained only to reproduce
        output from before this was fixed.
    betti_cap : int, optional
        Clip counts at this value. Default None (no clipping).
        The original code silently capped at 100; expose explicitly.

    Returns
    -------
    BifiltrationResult
        See :class:`BifiltrationResult`.

    Examples
    --------
    >>> result = betti_count_surface(centroids, dProd)
    >>> plot_betti_surface(result)

    Using distances from an existing SSTResult::

    >>> # sst is an SSTResult from sst_tPCA or a prior shapemmd run
    >>> result = betti_count_surface(centroids, sst.dProd)
    """
    centroids = np.asarray(centroids, dtype=float)
    dProd = np.asarray(dProd, dtype=float)

    if centroids.ndim != 2 or centroids.shape[1] != 2:
        raise ValueError(f"centroids must be (N, 2), got shape {centroids.shape}")
    if dProd.ndim != 1 or len(dProd) != len(centroids):
        raise ValueError(
            f"dProd must be 1-D with length {len(centroids)}, got shape {dProd.shape}"
        )

    # Build grids
    if lvls is None:
        lvls = _default_lvls(dProd, n_lvls, percentile_lo, percentile_hi)
    else:
        lvls = np.asarray(lvls, dtype=float)

    if eps is None:
        eps = _default_eps(centroids, n_eps, max_filtration)
    else:
        eps = np.asarray(eps, dtype=float)

    # np.max, not eps[-1]: an explicitly-supplied eps grid need not be sorted,
    # and truncating below the largest queried radius would leave bars marked
    # inf that are then counted alive past the radius we actually computed.
    _max_filt = float(np.max(eps)) if eps.size else 0.0

    # Per-sublevel: select centroids, compute persistence, count
    n_l = len(lvls)
    n_h = len(eps)
    surface = np.zeros((n_h, n_l), dtype=int)
    n_grains = np.zeros(n_l, dtype=int)
    all_intervals: List[np.ndarray] = []

    for i, lvl in enumerate(lvls):
        mask = dProd <= lvl
        pts = centroids[mask]
        n_grains[i] = int(mask.sum())

        ivs = _h1_intervals(pts, _max_filt, drop_infinite=drop_infinite)
        all_intervals.append(ivs)
        surface[:, i] = _count_alive(ivs, eps)

    if betti_cap is not None:
        np.clip(surface, 0, betti_cap, out=surface)

    return BifiltrationResult(
        betti_surface=surface,
        lvls=lvls,
        eps=eps,
        n_grains=n_grains,
        intervals=all_intervals,
        max_filtration=_max_filt,
    )


def betti_surface_from_intervals(
    result: BifiltrationResult,
    *,
    eps: Optional[np.ndarray] = None,
    betti_cap: Optional[int] = None,
) -> BifiltrationResult:
    """Recompute the Betti surface from saved intervals with a new ε grid.

    Avoids re-running Rips persistence when exploring different axis
    resolutions or cap values.

    Args:
        result:    Existing :class:`BifiltrationResult` with `.intervals`.
        eps:       New ε grid.  Must not extend past ``result.max_filtration``
                   — the intervals carry no information beyond the radius they
                   were computed at, and a cycle that would have died past it
                   is recorded as ``inf``, so it would be counted alive
                   forever.  Defaults to ``result.eps``.
        betti_cap: New cap.  Defaults to None (no clipping).

    Returns:
        New :class:`BifiltrationResult` with updated ``betti_surface`` and
        ``eps`` but same ``lvls``, ``n_grains``, ``intervals``, and
        ``max_filtration``.

    Raises:
        ValueError: if ``eps`` extends past ``result.max_filtration``.  Rerun
            :func:`betti_count_surface` with a larger ``max_filtration``
            instead — extrapolating here would silently invent topology.
    """
    if eps is None:
        eps = result.eps
    eps = np.asarray(eps, dtype=float)

    if eps.size and float(eps.max()) > result.max_filtration:
        raise ValueError(
            f"eps extends to {float(eps.max()):g}, past the radius the "
            f"intervals were computed at (max_filtration="
            f"{result.max_filtration:g}). Beyond that radius a cycle that "
            "would have died is recorded as inf and would be counted alive "
            "forever. Rerun betti_count_surface with a larger max_filtration."
        )

    n_h = len(eps)
    n_l = len(result.lvls)
    surface = np.zeros((n_h, n_l), dtype=int)
    for i, ivs in enumerate(result.intervals):
        surface[:, i] = _count_alive(ivs, eps)
    if betti_cap is not None:
        np.clip(surface, 0, betti_cap, out=surface)
    return BifiltrationResult(
        betti_surface=surface,
        lvls=result.lvls,
        eps=eps,
        n_grains=result.n_grains,
        intervals=result.intervals,
        max_filtration=result.max_filtration,
    )


def persistent_intervals(
    intervals: np.ndarray,
    *,
    k: float = 3.0,
    scale: float = 1.4826,
) -> np.ndarray:
    """Keep the bars that are long-lived relative to their own set.

    A finite bar survives when its lifetime ``d - b`` is at least
    ``median + k * scale * MAD`` of the set's finite lifetimes, where MAD is
    the **median** absolute deviation.  With the default ``scale = 1.4826``,
    ``scale * MAD`` estimates the standard deviation for normally distributed
    lifetimes, so the default is a robust 3-sigma rule: one long bar cannot
    inflate the threshold the way it would inflate a mean.

    Right-infinite bars are always kept.  They are cycles still open at the
    Rips truncation (see the module docstring), so they are the longest-lived
    bars in the window, not candidates for removal; they also take no part in
    the median and MAD.

    Parameters
    ----------
    intervals : ndarray, shape (K, 2)
        ``(birth, death)`` pairs, ``death = inf`` for an unclosed cycle.
    k : float
        How many robust standard deviations above the median.  Default 3.
    scale : float
        Consistency constant applied to the MAD.  Default 1.4826; pass 1.0 to
        threshold on the raw MAD.

    Returns
    -------
    ndarray, shape (K', 2)
        The surviving bars, in their original order.

    Notes
    -----
    When at least half the finite lifetimes are equal the MAD is zero, the
    threshold falls to the median, and every bar at least that long survives --
    the rule cannot separate bars it cannot rank.
    """
    if k < 0 or scale < 0:
        raise ValueError(f"k and scale must be >= 0, got k={k}, scale={scale}")
    ivs = np.asarray(intervals, dtype=float).reshape(-1, 2)
    if ivs.shape[0] == 0:
        return ivs
    life = ivs[:, 1] - ivs[:, 0]
    finite = np.isfinite(life)
    if not finite.any():
        return ivs
    med = np.median(life[finite])
    mad = np.median(np.abs(life[finite] - med))
    keep = ~finite | (life >= med + k * scale * mad)
    return ivs[keep]


def filter_persistent(
    result: BifiltrationResult,
    *,
    k: float = 3.0,
    scale: float = 1.4826,
) -> BifiltrationResult:
    """Apply :func:`persistent_intervals` to every sublevel of a result.

    The threshold is computed **per sublevel**, from that sublevel's own bars,
    and the surface is recounted on the same ``eps`` grid.  Any ``betti_cap``
    of the input is not carried over: the returned surface is uncapped.

    Returns
    -------
    BifiltrationResult
        Same ``lvls``, ``eps``, ``n_grains`` and ``max_filtration``; filtered
        ``intervals`` and the ``betti_surface`` counted from them.
    """
    kept = [persistent_intervals(ivs, k=k, scale=scale) for ivs in result.intervals]
    surface = np.zeros((len(result.eps), len(result.lvls)), dtype=int)
    for i, ivs in enumerate(kept):
        surface[:, i] = _count_alive(ivs, np.asarray(result.eps, dtype=float))
    return BifiltrationResult(
        betti_surface=surface,
        lvls=result.lvls,
        eps=result.eps,
        n_grains=result.n_grains,
        intervals=kept,
        max_filtration=result.max_filtration,
    )


@dataclass(frozen=True)
class BettiScore:
    """Output of :func:`betti_integral_score`.

    Attributes
    ----------
    score : float
        The double integral of the β₁ surface, ``∬ β₁(ε, L) dε dL``.
    peak_eps, peak_lvl : float
        Where the surface attains its maximum.  Reported because the score
        alone cannot say *why* a sample ranked where it did.
    converged : bool
        ``False`` when β₁ is still at its maximum on the **last** ε column,
        i.e. the surface has not turned over inside the computed window.  The
        score is then a **lower bound** and comparisons against it are unsafe.

        Note this is a test on the *tail*, not on ``argmax``.  A truncated
        surface typically plateaus -- β₁ rises and stays there -- and
        ``argmax`` reports the **first** index of a plateau, so an argmax-based
        test would call exactly the truncated case converged.  An all-zero
        surface counts as converged: there is no topology whose window could
        be too small.  Heuristic on a discrete grid, not a proof.
    n_infinite : int
        Right-infinite H₁ bars summed over sublevels.  A second, independent
        truncation signal: these cycles had not closed by ``max_filtration``.
    area : float or None
        The area ``score_per_area`` divides by, as passed in.
    score_per_area : float or None
        ``score / area`` when an area was given: topological content per unit
        of (say) analysed grain area, so samples whose fields of view differ in
        size can be compared.  ``None`` otherwise.
    """
    score: float
    peak_eps: float
    peak_lvl: float
    converged: bool
    n_infinite: int
    area: Optional[float] = None
    score_per_area: Optional[float] = None


def betti_integral_score(
    result: BifiltrationResult,
    *,
    min_persistence: float = 0.0,
    area: Optional[float] = None,
) -> BettiScore:
    """Reduce a β₁ count surface to one scalar: ``∬ β₁(ε, L) dε dL``.

    Ranks samples by how much topology they carry and how persistently they
    carry it -- a sample with many long-lived 1-cycles integrates high.

    Parameters
    ----------
    result : BifiltrationResult
        From :func:`betti_count_surface`.
    min_persistence : float, optional
        Drop H₁ bars shorter than this before counting.  Default 0.0 (keep
        everything).  Set it to the grid resolution to reject bars that are
        indistinguishable from sampling noise -- this is the defensible half
        of the ``notInterval_limit`` idea in the original MATLAB
        ``FixedLevelPersistence.m``.  **Right-infinite bars always survive**
        (``inf - b = inf``), which is correct: they are the longest-lived
        cycles in the window, not the shortest.  For a threshold relative to
        each sublevel's own bars, filter first with :func:`filter_persistent`.
    area : float, optional
        Also report ``score / area`` as ``BettiScore.score_per_area`` -- e.g.
        the total area of the grains the surface was built from, in the same
        length units as ``eps`` squared.  Must be positive.

    Returns
    -------
    BettiScore

    Notes
    -----
    **Comparable across samples only on a SHARED grid** -- the same ``eps``
    *and* the same ``lvls``.  Both default to per-sample quantities in
    :func:`betti_count_surface` (``eps`` from the sample's own centroid
    spread, ``lvls`` from percentiles of its own ``dProd``), so two samples
    scored with defaults are integrals over *different domains* and ranking
    them against each other is meaningless.  Pass explicit ``eps=`` and
    ``lvls=`` when scoring a collection; ``scripts/rank_ebsd_betti.py`` does.

    The integral is taken over the **uncapped** counts recomputed from
    ``result.intervals``, so a ``betti_cap`` used for display does not silently
    truncate the score.  With ``min_persistence=0`` and no cap this reproduces
    ``result.betti_surface`` exactly.

    ``eps`` and ``lvls`` are sorted before integrating -- an explicitly
    supplied grid need not be monotone, and the trapezoid rule on an unsorted
    abscissa returns nonsense (it can even come out negative).

    This is deliberately **not** normalized by total bar multiplicity.  The
    MATLAB original divided by it, which turns the score into a fraction and
    flattens exactly the difference in absolute topological content that a
    ranking needs.
    """
    if min_persistence < 0:
        raise ValueError(f"min_persistence must be >= 0, got {min_persistence}")
    if area is not None and not (np.isfinite(area) and area > 0):
        raise ValueError(f"area must be a positive finite number, got {area}")

    eps = np.asarray(result.eps, dtype=float)
    lvls = np.asarray(result.lvls, dtype=float)
    if eps.size < 2 or lvls.size < 2:
        raise ValueError(
            f"a double integral needs at least 2 points on each axis; got "
            f"{eps.size} eps and {lvls.size} lvls. Re-run betti_count_surface "
            "with larger n_eps / n_lvls."
        )

    surface = np.zeros((eps.size, lvls.size), dtype=float)
    n_infinite = 0
    for i, ivs in enumerate(result.intervals):
        if ivs.shape[0]:
            if min_persistence > 0:
                # inf - b = inf, so right-infinite bars pass this filter.
                ivs = ivs[(ivs[:, 1] - ivs[:, 0]) >= min_persistence]
            n_infinite += int(np.count_nonzero(~np.isfinite(ivs[:, 1])))
        surface[:, i] = _count_alive(ivs, eps)

    # Sort both axes; see Notes.
    e_ord, l_ord = np.argsort(eps), np.argsort(lvls)
    eps, lvls = eps[e_ord], lvls[l_ord]
    surface = surface[e_ord][:, l_ord]

    inner = _trapezoid(surface, eps, axis=0)        # (n_lvls,) -- integrate ε
    score = float(_trapezoid(inner, lvls))          # then integrate sublevel

    peak_e, peak_l = np.unravel_index(int(np.argmax(surface)), surface.shape)

    # Tail test, not an argmax test -- see BettiScore.converged.
    peak = float(surface.max())
    tail = float(surface[-1, :].max())
    converged = bool(peak == 0.0 or tail < peak)

    return BettiScore(
        score=score,
        peak_eps=float(eps[peak_e]),
        peak_lvl=float(lvls[peak_l]),
        converged=converged,
        n_infinite=n_infinite,
        area=None if area is None else float(area),
        score_per_area=None if area is None else score / float(area),
    )


def plot_betti_surface(
    result: BifiltrationResult,
    ax=None,
    *,
    cmap: str = "viridis",
    n_levels: int = 12,
    title: str = "β₁ count surface",
    xlabel: str = "Sublevel threshold (shape distance)",
    ylabel: str = "Rips radius ε",
    show_grain_count: bool = True,
) -> object:
    """Plot the Betti₁ count surface as a filled contour plot.

    Args:
        result:           :class:`BifiltrationResult` from :func:`betti_count_surface`.
        ax:               Matplotlib axes. Created if None.
        cmap:             Colormap name. Default ``"viridis"``.
        n_levels:         Number of contour levels.
        title:            Axes title.
        xlabel, ylabel:   Axis labels.
        show_grain_count: Annotate top x-axis with grain count per sublevel.

    Returns:
        The axes object.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))

    cf = ax.contourf(
        result.lvls,
        result.eps,
        result.betti_surface.astype(float),
        levels=n_levels,
        cmap=cmap,
    )
    plt.colorbar(cf, ax=ax, label="β₁ count")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    if show_grain_count:
        ax2 = ax.twiny()
        ax2.set_xlim(ax.get_xlim())
        ax2.set_xticks(result.lvls)
        ax2.set_xticklabels(result.n_grains, fontsize=7, rotation=45)
        ax2.set_xlabel("# grains at sublevel", fontsize=8)

    return ax
