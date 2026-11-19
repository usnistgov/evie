"""
Shape MMD - Product-manifold MMD test for shape ensembles.

Provides the full pipeline from curves to MMD hypothesis testing.

Author: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
Python port: Claude Code
"""

import numpy as np
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, Literal, Union, Sequence
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evie.planar_curves import srqd, SRQDResult, arc_length_reparam
from evie.planar_curves.sst_result import SSTResult
from evie.grassmannian import Gr_intrinsicmean, Gr_PGA
from evie.spd import SPD_intrinsicmean, SPD_PGA
from .mmd import pmmd, gmmd, MMDParams


def sst_tPCA(
    r: int,
    n_re: int,
    X1: Sequence[np.ndarray],
    X2: Sequence[np.ndarray],
    params: MMDParams,
    stype: Literal['periodic', 'natural', 'clamped'] = 'periodic',
    progress_callback=None,
    step=None,
    ref_shape: Union[np.ndarray, Callable[[int], np.ndarray], None] = None,
    cut: bool = False,
    traversal: Literal['either', 'given'] = 'either',
) -> Tuple[SSTResult, SSTResult, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Tangent-space PCA for two shape ensembles on the product manifold.

    Parameters
    ----------
    r : int
        Target dimensionality for Grassmannian PGA.
    n_re : int
        Number of landmarks for reparameterization.
    X1 : sequence of ndarray
        First ensemble of curves.
    X2 : sequence of ndarray
        Second ensemble of curves.
    params : MMDParams
        MMD parameters.
    stype : {'periodic', 'natural', 'clamped'}
        Spline type for reparameterization.
    ref_shape : ndarray, shape (n_re+1, d), or callable, optional
        Procrustes reference. It fixes each curve's rotation and, for closed
        curves, its **seam**, so it determines the coordinates of the whole
        ensemble.

        A callable is called with ``n_re`` and must return that landmark
        count's reference; :func:`evie.planar_curves.chiral_reference`
        qualifies. That is how a grid over several landmark counts gets one
        reference per count, which a single array cannot provide.

        Default None reproduces the historical behavior: for ``'periodic'``
        the reference is built from ``X1[0]`` — the first curve of the first
        ensemble — which makes the coordinates depend on ensemble order. A
        caller that draws ensembles at random therefore gets a different chart
        on every call, and the same two ensembles compared twice do not land in
        the same one. Supply a fixed template to make the chart reproducible.

        Choose an **asymmetric** template. Rotational symmetry (a circle being
        the worst case) makes the cyclic-Procrustes optimum degenerate, leaving
        the seam to numerical noise.

        Honored for open curves too, where it replaces ``srqd``'s default
        (likewise the first curve, ``X1[0]``).  Under ``traversal='either'``
        it must also lack mirror symmetry;
        :func:`evie.planar_curves.chiral_reference` has neither symmetry.
    cut : bool, optional
        Enable cut-locus removal in the Grassmannian PGA. Default False.
        Shapes whose *geodesic distance* from the mean reaches the convexity
        radius pi/4 are dropped and the mean and PGA recomputed until none
        remain.

        Removal applies to the **combined** ensemble, so every sample-indexed
        array is pruned in step -- both SRQD results, ``X_all``, ``i_PGA``, and
        the SPD factor, which runs on the survivors so the two manifolds stay on
        one population. **The returned SST1 and SST2 may therefore be smaller
        than the input ensembles**; each carries its own arrays, so the result
        remains internally consistent. Raises if either side falls below 2
        shapes, since a two-sample comparison cannot proceed.

        To *report* exceedance instead of pruning, leave this False and call
        ``Gr_PGA(X0, X_all, r, cut=False)`` directly, reading ``.dist``.

        Do **not** use ``sqrt(sum(gr_coords**2, axis=0))`` *for this
        particular question*. ``gr_coords`` is the log map projected onto the
        ``r`` retained
        directions, so its norm is a radius in the rank-``r`` model -- the right
        quantity for ``dGr`` and the clustering features, and the wrong one for
        a cut-locus test, whose threshold pi/4 is a property of the manifold.
        On Gr(2, 40) at r = 2 it flagged none of the 8 shapes genuinely past
        pi/4. The radial isometry that makes log-map norms exact applies to the
        full tangent ``Delta``, which is what ``.dist`` carries.
    traversal : {'either', 'given'}, optional
        Forwarded to :func:`evie.planar_curves.srqd`. Default ``'either'``
        registers each curve in whichever direction of traversal fits the
        reference better, so the coordinates do not depend on how a curve was
        traced (and a curve and its mirror image coincide). ``'given'``
        reproduces earlier outputs bit for bit.

    Returns
    -------
    SST1, SST2 : SSTResult
        Extended SST results for each ensemble. Smaller than the inputs when
        ``cut=True`` removed shapes.
    X0 : ndarray
        Grassmannian intrinsic mean.
    U_r : ndarray
        Grassmannian PGA basis.
    P0 : ndarray
        SPD intrinsic mean.
    L_r : ndarray
        SPD PGA basis.
    """
    N1 = len(X1)
    N2 = len(X2)

    # Build reference shape for closed curves.
    #
    # The reference sets each curve's rotation AND seam through the cyclic
    # Procrustes in srqd, so it determines the coordinates of every shape in
    # the ensemble.  Defaulting it to X1[0] makes those coordinates depend on
    # which curve happens to be first: callers that draw ensembles at random get
    # a different reference on every call, and the same two ensembles compared
    # twice do not land in the same chart.  Supply ref_shape to fix it.
    # Passing None preserves the historical behavior exactly.
    if callable(ref_shape):
        ref_shape = ref_shape(n_re)
    if ref_shape is not None:
        ref_shape = np.asarray(ref_shape, dtype=float)
    elif stype == 'periodic':
        rnd_crv = X1[0]
        ref_re, _, _, _ = arc_length_reparam(n_re + 1, rnd_crv, stype)
        # Center the reparameterized curve
        C = np.eye(n_re + 1) - np.ones((n_re + 1, n_re + 1)) / (n_re + 1)
        ref_shape = C @ ref_re
    else:
        ref_shape = None

    # Single SRQD call over the combined ensemble — one ProcessPool startup
    # and one progress bar instead of two.  Bit-equivalent to two separate
    # calls because both used the same ``ref_shape`` and SRQD is per-curve
    # independent.  Partitioning is just ``[:N1]`` / ``[N1:]`` along the
    # batch axis.
    combined_curves = list(X1) + list(X2)
    combined = srqd(
        combined_curves, n_re, stype, ref_shape, n_jobs=-1, verbose=False,
        progress_callback=progress_callback, traversal=traversal,
    )

    # Ambient embedding dimension (2 planar, 3 space curves), inferred from
    # the standardized shapes.  Drives the SPD tangent-vector length below.
    d = combined.Xstnd.shape[1]

    def _part(a, sl):
        return None if a is None else a[sl]

    srqd1 = SRQDResult(
        Xre=combined.Xre[:, :, :N1],
        b=combined.b[:N1],
        Xstnd=combined.Xstnd[:, :, :N1],
        P=combined.P[:, :, :N1],
        evals=combined.evals[:N1],
        L=combined.L[:N1],
        R=combined.R[:, :, :N1],
        closed=combined.closed,
        reversed=_part(combined.reversed, slice(None, N1)),
        traversal_margin=_part(combined.traversal_margin, slice(None, N1)),
    )
    srqd2 = SRQDResult(
        Xre=combined.Xre[:, :, N1:],
        b=combined.b[N1:],
        Xstnd=combined.Xstnd[:, :, N1:],
        P=combined.P[:, :, N1:],
        evals=combined.evals[N1:],
        L=combined.L[N1:],
        R=combined.R[:, :, N1:],
        closed=combined.closed,
        reversed=_part(combined.reversed, slice(N1, None)),
        traversal_margin=_part(combined.traversal_margin, slice(N1, None)),
    )

    # Learning indices
    if params.i_PGA is not None:
        i_PGA = params.i_PGA
    else:
        i_PGA = np.ones(N1 + N2, dtype=bool)

    # Combine standardized shapes
    X_all = np.concatenate([srqd1.Xstnd, srqd2.Xstnd], axis=2)

    # Karcher prints stay on (``||V||_F`` history is a non-trivial
    # convergence diagnostic).  PGA prints are silenced because the
    # ``step`` callback labels them via the spinner — having both fire
    # would duplicate the description.
    if step is not None:
        step(f"Computing Karcher mean (Grassmannian) for {N1+N2} samples...")
    X0 = Gr_intrinsicmean(X_all)

    if step is not None:
        step(f"Computing Grassmannian tPCA with all {N1+N2} samples...")
    gr_pga = Gr_PGA(X0, X_all, r, i_PGA, verbose=False, cut=cut)
    U_r = gr_pga.U_r
    T = gr_pga.gr_coords

    kept1 = kept2 = None                # None = nothing removed
    if gr_pga.kept is not None and not gr_pga.kept.all():
        # Cut-locus removal dropped shapes from the COMBINED ensemble, so every
        # sample-indexed array has to follow before the SPD side runs -- an SPD
        # mean over samples the Grassmannian has discarded would put the two
        # factors on different populations, and the ``:N1`` / ``N1:`` partition
        # at the end would silently mis-attribute shapes to the wrong ensemble.
        keep = gr_pga.kept
        k1, k2 = keep[:N1], keep[N1:]

        n1_new, n2_new = int(k1.sum()), int(k2.sum())
        if n1_new < 2 or n2_new < 2:
            raise ValueError(
                f"Cut-locus removal left ensemble sizes ({n1_new}, {n2_new}); "
                "a two-sample comparison needs at least 2 shapes per side. "
                "The ensembles are too dispersed for the convexity radius pi/4 "
                "-- inspect them, or run with cut=False and report the "
                "exceedance instead of pruning."
            )

        srqd1, srqd2 = srqd1.subset(k1), srqd2.subset(k2)
        kept1, kept2 = k1, k2
        N1, N2 = n1_new, n2_new
        X_all = X_all[:, :, keep]
        i_PGA = i_PGA[keep]
        X0 = gr_pga.X0          # mean recomputed over the survivors

    # Combine SPD matrices
    P_all = np.concatenate([srqd1.P, srqd2.P], axis=2)

    if step is not None:
        step(f"Computing Karcher mean (SPD) for {N1+N2} samples...")
    P0 = SPD_intrinsicmean(P_all)

    if step is not None:
        step(f"Computing SPD tPCA with all {N1+N2} samples...")
    # SPD(d) tangent vectors vectorize to d(d+1)/2 components (= 3 for d=2).
    spd_dim = d * (d + 1) // 2
    spd_pga = SPD_PGA(P0, P_all, spd_dim, i_PGA, verbose=False)
    L_r = spd_pga.U_r
    S = spd_pga.spd_coords

    if step is not None:
        step(None)  # hide spinner — substeps complete

    # Compute distances
    dGr = np.sqrt(np.sum(T[:r, :]**2, axis=0))
    dSPD = np.sqrt(np.sum(S**2, axis=0))

    # Normalized product metric
    dGr_max = np.max(dGr) if np.max(dGr) > 0 else 1
    dSPD_max = np.max(dSPD) if np.max(dSPD) > 0 else 1
    dProd = np.sqrt((dGr / dGr_max)**2 + (dSPD / dSPD_max)**2)

    # Partition coordinates
    SST1 = SSTResult(
        Xre=srqd1.Xre,
        b=srqd1.b,
        Xstnd=srqd1.Xstnd,
        P=srqd1.P,
        evals=srqd1.evals,
        gr_coords=T[:r, :N1],
        spd_coords=S[:, :N1],
        dGr=dGr[:N1],
        dSPD=dSPD[:N1],
        dProd=dProd[:N1],
        kept=kept1,
    )

    SST2 = SSTResult(
        Xre=srqd2.Xre,
        b=srqd2.b,
        Xstnd=srqd2.Xstnd,
        P=srqd2.P,
        evals=srqd2.evals,
        gr_coords=T[:r, N1:],
        spd_coords=S[:, N1:],
        dGr=dGr[N1:],
        dSPD=dSPD[N1:],
        dProd=dProd[N1:],
        kept=kept2,
    )

    return SST1, SST2, X0, U_r, P0, L_r


def srqd_phase_total(n1: int, n2: int) -> int:
    """Per-n_re SRQD bar total — one tick per curve across both ensembles
    (the two srqd calls are now combined into one inside ``sst_tPCA``)."""
    return n1 + n2


def mmd_phase_total(n_r: int, params: MMDParams) -> int:
    """Per-n_re pMMD bar total: ``n_r * n_tests * chunks_per_pmmd``.

    Skipped per-r cells (when ``r > d*(n_re - d)``, the Gr(d, n_re) horizontal
    dimension) still advance the bar so the total fills regardless of feasibility.
    """
    from .mmd import pmmd_chunk_count
    n_tests = 1 if params.test in ('gr', 'spd') else 2
    return n_r * n_tests * pmmd_chunk_count(params.shuff)


def shapemmd(
    r_vals: Union[List[int], np.ndarray],
    nre_vals: Union[List[int], np.ndarray],
    X1: Sequence[np.ndarray],
    X2: Sequence[np.ndarray],
    params: MMDParams,
    stype: Literal['periodic', 'natural', 'clamped'] = 'periodic',
    srqd_phase_factory=None,
    mmd_phase_factory=None,
    ref_shape: Union[np.ndarray, Callable[[int], np.ndarray], None] = None,
    cut: bool = False,
    traversal: Literal['either', 'given'] = 'either',
    tthresh: Literal['p_value', 'thresh'] = 'p_value',
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[SSTResult], Optional[SSTResult], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Product-manifold MMD test over a grid of (r, n_re) values.

    Parameters
    ----------
    r_vals : list of int or ndarray
        Candidate reduced dimensions.
    nre_vals : list of int or ndarray
        Candidate landmark counts.
    X1, X2 : sequence of ndarray
        Curve ensembles to compare.
    params : MMDParams
        MMD parameters.
    stype : {'periodic', 'natural', 'clamped'}
        Spline type.
    ref_shape : ndarray, shape (n_re+1, d), or callable, optional
        Fixed Procrustes reference, forwarded to :func:`sst_tPCA`. An array
        fits one landmark count, so when ``nre_vals`` holds several, pass a
        function of ``n_re`` such as ``chiral_reference``. Default None
        derives it from ``X1[0]``, which makes the coordinates depend on
        ensemble order. See :func:`sst_tPCA` for why that matters and how to
        choose a template.

    cut : bool, optional
        Forward cut-locus removal to :func:`sst_tPCA`. Default False. Shapes
        beyond the convexity radius pi/4 are dropped from the **combined**
        ensemble, so the SST results returned may be smaller than the inputs.
        See :func:`sst_tPCA`.
    traversal : {'either', 'given'}, optional
        Forwarded to :func:`sst_tPCA`, and from there to ``srqd``. Default
        ``'either'``; ``'given'`` reproduces earlier outputs bit for bit.
    tthresh : {'p_value', 'thresh'}, optional
        What the third output holds: each cell's permutation p-value (default),
        or its critical value, which is what MATLAB's ``shapemmd.m`` returns
        there.  ``params.permutations = 'matlab'`` replays MATLAB's permutation
        draws (see :func:`evie.mmd.mmd.pmmd`).

    Returns
    -------
    MMD : ndarray
        MMD statistics array (len(r_vals), len(nre_vals), n_tests).
    rslt : ndarray
        Results array (1 = fail to reject, 0 = reject).
    tThresh : ndarray
        Each cell's p-value, or its critical value with ``tthresh='thresh'``.
    SST1, SST2 : SSTResult or None
        Extended SST results at last feasible n_re, or None if no feasible grid point.
    X0 : ndarray or None
        Grassmannian mean, or None if no feasible grid point.
    U_r : ndarray or None
        Grassmannian PGA basis, or None if no feasible grid point.
    wit1 : ndarray or None
        Witness function evaluations for ensemble 1 at the last tested
        grid cell, shape (N1, n_tests); :func:`witness_cell` names that cell.
        None if no cell was tested.
    wit2 : ndarray or None
        Witness function evaluations for ensemble 2, shape (N2, n_tests).

    Notes
    -----
    Returns 9 values.  The MATLAB ``shapemmd`` returns 11 (including ``P0``
    and ``L_r``); these are omitted here because they are only used
    internally by ``sst_tPCA`` and are not needed downstream.
    """
    from contextlib import contextmanager
    from .mmd import pmmd_chunk_count

    # Default phase factories yield no-op callbacks so callers without
    # any UI plumbing still produce numerical results.
    @contextmanager
    def _noop_srqd_phase(n_re, n1, n2):
        yield (None, None)

    @contextmanager
    def _noop_mmd_phase(n_re, n_r):
        yield None

    if srqd_phase_factory is None:
        srqd_phase_factory = _noop_srqd_phase
    if mmd_phase_factory is None:
        mmd_phase_factory = _noop_mmd_phase
    if tthresh not in ('p_value', 'thresh'):
        raise ValueError(f"tthresh must be 'p_value' or 'thresh', got {tthresh!r}")

    N1 = len(X1)
    N2 = len(X2)

    # Ambient embedding dimension (2 planar, 3 space curves).  The Grassmannian
    # PGA component cap is the dimension of the horizontal tangent space of
    # Gr(d, n_re): for X0 with orthonormal d columns, a horizontal vector H is
    # n_re-by-d (d*n_re entries) subject to X0' H = 0 (d^2 constraints), giving
    # dim = d*n_re - d^2 = d*(n_re - d) (= 2*n_re - 4 for planar d=2).
    d = np.asarray(X1[0]).shape[1]
    def _r_cap(n_re):
        return d * (n_re - d)

    # Number of tests
    num_tst = 1 if params.test in ['gr', 'spd'] else 2

    # Preallocate
    n_r = len(r_vals)
    n_nre = len(nre_vals)
    MMD = np.full((n_r, n_nre, num_tst), np.nan)
    rslt = np.full((n_r, n_nre, num_tst), np.nan)
    tThresh = np.full((n_r, n_nre, num_tst), np.nan)

    SST1 = SST2 = X0 = U_r = None
    wit1 = wit2 = None

    chunks_per_pmmd = pmmd_chunk_count(params.shuff)
    mmd_skip_advance = num_tst * chunks_per_pmmd

    N = N1 + N2
    for i_nre, n_re in enumerate(nre_vals):
        r_cap = _r_cap(n_re)
        # One PGA per column, sized for the largest r the column can serve:
        # r may exceed neither d(n_re - d), the Grassmannian's horizontal
        # dimension, nor the N shapes.  Cells above either limit are skipped
        # one by one below, and the rest are tested.  The leading PGA
        # directions do not depend on how many are computed, so a tested cell
        # gets the answer it would get with no larger r in the grid.  (Until
        # 2026-11-18 one r above N skipped the whole column, small r included.)
        r_max = min(r_cap, max(r_vals), N)

        if not any(r <= min(r_cap, N) for r in r_vals):
            print(f"SKIPPING n = {n_re}: no r in the grid is at most "
                  f"min(d*(n-d), N) = {min(r_cap, N)}")
            continue

        # Phase 1: SRQD + Karcher + tPCA — workflow's factory opens a
        # Progress for this n_re; the bar/spinner freeze in the output
        # at the phase-1 position before phase 2 opens its own.
        with srqd_phase_factory(n_re, N1, N2) as (advance_srqd, step):
            SST1, SST2, X0, U_r, P0, L_r = sst_tPCA(
                r_max, n_re, X1, X2, params, stype,
                progress_callback=advance_srqd, step=step,
                ref_shape=ref_shape,
                cut=cut,
                traversal=traversal,
            )

        # Phase 2: pMMD over the r grid for this n_re.
        with mmd_phase_factory(n_re, n_r) as advance_mmd:
            for i_r, r in enumerate(r_vals):
                if r > r_cap or r > N:
                    print("SKIPPING: " + (f"r = {r} > d*(n-d) = {r_cap}" if r > r_cap
                                          else f"r = {r} > N = {N}"))
                    if advance_mmd is not None:
                        advance_mmd(mmd_skip_advance)
                    continue

                print("=" * 60)
                print(f"  (r = {r}, n = {n_re})")
                print("=" * 60)

                results = pmmd(
                    SST1.gr_coords[:r, :], SST1.spd_coords,
                    SST2.gr_coords[:r, :], SST2.spd_coords,
                    alpha=params.alpha,
                    test=params.test,
                    shuff=params.shuff,
                    stnd=params.stnd,
                    sig=params.sig,
                    progress_callback=advance_mmd,
                    permutations=getattr(params, 'permutations', 'evie'),
                )

                wit1 = results['wit1']
                wit2 = results['wit2']

                if params.test == 'gr':
                    MMD[i_r, i_nre, 0] = results['gr'].test_stat
                    rslt[i_r, i_nre, 0] = 1 if results['accept_gr'] else 0
                    tThresh[i_r, i_nre, 0] = getattr(results['gr'], tthresh)
                elif params.test == 'spd':
                    MMD[i_r, i_nre, 0] = results['spd'].test_stat
                    rslt[i_r, i_nre, 0] = 1 if results['accept_spd'] else 0
                    tThresh[i_r, i_nre, 0] = getattr(results['spd'], tthresh)
                else:
                    MMD[i_r, i_nre, 0] = results['gr'].test_stat
                    rslt[i_r, i_nre, 0] = 1 if results['accept_gr'] else 0
                    tThresh[i_r, i_nre, 0] = getattr(results['gr'], tthresh)
                    MMD[i_r, i_nre, 1] = results['spd'].test_stat
                    rslt[i_r, i_nre, 1] = 1 if results['accept_spd'] else 0
                    tThresh[i_r, i_nre, 1] = getattr(results['spd'], tthresh)

    return MMD, rslt, tThresh, SST1, SST2, X0, U_r, wit1, wit2


def tested_cells(r_vals, nre_vals, rslt) -> np.ndarray:
    """(n_r, n_nre) bool: the grid cells ``shapemmd`` tested.

    A cell is tested when its ``rslt`` is not NaN in any test channel;
    ``shapemmd`` leaves skipped cells at their NaN preallocation.
    """
    n_r, n_nre = len(r_vals), len(nre_vals)
    a = np.asarray(rslt, dtype=float)
    if a.ndim == 2:
        a = a[:, :, None]
    if a.shape[:2] != (n_r, n_nre):
        raise ValueError(f"rslt has shape {a.shape}; expected "
                         f"({n_r}, {n_nre}, n_tests) for this grid")
    return ~np.all(np.isnan(a), axis=2)


def witness_cell(r_vals, nre_vals, rslt) -> Optional[Tuple[int, int]]:
    """The ``(r, n_re)`` cell whose witness ``shapemmd`` returns.

    ``shapemmd`` overwrites ``wit1``/``wit2`` at every cell it tests, in its
    own loop order (``n_re`` outer, ``r`` inner).  The witness it returns
    therefore belongs to the last cell, in that order, whose result is not
    NaN.  Returns ``None`` when no cell was tested (and ``wit1`` is None).

    The returned ``SST1``/``SST2`` come from the last ``n_re`` that built an
    SST, which is not always this cell's ``n_re``: a column whose ``r`` values
    all exceed ``d*(n_re - d)`` builds an SST and tests nothing.

    MATLAB twin: ``witness_cell.m``.
    """
    tested = tested_cells(r_vals, nre_vals, rslt)
    for i_nre in range(len(nre_vals) - 1, -1, -1):
        for i_r in range(len(r_vals) - 1, -1, -1):
            if tested[i_r, i_nre]:
                return int(r_vals[i_r]), int(nre_vals[i_nre])
    return None


def r_tested_at(r_vals, nre_vals, rslt, n_re) -> List[int]:
    """The ``r`` values tested at ``n_re``, in ``r_vals`` order.

    Coordinates are kept for one ``n_re`` (an SST is one landmark count), so
    these are the cells at which a witness can be recomputed from a run's
    ``SST1``/``SST2``.  Empty when ``n_re`` is not in the grid or none of its
    cells was tested.
    """
    tested = tested_cells(r_vals, nre_vals, rslt)
    cols = [j for j, n in enumerate(nre_vals) if int(n) == int(n_re)]
    return [int(r) for i, r in enumerate(r_vals)
            if any(tested[i, j] for j in cols)]


# ---------------------------------------------------------------------------
# Gated decision tree over an (r, n_re) grid
# ---------------------------------------------------------------------------

# Attribution codes for GatedGridResult.attribution.  These are CATEGORICAL --
# identities, not magnitudes -- so they must never be rendered on a sequential
# colormap; use the project's categorical palette and a legend.
ATTR_NO_DISCREPANCY = 0
ATTR_EXPLAINED_T = 1
ATTR_EXPLAINED_L = 2
ATTR_EXPLAINED_BOTH = 3
ATTR_FTE = 4

ATTRIBUTION_LABELS = {
    ATTR_NO_DISCREPANCY: 'no_discrepancy',
    ATTR_EXPLAINED_T: 'explained_t',
    ATTR_EXPLAINED_L: 'explained_l',
    ATTR_EXPLAINED_BOTH: 'explained_both',
    ATTR_FTE: 'FTE',
}

# Channel order along the last axis of MMD / rslt / pvals.  Channel 0 is the
# gate, and its fail-to-reject flag IS the aggregate decision H -- which is
# why ``rslt[:, :, CH_GATE]`` drops straight into ``decision_land`` with no
# new landscape machinery.
CH_GATE, CH_T, CH_L = 0, 1, 2
N_CHANNELS = 3


def attribution_code(out: Dict[str, Any]) -> int:
    """Map one ``gmmd`` result dict onto its categorical attribution code.

    ``H_t``/``H_l`` follow the pipeline convention where 1 means fail to
    reject, so a marginal *owns* the discrepancy exactly when its H is 0.
    """
    leaf = out['leaf']
    if leaf == 'no_discrepancy':
        return ATTR_NO_DISCREPANCY
    if leaf == 'FTE':
        return ATTR_FTE

    t_owns = out['H_t'] == 0
    l_owns = out['H_l'] == 0
    if t_owns and l_owns:
        return ATTR_EXPLAINED_BOTH
    return ATTR_EXPLAINED_T if t_owns else ATTR_EXPLAINED_L


@dataclass(frozen=True)
class GatedGridResult:
    """Outcome of :func:`shape_gmmd` over an ``(r, n_re)`` grid.

    Attributes
    ----------
    MMD, rslt, pvals : ndarray, shape (n_r, n_nre, 3)
        Per-channel statistic, fail-to-reject flag, and p-value, ordered
        ``(gate, t-marginal, l-marginal)``.  The marginal columns are NaN
        wherever the gate failed to reject, because the tree did not consult
        them -- that absence is information, not a gap to be filled.
    attribution : ndarray, shape (n_r, n_nre)
        Categorical leaf code; see ``ATTRIBUTION_LABELS``.
    sigma_t, sigma_s : ndarray, shape (n_r, n_nre)
        Per-factor bandwidths actually used.  Recorded because the
        factorization ``K_f = K_h o K_q`` is exact only under per-factor
        bandwidths, so these are part of the result, not a diagnostic.
    passes : ndarray, shape (n_r, n_nre)
        Calibration passes spent by the tree (audit excluded): 1 when the gate
        failed to reject, 3 when it fired.
    audit : list of lists or None
        ``(n_r, n_nre)`` nested lists of per-ensemble HSIC dicts, or None
        entries where the audit did not run.  None entirely when
        ``audit=False``.
    wit1, wit2 : ndarray or None
        Witness evaluations at the last feasible grid point, shape
        ``(N, 3)`` with NaN columns for channels the tree did not consult.
    SST1, SST2, X0, U_r
        As returned by :func:`shapemmd`, at the last feasible grid point.

    Notes
    -----
    ``rslt[:, :, CH_GATE]`` is the aggregate decision ``H`` and is accepted by
    ``evie.mmd.decision_land`` unchanged.
    """
    MMD: np.ndarray
    rslt: np.ndarray
    pvals: np.ndarray
    attribution: np.ndarray
    sigma_t: np.ndarray
    sigma_s: np.ndarray
    passes: np.ndarray
    audit: Optional[List[List[Optional[dict]]]] = None
    wit1: Optional[np.ndarray] = None
    wit2: Optional[np.ndarray] = None
    SST1: Optional[SSTResult] = None
    SST2: Optional[SSTResult] = None
    X0: Optional[np.ndarray] = None
    U_r: Optional[np.ndarray] = None


def gated_phase_total(n_r: int, params: MMDParams, audit: bool = False) -> int:
    """Per-``n_re`` progress total for :func:`shape_gmmd`.

    The tree spends one calibration pass when the gate fails to reject and
    three when it fires, plus two more if the audit runs on an FTE leaf.  The
    bar is therefore sized for the worst case and any unspent passes are
    advanced when the cell finishes, so the total always fills regardless of
    which branch each cell took.
    """
    from .mmd import pmmd_chunk_count
    max_passes = N_CHANNELS + (2 if audit else 0)
    return n_r * max_passes * pmmd_chunk_count(params.shuff)


def shape_gmmd(
    r_vals: Union[List[int], np.ndarray],
    nre_vals: Union[List[int], np.ndarray],
    X1: Sequence[np.ndarray],
    X2: Sequence[np.ndarray],
    params: MMDParams,
    stype: Literal['periodic', 'natural', 'clamped'] = 'periodic',
    seed: int = 42,
    audit: bool = False,
    srqd_phase_factory=None,
    gated_phase_factory=None,
    ref_shape: Union[np.ndarray, Callable[[int], np.ndarray], None] = None,
    cut: bool = False,
    traversal: Literal['either', 'given'] = 'either',
) -> GatedGridResult:
    """Gated decision tree over a grid of ``(r, n_re)`` values.

    The grid sweep is identical to :func:`shapemmd` -- the same ``sst_tPCA``
    call per ``n_re``, the same feasibility cap ``r <= d*(n_re - d)`` -- and
    only the test differs: :func:`evie.mmd.gmmd` in place of
    :func:`evie.mmd.pmmd`.

    Parameters
    ----------
    r_vals, nre_vals, X1, X2, params, stype
        As for :func:`shapemmd`.  ``params.test`` is ignored: the gated tree
        always evaluates all three channels.  ``params.sig`` seeds *both*
        per-factor bandwidths (-1 selects the median heuristic for each
        separately, which is what keeps ``K_f = K_h o K_q`` exact).
    seed : int, optional
        Base seed for the permutation streams.  Every cell of the grid uses
        it; the channels within a cell take distinct offsets internally.
    audit : bool, optional
        Run the per-ensemble HSIC audit wherever an FTE leaf is reached.
    ref_shape : ndarray, shape (n_re+1, d), or callable, optional
        Fixed Procrustes reference, forwarded to :func:`sst_tPCA`. An array
        fits one landmark count; a function of ``n_re`` such as
        ``chiral_reference`` serves the whole grid. Default None derives it
        from ``X1[0]``, which makes the coordinates depend on ensemble order.
        See :func:`sst_tPCA`.

    cut : bool, optional
        Forward cut-locus removal to :func:`sst_tPCA`. Default False. Shapes
        beyond the convexity radius pi/4 are dropped from the **combined**
        ensemble, so the SST results returned may be smaller than the inputs.
        See :func:`sst_tPCA`.
    traversal : {'either', 'given'}, optional
        Forwarded to :func:`sst_tPCA`, and from there to ``srqd``. Default
        ``'either'``; ``'given'`` reproduces earlier outputs bit for bit.

    Returns
    -------
    GatedGridResult

    Notes
    -----
    ``params.alpha`` is the TOTAL significance budget.  ``gmmd`` spends it at
    the gate and applies the ``alpha/2`` Bonferroni split to the marginals
    itself -- do NOT pre-halve it, or the marginals run at ``alpha/4``.
    """
    from contextlib import contextmanager
    from .mmd import pmmd_chunk_count

    @contextmanager
    def _noop_srqd_phase(n_re, n1, n2):
        yield (None, None)

    @contextmanager
    def _noop_gated_phase(n_re, n_r):
        yield None

    if srqd_phase_factory is None:
        srqd_phase_factory = _noop_srqd_phase
    if gated_phase_factory is None:
        gated_phase_factory = _noop_gated_phase

    N1 = len(X1)
    N2 = len(X2)

    # Ambient embedding dimension and the Gr(d, n_re) horizontal-dimension cap,
    # exactly as in shapemmd.
    d = np.asarray(X1[0]).shape[1]

    def _r_cap(n_re):
        return d * (n_re - d)

    n_r = len(r_vals)
    n_nre = len(nre_vals)

    MMD = np.full((n_r, n_nre, N_CHANNELS), np.nan)
    rslt = np.full((n_r, n_nre, N_CHANNELS), np.nan)
    pvals = np.full((n_r, n_nre, N_CHANNELS), np.nan)
    attribution = np.full((n_r, n_nre), -1, dtype=int)
    sigma_t = np.full((n_r, n_nre), np.nan)
    sigma_s = np.full((n_r, n_nre), np.nan)
    passes = np.full((n_r, n_nre), 0, dtype=int)
    audit_grid = [[None] * n_nre for _ in range(n_r)] if audit else None

    SST1 = SST2 = X0 = U_r = None
    wit1 = wit2 = None

    chunks = pmmd_chunk_count(params.shuff)
    max_passes = N_CHANNELS + (2 if audit else 0)
    skip_advance = max_passes * chunks

    N = N1 + N2
    for i_nre, n_re in enumerate(nre_vals):
        r_cap = _r_cap(n_re)
        # Sized for the largest r the column can serve, exactly as shapemmd:
        # cells above d(n_re - d) or N are skipped one by one, the rest tested.
        r_max = min(r_cap, max(r_vals), N)

        if not any(r <= min(r_cap, N) for r in r_vals):
            print(f"SKIPPING n = {n_re}: no r in the grid is at most "
                  f"min(d*(n-d), N) = {min(r_cap, N)}")
            continue

        with srqd_phase_factory(n_re, N1, N2) as (advance_srqd, step):
            SST1, SST2, X0, U_r, P0, L_r = sst_tPCA(
                r_max, n_re, X1, X2, params, stype,
                progress_callback=advance_srqd, step=step,
                ref_shape=ref_shape,
                cut=cut,
                traversal=traversal,
            )

        with gated_phase_factory(n_re, n_r) as advance:
            for i_r, r in enumerate(r_vals):
                if r > r_cap or r > N:
                    print("SKIPPING: " + (f"r = {r} > d*(n-d) = {r_cap}" if r > r_cap
                                          else f"r = {r} > N = {N}"))
                    if advance is not None:
                        advance(skip_advance)
                    continue

                print("=" * 60)
                print(f"  (r = {r}, n = {n_re})")
                print("=" * 60)

                out = gmmd(
                    SST1.gr_coords[:r, :], SST1.spd_coords,
                    SST2.gr_coords[:r, :], SST2.spd_coords,
                    alpha=params.alpha,          # TOTAL budget; gmmd splits it
                    shuff=params.shuff,
                    stnd=params.stnd,
                    sig_t=params.sig,
                    sig_s=params.sig,
                    seed=seed,
                    audit=audit,
                    n_jobs=params.n_jobs,
                    progress_callback=advance,
                )

                gate = out['gate']
                MMD[i_r, i_nre, CH_GATE] = gate.test_stat
                pvals[i_r, i_nre, CH_GATE] = gate.p_value
                # Channel 0's fail-to-reject flag is the aggregate decision H.
                rslt[i_r, i_nre, CH_GATE] = out['H']

                if out['marginals'] is not None:
                    mt = out['marginals']['gr']
                    ml = out['marginals']['spd']
                    MMD[i_r, i_nre, CH_T] = mt.test_stat
                    MMD[i_r, i_nre, CH_L] = ml.test_stat
                    pvals[i_r, i_nre, CH_T] = mt.p_value
                    pvals[i_r, i_nre, CH_L] = ml.p_value
                    rslt[i_r, i_nre, CH_T] = out['H_t']
                    rslt[i_r, i_nre, CH_L] = out['H_l']

                attribution[i_r, i_nre] = attribution_code(out)
                sigma_t[i_r, i_nre] = out['sigma_t']
                sigma_s[i_r, i_nre] = out['sigma_s']
                passes[i_r, i_nre] = out['passes']

                if audit:
                    audit_grid[i_r][i_nre] = out['audit']

                # Witnesses at the last feasible point, NaN for channels the
                # tree never consulted.
                wit1 = np.full((SST1.gr_coords.shape[1], N_CHANNELS), np.nan)
                wit2 = np.full((SST2.gr_coords.shape[1], N_CHANNELS), np.nan)
                wit1[:, CH_GATE] = gate.wit_x
                wit2[:, CH_GATE] = gate.wit_y
                if out['marginals'] is not None:
                    wit1[:, CH_T] = out['marginals']['gr'].wit_x
                    wit2[:, CH_T] = out['marginals']['gr'].wit_y
                    wit1[:, CH_L] = out['marginals']['spd'].wit_x
                    wit2[:, CH_L] = out['marginals']['spd'].wit_y

                # Fill the bar for whatever the taken branch did not spend.
                # Only the gate and the marginals carry the callback -- the
                # HSIC audit takes none -- so the callback has advanced
                # out['passes'] * chunks and nothing more, whether or not the
                # audit ran.
                if advance is not None and max_passes > out['passes']:
                    advance((max_passes - out['passes']) * chunks)

    return GatedGridResult(
        MMD=MMD, rslt=rslt, pvals=pvals, attribution=attribution,
        sigma_t=sigma_t, sigma_s=sigma_s, passes=passes, audit=audit_grid,
        wit1=wit1, wit2=wit2,
        SST1=SST1, SST2=SST2, X0=X0, U_r=U_r,
    )
