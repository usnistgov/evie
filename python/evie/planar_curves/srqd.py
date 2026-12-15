"""
Square-Root Quadrature Decomposition (SRQD) of shape ensembles.

The SRQD decomposes a collection of curves into standardized representations
suitable for statistical shape analysis on product manifolds.  The ambient
embedding dimension ``d`` is inferred from the input: ``d=2`` for planar
curves (the canonical case) and ``d=3`` for space curves (e.g. geodesic
segments traced on a surface).  Closed/periodic shapes are supported for
``d=2`` only; space curves must use an open spline type.

Backend selection (see ``evie.planar_curves.parallel``):

- ``'sequential'`` — single-threaded loop.
- ``'multiprocess'`` — :class:`ProcessPoolExecutor` over per-curve work.
  This is the only option that bypasses the GIL for SRQD's scipy spline calls.
- ``'auto'`` — sequential when ``n_jobs == 1`` or when the ensemble is too
  small to amortize pool startup; multiprocess otherwise.

The previous ``'numba'`` and ``'cuda'`` backend strings were removed in
v2.0.x — see the ``evie.planar_curves.parallel`` module docstring for the
rationale.  Passing them now raises ``ValueError``.

Author: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
Python port: Claude Code
"""

import warnings
import numpy as np
from dataclasses import dataclass
from typing import Optional, Literal, Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed

from .utils import unique_lndmk
from .arc_length_reparam import arc_length_reparam
from .affine_trans import affine_trans
from .cycl_procrustes import cycl_procrustes_fft
from .parallel import get_available_backends, select_backend


@dataclass
class SRQDResult:
    """
    Result container for SRQD computation.

    Attributes
    ----------
    (``d`` is the ambient embedding dimension: 2 for planar curves, 3 for
    space curves.)

    Xre : ndarray, shape (n_re, d, N)
        Reparameterized, scaled, and rotated landmarks.
    b : ndarray, shape (N, d)
        Translation vectors (curve barycenters * length).
    Xstnd : ndarray, shape (n_re, d, N)
        Standardized shapes (zero-mean, unit-scale) from affine_trans.
    P : ndarray, shape (d, d, N)
        Generalized scaling matrices pi_inv = L[i] * P[i].
    evals : ndarray, shape (N, d)
        Eigenvalues of covariance matrix for each shape.
    L : ndarray, shape (N,)
        Arc lengths of each original curve.
    R : ndarray, shape (d, d, N)
        Rotation matrices from Procrustes alignment.
    closed : bool
        Whether curves were treated as closed.
    reversed : ndarray of bool, shape (N,), or None
        Under ``traversal='either'``: True where the registration kept the
        landmarks in reverse order, i.e. read the curve traced the other way.
        ``Xre`` then lists that curve's landmarks in reverse order. None under
        ``traversal='given'``.
    traversal_margin : ndarray, shape (N,), or None
        Under ``traversal='either'``: the relative gap between the best fits
        of the two traversals, ``|f_given - f_reversed| / max(f_given,
        f_reversed)``. Values near zero mark curves whose traversal -- and so,
        with reflections in the alignment, whether the curve or its mirror
        image represents it -- was decided by a small margin. None under
        ``traversal='given'``.
    """
    Xre: np.ndarray
    b: np.ndarray
    Xstnd: np.ndarray
    P: np.ndarray
    evals: np.ndarray
    L: np.ndarray
    R: np.ndarray
    closed: bool
    reversed: Optional[np.ndarray] = None
    traversal_margin: Optional[np.ndarray] = None

    def subset(self, indices: np.ndarray) -> 'SRQDResult':
        """
        Create a subset of the SRQD result using given indices.

        Twin of :meth:`evie.planar_curves.sst_result.SSTResult.subset`, so a
        caller that prunes shapes (cut-locus removal, say) can keep the SRQD
        arrays aligned with the SST ones instead of slicing seven fields by
        hand at each site.

        Parameters
        ----------
        indices : ndarray
            Boolean or integer array selecting shapes.

        Returns
        -------
        SRQDResult
            New SRQDResult containing only the selected shapes.
        """
        return SRQDResult(
            Xre=self.Xre[:, :, indices],
            b=self.b[indices, :],
            Xstnd=self.Xstnd[:, :, indices],
            P=self.P[:, :, indices],
            evals=self.evals[indices, :],
            L=self.L[indices],
            R=self.R[:, :, indices],
            closed=self.closed,
            reversed=None if self.reversed is None else self.reversed[indices],
            traversal_margin=(None if self.traversal_margin is None
                              else self.traversal_margin[indices]),
        )


# A reference whose fit to its own reversal is within this relative gap of its
# fit to itself is treated as mirror-symmetric (see srqd's traversal option).
_TIE_RTOL = 1e-8


def _orthogonal_fit(X: np.ndarray, Y: np.ndarray):
    """Orthogonal Procrustes: the O maximizing tr(O' X' Y), and that maximum
    (the nuclear norm of X' Y)."""
    U, s, Vt = np.linalg.svd(X.T @ Y)
    return U @ Vt, float(np.sum(s))


def _pick_traversal(fit_given: float, fit_reversed: float):
    """Keep the reversed traversal only when it fits strictly better; also
    return the relative gap between the two fits."""
    rev = bool(fit_reversed > fit_given)
    top = max(fit_given, fit_reversed)
    margin = float(abs(fit_given - fit_reversed) / top) if top > 0 else 0.0
    return rev, margin


def _self_traversal_gap(ref: np.ndarray, closed: bool) -> float:
    """Relative gap between a reference's best fit to itself and to its own
    reversal.  Zero, to rounding, means the reference matches its mirror image:
    a backward-traced curve is fitted as its mirror image, so under
    ``traversal='either'`` the two traversals of every curve would tie."""
    Y = ref - ref.mean(axis=0)
    if closed:
        f = float(cycl_procrustes_fft(Y, Y).obj.max())
        r = float(cycl_procrustes_fft(Y[::-1].copy(), Y).obj.max())
    else:
        _, f = _orthogonal_fit(Y, Y)
        _, r = _orthogonal_fit(Y[::-1].copy(), Y)
    return abs(f - r) / f if f > 0 else 0.0


def _process_single_curve(
    curve: np.ndarray,
    n_re: int,
    stype: Literal['periodic', 'natural', 'clamped'],
    ref_shp: Optional[np.ndarray],
    closed: bool,
    idx: int,
    quad_weights: Optional[np.ndarray] = None,
    quad_nodes: Optional[np.ndarray] = None,
    traversal: Literal['either', 'given'] = 'given',
) -> dict:
    """
    Process a single curve for SRQD (internal worker function).

    Parameters
    ----------
    curve : ndarray
        Single curve landmarks.
    n_re : int
        Number of landmarks after reparameterization.
    stype : {'periodic', 'natural', 'clamped'}
        Spline type for arc-length reparameterization.
    ref_shp : ndarray or None
        Reference shape for Procrustes alignment.
    closed : bool
        Whether to treat as closed curve.
    idx : int
        Index of this curve in the ensemble.
    quad_weights : ndarray, shape (n_re,), optional
        Quadrature weights summing to 1. Default: uniform (1/n_re).
    quad_nodes : ndarray, shape (n_re,), optional
        Arc-length-space nodes in [0,1]. Default: uniform linspace.
    traversal : {'either', 'given'}, optional
        ``'either'`` also tries the landmarks in reverse order and keeps the
        better fit to ``ref_shp``; ``'given'`` keeps the supplied order and,
        for open curves, skips the orthogonal alignment as before.  ``srqd``
        always passes it.

    Returns
    -------
    dict
        Dictionary containing processed results for this curve.
    """
    # Remove duplicate points (arc-length default, memory-light for curves)
    curve_unique, _, _ = unique_lndmk(curve)

    # Embedding dimension (2 for planar curves, 3 for space curves, ...).
    # Inferred per-curve so the worker stays agnostic to the ensemble's d.
    d = curve_unique.shape[1]

    # Default weights
    if quad_weights is None:
        w = np.full(n_re, 1.0 / n_re)
    else:
        w = quad_weights

    # Traversal kept and its margin (only meaningful under traversal='either')
    rev, margin = False, float('nan')

    if closed:
        # Close the curve (convention for arc-length reparameterization)
        if np.linalg.norm(curve_unique[0] - curve_unique[-1]) > 1e-10:
            curve_unique = np.vstack([curve_unique, curve_unique[0:1]])

        # Reparameterize uniformly and get arc length
        reparam_kw = {}
        if quad_nodes is not None:
            nodes_ext = np.append(quad_nodes, 1.0)
            reparam_kw['nodes'] = nodes_ext
        X_scl, L_i, _, _ = arc_length_reparam(n_re + 1, curve_unique, stype, **reparam_kw)

        # Compute weighted barycenter
        b_i = L_i * (w @ X_scl[:-1, :])

        # Center using quadrature weights (remove duplicate closure point)
        X_scl = X_scl[:-1, :]
        C = np.eye(n_re) - np.ones((n_re, 1)) @ w[np.newaxis, :]
        X_scl = C @ X_scl

        # Align to centered reference
        if ref_shp is not None:
            scl = np.max(np.linalg.norm(X_scl, axis=1)) / np.max(np.linalg.norm(ref_shp, axis=1))
            target = scl * ref_shp[:n_re, :]
            result = cycl_procrustes_fft(X_scl, target)
            if traversal == 'either':
                # The cyclic shifts never reverse the landmark order, and the
                # reflections in O(2) act on coordinates, not on that order:
                # a curve traced backwards would be fitted as its mirror image.
                # So try the reversed order as well and keep the better fit.
                result_r = cycl_procrustes_fft(X_scl[::-1].copy(), target)
                rev, margin = _pick_traversal(result.obj.max(), result_r.obj.max())
                if rev:
                    result = result_r
            X_match = result.X_match
            R_i = result.O_star
        else:
            X_match = X_scl
            R_i = np.eye(d)
    else:
        # Open curves: reparameterize without closure
        reparam_kw = {}
        if quad_nodes is not None:
            reparam_kw['nodes'] = quad_nodes
        X_scl, L_i, _, _ = arc_length_reparam(n_re, curve_unique, stype, **reparam_kw)

        # Compute weighted barycenter
        b_i = L_i * (w @ X_scl)

        # Center with quadrature weights
        C = np.eye(n_re) - np.ones((n_re, 1)) @ w[np.newaxis, :]
        X_c = C @ X_scl

        if traversal == 'either' and ref_shp is not None:
            # An open curve has no cyclic shifts, so the search is the better
            # of its two orientations, each with its optimal orthogonal map.
            O_f, fit_f = _orthogonal_fit(X_c, ref_shp)
            X_r = X_c[::-1].copy()
            O_r, fit_r = _orthogonal_fit(X_r, ref_shp)
            rev, margin = _pick_traversal(fit_f, fit_r)
            X_c, R_i = (X_r, O_r) if rev else (X_c, O_f)
            X_match = X_c @ R_i
        else:
            X_match = X_c
            R_i = np.eye(d)

    # Assign reparameterized landmarks
    X_i = L_i * X_match @ R_i.T + b_i

    # SRQD: standardize scaled and aligned shape (weighted)
    affine_result = affine_trans(X_match, w)

    # Dilate generalized scales and eigenvalues
    P_i = L_i * affine_result.P
    evals_i = L_i * affine_result.evals

    return {
        'idx': idx,
        'X': X_i,
        'X_pol': affine_result.X_pol,
        'P': P_i,
        'evals': evals_i,
        'b': b_i,
        'L': L_i,
        'R': R_i,
        'reversed': rev,
        'margin': margin,
    }


def srqd(
    curves: Sequence[np.ndarray],
    n_re: int,
    stype: Literal['periodic', 'natural', 'clamped'] = 'periodic',
    ref_shp: Optional[np.ndarray] = None,
    n_jobs: int = 1,
    backend: Literal['auto', 'multiprocess', 'sequential'] = 'auto',
    verbose: bool = False,
    *,
    closed: Optional[object] = None,
    quad_weights: Optional[np.ndarray] = None,
    quad_nodes: Optional[np.ndarray] = None,
    progress_callback: Optional[Callable[[int], None]] = None,
    traversal: Literal['either', 'given'] = 'either',
) -> SRQDResult:
    """
    Compute Square-Root Quadrature Decomposition of a shape ensemble.

    Parameters
    ----------
    curves : list of ndarray
        List of N curves, each a (K_i, d) array of ordered landmarks, where d
        is the ambient embedding dimension (2 for planar, 3 for space curves).
        d is inferred from the first curve.
    n_re : int
        Desired number of landmarks after reparameterization.
    stype : {'periodic', 'natural', 'clamped'}, optional
        Spline type for arc-length reparameterization. Default 'periodic'.
    closed : bool or array of bool, optional
        Whether the curves are closed. Default ``None`` keeps the historical
        rule -- ``stype='periodic'`` implies closed, and an unclosed polygon is
        closed automatically -- which is deliberate, because geometry alone
        cannot distinguish a polygon missing its seam point from a genuine arc.

        Supply it when you *know*, e.g. from a curve-ensemble file that records
        closure per curve. A supplied flag is authoritative and a contradicting
        ``stype`` raises rather than being resolved silently.

        **An array containing both True and False raises.** An ensemble is one
        coordinate chart, and closed and open curves are different objects
        under different constraints; the intrinsic mean of a set containing
        both is not a meaningful object, so they cannot share a chart. Split
        by closure and call ``srqd`` on each part. ``evie.ebsd`` produces
        exactly this situation -- grain polygons are closed, wall segments
        between triple points are open, and island walls are closed again.
    ref_shp : ndarray, shape (n_re+1, d), optional
        Reference shape for Procrustes alignment. If None, defaults to the
        FIRST ensemble curve: reparameterized at ``n_re + 1`` points for
        closed curves, at ``n_re`` points for open ones, and centered.  This
        is deterministic -- ``curves[0]``, not a random draw, despite earlier
        wording here that said otherwise.  (A straight segment would not do
        for open curves: reversed, it is the same segment rotated by pi, so
        it cannot choose a traversal.)  Under
        ``traversal='either'`` a supplied open reference whose row count is
        not ``n_re`` is resampled to ``n_re`` points by arc length.
        Choose an asymmetric reference: one with rotational symmetry leaves
        the seam of a closed curve to rounding, and one with mirror symmetry
        does the same to the traversal (``chiral_reference`` has neither).
    n_jobs : int, optional
        Number of parallel jobs. Default 1.
    backend : {'auto', 'multiprocess', 'sequential'}, optional
        Parallel backend to use. Default ``'auto'``.  ``'auto'`` picks
        ``'sequential'`` for ensembles below the multiprocess threshold
        (see ``evie.planar_curves.parallel._MULTIPROCESS_THRESHOLD_N``)
        and ``'multiprocess'`` above it.  Passing ``'numba'`` or ``'cuda'``
        (accepted by older versions) now raises ``ValueError``.
    verbose : bool, optional
        Print progress information. Default False.
    quad_weights : ndarray, shape (n_re,), optional
        Quadrature weights summing to 1. Default: uniform (1/n_re).
        Closed curves accept only the uniform weights (see the note below).
    quad_nodes : ndarray, shape (n_re,), optional
        Arc-length-space nodes in [0,1] for curve evaluation.
        Default: linspace(0, 1, n_re) for open curves, and
        np.arange(n_re) / n_re for closed ones (the closure point at 1 is
        added internally).  Closed curves accept only that default: their
        registration shifts the landmark rows cyclically to move the seam,
        which keeps each point at its own node and weight only when nodes
        are evenly spaced and weights equal.  Anything else raises.
    traversal : {'either', 'given'}, optional
        Whether the registration may read each curve in either direction of
        traversal.  Default ``'either'``.

        The alignment searches cyclic shifts of the landmark rows (closed
        curves) and an orthogonal map of the coordinates.  Neither reverses
        the landmark order, so under ``'given'`` a curve and the same curve
        traced backwards get different coordinates: the backward one is
        fitted as its *mirror image* traced forwards.  Segmentation traces
        holes opposite to outer boundaries, so this is not hypothetical.

        ``'either'`` also fits the reversed landmark order and keeps whichever
        fits the reference better -- for closed curves over all cyclic shifts
        of both orders, for open curves the better of the two orientations,
        each with its optimal orthogonal map.  The result then does not depend
        on the direction of traversal.  Because the orthogonal map includes
        reflections, a curve and its mirror image then register to the same
        point: the SST becomes blind to handedness.  Which of the two
        represents a curve is decided by the reference, so the reference must
        not match its own mirror image; a warning is raised if it does.

        ``'given'`` keeps the supplied order and reproduces earlier outputs
        bit for bit; for open curves it also skips the orthogonal alignment,
        as before.  Open curves under ``'either'`` need quadrature weights and
        nodes that are symmetric under reversal (uniform and Gauss-Legendre
        are); anything else raises.

    Returns
    -------
    result : SRQDResult
        Dataclass with Xre, b, Xstnd, P, evals, L, R, closed fields, and
        ``reversed`` / ``traversal_margin`` under ``traversal='either'``.

    Notes
    -----
    - When quad_weights are supplied, centering uses ``w'*X`` (weighted centroid),
      the centering projector becomes ``(I - ones*w')``, and affine_trans receives
      the weight vector for weighted SVD.
    - quad_nodes are passed through to arc_length_reparam for interpolant
      evaluation at those arc-length-space positions.
    - affine_trans(X) and affine_trans(X, uniform_weights) produce identical
      results, so the default (uniform) is backward-compatible.

    Examples
    --------
    >>> import numpy as np
    >>> t = np.linspace(0, 2*np.pi, 120)
    >>> curves = [np.column_stack([np.cos(t), np.sin(t)]) for _ in range(10)]
    >>> result = srqd(curves, 150, 'periodic')
    """
    if traversal not in ('either', 'given'):
        raise ValueError(f"traversal must be 'either' or 'given'; got {traversal!r}")

    N = len(curves)

    # Embedding dimension of the ambient space the curves live in.  d=2 for
    # planar curves (the historical default); d=3 for space curves such as
    # geodesic segments traced on a surface.  Inferred from the data so the
    # decomposition stays dimension-generic — affine_trans, the Grassmannian
    # log/exp maps, and SPD(d) are all already written for arbitrary d.
    d = np.asarray(curves[0]).shape[1]

    # Select parallel backend.  Pass N so 'auto' can keep small ensembles on
    # the sequential path (ProcessPoolExecutor startup dominates per-curve
    # cost below ~1000 curves with the v2.0.1 vectorized SRQD).
    selected_backend, resolved_n_jobs = select_backend(
        backend, n_jobs, verbose, n_curves=N
    )

    if verbose:
        backends = get_available_backends()
        print(f"SRQD: Processing {N} curves with backend='{selected_backend}', n_jobs={resolved_n_jobs}")
        if backends['numba']:
            print(f"  Numba version: {backends['numba_version']} (used by evie.mmd)")

    # ---- Determine closed vs open ---------------------------------------
    #
    # AN ENSEMBLE IS ONE CHART, SO IT IS ONE CLOSURE TYPE.  Closed and open
    # curves are different objects satisfying different constraints, and the
    # intrinsic mean of a set containing both has no theoretical
    # interpretation -- the Karcher mean would be averaging across a
    # constraint boundary the submanifold structure exists to respect.  A
    # mixed ensemble is therefore refused here rather than silently producing
    # coordinates that look like one chart and are not.  Split it and run each
    # type separately (see evie.ebsd.boundary_segments for a natural source of
    # mixed input: grain polygons are closed, wall segments are open, and
    # island walls are closed again).
    supplied_closed = closed
    if supplied_closed is not None:
        flags = np.atleast_1d(np.asarray(supplied_closed, dtype=bool))
        if flags.size not in (1, N):
            raise ValueError(
                f"closed must be a scalar or one flag per curve; got "
                f"{flags.size} flags for {N} curves"
            )
        if flags.size == N and flags.any() and not flags.all():
            n_c = int(flags.sum())
            idx_open = np.flatnonzero(~flags)[:8].tolist()
            raise ValueError(
                f"mixed-closure ensemble: {n_c} closed and {N - n_c} open "
                f"curves (open at indices {idx_open}"
                f"{', ...' if N - n_c > 8 else ''}). Closed and open curves "
                "are different objects under different constraints, so their "
                "intrinsic mean is not meaningful and they cannot share a "
                "chart. Split by closure and run srqd on each part."
            )
        closed = bool(flags.all())

        # A supplied flag is authoritative, so a contradicting stype is a
        # caller error rather than something to resolve silently.  Getting
        # this wrong is expensive and quiet: 'periodic' on a genuine arc
        # closes it and inflates the arc length (pi -> 5.56 on a unit
        # semicircle, +77%), and every downstream number is then computed on
        # a shape the caller never supplied.
        if not closed and stype == 'periodic':
            raise ValueError(
                "closed=False with stype='periodic': a periodic spline always "
                "means a closed curve, so this would silently close the input "
                "and change its arc length. Use stype='natural' or 'clamped' "
                "for open curves."
            )
        if closed and stype != 'periodic':
            raise ValueError(
                f"closed=True with stype={stype!r}: closed curves are aligned "
                "by cyclic Procrustes, which only runs on the periodic path. "
                "Use stype='periodic'."
            )
    else:
        # No flag supplied -- the historical rule, unchanged.  'periodic'
        # IMPLIES closed and will close an unclosed polygon, which is
        # deliberate: geometry alone cannot tell a polygon missing its seam
        # point from a genuine arc.  Pass `closed=` when you know which.
        closed = False
        if ref_shp is not None:
            if np.linalg.norm(ref_shp[0] - ref_shp[-1]) <= 2 * np.finfo(float).eps:
                closed = True
        if stype == 'periodic':
            closed = True

    # The closed-curve branch aligns via cycl_procrustes_fft, an FFT-based
    # cyclic Procrustes that is intrinsically planar (it rotates with a 2x2
    # O_star).  There is no drop-in cyclic alignment for d>2, so reject that
    # combination explicitly rather than silently mis-rotating space curves.
    if closed and d != 2:
        raise NotImplementedError(
            f"Closed/periodic SRQD is only implemented for planar curves "
            f"(d=2); got d={d}. Use stype='natural' or 'clamped' for open "
            f"space curves, or supply an open reference shape."
        )

    # Closed curves are registered by shifting their landmark rows cyclically,
    # which moves the seam along the curve only when the rows sit at evenly
    # spaced nodes with equal weights: the periodic trapezoid rule, which is
    # also the right quadrature for a closed curve.  Uneven nodes or weights
    # would travel with the rows and end up attached to the wrong points, so
    # refuse them rather than return wrong coordinates quietly.  (For now:
    # moving the nodes with the rows would lift this if a study needs it.)
    if closed:
        if quad_nodes is not None:
            nodes = np.asarray(quad_nodes, dtype=float)
            if nodes.shape != (n_re,) or not np.allclose(
                    nodes, np.arange(n_re) / n_re, rtol=0.0, atol=1e-12):
                raise ValueError(
                    "closed curves need evenly spaced quadrature nodes "
                    "(np.arange(n_re) / n_re, the default; omit quad_nodes): "
                    "registration moves the seam by shifting the landmark rows "
                    "cyclically, which keeps each point at its own node only "
                    "when the nodes are evenly spaced."
                )
        if quad_weights is not None:
            w_closed = np.asarray(quad_weights, dtype=float)
            if w_closed.shape != (n_re,) or not np.allclose(
                    w_closed, 1.0 / n_re, rtol=0.0, atol=1e-12):
                raise ValueError(
                    "closed curves need uniform quadrature weights (1 / n_re "
                    "each, the default; omit quad_weights): registration moves "
                    "the seam by shifting the landmark rows cyclically, which "
                    "keeps each weight on its own point only when the weights "
                    "are equal."
                )

    # Default reference shape
    if ref_shp is None:
        if closed:
            # FIRST curve of the ensemble, centered & reparameterized.  This
            # is deterministic; the name below is historical.
            rnd_crv = curves[0].copy()
            if np.linalg.norm(rnd_crv[0] - rnd_crv[-1]) > 1e-10:
                rnd_crv = np.vstack([rnd_crv, rnd_crv[0:1]])
            X_ref, _, _, _ = arc_length_reparam(n_re + 1, rnd_crv, stype)
            n_ref = n_re + 1
            C_ref = np.eye(n_ref) - np.ones((n_ref, n_ref)) / n_ref
            ref_shp = C_ref @ X_ref
        else:
            # Open default: the FIRST curve, deduplicated and reparameterized
            # at n_re points (at quad_nodes when given) -- the open analog
            # of the closed default; centered below.  The straight segment
            # used before cannot choose a traversal: reversed, it is the same
            # segment rotated by pi, so under traversal='either' every curve
            # would tie.  It was never used for alignment under 'given'.
            rnd_crv = unique_lndmk(np.asarray(curves[0], dtype=float))[0]
            reparam_kw = {} if quad_nodes is None else {'nodes': quad_nodes}
            ref_shp, _, _, _ = arc_length_reparam(n_re, rnd_crv, stype, **reparam_kw)

    # Open curves are aligned only under traversal='either', and then against
    # a reference with the curves' own n_re rows, centered with their weights.
    if not closed and traversal == 'either':
        w = (np.full(n_re, 1.0 / n_re) if quad_weights is None
             else np.asarray(quad_weights, dtype=float))
        # Reversing an open curve's rows reads it at the mirrored nodes with
        # the mirrored weights.  That is the curve traced backwards only when
        # nodes and weights are symmetric under reversal; anything else would
        # silently re-weight the curve, so refuse it.
        if quad_weights is not None and not np.allclose(w, w[::-1], rtol=0.0, atol=1e-12):
            raise ValueError(
                "traversal='either' reads an open curve in reverse order, which "
                "needs quadrature weights symmetric under reversal "
                "(w == w[::-1]; uniform and Gauss-Legendre are). Pass "
                "traversal='given' to keep the supplied order."
            )
        if quad_nodes is not None:
            nodes = np.asarray(quad_nodes, dtype=float)
            if not np.allclose(nodes + nodes[::-1], 1.0, rtol=0.0, atol=1e-12):
                raise ValueError(
                    "traversal='either' reads an open curve in reverse order, "
                    "which needs quadrature nodes symmetric about 1/2 "
                    "(nodes + nodes[::-1] == 1). Pass traversal='given' to "
                    "keep the supplied order."
                )
        ref_open = np.asarray(ref_shp, dtype=float)
        if ref_open.shape[0] != n_re:
            reparam_kw = {} if quad_nodes is None else {'nodes': quad_nodes}
            ref_open, _, _, _ = arc_length_reparam(
                n_re, unique_lndmk(ref_open)[0], stype, **reparam_kw)
        ref_shp = ref_open - w @ ref_open

    # A mirror-symmetric reference ties the two traversals of every curve,
    # and rounding then decides whether a curve or its mirror image
    # represents it.  Say so rather than return arbitrary coordinates quietly.
    if traversal == 'either':
        gap = _self_traversal_gap(ref_shp[:n_re, :], closed)
        if gap < _TIE_RTOL:
            warnings.warn(
                f"srqd: the reference shape fits its own reversal as well as "
                f"itself (relative gap {gap:.1e}), so it is mirror-symmetric. "
                "Under traversal='either' the two traversals of every curve "
                "then tie, and rounding decides whether a curve or its mirror "
                "image represents it. Pass an asymmetric reference such as "
                "evie.planar_curves.chiral_reference(n_re), or "
                "traversal='given'.",
                UserWarning, stacklevel=2,
            )

    # Preallocate output arrays (d-dimensional embedding)
    X = np.zeros((n_re, d, N))
    X_pol = np.zeros((n_re, d, N))
    P = np.zeros((d, d, N))
    evals = np.zeros((N, d))
    R = np.zeros((d, d, N))
    L = np.zeros(N)
    b = np.zeros((N, d))
    rev_out = np.zeros(N, dtype=bool) if traversal == 'either' else None
    margin_out = np.full(N, np.nan) if traversal == 'either' else None

    # Reference shape for alignment
    ref_proc = ref_shp

    # Execute based on selected backend
    extra_kw = {'quad_weights': quad_weights, 'quad_nodes': quad_nodes,
                'traversal': traversal}

    if selected_backend == 'sequential' or resolved_n_jobs == 1:
        _srqd_sequential(curves, n_re, stype, ref_proc, closed, N, verbose,
                         X, X_pol, P, evals, R, L, b,
                         progress_callback=progress_callback,
                         rev_out=rev_out, margin_out=margin_out, **extra_kw)
    else:  # multiprocess
        _srqd_multiprocess(curves, n_re, stype, ref_proc, closed, N, resolved_n_jobs, verbose,
                           X, X_pol, P, evals, R, L, b,
                           progress_callback=progress_callback,
                           rev_out=rev_out, margin_out=margin_out, **extra_kw)

    return SRQDResult(
        Xre=X,
        b=b,
        Xstnd=X_pol,
        P=P,
        evals=evals,
        L=L,
        R=R,
        closed=closed,
        reversed=rev_out,
        traversal_margin=margin_out,
    )


def _srqd_sequential(curves, n_re, stype, ref_proc, closed, N, verbose,
                     X, X_pol, P, evals, R, L, b,
                     progress_callback=None, rev_out=None, margin_out=None,
                     **kwargs):
    """Sequential SRQD processing."""
    for i, curve in enumerate(curves):
        if verbose and progress_callback is None and (i + 1) % 100 == 0:
            print(f"  Processed {i + 1}/{N} curves")

        result = _process_single_curve(curve, n_re, stype, ref_proc, closed, i, **kwargs)
        X[:, :, i] = result['X']
        X_pol[:, :, i] = result['X_pol']
        P[:, :, i] = result['P']
        evals[i, :] = result['evals']
        R[:, :, i] = result['R']
        L[i] = result['L']
        b[i, :] = result['b']
        if rev_out is not None:
            rev_out[i] = result['reversed']
            margin_out[i] = result['margin']

        if progress_callback is not None:
            progress_callback(1)


def _srqd_multiprocess(curves, n_re, stype, ref_proc, closed, N, n_jobs, verbose,
                       X, X_pol, P, evals, R, L, b,
                       progress_callback=None, rev_out=None, margin_out=None,
                       **kwargs):
    """Process pool SRQD processing."""
    completed = [0]

    with ProcessPoolExecutor(max_workers=n_jobs) as executor:
        futures = {
            executor.submit(
                _process_single_curve, curve, n_re, stype, ref_proc, closed, i,
                **kwargs
            ): i for i, curve in enumerate(curves)
        }

        # Collect failures rather than raising on the first one, so the error
        # can name every bad curve in a single pass instead of one per rerun.
        failures = {}

        for future in as_completed(futures):
            try:
                result = future.result()
                i = result['idx']
                X[:, :, i] = result['X']
                X_pol[:, :, i] = result['X_pol']
                P[:, :, i] = result['P']
                evals[i, :] = result['evals']
                R[:, :, i] = result['R']
                L[i] = result['L']
                b[i, :] = result['b']
                if rev_out is not None:
                    rev_out[i] = result['reversed']
                    margin_out[i] = result['margin']

                completed[0] += 1
                if verbose and progress_callback is None and completed[0] % 100 == 0:
                    print(f"  Processed {completed[0]}/{N} curves")
                if progress_callback is not None:
                    progress_callback(1)
            except Exception as e:
                failures[futures[future]] = e

    if failures:
        # These slots are still the np.zeros pre-allocation.  A zero matrix is
        # NOT a valid SPD element: it flows into SPD_intrinsicmean, which
        # returns NaN, and dies inside SPD_PGA as
        # "LinAlgError: SVD did not converge" -- hundreds of lines from the
        # cause, naming nothing useful.  Worse, with only a few bad curves it
        # may not crash at all and instead quietly biases the Karcher mean and
        # every distance derived from it, behind a scrolling UserWarning.
        #
        # _srqd_sequential has never had a handler here: a failing curve simply
        # propagates.  Raising keeps the two backends to one contract, so a
        # result does not depend on n_jobs.
        idx = sorted(failures)
        shown = ', '.join(str(i) for i in idx[:10])
        more = f" (+{len(idx) - 10} more)" if len(idx) > 10 else ""
        first = failures[idx[0]]
        raise RuntimeError(
            f"SRQD failed on {len(idx)} of {N} curves: indices {shown}{more}. "
            f"First error (curve {idx[0]}): {type(first).__name__}: {first}. "
            "Their output slots would otherwise stay all-zero, which is not a "
            "valid SPD element and surfaces later as NaN or a misleading "
            "'SVD did not converge'. Fix or drop those curves and rerun; "
            "sequential (n_jobs=1) raises on the same input."
        ) from first
