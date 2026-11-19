"""
Arc-length reparameterization of curves using cubic splines.

This is the Python equivalent of MATLAB's planar_reparam.m. The core engine
uses Gauss-Legendre quadrature for arc-length computation and a PCHIP inverse
map for evaluation at uniform (or custom) arc-length positions.  It is generic
in the ambient dimension D (>= 2); the geometric outputs nml/kappa are planar
(D=2) quantities.

Author: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
Python port: Claude Code
"""

import numpy as np
from dataclasses import dataclass
from scipy.interpolate import CubicSpline, PchipInterpolator
from typing import Callable, Literal, Optional, Union
from .utils import gauss_legendre, unique_arc


@dataclass
class ReparamResult:
    """Full result from arc-length reparameterization.

    Attributes
    ----------
    X_re : ndarray, shape (n_re, D)
        Reparameterized points (length-normalized).
    L : float
        Total arc-length of the spline.
    nml : ndarray, shape (n_re, 2)
        Unit normal vectors at each landmark.
    kappa : ndarray, shape (n_re,)
        Curvature at each landmark.
    gauge : float
        Maximum chordal segment length.
    t_re : ndarray, shape (n_re,)
        Arc-length parameter values in [0, 1].
    srvf : callable
        Square-root velocity function handle.
    """
    X_re: np.ndarray
    L: float
    nml: np.ndarray
    kappa: np.ndarray
    gauge: float
    t_re: np.ndarray
    srvf: Callable


def arc_length_reparam(
    n_re: int,
    X: np.ndarray,
    conds: Literal['periodic', 'natural', 'clamped'] = 'natural',
    *,
    nodes: Optional[np.ndarray] = None,
    full_output: bool = False,
) -> Union[tuple, ReparamResult]:
    """
    Re-parameterize a curve by arc-length using cubic-spline quadrature.

    Parameters
    ----------
    n_re : int
        Desired number of landmarks after reparameterization.
    X : ndarray, shape (M, D)
        Sampled points from the original curve, where M is the number of
        raw samples and D (>= 2) is the ambient dimension.
    conds : {'periodic', 'natural', 'clamped'}, optional
        End condition for the cubic spline. Default 'natural'.
    nodes : ndarray, shape (n_re,), optional
        Custom arc-length-space nodes in [0, 1] at which to evaluate the
        curve. Nodes are mapped through the arc-length inverse before
        evaluating the spline. Default: linspace(0, 1, n_re).
    full_output : bool, optional
        If True, return a ReparamResult with geometric outputs (normals,
        curvature, gauge). Default False preserves backward compatibility.

    Returns
    -------
    If full_output is False (default):
        X_re : ndarray, shape (n_re, D)
            Points after arc-length-uniform reparameterization.
        L_mu : float
            Total length of the spline.
        t_re : ndarray, shape (n_re,)
            Uniform parameter values in [0, 1].
        srvf : callable
            Square-root velocity function.

    If full_output is True:
        ReparamResult dataclass with all fields.

    Examples
    --------
    >>> t_raw = np.linspace(0, 2 * np.pi, 150)
    >>> X_raw = np.column_stack([np.cos(t_raw), np.sin(t_raw)])
    >>> X_re, L, t_re, srvf = arc_length_reparam(500, X_raw, 'periodic')
    >>> result = arc_length_reparam(500, X_raw, 'periodic', full_output=True)
    >>> result.nml.shape
    (500, 2)
    """
    X = np.asarray(X, dtype=float).copy()

    # ---- Closure convention ---------------------------------------------
    # Closure is either RAW -- the caller supplied the (n+1)'th point
    # duplicating the first -- or IMPLIED by selecting a periodic spline.  A
    # periodic spline ALWAYS implies a closed curve; there is no third state.
    #
    # The raw condition is detected BEFORE dedup and re-asserted after, so the
    # dedup cannot silently change the flag.  Today `unique_arc` happens to
    # leave the seam alone -- it removes *consecutive* duplicates and the seam
    # duplicates the FIRST point, not the previous one -- but nothing in that
    # routine knows the seam is special, so the invariant is enforced here
    # rather than inherited by luck.
    #
    # This block is the Python twin of planar_reparam.m:93-131.  It previously
    # closed only `if conds == 'periodic'`, and only after dedup, with no
    # raw_closed concept and no post-condition.  Outcomes matched for every
    # realistic input -- because the seam survives dedup -- but they matched by
    # accident, and a `raw_closed` curve requested with 'natural' relied
    # entirely on that accident to stay closed.
    CLOSE_TOL = 1e-10          # matches planar_reparam.m CLOSE_TOL
    is_periodic = conds == 'periodic'
    raw_closed = X.shape[0] > 1 and np.linalg.norm(X[0] - X[-1]) <= CLOSE_TOL

    # Remove arc-length-close duplicates
    X, _, _ = unique_arc(X, 1e-7)

    # Re-assert closure after dedup: a curve that arrived closed stays closed,
    # and a periodic spline request closes an open curve.
    if (raw_closed or is_periodic) and np.linalg.norm(X[0] - X[-1]) > CLOSE_TOL:
        X = np.vstack([X, X[0:1]])

    # Post-condition, asserted rather than assumed.  The entire cost of this
    # defect was its silence, so a periodic curve still open here is a
    # programming error and must say so.
    if is_periodic and np.linalg.norm(X[0] - X[-1]) > CLOSE_TOL:
        raise RuntimeError(
            "Periodic spline requires a closed curve, but the closure step "
            f"left a gap of {np.linalg.norm(X[0] - X[-1]):.3e}. This is an "
            "internal error, not bad input."
        )

    # Chordal lengths and gauge, computed AFTER closure so the seam segment
    # counts toward the maximum -- matching planar_reparam.m:137-138, which
    # takes gauge after its closure block.
    #
    # This is a second, quieter divergence that came out of the same audit.
    # The old code took gauge *before* closing, then recomputed `dt_chords`
    # after and left `gauge` stale, so a curve closed by a periodic request
    # reported a gauge that excluded the very segment closure had just added.
    # Nothing in the repo consumes `gauge` (it is exposed on ReparamResult for
    # callers), so no downstream number moves -- but the two languages now
    # agree, and the value is the one the docstring describes.
    dX = np.diff(X, axis=0)
    dt_chords = np.linalg.norm(dX, axis=1)
    gauge = float(np.max(dt_chords))

    # Normalized chordal parameterization
    t = np.concatenate([[0], np.cumsum(dt_chords)]) / np.sum(dt_chords)

    # Build cubic spline interpolant
    if conds == 'periodic':
        pp = CubicSpline(t, X, bc_type='periodic')
    elif conds == 'clamped':
        pp = CubicSpline(t, X, bc_type='clamped')
    else:
        pp = CubicSpline(t, X, bc_type='natural')

    dpp = pp.derivative()

    # ---- Step 1: Gauss-Legendre arc-length integration -------------------
    # Vectorized to mirror MATLAB planar_reparam.m: one bulk spline-derivative
    # evaluation at (n_quad-1)*ord points, one matvec for the per-interval
    # quadrature, one cumsum.  Replaces a (formerly) Python for-loop that
    # iterated n_quad-1 times calling dpp() on a length-ord array.
    n_quad = 10000
    t_quad = np.linspace(0, 1, n_quad)
    xi_nodes, w_nodes = gauss_legendre(3)

    dt_q = np.diff(t_quad)  # (n_quad-1,)

    # Affine-map the ord canonical Gauss nodes onto each sub-interval:
    # aff_nodes[i, j] = dt_q[i] * (xi_nodes[j] + 1) / 2 + t_quad[i]
    aff_nodes = dt_q[:, None] * (xi_nodes[None, :] + 1.0) / 2.0 + t_quad[:-1, None]

    # CubicSpline.__call__ broadcasts: shape (M, ord) input -> (M, ord, D) output.
    dpp_vals = dpp(aff_nodes)                      # (n_quad-1, ord, d)
    speed = np.linalg.norm(dpp_vals, axis=2)       # (n_quad-1, ord)

    # Per-interval Gauss-Legendre quadrature: dt_q[i]/2 * sum_j w_j * speed[i,j]
    interval_int = dt_q * (speed @ w_nodes) / 2.0  # (n_quad-1,)

    Xi_inv = np.concatenate(([0.0], np.cumsum(interval_int)))
    L_mu = Xi_inv[-1]

    # ---- Step 2: PCHIP inverse map Xi: [0,1] -> [0,1] -------------------
    Xi = PchipInterpolator(Xi_inv / L_mu, t_quad)
    dXi = Xi.derivative()

    # ---- Step 3: Evaluate at arc-length-space nodes ----------------------
    if nodes is not None:
        t_re = np.asarray(nodes, dtype=float).ravel()
    else:
        t_re = np.linspace(0, 1, n_re)

    t_mapped = Xi(t_re)
    X_re = pp(t_mapped) / L_mu

    # ---- Step 4: SRVF function handle ------------------------------------
    def srvf(s):
        """Square-root velocity function."""
        s = np.atleast_1d(s)
        t_s = Xi(s)
        dpp_val = dpp(t_s) / L_mu
        dXi_val = dXi(s)[:, np.newaxis]
        dcurve_val = dpp_val * dXi_val
        norms = np.linalg.norm(dcurve_val, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return dcurve_val / norms

    if not full_output:
        return X_re, L_mu, t_re, srvf

    # ---- Step 5: Geometric outputs (normals, curvature) ------------------
    d2pp = dpp.derivative()
    d2Xi = dXi.derivative()

    dXi_vals = dXi(t_re)
    d2Xi_vals = d2Xi(t_re)

    # First derivatives via chain rule: dg/ds = (1/L) * dg/dt * dt/ds
    dg_dt = dpp(t_mapped)
    dx = (1.0 / L_mu) * dg_dt[:, 0] * dXi_vals
    dy = (1.0 / L_mu) * dg_dt[:, 1] * dXi_vals

    # Second derivatives: d2g/ds2 = (1/L) * [d2g/dt2*(dt/ds)^2 + dg/dt*d2t/ds2]
    d2g_dt2 = d2pp(t_mapped)
    ddx = (1.0 / L_mu) * (d2g_dt2[:, 0] * dXi_vals**2 + dg_dt[:, 0] * d2Xi_vals)
    ddy = (1.0 / L_mu) * (d2g_dt2[:, 1] * dXi_vals**2 + dg_dt[:, 1] * d2Xi_vals)

    # Unit normals (rotate tangent 90 degrees clockwise)
    speed_s = np.sqrt(dx**2 + dy**2)
    speed_s[speed_s == 0] = 1  # avoid division by zero
    tangent = np.column_stack([dx, dy]) / speed_s[:, np.newaxis]
    nml = tangent @ np.array([[0, 1], [-1, 0]], dtype=float)

    # Curvature
    kappa = np.abs(dx * ddy - dy * ddx) / speed_s**3

    return ReparamResult(
        X_re=X_re,
        L=L_mu,
        nml=nml,
        kappa=kappa,
        gauge=gauge,
        t_re=t_re,
        srvf=srvf,
    )
