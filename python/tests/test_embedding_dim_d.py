"""
Embedding-dimension generality of the SST pipeline.

The planar (d=2) pipeline historically hard-coded the ambient dimension in a
handful of preallocations and reshapes.  These tests exercise the d=3 path
(open space curves, e.g. geodesic segments traced on a surface) end-to-end
through SRQD -> Grassmannian PGA -> SPD PGA -> reconstruction, and pin the
d=2 behavior so the generalization stays backward compatible.

The underlying math (affine_trans, Gr_log/exp, SPD(d)) was already
dimension-generic; only the array bookkeeping needed to follow d.

Author: Claude Code (for the Stanford-bunny SST experiment)
"""

import numpy as np
import pytest

from evie.planar_curves import srqd, SSTResult, sst_approx
from evie.planar_curves.sst_approx import compute_reconstruction_errors
from evie.grassmannian import Gr_intrinsicmean, Gr_PGA
from evie.spd import SPD_intrinsicmean, SPD_PGA
from evie.mmd.shapemmd import shapemmd
from evie.mmd.mmd import MMDParams


def _space_curve_ensemble(N=14, m=60, seed=0):
    """Ensemble of open helical arcs in R^3 with small per-curve perturbations."""
    rng = np.random.default_rng(seed)
    curves = []
    for _ in range(N):
        t = np.linspace(0.0, 1.5 * np.pi, m)
        a = 1.0 + 0.2 * rng.standard_normal()
        pitch = 0.3 + 0.1 * rng.standard_normal()
        pts = np.column_stack([a * np.cos(t), a * np.sin(t), pitch * t])
        pts = pts + 0.01 * rng.standard_normal((m, 3))
        curves.append(pts)
    return curves


def _chiral_profile(t):
    """The chiral archetype's radius, 1 + 0.55 cos 2t + 0.30 sin(3t + pi/4).

    A helix of constant radius is its own reversal up to a half-turn, so as
    the default (first-curve) reference it would leave the traversal to
    rounding.  Modulating the radius by this profile removes the symmetry.
    """
    return 1 + 0.55 * np.cos(2 * t) + 0.30 * np.sin(3 * t + np.pi / 4)


def test_srqd_d3_output_shapes():
    n_re, N = 80, 14
    curves = _space_curve_ensemble(N=N)
    res = srqd(curves, n_re, stype='natural', n_jobs=1, verbose=False)

    assert res.Xre.shape == (n_re, 3, N)
    assert res.Xstnd.shape == (n_re, 3, N)
    assert res.P.shape == (3, 3, N)
    assert res.R.shape == (3, 3, N)
    assert res.evals.shape == (N, 3)
    assert res.b.shape == (N, 3)
    assert np.all(np.isfinite(res.Xstnd))


def test_grassmannian_pga_d3_basis_shape():
    n_re, N, r = 80, 14, 5
    curves = _space_curve_ensemble(N=N)
    res = srqd(curves, n_re, stype='natural', n_jobs=1, verbose=False)
    X0 = Gr_intrinsicmean(res.Xstnd, verbose=False)
    gr = Gr_PGA(X0, res.Xstnd, r, verbose=False)

    # Tangent vectors live in R^{p*n_re}; basis is (p*n_re, r) with p=3.
    assert X0.shape == (n_re, 3)
    assert gr.U_r.shape == (3 * n_re, r)
    assert gr.gr_coords.shape == (r, N)


def test_spd3_pga_vec_dimension():
    # SPD(3) tangent vectors vectorize to 3*4/2 = 6 components.
    n_re, N = 80, 14
    curves = _space_curve_ensemble(N=N)
    res = srqd(curves, n_re, stype='natural', n_jobs=1, verbose=False)
    P0 = SPD_intrinsicmean(res.P, verbose=False)
    spd = SPD_PGA(P0, res.P, 6, verbose=False)

    assert P0.shape == (3, 3)
    assert spd.U_r.shape[0] == 6
    assert spd.spd_coords.shape == (6, N)


def test_sst_approx_d3_shape_and_convergence():
    n_re, N, r = 80, 14, 8
    curves = _space_curve_ensemble(N=N)
    res = srqd(curves, n_re, stype='natural', n_jobs=1, verbose=False)
    SST = SSTResult(Xre=res.Xre, b=res.b, Xstnd=res.Xstnd, P=res.P, evals=res.evals)
    X0 = Gr_intrinsicmean(SST.Xstnd, verbose=False)
    gr = Gr_PGA(X0, SST.Xstnd, r, verbose=False)
    SST.gr_coords = gr.gr_coords[:r, :]

    SST = sst_approx(SST, X0, gr.U_r, n_jobs=1)
    assert SST.Xapprx.shape == (n_re, 3, N)
    assert np.all(np.isfinite(SST.Xapprx))

    # Reconstruction error must be non-increasing from r=1 to full r
    # (more modes never hurt the mean fit).
    _, err_by_dim = compute_reconstruction_errors(SST, X0, gr.U_r, gr.gr_coords)
    mean_curve = err_by_dim.mean(axis=1)
    assert mean_curve[-1] <= mean_curve[0] + 1e-9


def test_closed_space_curve_rejected():
    # Cyclic Procrustes alignment is planar-only; closed d>2 must raise.
    curves = _space_curve_ensemble(N=6)
    with pytest.raises(NotImplementedError):
        srqd(curves, 60, stype='periodic', n_jobs=1, verbose=False)


def test_shapemmd_d3_end_to_end():
    # The product-manifold MMD pipeline must run on d=3 ensembles: the
    # Grassmannian component cap generalizes to dim Gr(d, n_re) = d*(n_re - d),
    # and the SPD coordinates have length d(d+1)/2 (= 6 for d=3).
    rng = np.random.default_rng(3)

    def helix_ensemble(n, twist):
        out = []
        for _ in range(n):
            t = np.linspace(0, 1.5 * np.pi, 50)
            a = (1 + 0.15 * rng.standard_normal()) * _chiral_profile(t)
            out.append(np.column_stack([a * np.cos(t), a * np.sin(t),
                                        (twist + 0.05 * rng.standard_normal()) * t]))
        return out

    X1, X2 = helix_ensemble(16, 0.30), helix_ensemble(16, 0.55)
    params = MMDParams(sig=-1, shuff=100, stnd=False, alpha=0.05, test='both')
    n_re = 60
    MMD, rslt, tThresh, SST1, SST2, X0, U_r, wit1, wit2 = shapemmd(
        [5, 10], [n_re], X1, X2, params, stype='natural')

    d = 3
    assert SST1.spd_coords.shape[0] == d * (d + 1) // 2   # SPD(3) -> 6 coords
    assert U_r.shape[0] == d * n_re                       # Gr(3, n_re) basis rows
    computed = MMD[~np.isnan(MMD)]
    assert computed.size > 0 and np.all(np.isfinite(computed))


def test_shapemmd_r_cap_is_grassmann_dimension():
    # Components beyond dim Gr(d, n_re) = d*(n_re - d) must be skipped (NaN),
    # and this must reduce to 2*n_re - 4 for planar d=2.
    rng = np.random.default_rng(5)

    def helix_ensemble(n):
        out = []
        for _ in range(n):
            t = np.linspace(0, 1.5 * np.pi, 40)
            rho = _chiral_profile(t)
            out.append(np.column_stack([rho * np.cos(t), rho * np.sin(t),
                                        (0.3 + 0.05 * rng.standard_normal()) * t]))
        return out

    X1, X2 = helix_ensemble(12), helix_ensemble(12)
    n_re, d = 8, 3
    r_cap = d * (n_re - d)                              # = 15
    params = MMDParams(sig=-1, shuff=50, stnd=False, alpha=0.05, test='gr')
    # r just above the cap must be skipped (NaN); r at the cap is computed.
    MMD, *_ = shapemmd([r_cap, r_cap + 1], [n_re], X1, X2, params, stype='natural')
    assert np.isfinite(MMD[0, 0, 0])                   # r = r_cap -> computed
    assert np.isnan(MMD[1, 0, 0])                      # r = r_cap + 1 -> skipped


def test_d2_backward_compatible_shapes():
    # Planar ensemble still produces 2-column output (regression guard).
    rng = np.random.default_rng(1)
    t = np.linspace(0, 2 * np.pi, 100)
    curves = [np.column_stack([np.cos(t), np.sin(t)]) + 0.01 * rng.standard_normal((100, 2))
              for _ in range(8)]
    res = srqd(curves, 120, stype='periodic', n_jobs=1, verbose=False)
    assert res.Xstnd.shape == (120, 2, 8)
    assert res.P.shape == (2, 2, 8)
    assert res.evals.shape == (8, 2)
