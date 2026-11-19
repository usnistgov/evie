"""Chart-free distances: dGr_np, dist_SPD and sst_pdist.

Twins of the MATLAB dGr_np, dist_SPD and sst_pdist.  Agreement between the languages
is gated by matlab/Planar_Curves/check_sst_pdist_parity.m; these tests pin the
Python side against oracles that do not depend on either implementation:
closed-form values, invariances, and the exact geodesic distance that
Gr_PGA already reports (PGAResult.dist).
"""
import warnings

import numpy as np
import pytest

from evie.grassmannian import Gr_intrinsicmean, Gr_PGA, dGr_np
from evie.planar_curves import SSTPdist, srqd, sst_pdist
from evie.spd import dist_SPD


def _ensemble(n=10, n_re=60, seed=3):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 2 * np.pi, 240, endpoint=False)
    curves = []
    for _ in range(n):
        rad = 1 + 0.2 * np.sin(3 * t + rng.uniform(0, 6))
        A = np.eye(2) + 0.3 * rng.standard_normal((2, 2))
        c = np.c_[rad * np.cos(t), 0.7 * rad * np.sin(t)] @ A.T
        curves.append(np.vstack([c, c[:1]]))
    return srqd(curves, n_re, "periodic")


@pytest.fixture(scope="module")
def sst():
    return _ensemble()


# ---- dist_SPD ---------------------------------------------------------------

class TestDistSPD:
    def test_known_values_are_distances_not_squares(self):
        D = np.stack([np.diag([np.e ** 2, 1.0]), np.diag([np.e ** 3, np.e ** 4])], axis=2)
        np.testing.assert_allclose(dist_SPD(np.eye(2), D), [2.0, 5.0], rtol=1e-14)

    def test_single_matrix_input(self):
        assert dist_SPD(np.eye(2), np.diag([np.e, 1.0])).shape == (1,)

    def test_congruence_invariance(self, sst):
        G = np.array([[1.3, 0.4], [-0.2, 0.8]])
        P, Q = sst.P[:, :, 0], sst.P[:, :, 1:]
        GQ = np.einsum("ij,jkn,lk->iln", G, Q, G)
        np.testing.assert_allclose(dist_SPD(G @ P @ G.T, GQ), dist_SPD(P, Q), rtol=1e-12)

    def test_symmetric(self, sst):
        P, Q = sst.P[:, :, 2], sst.P[:, :, 5]
        assert dist_SPD(P, Q)[0] == pytest.approx(dist_SPD(Q, P)[0], rel=1e-12)

    def test_not_positive_definite_refused(self):
        with pytest.raises(ValueError, match="not positive definite"):
            dist_SPD(np.eye(2), np.diag([1.0, -1.0]))


# ---- dGr_np -----------------------------------------------------------------

class TestDGrNp:
    def test_equals_exact_geodesic_distance_from_mean(self, sst):
        """At full rank, PGAResult.dist is the norm of the log map: the exact
        geodesic distance.  Principal angles must reproduce it."""
        X = sst.Xstnd
        X0 = Gr_intrinsicmean(X, verbose=False)
        n_re, p, N = X.shape
        pga = Gr_PGA(X0, X, p * (n_re - p), verbose=False)
        got = np.array([dGr_np(X0, X[:, :, i]) for i in range(N)])
        np.testing.assert_allclose(got, pga.dist, atol=1e-12)

    def test_known_angle(self):
        th = 0.37
        P1 = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
        P2 = np.array([[1.0, 0.0], [0.0, np.cos(th)], [0.0, np.sin(th)]])
        assert dGr_np(P1, P2) == pytest.approx(th, abs=1e-14)

    def test_warns_on_non_orthonormal(self):
        P = np.array([[2.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
        with pytest.warns(RuntimeWarning, match="Grassmannian"):
            dGr_np(P, np.eye(3)[:, :2])

    def test_no_warning_on_srqd_output(self, sst):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            dGr_np(sst.Xstnd[:, :, 0], sst.Xstnd[:, :, 1])

    def test_shape_mismatch_refused(self):
        with pytest.raises(ValueError):
            dGr_np(np.eye(4)[:, :2], np.eye(5)[:, :2])


# ---- sst_pdist --------------------------------------------------------------

class TestSSTPdist:
    def test_matches_the_primitives(self, sst):
        r = sst_pdist(sst)
        assert isinstance(r, SSTPdist)
        N = sst.Xstnd.shape[2]
        for i, j in [(0, 1), (2, 7), (5, 9)]:
            assert r.dGr[i, j] == pytest.approx(
                dGr_np(sst.Xstnd[:, :, i], sst.Xstnd[:, :, j]), abs=1e-12)
        np.testing.assert_allclose(r.dSPD[3], dist_SPD(sst.P[:, :, 3], sst.P), atol=1e-12)
        assert r.dGr.shape == r.dSPD.shape == r.dProd.shape == (N, N)

    def test_self_comparison_symmetric_zero_diagonal(self, sst):
        r = sst_pdist(sst)
        for M in (r.dGr, r.dSPD, r.dProd):
            assert np.array_equal(M, M.T)
            assert np.all(np.diag(M) == 0)

    def test_block_of_rows_equals_the_full_rows(self, sst):
        full = sst_pdist(sst)
        rows = np.arange(3, 7)
        part = sst_pdist(sst.subset(rows), sst)
        off = np.ones_like(part.dGr, dtype=bool)
        off[np.arange(4), rows] = False          # the full matrix zeroes these
        np.testing.assert_allclose(part.dGr[off], full.dGr[rows][off], atol=1e-13)
        np.testing.assert_allclose(part.dSPD[off], full.dSPD[rows][off], atol=1e-13)

    def test_blocking_does_not_change_values(self, sst, monkeypatch):
        """The Grassmannian GEMM is blocked by row; a one-row block must give
        the same numbers as the default."""
        import sys
        mod = sys.modules["evie.planar_curves.sst_pdist"]   # the module, not the function
        ref = sst_pdist(sst).dGr
        monkeypatch.setattr(mod, "_BLOCK_ELEMS", 1)
        np.testing.assert_allclose(sst_pdist(sst).dGr, ref, atol=1e-14)

    def test_invariant_to_the_span_representative(self, sst):
        """The Grassmannian identifies a curve with its span: any invertible
        mixing of Xstnd's columns leaves dGr unchanged."""
        G = np.array([[2.0, 0.3], [-0.5, 0.7]])
        mixed = {"Xstnd": np.einsum("nki,kl->nli", sst.Xstnd, G), "P": sst.P}
        got, ref = sst_pdist(mixed, sst).dGr, sst_pdist(sst, sst).dGr
        off = ~np.eye(got.shape[0], dtype=bool)
        np.testing.assert_allclose(got[off], ref[off], atol=1e-12)
        # Each curve against its own span: zero up to the documented arccos
        # floor (cosines within rounding of 1 resolve only to ~1e-8).
        assert np.all(np.diag(got) < 1e-7)

    def test_weights_reproduce_the_radius_normalization(self, sst):
        r = sst_pdist(sst)
        a, b = 1 / r.dGr.max() ** 2, 1 / r.dSPD.max() ** 2
        w = sst_pdist(sst, weights=(a, b))
        expect = np.sqrt((r.dGr / r.dGr.max()) ** 2 + (r.dSPD / r.dSPD.max()) ** 2)
        np.testing.assert_allclose(w.dProd, expect, rtol=1e-12)
        assert w.weights == (a, b)

    def test_default_is_the_unweighted_product(self, sst):
        r = sst_pdist(sst)
        np.testing.assert_allclose(r.dProd, np.hypot(r.dGr, r.dSPD), rtol=1e-14)

    def test_accepts_a_mapping(self, sst):
        r = sst_pdist({"Xstnd": sst.Xstnd, "P": sst.P})
        np.testing.assert_array_equal(r.dGr, sst_pdist(sst).dGr)

    @pytest.mark.parametrize("weights", [(0, 0), (-1, 1), (np.nan, 1)])
    def test_bad_weights_refused(self, sst, weights):
        with pytest.raises(ValueError, match="weights"):
            sst_pdist(sst, weights=weights)

    def test_mixed_closure_refused(self, sst):
        open_like = {"Xstnd": sst.Xstnd, "P": sst.P}

        class Open:
            Xstnd, P, closed = sst.Xstnd, sst.P, False
        with pytest.raises(ValueError, match="closed"):
            sst_pdist(sst, Open())
        sst_pdist(sst, open_like)                 # closure unknown: allowed

    def test_mismatched_shapes_refused(self, sst):
        other = _ensemble(n=3, n_re=40)
        with pytest.raises(ValueError, match="n_re"):
            sst_pdist(sst, other)

    def test_missing_field_is_a_clear_error(self):
        with pytest.raises(TypeError, match="Xstnd"):
            sst_pdist(object())
