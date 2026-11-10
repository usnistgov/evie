"""Tests for minimin_dist and knn_minimin."""

import numpy as np
import pytest

from evie.planar_curves.minimin_dist import minimin_dist
from evie.planar_curves.knn_minimin import knn_minimin


# ---- minimin_dist tests ---------------------------------------------------

class TestMiniminDist:
    """Tests for minimin_dist."""

    def test_brute_separated_sets(self):
        """Two well-separated point sets."""
        S1 = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 0.5]])
        S2 = np.array([[3.0, 0.0], [4.0, 0.0], [3.5, 0.5]])
        d, p1, p2, i1, i2 = minimin_dist(S1, S2, "brute")
        assert d == pytest.approx(2.0, abs=1e-12)
        assert i1 == 1  # (1,0) in S1
        assert i2 == 0  # (3,0) in S2

    def test_hull_matches_brute(self):
        """Hull method produces same result as brute force."""
        rng = np.random.default_rng(42)
        S1 = rng.standard_normal((50, 2))
        S2 = rng.standard_normal((30, 2)) + 3.0
        d_brute, _, _, i1_b, i2_b = minimin_dist(S1, S2, "brute")
        d_hull, _, _, i1_h, i2_h = minimin_dist(S1, S2, "hull")
        assert d_hull == pytest.approx(d_brute, abs=1e-10)

    def test_gabriel_matches_brute(self):
        """Gabriel method produces same result as brute force."""
        rng = np.random.default_rng(7)
        S1 = rng.standard_normal((20, 2))
        S2 = rng.standard_normal((15, 2)) + 2.0
        d_brute, _, _, _, _ = minimin_dist(S1, S2, "brute")
        d_gabriel, _, _, _, _ = minimin_dist(S1, S2, "gabriel")
        assert d_gabriel == pytest.approx(d_brute, abs=1e-10)

    def test_identical_points(self):
        """Distance is zero when sets share a point."""
        S1 = np.array([[0.0, 0.0], [1.0, 1.0]])
        S2 = np.array([[1.0, 1.0], [5.0, 5.0]])
        d, _, _, _, _ = minimin_dist(S1, S2)
        assert d == pytest.approx(0.0, abs=1e-12)

    def test_single_points(self):
        """Each set has one point."""
        S1 = np.array([[0.0, 0.0]])
        S2 = np.array([[3.0, 4.0]])
        d, p1, p2, i1, i2 = minimin_dist(S1, S2)
        assert d == pytest.approx(5.0, abs=1e-12)
        assert i1 == 0
        assert i2 == 0

    def test_invalid_method(self):
        S1 = np.array([[0.0, 0.0]])
        S2 = np.array([[1.0, 1.0]])
        with pytest.raises(ValueError, match="Unknown method"):
            minimin_dist(S1, S2, "bad")

    def test_empty_set_raises(self):
        with pytest.raises(ValueError, match="empty"):
            minimin_dist(np.zeros((0, 2)), np.array([[1.0, 1.0]]))

    def test_wrong_dimension_raises(self):
        with pytest.raises(ValueError, match="must be"):
            minimin_dist(np.array([[1, 2, 3]]), np.array([[1, 2]]))

    def test_returned_points_match_indices(self):
        """p1 and p2 correspond to idx1 and idx2."""
        rng = np.random.default_rng(99)
        S1 = rng.standard_normal((40, 2))
        S2 = rng.standard_normal((25, 2)) + 5.0
        for method in ["brute", "hull", "gabriel"]:
            d, p1, p2, i1, i2 = minimin_dist(S1, S2, method)
            np.testing.assert_array_equal(p1, S1[i1])
            np.testing.assert_array_equal(p2, S2[i2])
            assert d == pytest.approx(np.linalg.norm(p1 - p2), abs=1e-12)


# ---- knn_minimin tests ---------------------------------------------------

def _make_synthetic_curves(N=10, n_re=30, seed=42):
    """Generate N circular curves with random radii and centers."""
    rng = np.random.default_rng(seed)
    theta = np.linspace(0, 2 * np.pi, n_re, endpoint=False)
    curves = np.zeros((n_re, 2, N))
    for i in range(N):
        r = 1.0 + rng.uniform(-0.3, 0.3)
        cx, cy = rng.uniform(-5, 5, 2)
        curves[:, 0, i] = cx + r * np.cos(theta)
        curves[:, 1, i] = cy + r * np.sin(theta)
    return curves


class TestKnnMinimin:
    """Tests for knn_minimin."""

    def test_exhaustive_basic(self):
        """Exhaustive strategy returns correct shapes."""
        curves = _make_synthetic_curves(N=8, n_re=20)
        Cij, dists, adj = knn_minimin(curves, 2, strategy="exhaustive", dist_method="brute")
        assert Cij.shape == (8, 2, 4)
        assert dists.shape == (8, 2)
        assert adj.shape == (8, 2)
        # Distances should be non-negative
        assert np.all(dists >= 0)
        # No self-neighbors
        for i in range(8):
            assert i not in adj[i]

    def test_direct_basic(self):
        """Direct strategy returns correct shapes."""
        curves = _make_synthetic_curves(N=8, n_re=20)
        Cij, dists, adj = knn_minimin(curves, 2, strategy="direct")
        assert Cij.shape == (8, 2, 4)
        assert dists.shape == (8, 2)
        assert adj.shape == (8, 2)
        assert np.all(dists >= 0)

    def test_centers_basic(self):
        """Centers strategy returns correct shapes."""
        curves = _make_synthetic_curves(N=8, n_re=20)
        Cij, dists, adj = knn_minimin(curves, 2, strategy="centers")
        assert Cij.shape == (8, 2, 4)
        assert dists.shape == (8, 2)
        assert adj.shape == (8, 2)
        assert np.all(dists >= 0)

    def test_exhaustive_vs_direct_distances(self):
        """Exhaustive brute and direct should find the same nearest neighbor distances."""
        curves = _make_synthetic_curves(N=6, n_re=30, seed=123)
        _, dists_exh, adj_exh = knn_minimin(curves, 1, strategy="exhaustive", dist_method="brute")
        _, dists_dir, adj_dir = knn_minimin(curves, 1, strategy="direct")
        # The nearest neighbor and distance should match
        np.testing.assert_allclose(dists_exh, dists_dir, atol=1e-10)
        np.testing.assert_array_equal(adj_exh, adj_dir)

    def test_k_equals_N_raises(self):
        curves = _make_synthetic_curves(N=5)
        with pytest.raises(ValueError, match="k=5 must be less"):
            knn_minimin(curves, 5)

    def test_invalid_strategy_raises(self):
        curves = _make_synthetic_curves(N=5)
        with pytest.raises(ValueError, match="Unknown strategy"):
            knn_minimin(curves, 2, strategy="bad")

    def test_wrong_shape_raises(self):
        with pytest.raises(ValueError, match="must be"):
            knn_minimin(np.zeros((5, 3, 10)), 2)

    def test_k1_nearest(self):
        """With k=1, the nearest neighbor distance is the global minimum for each curve."""
        # Place curves at known positions along x-axis
        n_re = 20
        theta = np.linspace(0, 2 * np.pi, n_re, endpoint=False)
        curves = np.zeros((n_re, 2, 4))
        for i, cx in enumerate([0, 3, 7, 20]):
            curves[:, 0, i] = cx + np.cos(theta)
            curves[:, 1, i] = np.sin(theta)

        _, dists, adj = knn_minimin(curves, 1, strategy="exhaustive", dist_method="brute")
        # Curve 0 (center=0) nearest is curve 1 (center=3), gap = 3-2 = 1
        assert adj[0, 0] == 1
        assert dists[0, 0] == pytest.approx(1.0, abs=0.1)

    def test_cij_coordinates_valid(self):
        """Cij coordinates should lie on the respective curves."""
        curves = _make_synthetic_curves(N=6, n_re=50, seed=77)
        Cij, _, adj = knn_minimin(curves, 2, strategy="exhaustive", dist_method="brute")

        for i in range(6):
            for j in range(2):
                ci = Cij[i, j, :2]  # point on curve i
                cj = Cij[i, j, 2:]  # point on curve adj[i,j]
                # ci should be a landmark of curve i
                dists_i = np.linalg.norm(curves[:, :, i] - ci, axis=1)
                assert np.min(dists_i) < 1e-10
                # cj should be a landmark of curve adj[i,j]
                dists_j = np.linalg.norm(curves[:, :, adj[i, j]] - cj, axis=1)
                assert np.min(dists_j) < 1e-10
