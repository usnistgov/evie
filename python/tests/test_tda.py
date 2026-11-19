"""Smoke tests for evie.tda — import, compute persistence, measure distances.

All tests are skipped when the [tda] extra is not installed.  CI only runs
them in the tda-extra job; the base-install job skips the whole file.
"""

import numpy as np
import pytest

tda = pytest.importorskip("gudhi", reason="[tda] extra not installed")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _circle_cloud(n: int = 80, noise: float = 0.05) -> np.ndarray:
    """Point cloud sampled near the unit circle in R^2."""
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = np.column_stack([np.cos(theta), np.sin(theta)])
    rng = np.random.default_rng(0)
    return pts + rng.normal(0, noise, pts.shape)


def _disk_scalar(size: int = 30) -> np.ndarray:
    """2-D scalar field: distance from the center of a square grid."""
    yy, xx = np.ogrid[:size, :size]
    centre = size / 2
    return np.sqrt((xx - centre) ** 2 + (yy - centre) ** 2)


# ---------------------------------------------------------------------------
# persistence.py
# ---------------------------------------------------------------------------

class TestRipsPersistence:
    def test_gudhi_backend_returns_simplex_tree(self):
        from evie.tda.persistence import rips_persistence
        pts = _circle_cloud()
        st = rips_persistence(pts, max_dim=2, backend="gudhi")
        import gudhi
        assert isinstance(st, gudhi.SimplexTree)

    def test_h1_loop_detected_on_circle(self):
        from evie.tda.persistence import rips_persistence
        pts = _circle_cloud(n=80)
        st = rips_persistence(pts, max_dim=2)
        h1 = [(b, d) for (dim, (b, d)) in st.persistence() if dim == 1 and d - b > 0.5]
        assert len(h1) >= 1, "Expected at least one persistent H_1 class on a circle"

    def test_ripser_backend(self):
        pytest.importorskip("ripser", reason="ripser not installed")
        from evie.tda.persistence import rips_persistence
        pts = _circle_cloud()
        result = rips_persistence(pts, max_dim=1, backend="ripser")
        assert "dgms" in result
        assert len(result["dgms"]) == 2   # H_0, H_1


class TestCubicalPersistence:
    def test_returns_cubical_complex(self):
        from evie.tda.persistence import cubical_persistence
        import gudhi
        field = _disk_scalar()
        cc = cubical_persistence(field)
        assert isinstance(cc, gudhi.CubicalComplex)

    def test_singleton_dim_squeezed(self):
        from evie.tda.persistence import cubical_persistence
        field = _disk_scalar(20)[:, :, np.newaxis]  # (H, W, 1)
        cubical_persistence(field)  # should not raise


# ---------------------------------------------------------------------------
# distances.py
# ---------------------------------------------------------------------------

class TestDistances:
    def _two_diagrams(self):
        pts1 = _circle_cloud(n=60)
        pts2 = _circle_cloud(n=60, noise=0.15)
        from evie.tda.persistence import rips_persistence
        st1 = rips_persistence(pts1, max_dim=1)
        st2 = rips_persistence(pts2, max_dim=1)
        diag1 = np.array([[b, d] for (dim, (b, d)) in st1.persistence()
                          if dim == 1 and not np.isinf(d)])
        diag2 = np.array([[b, d] for (dim, (b, d)) in st2.persistence()
                          if dim == 1 and not np.isinf(d)])
        return diag1, diag2

    def test_wasserstein_non_negative(self):
        pytest.importorskip("persim", reason="persim not installed")
        from evie.tda.distances import wasserstein
        d1, d2 = self._two_diagrams()
        assert wasserstein(d1, d2) >= 0

    def test_bottleneck_self_distance_zero(self):
        from evie.tda.distances import bottleneck
        d1, _ = self._two_diagrams()
        assert bottleneck(d1, d1) == pytest.approx(0.0, abs=1e-6)

    def test_bottleneck_known_values(self):
        """Pin actual distances, not just d(x, x) == 0.

        A self-distance test passes for any implementation that mangles both
        inputs identically, which is exactly how a .ravel() bug survived here:
        it returned 2.0 for the first case below, where the answer is 0.5.
        """
        from evie.tda.distances import bottleneck

        # One off-diagonal point each. Matching them costs max(|1-3|,|2-4|)=2;
        # sending both to the diagonal costs max(0.5, 0.5)=0.5. So 0.5 wins.
        assert bottleneck(np.array([[1.0, 2.0]]),
                          np.array([[3.0, 4.0]])) == pytest.approx(0.5)

        # Shifting a single death by 0.1, plus a near-diagonal point that is
        # cheaper to delete than to match.
        a = np.array([[0.0, 5.0], [1.0, 1.2]])
        b = np.array([[0.0, 5.1]])
        assert bottleneck(a, b) == pytest.approx(0.1, abs=1e-9)

    def test_bottleneck_agrees_with_gudhi_directly(self):
        """Our wrapper must not transform the diagrams on the way through."""
        gd = pytest.importorskip("gudhi")
        from evie.tda.distances import bottleneck
        rng = np.random.default_rng(0)
        for _ in range(5):
            b1 = rng.uniform(0, 1, (6, 1)); d1 = b1 + rng.uniform(0.01, 1, (6, 1))
            b2 = rng.uniform(0, 1, (4, 1)); d2 = b2 + rng.uniform(0.01, 1, (4, 1))
            A = np.hstack([b1, d1])
            B = np.hstack([b2, d2])
            assert bottleneck(A, B) == pytest.approx(
                gd.bottleneck_distance(A, B), rel=1e-12
            )

    def test_distance_matrix_shape(self):
        pytest.importorskip("persim", reason="persim not installed")
        from evie.tda.persistence import rips_persistence
        from evie.tda.distances import distance_matrix, wasserstein
        clouds = [_circle_cloud(n=30 + 10 * i) for i in range(4)]
        diags = []
        for pts in clouds:
            st = rips_persistence(pts, max_dim=1)
            diags.append(np.array([[b, d] for (dim, (b, d)) in st.persistence()
                                   if dim == 1 and not np.isinf(d)]))
        D = distance_matrix(diags, metric=wasserstein)
        assert D.shape == (4, 4)
        assert np.allclose(D, D.T)
        assert np.all(np.diag(D) == pytest.approx(0.0, abs=1e-5))


# ---------------------------------------------------------------------------
# merge_tree.py
# ---------------------------------------------------------------------------

class TestMergeTree:
    def test_profile_returns_list(self):
        from evie.tda.merge_tree import persistence_profile
        profile = persistence_profile(_disk_scalar(20).ravel())
        assert isinstance(profile, list)

    def test_profile_non_empty_on_structured_field(self):
        from evie.tda.merge_tree import persistence_profile
        x = np.linspace(0, 4 * np.pi, 100)
        profile = persistence_profile(np.sin(x))
        assert len(profile) > 0

    def test_each_segment_is_list_of_pairs(self):
        from evie.tda.merge_tree import persistence_profile
        profile = persistence_profile(np.array([0.0, 1.0, 0.5, 2.0, 0.3]))
        for seg in profile:
            for pt in seg:
                assert len(pt) == 2


# ---------------------------------------------------------------------------
# mapper.py
# ---------------------------------------------------------------------------

class TestMapper:
    def test_run_mapper_returns_graph_and_mapper(self):
        pytest.importorskip("kmapper", reason="kmapper not installed")
        from evie.tda.mapper import run_mapper
        rng = np.random.default_rng(42)
        pts = rng.standard_normal((120, 3))
        graph, mapper = run_mapper(pts, n_cubes=5, overlap=0.2)
        assert isinstance(graph, dict)
        assert "nodes" in graph


# ---------------------------------------------------------------------------
# __init__.py public surface
# ---------------------------------------------------------------------------

class TestPublicSurface:
    def test_top_level_imports(self):
        import evie.tda as tda
        for name in [
            "rips_persistence", "cubical_persistence",
            "persistence_pairs", "plot_persistence_diagram", "plot_barcode",
            "wasserstein", "bottleneck", "distance_matrix", "cluster_diagrams",
            "run_mapper", "persistence_profile",
            "BifiltrationResult", "betti_count_surface",
            "betti_surface_from_intervals", "plot_betti_surface",
        ]:
            assert hasattr(tda, name), f"evie.tda missing: {name}"


# ---------------------------------------------------------------------------
# bifiltration.py
# ---------------------------------------------------------------------------

class TestBifiltration:
    def _data(self, n=80, seed=0):
        rng = np.random.default_rng(seed)
        centroids = rng.uniform(0, 200, (n, 2))
        dProd = rng.uniform(0, 1, n)
        return centroids, dProd

    def test_basic_shape(self):
        from evie.tda import betti_count_surface
        c, d = self._data()
        r = betti_count_surface(c, d, n_lvls=6, n_eps=20)
        assert r.betti_surface.shape == (20, 6)
        assert len(r.n_grains) == 6
        assert len(r.intervals) == 6

    def test_n_grains_monotone(self):
        from evie.tda import betti_count_surface
        c, d = self._data()
        r = betti_count_surface(c, d, n_lvls=8, n_eps=10)
        # Each sublevel ⊇ previous (monotone inclusion)
        assert np.all(np.diff(r.n_grains) >= 0)

    def test_surface_non_negative(self):
        from evie.tda import betti_count_surface
        c, d = self._data()
        r = betti_count_surface(c, d, n_lvls=6, n_eps=15)
        assert np.all(r.betti_surface >= 0)

    def test_betti_cap_applied(self):
        from evie.tda import betti_count_surface
        c, d = self._data(n=200)
        r = betti_count_surface(c, d, n_lvls=6, n_eps=20, betti_cap=2)
        assert r.betti_surface.max() <= 2

    @staticmethod
    def _ring(n=24, radius=2.0):
        """A clean 1-cycle: born ~0.52, dies ~3.46 (well past a short grid)."""
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        return np.c_[radius * np.cos(t), radius * np.sin(t)]

    def test_truncated_cycle_still_counted(self):
        """Regression: a loop alive at the top of the eps grid must be counted.

        The Rips complex is truncated at eps[-1], so a cycle that has not
        closed by then is reported with death=inf.  It is nonetheless alive
        across the whole queried window.  Dropping it (the old default)
        reported beta_1 = 0 for a literal circle.
        """
        from evie.tda.bifiltration import _h1_intervals, _count_alive

        ring = self._ring()
        eps = np.linspace(0, 1.5, 4)          # tops out below the death radius

        # Ground truth from an UNtruncated filtration (no inf bars can arise).
        reference = _count_alive(_h1_intervals(ring, 100.0), eps)
        assert reference.tolist() == [0, 0, 1, 1]

        truncated = _count_alive(_h1_intervals(ring, float(eps[-1])), eps)
        assert truncated.tolist() == reference.tolist()

        # Discarding infinite bars loses the cycle entirely.
        dropped = _count_alive(
            _h1_intervals(ring, float(eps[-1]), drop_infinite=True), eps
        )
        assert dropped.tolist() == [0, 0, 0, 0]
        assert np.all(dropped <= truncated)
        assert truncated.sum() > dropped.sum()

    def test_drop_infinite_undercounts_surface(self):
        """Same defect through the public surface API, not just the helpers."""
        from evie.tda import betti_count_surface

        ring = self._ring()
        # Every sublevel keeps the whole ring, so each one contains the loop.
        d = np.zeros(len(ring))
        eps = np.linspace(0, 1.5, 4)

        keep = betti_count_surface(ring, d, lvls=np.array([0.0, 0.5]), eps=eps)
        drop = betti_count_surface(
            ring, d, lvls=np.array([0.0, 0.5]), eps=eps, drop_infinite=True
        )
        assert keep.betti_surface.max() == 1
        assert drop.betti_surface.max() == 0
        assert np.all(keep.betti_surface >= drop.betti_surface)

    def test_explicit_grids(self):
        from evie.tda import betti_count_surface
        c, d = self._data()
        lvls = np.linspace(d.min(), d.max(), 5)
        eps  = np.linspace(0, 150, 25)
        r = betti_count_surface(c, d, lvls=lvls, eps=eps)
        assert r.betti_surface.shape == (25, 5)

    def test_recompute_from_intervals(self):
        from evie.tda import betti_count_surface, betti_surface_from_intervals
        c, d = self._data()
        # Pin the truncation so the refinement below stays inside it.
        r = betti_count_surface(c, d, n_lvls=6, eps=np.linspace(0, 200, 20))
        assert r.max_filtration == 200.0
        eps_fine = np.linspace(0, 200, 40)          # refines, does not extend
        r2 = betti_surface_from_intervals(r, eps=eps_fine)
        assert r2.betti_surface.shape == (40, 6)
        # Intervals unchanged, and the validity domain travels with them
        assert len(r2.intervals) == len(r.intervals)
        assert r2.max_filtration == r.max_filtration

    def test_recompute_past_max_filtration_raises(self):
        """Cached intervals carry no information past their truncation radius."""
        from evie.tda import betti_count_surface, betti_surface_from_intervals
        c, d = self._data()
        r = betti_count_surface(c, d, n_lvls=4, eps=np.linspace(0, 100, 10))
        with pytest.raises(ValueError, match="past the radius"):
            betti_surface_from_intervals(r, eps=np.linspace(0, 250, 20))

    def test_unsorted_eps_truncates_at_the_true_maximum(self):
        """max_filtration must be max(eps), not eps[-1].

        An explicitly-supplied grid need not be sorted. Truncating at the last
        element would leave bars marked inf that then get counted alive past
        the radius actually computed.
        """
        from evie.tda import betti_count_surface
        ring = self._ring()
        d = np.zeros(len(ring))
        ordered = np.linspace(0, 1.5, 4)
        shuffled = ordered[[2, 0, 3, 1]]        # same values, eps[-1] != max

        r_ord = betti_count_surface(ring, d, lvls=np.array([0.0]), eps=ordered)
        r_shuf = betti_count_surface(ring, d, lvls=np.array([0.0]), eps=shuffled)

        assert r_shuf.max_filtration == r_ord.max_filtration == 1.5
        # Counts must follow the eps values, whatever order they arrive in.
        remap = {round(float(e), 9): int(c)
                 for e, c in zip(r_shuf.eps, r_shuf.betti_surface[:, 0])}
        for e, c in zip(r_ord.eps, r_ord.betti_surface[:, 0]):
            assert remap[round(float(e), 9)] == int(c)

    def test_recompute_chained_keeps_domain(self):
        """A second chained recompute compares against the true ceiling.

        Guards the reason max_filtration is a stored field rather than being
        re-derived from eps[-1]: the intermediate result narrows eps, and a
        re-derived ceiling would then falsely reject a valid regrid.
        """
        from evie.tda import betti_count_surface, betti_surface_from_intervals
        c, d = self._data()
        r = betti_count_surface(c, d, n_lvls=4, eps=np.linspace(0, 200, 10))
        narrow = betti_surface_from_intervals(r, eps=np.linspace(0, 50, 10))
        widened = betti_surface_from_intervals(narrow, eps=np.linspace(0, 200, 10))
        assert widened.betti_surface.shape == (10, 4)
        assert widened.max_filtration == 200.0

    def test_bad_centroids_raises(self):
        from evie.tda import betti_count_surface
        with pytest.raises(ValueError, match="centroids must be"):
            betti_count_surface(np.ones((10, 3)), np.ones(10))

    def test_mismatched_lengths_raises(self):
        from evie.tda import betti_count_surface
        with pytest.raises(ValueError, match="dProd must be 1-D"):
            betti_count_surface(np.ones((10, 2)), np.ones(8))
