"""
Integral Betti score -- ``evie.tda.betti_integral_score``.

Reduces a two-parameter beta_1 count surface to one scalar per sample so a
collection can be ranked.  All tests are skipped when the [tda] extra is not
installed; CI runs them only in the tda-extra job.

**What this file is really guarding.** The score is a double integral over an
(epsilon, sublevel) domain, so it is comparable across samples *only* on a
shared grid, and the trapezoid rule silently returns nonsense on an unsorted
abscissa.  Both are pinned below, because both fail quietly rather than loudly.

Author: Claude Code
"""

import numpy as np
import pytest

pytest.importorskip("gudhi", reason="[tda] extra not installed")


def _ring(n=40, radius=2.0, seed=0):
    """Exact circle -- one long-lived H1 class."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([radius * np.cos(t), radius * np.sin(t)])


def _blob(n=40, seed=1):
    """Gaussian blob -- no persistent 1-cycle worth the name."""
    rng = np.random.default_rng(seed)
    return rng.normal(scale=0.4, size=(n, 2))


def _surface(points, dProd=None, **kw):
    """Bifiltration whose every sublevel keeps every point.

    ``dProd = 0`` with strictly positive ``lvls`` makes ``dProd <= lvl`` true
    everywhere, so the ring stays whole at each sublevel.  The percentile
    defaults would instead select a *prefix* of the points -- an arc, not a
    loop -- and there would be no H1 class to measure at all.  Sublevel
    selection itself is already covered by ``test_tda.py::TestBifiltration``.
    """
    from evie.tda import betti_count_surface
    if dProd is None:
        dProd = np.zeros(len(points))
    kw.setdefault("lvls", np.linspace(0.5, 1.0, 6))
    kw.setdefault("n_eps", 40)
    return betti_count_surface(points, dProd, **kw)


class TestBettiIntegralScore:
    def test_ring_scores_positive_and_finite(self):
        from evie.tda import betti_integral_score
        sc = betti_integral_score(_surface(_ring()))
        assert np.isfinite(sc.score)
        assert sc.score > 0, "a ring must carry measurable H1 mass"
        assert sc.peak_eps > 0

    def test_ring_outscores_a_shapeless_blob(self):
        """The ranking claim, on the same grid for both."""
        from evie.tda import betti_count_surface, betti_integral_score
        ring, blob = _ring(), _blob()
        eps = np.linspace(0, 6.0, 40)
        lvls = np.linspace(0.2, 1.0, 6)
        s_ring = betti_integral_score(
            betti_count_surface(ring, np.linspace(0, 1, len(ring)),
                                eps=eps, lvls=lvls))
        s_blob = betti_integral_score(
            betti_count_surface(blob, np.linspace(0, 1, len(blob)),
                                eps=eps, lvls=lvls))
        assert s_ring.score > s_blob.score

    def test_min_persistence_is_monotone_non_increasing(self):
        from evie.tda import betti_integral_score
        surf = _surface(_ring())
        scores = [betti_integral_score(surf, min_persistence=m).score
                  for m in (0.0, 0.25, 0.5, 1.0, 10.0)]
        for a, b in zip(scores, scores[1:]):
            assert b <= a + 1e-9, f"cutoff raised the score: {scores}"
        assert scores[-1] == 0.0, "an absurd cutoff must drop every bar"

    def test_min_persistence_rejects_negative(self):
        from evie.tda import betti_integral_score
        with pytest.raises(ValueError, match="min_persistence"):
            betti_integral_score(_surface(_ring()), min_persistence=-1.0)

    def test_infinite_bars_survive_the_cutoff(self):
        """inf - b = inf, so a truncated cycle is the LONGEST-lived, not the
        shortest.  Filtering it out would repeat the drop_infinite regression."""
        from evie.tda import betti_integral_score
        # Ceiling well below the ring's death radius -> its bar is right-infinite.
        surf = _surface(_ring(radius=3.0), max_filtration=1.5)
        assert surf.max_filtration == pytest.approx(1.5)
        sc = betti_integral_score(surf, min_persistence=0.9)
        assert sc.n_infinite > 0, "fixture did not produce a truncated cycle"
        assert sc.score > 0, "an aggressive cutoff deleted the infinite bars"

    def test_converged_flag_fires_on_truncation(self):
        from evie.tda import betti_integral_score
        truncated = betti_integral_score(_surface(_ring(radius=3.0),
                                                  max_filtration=1.5))
        assert truncated.converged is False
        assert truncated.n_infinite > 0

    def test_converged_flag_clear_on_a_generous_window(self):
        from evie.tda import betti_integral_score
        sc = betti_integral_score(_surface(_ring(radius=2.0),
                                           max_filtration=30.0))
        assert sc.converged is True, "surface should turn over well inside 30"

    def test_score_converges_under_eps_refinement(self):
        """It is an integral, so refining the quadrature grid must settle."""
        from evie.tda import betti_count_surface, betti_integral_score
        ring = _ring()
        dProd = np.linspace(0, 1, len(ring))
        lvls = np.linspace(0.2, 1.0, 6)
        vals = []
        for n_eps in (50, 100, 200, 400):
            eps = np.linspace(0, 6.0, n_eps)
            vals.append(betti_integral_score(
                betti_count_surface(ring, dProd, eps=eps, lvls=lvls)).score)
        # successive differences must shrink toward zero
        d1, d2 = abs(vals[1] - vals[0]), abs(vals[3] - vals[2])
        assert d2 < d1, f"not converging: {vals}"
        assert abs(vals[3] - vals[2]) < 0.02 * abs(vals[3])

    def test_unsorted_eps_grid_gives_the_same_score(self):
        """The trap: trapezoid on an unsorted abscissa can even go negative.

        betti_count_surface explicitly permits an unsorted eps grid, so the
        score must sort before integrating rather than trusting the caller.
        """
        from evie.tda import betti_count_surface, betti_integral_score
        ring = _ring()
        dProd = np.linspace(0, 1, len(ring))
        lvls = np.linspace(0.2, 1.0, 6)
        eps = np.linspace(0, 6.0, 40)
        rng = np.random.default_rng(7)
        shuffled = eps[rng.permutation(len(eps))]

        ordered = betti_integral_score(
            betti_count_surface(ring, dProd, eps=eps, lvls=lvls))
        jumbled = betti_integral_score(
            betti_count_surface(ring, dProd, eps=shuffled, lvls=lvls))
        assert jumbled.score == pytest.approx(ordered.score, rel=1e-12)
        assert jumbled.score > 0

    def test_betti_cap_does_not_truncate_the_score(self):
        """A cap is a display device; the score reads the raw intervals."""
        from evie.tda import betti_count_surface, betti_integral_score
        ring, dProd = _ring(), np.linspace(0, 1, 40)
        eps, lvls = np.linspace(0, 6.0, 40), np.linspace(0.2, 1.0, 6)
        plain = betti_count_surface(ring, dProd, eps=eps, lvls=lvls)
        capped = betti_count_surface(ring, dProd, eps=eps, lvls=lvls, betti_cap=1)
        assert capped.betti_surface.max() <= 1
        assert (betti_integral_score(capped).score
                == pytest.approx(betti_integral_score(plain).score))

    def test_degenerate_grid_raises(self):
        from evie.tda import betti_count_surface, betti_integral_score
        ring = _ring()
        surf = betti_count_surface(ring, np.linspace(0, 1, len(ring)),
                                   eps=np.array([0.0, 1.0]),
                                   lvls=np.array([1.0]))
        with pytest.raises(ValueError, match="at least 2 points"):
            betti_integral_score(surf)

    def test_public_surface(self):
        import evie.tda as tda
        for name in ("betti_integral_score", "BettiScore"):
            assert name in tda.__all__
            assert hasattr(tda, name)


class TestPolygonCentroid:
    """Promoted out of notebook 07 so the notebook and the ranking script
    share one implementation."""

    def test_unit_square(self):
        from evie.planar_curves import polygon_centroid
        sq = np.array([[0.0, 0], [1, 0], [1, 1], [0, 1]])
        assert polygon_centroid(sq) == pytest.approx([0.5, 0.5])

    def test_area_centroid_differs_from_vertex_mean(self):
        """The reason it is not just curve.mean(axis=0): uneven vertex spacing
        drags the vertex mean, and traced contours are always uneven."""
        from evie.planar_curves import polygon_centroid
        sq = np.array([[0.0, 0], [0.25, 0], [0.5, 0], [0.75, 0],
                       [1, 0], [1, 1], [0, 1]])
        assert polygon_centroid(sq) == pytest.approx([0.5, 0.5], abs=1e-12)
        assert abs(sq.mean(axis=0)[1] - 0.5) > 0.1

    def test_winding_direction_does_not_matter(self):
        from evie.planar_curves import polygon_centroid
        sq = np.array([[0.0, 0], [1, 0], [1, 1], [0, 1]])
        assert polygon_centroid(sq) == pytest.approx(polygon_centroid(sq[::-1]))

    def test_degenerate_polygon_falls_back_to_vertex_mean(self):
        from evie.planar_curves import polygon_centroid
        line = np.array([[0.0, 0], [1, 1], [2, 2]])
        assert polygon_centroid(line) == pytest.approx([1.0, 1.0])

    def test_translation_equivariant(self):
        from evie.planar_curves import polygon_centroid
        rng = np.random.default_rng(3)
        t = np.linspace(0, 2 * np.pi, 17, endpoint=False)
        poly = np.column_stack([np.cos(t), 0.6 * np.sin(t)])
        shift = rng.normal(size=2) * 10
        assert (polygon_centroid(poly + shift)
                == pytest.approx(polygon_centroid(poly) + shift))
