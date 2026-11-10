"""
Robust persistent-bar filtering and the per-area Betti score.

``persistent_intervals`` keeps a finite bar when its lifetime reaches
``median + k * scale * MAD`` of its own set's finite lifetimes, and always keeps
right-infinite bars.  The tests pin the threshold against hand-computed values
and against SciPy's independent ``median_abs_deviation``, and check the two
properties a filter like this can quietly lose: infinite bars neither vanish
nor move the threshold, and ``filter_persistent`` thresholds each sublevel on
its OWN bars rather than on a pool.

No gudhi needed: the surfaces here are built from intervals directly.

Author: Claude Code
"""

import numpy as np
import pytest

from evie.tda import (
    BifiltrationResult,
    betti_integral_score,
    betti_surface_from_intervals,
    filter_persistent,
    persistent_intervals,
)

INF = np.inf


def _bars(lifetimes, birth=0.0):
    return np.array([[birth, birth + t] for t in lifetimes], dtype=float)


class TestPersistentIntervals:

    def test_hand_computed_threshold(self):
        # lifetimes 1,2,3,4,100: median 3, absolute deviations 2,1,0,1,97 ->
        # MAD 1, threshold 3 + 3 * 1.4826 * 1 = 7.4478: only the 100 survives.
        got = persistent_intervals(_bars([1, 2, 3, 4, 100]))
        np.testing.assert_array_equal(got, _bars([100]))

    def test_k_and_scale_move_the_threshold_as_documented(self):
        bars = _bars([1, 2, 3, 4, 100])
        # k = 0: the threshold is the median itself.
        np.testing.assert_array_equal(persistent_intervals(bars, k=0.0), _bars([3, 4, 100]))
        # scale = 1, k = 1: threshold 3 + 1 = 4.
        np.testing.assert_array_equal(
            persistent_intervals(bars, k=1.0, scale=1.0), _bars([4, 100]))

    def test_matches_scipy_robust_sigma(self):
        stats = pytest.importorskip("scipy.stats")
        rng = np.random.default_rng(0)
        births = rng.uniform(0, 50, 200)
        life = rng.gamma(2.0, 3.0, 200)
        bars = np.column_stack([births, births + life])
        sigma = stats.median_abs_deviation(life, scale="normal")
        expect = bars[life >= np.median(life) + 3.0 * sigma]
        # scale="normal" divides by Phi^-1(3/4) = 0.67449, i.e. multiplies by
        # 1.48260; the default constant matches it to its printed precision.
        got = persistent_intervals(bars)
        np.testing.assert_array_equal(got, expect)

    def test_infinite_bars_are_kept_and_do_not_move_the_threshold(self):
        finite = _bars([1, 2, 3, 4, 100])
        with_inf = np.vstack([finite, [[5.0, INF], [0.5, INF]]])
        got = persistent_intervals(with_inf)
        assert np.sum(~np.isfinite(got[:, 1])) == 2
        np.testing.assert_array_equal(got[np.isfinite(got[:, 1])], _bars([100]))

    def test_only_infinite_bars_returns_them_all(self):
        bars = np.array([[1.0, INF], [2.0, INF]])
        np.testing.assert_array_equal(persistent_intervals(bars), bars)

    def test_empty_input(self):
        assert persistent_intervals(np.empty((0, 2))).shape == (0, 2)

    def test_zero_mad_falls_back_to_the_median(self):
        # Three of four lifetimes equal: MAD = 0, threshold = median = 2.
        got = persistent_intervals(_bars([2, 2, 2, 5, 1]))
        np.testing.assert_array_equal(got, _bars([2, 2, 2, 5]))

    def test_order_is_preserved(self):
        # lifetimes 100, 2, 197, 3, 4, 5: median 4.5, MAD 2.0, threshold
        # 4.5 + 3 * 1.4826 * 2 = 13.4 -> rows 0 and 2, in that order.
        bars = np.array([[0, 100], [1, 3], [3, 200], [4, 7], [5, 9], [6, 11]], float)
        got = persistent_intervals(bars)
        np.testing.assert_array_equal(got, bars[[0, 2]])

    def test_negative_parameters_raise(self):
        with pytest.raises(ValueError):
            persistent_intervals(_bars([1, 2]), k=-1.0)
        with pytest.raises(ValueError):
            persistent_intervals(_bars([1, 2]), scale=-1.0)


def _result(intervals, eps, lvls=None):
    eps = np.asarray(eps, dtype=float)
    lvls = np.arange(len(intervals), dtype=float) if lvls is None else np.asarray(lvls, float)
    seed = BifiltrationResult(
        betti_surface=np.zeros((len(eps), len(lvls)), dtype=int),
        lvls=lvls, eps=eps, n_grains=np.full(len(lvls), 10),
        intervals=[np.asarray(i, float).reshape(-1, 2) for i in intervals],
        max_filtration=float(eps.max()),
    )
    return betti_surface_from_intervals(seed)    # a consistently counted surface


class TestFilterPersistent:

    def test_threshold_is_per_sublevel(self):
        # A lifetime-5 bar is long among short bars (sublevel 0) and short
        # among long ones (sublevel 1), so it survives only in the first.
        short = np.vstack([_bars([1, 1, 2, 2, 1]), [[10.0, 15.0]]])
        long_ = np.vstack([_bars([20, 30, 40, 50, 60]), [[10.0, 15.0]]])
        res = filter_persistent(_result([short, long_], np.linspace(0, 100, 21)))
        assert [10.0, 15.0] in res.intervals[0].tolist()
        assert [10.0, 15.0] not in res.intervals[1].tolist()

    def test_surface_is_recounted_and_metadata_kept(self):
        eps = np.linspace(0, 100, 21)
        src = _result([_bars([1, 2, 3, 4, 100]), np.array([[3.0, INF]])], eps, lvls=[0.2, 0.7])
        res = filter_persistent(src)
        expect = betti_surface_from_intervals(
            BifiltrationResult(src.betti_surface, src.lvls, src.eps, src.n_grains,
                               [persistent_intervals(i) for i in src.intervals],
                               src.max_filtration))
        np.testing.assert_array_equal(res.betti_surface, expect.betti_surface)
        np.testing.assert_array_equal(res.lvls, src.lvls)
        np.testing.assert_array_equal(res.eps, src.eps)
        np.testing.assert_array_equal(res.n_grains, src.n_grains)
        assert res.max_filtration == src.max_filtration
        # The infinite bar is alive from its birth to the end of the window.
        assert res.betti_surface[-1, 1] == 1


class TestScorePerArea:

    def _surface(self):
        return _result([_bars([10, 20]), _bars([30]), _bars([5, 50])],
                       np.linspace(0, 60, 31))

    def test_area_divides_and_leaves_the_score_alone(self):
        res = self._surface()
        plain = betti_integral_score(res)
        scaled = betti_integral_score(res, area=250.0)
        assert scaled.score == plain.score
        assert scaled.area == 250.0
        assert scaled.score_per_area == pytest.approx(plain.score / 250.0, rel=1e-15)

    def test_no_area_means_no_per_area_score(self):
        s = betti_integral_score(self._surface())
        assert s.area is None and s.score_per_area is None

    @pytest.mark.parametrize("bad", [0.0, -1.0, np.inf, np.nan])
    def test_area_must_be_positive_and_finite(self, bad):
        with pytest.raises(ValueError):
            betti_integral_score(self._surface(), area=bad)
