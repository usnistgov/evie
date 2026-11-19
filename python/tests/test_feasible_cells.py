"""One large r no longer skips a whole n_re column of the test grid.

``shapemmd`` and ``shape_gmmd`` learn one PGA per n_re column, sized for the
largest r the column must serve. Until 2026-11-18, an r above the number of
shapes N made them skip the whole column, small r included, so a feasible
request (r = 2 here) came back untested. Now each cell above d(n_re - d) or N
is skipped on its own and the rest are tested, with the answers they would get
with no larger r in the grid: the leading PGA directions do not depend on how
many are computed. The owner's launch decision PAR-6. The MATLAB twins
(``shapemmd.m``, ``shapegMMD.m``) follow the same rule.
"""

import numpy as np

from evie.mmd import CH_GATE, MMDParams, shape_gmmd, shapemmd


def _ellipses(n, ax, ay, seed, m=80):
    """Closed planar ellipse ensemble with mild per-curve jitter."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 2 * np.pi, m, endpoint=False)
    return [
        np.column_stack([ax * (1 + 0.03 * rng.standard_normal()) * np.cos(t),
                         ay * (1 + 0.03 * rng.standard_normal()) * np.sin(t)])
        + 0.005 * rng.standard_normal((m, 2))
        for _ in range(n)
    ]


A = _ellipses(6, 1.0, 1.0, 21)
B = _ellipses(6, 1.3, 0.8, 22)          # N = 12 shapes in all
N_RE = 40                                # d(n_re - d) = 76, well above N
BIG = 20                                 # above N, below d(n_re - d)


def _params():
    return MMDParams(sig=-1, shuff=50, stnd=False, alpha=0.05, test="gr")


def test_shapemmd_tests_the_cells_it_can():
    MMD, rslt, *_ = shapemmd([2, BIG], [N_RE], A, B, _params())
    assert np.isfinite(MMD[0, 0, 0]) and not np.isnan(rslt[0, 0, 0])   # r = 2: tested
    assert np.isnan(MMD[1, 0, 0]) and np.isnan(rslt[1, 0, 0])          # r = 20 > N


def test_shapemmd_cell_keeps_the_answer_it_has_alone():
    alone = shapemmd([2], [N_RE], A, B, _params())
    beside = shapemmd([2, BIG], [N_RE], A, B, _params())
    np.testing.assert_allclose(beside[0][0], alone[0][0], rtol=1e-9)   # MMD
    np.testing.assert_array_equal(beside[1][0], alone[1][0])           # decision
    np.testing.assert_allclose(beside[2][0], alone[2][0], rtol=1e-9)   # p-value


def test_shape_gmmd_tests_the_cells_it_can():
    res = shape_gmmd([2, BIG], [N_RE], A, B, _params(), seed=3)
    alone = shape_gmmd([2], [N_RE], A, B, _params(), seed=3)
    assert np.isfinite(res.MMD[0, 0, CH_GATE])
    assert np.isnan(res.MMD[1, 0, CH_GATE]) and res.attribution[1, 0] == -1
    np.testing.assert_allclose(res.MMD[0, 0, CH_GATE], alone.MMD[0, 0, CH_GATE], rtol=1e-9)
    assert res.attribution[0, 0] == alone.attribution[0, 0]
