"""The SST reference shape, and why it must be fixable by the caller.

``sst_tPCA`` builds its Procrustes reference from ``X1[0]`` unless one is
supplied.  That reference sets every closed curve's rotation *and* seam through
``cycl_procrustes_fft``, so it determines the coordinates of the whole ensemble.
A caller that draws ensembles at random therefore gets a different chart on every
call, and the same two ensembles compared twice do not land in the same one.

These tests pin the three properties the ``ref_shape`` parameter has to have:
passing ``None`` changes nothing for existing callers, passing a reference makes
the coordinates independent of ensemble order, and **both** public entry points
honour it.  The last matters because the two entry points forward to each other:
if only one gains the parameter, the name resolves as an unbound global and the
other raises ``NameError`` at call time rather than at import.
"""

import numpy as np
import pytest

from evie.mmd.mmd import MMDParams
from evie.mmd.shapemmd import sst_tPCA, shapemmd, shape_gmmd
from evie.planar_curves import chiral_reference


N_RE = 48
R = 4


def _closed_ensemble(n=10, m=90, seed=0, wobble=0.25):
    """Closed planar curves with per-curve phase and radial noise."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        t = np.linspace(0.0, 2.0 * np.pi, m)
        rad = (1.0
               + wobble * np.cos(2.0 * t + rng.uniform(0.0, 2.0 * np.pi))
               + 0.05 * rng.standard_normal())
        pts = np.column_stack([rad * np.cos(t), rad * np.sin(t)])
        out.append(pts - pts.mean(axis=0))
    return out


def _template(n_re=N_RE):
    """A deterministic reference with no rotational and no mirror symmetry.

    A circle is the worst possible reference here: rotational symmetry makes
    the cyclic Procrustes optimum degenerate, so the seam would be decided by
    numerical noise.  Mirror symmetry does the same to the traversal under
    srqd's default traversal='either'.  The template used before,
    1 + 0.55 cos 2t + 0.30 sin 3t, avoided the first and not the second.
    """
    return chiral_reference(n_re)


@pytest.fixture(scope="module")
def ensembles():
    return _closed_ensemble(seed=0), _closed_ensemble(seed=100)


@pytest.fixture(scope="module")
def params():
    return MMDParams(sig=-1, shuff=5, alpha=0.05, n_jobs=1)


def test_ref_shape_none_reproduces_the_default(ensembles, params):
    """Backward compatibility: ``None`` must not perturb any existing caller."""
    X1, X2 = ensembles
    a = sst_tPCA(R, N_RE, X1, X2, params)[0]
    b = sst_tPCA(R, N_RE, X1, X2, params, ref_shape=None)[0]
    assert np.array_equal(a.Xstnd, b.Xstnd)


def test_fixed_reference_makes_coordinates_order_invariant(ensembles, params):
    """Reordering one ensemble must not move the *other* ensemble's chart.

    Mathematically the standardized coordinates of ``X2`` cannot depend on the
    order of ``X1``.  With the default reference they do, because the reference
    is ``X1[0]``.
    """
    X1, X2 = ensembles
    perm = list(np.random.default_rng(7).permutation(len(X1)))
    X1p = [X1[i] for i in perm]
    ref = _template()

    fixed_a = sst_tPCA(R, N_RE, X1, X2, params, ref_shape=ref)[1].Xstnd
    fixed_b = sst_tPCA(R, N_RE, X1p, X2, params, ref_shape=ref)[1].Xstnd
    assert np.allclose(fixed_a, fixed_b, rtol=0.0, atol=1e-12)

    # And the defect this guards against is real, not hypothetical: without a
    # supplied reference the same reordering does move them.
    free_a = sst_tPCA(R, N_RE, X1, X2, params)[1].Xstnd
    free_b = sst_tPCA(R, N_RE, X1p, X2, params)[1].Xstnd
    assert not np.allclose(free_a, free_b, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("entry", ["shapemmd", "shape_gmmd"])
def test_both_entry_points_accept_ref_shape(ensembles, params, entry):
    """Regression guard.

    ``shapemmd`` once forwarded ``ref_shape`` without declaring it, which raised
    ``NameError`` on the primary MMD path while the gated path stayed green.  A
    test that exercised only one entry point would not have caught it.
    """
    X1, X2 = ensembles
    ref = _template()
    if entry == "shapemmd":
        MMD = shapemmd([R], [N_RE], X1, X2, params, ref_shape=ref)[0]
        value = MMD[0, 0, 0]
    else:
        value = shape_gmmd([R], [N_RE], X1, X2, params, seed=1, audit=False,
                           ref_shape=ref).MMD[0, 0, 0]
    assert np.isfinite(value)


@pytest.mark.parametrize("entry", ["shapemmd", "shape_gmmd"])
def test_a_reference_function_serves_a_landmark_grid(ensembles, params, entry):
    """An array fits one landmark count; a function of ``n_re`` fits a grid.

    Each grid column calls the function at its own ``n_re`` and gives exactly
    what passing that column's array gives.
    """
    X1, X2 = ensembles
    grid = [N_RE, N_RE + 12]

    def mmd(nre_vals, ref):
        if entry == "shapemmd":
            return shapemmd([R], nre_vals, X1, X2, params, ref_shape=ref)[0]
        return shape_gmmd([R], nre_vals, X1, X2, params, seed=1, audit=False,
                          ref_shape=ref).MMD

    both = mmd(grid, chiral_reference)
    for j, n in enumerate(grid):
        np.testing.assert_array_equal(both[:, j], mmd([n], chiral_reference(n))[:, 0])
