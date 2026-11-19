"""
Cut-locus removal in ``Gr_PGA``.

Shapes whose *geodesic distance* from the mean exceeds the convexity radius
``pi/4`` sit where the tangent linearization degrades and the Karcher mean is no
longer provably unique.  ``Gr_PGA(..., cut=True)`` iteratively removes them.

**The criterion is ``||Delta||``, not ``||T||``** (see ``TestProjectedNorm``).
``T = U_r.T @ Delta`` keeps only the ``r`` retained directions, so its norm
underestimates distance-from-mean at reduced rank and the loop under-prunes.

**What these tests guard against.** A cut that silently does nothing.  If the
removal were gated on the input being an SST (``if cut and is_sst``), every
caller reaching PGA through a bare array -- ``sst_tPCA``, and with it the whole
MMD pipeline -- would get no cut at all, even when asking for one.  So
``cut=True`` is exercised here through both entry points, array and SST.

Geometry used throughout: a tight cluster of shapes at geodesic distance 0.05
from a base point, plus one deliberate outlier at distance 1.0 -- comfortably
past ``pi/4 ~ 0.785`` but inside the injectivity radius ``pi/2``, so the log map
stays single-valued and the outlier is a legitimate point, merely a badly placed
one.

Author: Claude Code
"""

import numpy as np
import pytest

from evie.grassmannian import Gr_exp, Gr_log, Gr_PGA, Gr_intrinsicmean
from evie.planar_curves.sst_result import SSTResult


N_DEFAULT = 15
CUT_RADIUS = np.pi / 4


def _ensemble(n=12, p=2, N=N_DEFAULT, outlier_dist=1.0, seed=0):
    """Tight cluster plus one outlier past pi/4. Outlier is the LAST sample."""
    rng = np.random.default_rng(seed)

    def rand_pt():
        Q, _ = np.linalg.qr(rng.standard_normal((n, p)))
        return Q[:, :p]

    def horiz(Y):
        B = rng.standard_normal(Y.shape)
        H = B - Y @ (Y.T @ B)
        return H / np.linalg.norm(H)

    base = rand_pt()
    shapes = [Gr_exp(0.05, base, horiz(base)) for _ in range(N - 1)]
    shapes.append(Gr_exp(outlier_dist, base, horiz(base)))
    return np.stack(shapes, axis=-1)            # (n, p, N)


def _as_sst(X):
    """Minimal SSTResult wrapper so the same ensemble can drive SST mode."""
    n, p, N = X.shape
    return SSTResult(
        Xre=X.copy(),
        b=np.zeros((N, p)),
        Xstnd=X.copy(),
        P=np.tile(np.eye(p)[:, :, None], (1, 1, N)),
        evals=np.ones((N, p)),
    )


def _norms(T):
    return np.sqrt(np.sum(T ** 2, axis=0))


def _spread_ensemble(n=40, p=2, N=30, n_far=8, far=0.9, near=0.05, seed=3):
    """Outliers in MUTUALLY DIFFERENT tangent directions.

    This is the geometry that separates ``||T||`` from ``||Delta||``.  The
    single-outlier fixture above cannot: one outlier dominates the SVD, lands
    almost entirely in the first principal direction, and the projected norm
    recovers it.  Spread the excursions across many directions and a rank-r
    basis can only ever hold r of them, so the projected norm collapses while
    the true distance does not.  Outliers are the LAST ``n_far`` samples.
    """
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((n, p)))
    base = Q[:, :p]

    def horiz():
        B = rng.standard_normal((n, p))
        H = B - base @ (base.T @ B)
        return H / np.linalg.norm(H)

    shapes = [Gr_exp(near, base, horiz()) for _ in range(N - n_far)]
    shapes += [Gr_exp(far, base, horiz()) for _ in range(n_far)]
    return np.stack(shapes, axis=-1)


def _true_dist(X0, X):
    """Geodesic distance from X0, computed independently of Gr_PGA."""
    return np.array([
        np.linalg.norm(Gr_log(X0, X[:, :, i])[0]) for i in range(X.shape[2])
    ])


class TestCutLocus:
    def test_fixture_has_exactly_one_shape_past_the_radius(self):
        """Guard the guard: if the geometry drifts, every test below is vacuous."""
        X = _ensemble()
        res = Gr_PGA(Gr_intrinsicmean(X, verbose=False), X, r=6, verbose=False)
        beyond = _norms(res.gr_coords) >= CUT_RADIUS
        assert int(beyond.sum()) == 1, f"expected 1 outlier, got {int(beyond.sum())}"
        assert beyond[-1], "the outlier should be the last sample"

    def test_cut_false_keeps_everything(self):
        X = _ensemble()
        res = Gr_PGA(Gr_intrinsicmean(X, verbose=False), X, r=6,
                     verbose=False, cut=False)
        assert res.gr_coords.shape[1] == N_DEFAULT
        assert res.kept is None, "kept is only populated when cut runs"

    def test_cut_prunes_in_array_mode(self):
        """The regression this file was written for.

        Before the fix, removal was gated `if cut and is_sst`, so passing an
        ndarray made cut=True do nothing at all -- silently. This asserts the
        outlier is actually gone.
        """
        X = _ensemble()
        res = Gr_PGA(Gr_intrinsicmean(X, verbose=False), X, r=6,
                     verbose=False, cut=True)
        assert res.gr_coords.shape[1] == N_DEFAULT - 1
        assert np.all(_norms(res.gr_coords) < CUT_RADIUS)

    def test_cut_true_differs_from_cut_false_in_array_mode(self):
        """Stated as a no-op check, because a no-op is the failure mode."""
        X = _ensemble()
        X0 = Gr_intrinsicmean(X, verbose=False)
        off = Gr_PGA(X0, X, r=6, verbose=False, cut=False)
        on = Gr_PGA(X0, X, r=6, verbose=False, cut=True)
        assert on.gr_coords.shape[1] != off.gr_coords.shape[1], "cut=True silently did nothing"

    def test_kept_mask_names_the_removed_sample(self):
        """Without this mask an array-mode caller cannot map T's columns back."""
        X = _ensemble()
        res = Gr_PGA(Gr_intrinsicmean(X, verbose=False), X, r=6,
                     verbose=False, cut=True)
        assert res.kept.shape == (N_DEFAULT,)
        assert res.kept.dtype == bool
        assert int(res.kept.sum()) == N_DEFAULT - 1
        assert np.flatnonzero(~res.kept).tolist() == [N_DEFAULT - 1]
        assert res.gr_coords.shape[1] == int(res.kept.sum())

    def test_array_and_sst_modes_agree_exactly(self):
        """Array mode must be a faithful generalization, not a second algorithm."""
        X = _ensemble()
        X0 = Gr_intrinsicmean(X, verbose=False)
        arr = Gr_PGA(X0, X, r=6, verbose=False, cut=True)
        sst = Gr_PGA(X0, _as_sst(X), r=6, verbose=False, cut=True)

        assert np.array_equal(arr.kept, sst.kept)
        assert np.allclose(arr.gr_coords, sst.gr_coords)
        assert np.allclose(arr.U_r, sst.U_r)
        assert np.allclose(arr.Sigma, sst.Sigma)
        # SST bookkeeping stays SST-only
        assert sst.SST is not None and sst.SST.Xstnd.shape[2] == N_DEFAULT - 1
        assert arr.SST is None

    def test_raises_rather_than_stripping_the_ensemble(self):
        """Removal that leaves too few shapes must fail loudly, not return junk.

        Built around ONE base point so the outliers really are far from the
        mean -- concatenating two independently-based clusters instead pulls the
        Karcher mean between them and nothing exceeds the radius.
        """
        n, p, seed = 12, 2, 5
        rng = np.random.default_rng(seed)
        Q, _ = np.linalg.qr(rng.standard_normal((n, p)))
        base = Q[:, :p]

        def horiz(Y):
            B = rng.standard_normal(Y.shape)
            H = B - Y @ (Y.T @ B)
            return H / np.linalg.norm(H)

        # 2 tight + 3 far past pi/4: pruning the far ones leaves only 2.
        shapes = [Gr_exp(0.02, base, horiz(base)) for _ in range(2)]
        shapes += [Gr_exp(1.2, base, horiz(base)) for _ in range(3)]
        X = np.stack(shapes, axis=-1)

        with pytest.raises(ValueError, match="fewer than 3 shapes"):
            Gr_PGA(Gr_intrinsicmean(X, verbose=False), X, r=3,
                   verbose=False, cut=True)


class TestProjectedNorm:
    """``||T||`` is a projection of the log map, not a geodesic distance.

    ``T = U_r.T @ Delta`` and ``U_r`` has orthonormal columns, so
    ``||U_r.T @ d|| <= ||d||`` with equality only when the tangent lies wholly
    in ``span(U_r)``.  The radial-isometry argument that makes log-map norms
    exact applies to ``||Delta||``, never to its projection.

    This mattered because ``Gr_PGA``'s own cut criterion used the projected
    norm, so ``cut=True`` under-pruned at reduced rank -- silently, and the
    docstring advertised the projected norm as an exact distance.  The
    Karcher-uniqueness guarantee the flag exists to provide was therefore
    conditional on ``r``, which nothing said.
    """

    def test_dist_is_populated_and_exact(self):
        X = _spread_ensemble()
        X0 = Gr_intrinsicmean(X, verbose=False)
        res = Gr_PGA(X0, X, r=2, verbose=False)

        assert res.dist is not None, "dist must always be populated"
        assert res.dist.shape == (X.shape[2],)
        np.testing.assert_allclose(res.dist, _true_dist(X0, X), atol=1e-10)

    def test_dist_dominates_the_projected_norm(self):
        """The inequality itself, at reduced rank and at full rank."""
        X = _spread_ensemble()
        X0 = Gr_intrinsicmean(X, verbose=False)

        low = Gr_PGA(X0, X, r=2, verbose=False)
        assert np.all(_norms(low.gr_coords) <= low.dist + 1e-12)
        assert np.max(low.dist - _norms(low.gr_coords)) > 0.1, \
            "fixture is not exercising the gap; rank-r basis is too rich"

        n, p, _ = X.shape
        full = Gr_PGA(X0, X, r=p * n, verbose=False)
        np.testing.assert_allclose(_norms(full.gr_coords), full.dist, atol=1e-10)

    def test_projected_norm_would_have_under_pruned(self):
        """Guard the guard: pin the failure the fix removes.

        If this stops holding, the fixture no longer reproduces the defect and
        every assertion below it is vacuous.
        """
        X = _spread_ensemble()
        X0 = Gr_intrinsicmean(X, verbose=False)
        res = Gr_PGA(X0, X, r=2, verbose=False)

        flagged_by_projection = int(np.sum(_norms(res.gr_coords) >= CUT_RADIUS))
        genuinely_beyond = int(np.sum(res.dist >= CUT_RADIUS))

        assert genuinely_beyond >= 5, "fixture should have several true outliers"
        assert flagged_by_projection < genuinely_beyond, (
            "the projected norm is supposed to under-report here "
            f"({flagged_by_projection} vs {genuinely_beyond})"
        )

    def test_cut_prunes_everything_beyond_the_radius_at_low_rank(self):
        """The fix. At r=2 the old criterion removed far too few."""
        X = _spread_ensemble()
        X0 = Gr_intrinsicmean(X, verbose=False)
        res = Gr_PGA(X0, X, r=2, verbose=False, cut=True)

        assert np.all(res.dist < CUT_RADIUS)
        assert res.dist.shape[0] == res.gr_coords.shape[1], \
            "dist must stay aligned with T's columns after pruning"
        assert int(res.kept.sum()) == res.gr_coords.shape[1]

    def test_pruning_is_rank_independent(self):
        """The property the whole change buys.

        Which shapes lie beyond the convexity radius is a fact about the
        ensemble and the mean, not about how many principal directions the
        caller happened to retain. Survivor sets at r=2 and near-full rank must
        therefore agree exactly.
        """
        X = _spread_ensemble()
        X0 = Gr_intrinsicmean(X, verbose=False)
        n, p, _ = X.shape

        low = Gr_PGA(X0, X, r=2, verbose=False, cut=True)
        high = Gr_PGA(X0, X, r=p * n, verbose=False, cut=True)

        assert np.array_equal(low.kept, high.kept)

    def test_cut_false_reports_exceedance_without_pruning(self):
        """The documented reporting route -- what the consuming study wants."""
        X = _spread_ensemble()
        X0 = Gr_intrinsicmean(X, verbose=False)
        res = Gr_PGA(X0, X, r=2, verbose=False, cut=False)

        assert res.gr_coords.shape[1] == X.shape[2], "cut=False must not prune"
        assert res.kept is None
        assert int(np.sum(res.dist >= CUT_RADIUS)) > 0
