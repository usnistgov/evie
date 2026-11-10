"""Tests for the gated MMD tree (gmmd), the HSIC audit, and the shared
scaling conventions that make K_f = K_h o K_q exact.

The conventions pinned here are the ones that historically drifted between
the MATLAB implementation and the Python port -- standardization denominator,
bandwidth heuristic, kernel exponent, and the permutation p-value -- so these
tests exist to make that drift impossible to reintroduce silently.
"""

import numpy as np
import pytest

from evie.mmd import (
    gmmd, pmmd, hsic_test, mmd_from_gram, mmd_test_boot, MMDParams,
    shape_gmmd, decision_land, attribution_code, gated_phase_total,
    ATTRIBUTION_LABELS, ATTR_NO_DISCREPANCY, ATTR_EXPLAINED_T,
    ATTR_EXPLAINED_L, ATTR_EXPLAINED_BOTH, ATTR_FTE, CH_GATE, CH_T, CH_L,
)
from evie.mmd.mmd import (
    _gaussian_gram, _standardize_pair, _resolve_bandwidth, _permutation_p_value,
    pmmd_chunk_count,
)


def _planar(n, r, mt=0.0, ml=0.0, s=1.0, rng=None):
    """Centered planar Gaussian with correlation ``r``, then mean-shifted.

    Returns ``(T, S)`` shaped ``(1, n)`` each, the pmmd/gmmd layout.
    """
    cov = np.array([[s ** 2, r * s * s], [r * s * s, s ** 2]])
    z = rng.multivariate_normal([0.0, 0.0], cov, size=n)
    z[:, 0] += mt
    z[:, 1] += ml
    return z[:, :1].T, z[:, 1:].T


# ---------------------------------------------------------------------------
# Scaling conventions
# ---------------------------------------------------------------------------

class TestConventions:

    def test_standardization_uses_n_minus_one(self):
        """MATLAB std(X,0,1) is the N-1 denominator; the port must match."""
        rng = np.random.default_rng(0)
        X = rng.normal(size=(20, 3)) * 5.0
        Xs, _ = _standardize_pair(X.copy(), X.copy(), True)
        np.testing.assert_allclose(Xs, X / np.std(X, axis=0, ddof=1))
        # and is NOT the population (N) denominator
        assert not np.allclose(Xs, X / np.std(X, axis=0, ddof=0))

    def test_standardization_reference_is_first_ensemble(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(30, 2))
        Y = rng.normal(size=(25, 2)) * 10.0
        Xs, Ys = _standardize_pair(X.copy(), Y.copy(), True)
        sig = np.std(X, axis=0, ddof=1)
        np.testing.assert_allclose(Ys, Y / sig)

    def test_standardization_guards_degenerate_scale(self):
        X = np.ones((5, 2))          # zero variance
        Xs, _ = _standardize_pair(X.copy(), X.copy(), True)
        assert np.all(np.isfinite(Xs))
        # single observation has no sample std and must not produce nan
        X1 = np.array([[3.0, 4.0]])
        Xs1, _ = _standardize_pair(X1.copy(), X1.copy(), True)
        assert np.all(np.isfinite(Xs1))

    def test_kernel_has_no_half_in_exponent(self):
        """exp(-d^2/s^2), not exp(-d^2/(2 s^2)); a factor of 2 here would
        silently rescale every reported bandwidth."""
        A = np.array([[0.0]])
        B = np.array([[2.0]])
        got = _gaussian_gram(A, B, 3.0)[0, 0]
        assert got == pytest.approx(np.exp(-4.0 / 9.0))

    def test_bandwidth_is_pooled_median_of_squared_distances(self):
        rng = np.random.default_rng(2)
        X = rng.normal(size=(40, 2))
        Y = rng.normal(size=(30, 2)) + 3.0
        got = _resolve_bandwidth(X, Y, -1, np.random.default_rng(0))
        from scipy.spatial.distance import pdist
        want = np.sqrt(np.median(pdist(np.vstack([X, Y]), 'sqeuclidean')))
        assert got == pytest.approx(want)

    def test_explicit_bandwidth_passes_through(self):
        X = np.zeros((3, 1))
        assert _resolve_bandwidth(X, X, 1.75, np.random.default_rng(0)) == 1.75


class TestPermutationPValue:

    def test_never_zero_and_hits_the_floor(self):
        null = np.zeros(200)
        assert _permutation_p_value(null, 1e9, 200) == pytest.approx(1.0 / 201.0)

    def test_all_null_above_gives_one(self):
        null = np.ones(50)
        assert _permutation_p_value(null, 0.0, 50) == pytest.approx(1.0)

    def test_matches_closed_form(self):
        null = np.array([0.0, 1.0, 2.0, 3.0])
        # two draws >= 1.5  ->  (1 + 2)/(1 + 4)
        assert _permutation_p_value(null, 1.5, 4) == pytest.approx(0.6)

    def test_large_effect_still_bounded_below(self):
        rng = np.random.default_rng(3)
        X = rng.normal(size=(80, 2))
        Y = rng.normal(size=(80, 2)) + 8.0
        r = mmd_test_boot(X, Y, alpha=0.05, params=MMDParams(shuff=200), seed=5)
        assert r.p_value >= 1.0 / 201.0
        assert r.reject


# ---------------------------------------------------------------------------
# The factorization the gate depends on
# ---------------------------------------------------------------------------

class TestFactorization:

    def test_hadamard_equals_anisotropic_joint_gaussian(self):
        """K_h o K_q is the anisotropic Gaussian on the product domain --
        exactly the identity Remark 'Gaussian instance' asserts."""
        rng = np.random.default_rng(4)
        Zt = rng.normal(size=(50, 3))
        Zs = rng.normal(size=(50, 2))
        st, ss = 1.3, 0.7

        Kf = _gaussian_gram(Zt, Zt, st) * _gaussian_gram(Zs, Zs, ss)
        Zj = np.hstack([Zt / st, Zs / ss])
        Kf_direct = _gaussian_gram(Zj, Zj, 1.0)

        np.testing.assert_allclose(Kf, Kf_direct, atol=1e-12)

    def test_standardization_commutes_with_the_block_split(self):
        """Per-coordinate scaling on disjoint blocks is the same whether done
        jointly or per factor, so stnd=True does not break K_f = K_h o K_q."""
        rng = np.random.default_rng(5)
        Xt, Yt = rng.normal(size=(30, 3)), rng.normal(size=(25, 3))
        Xs, Ys = rng.normal(size=(30, 2)), rng.normal(size=(25, 2))

        bt, _ = _standardize_pair(Xt.copy(), Yt.copy(), True)
        bs, _ = _standardize_pair(Xs.copy(), Ys.copy(), True)
        jX, _ = _standardize_pair(
            np.hstack([Xt, Xs]).copy(), np.hstack([Yt, Ys]).copy(), True
        )
        np.testing.assert_allclose(jX, np.hstack([bt, bs]), atol=1e-12)

    def test_gram_is_psd(self):
        rng = np.random.default_rng(6)
        Z = rng.normal(size=(25, 2))
        Kf = _gaussian_gram(Z, Z, 1.0) * _gaussian_gram(Z, Z, 2.0)
        assert np.min(np.linalg.eigvalsh(Kf)) > -1e-10


class TestMMDFromGram:

    def test_agrees_with_mmd_test_boot(self):
        rng = np.random.default_rng(7)
        X = rng.normal(size=(40, 2))
        Y = rng.normal(size=(35, 2)) + 0.6
        params = MMDParams(shuff=200, sig=1.1)

        ref = mmd_test_boot(X, Y, alpha=0.05, params=params, seed=11)
        Z = np.vstack([X, Y])
        Kz = _gaussian_gram(Z, Z, 1.1)
        stat, thresh, p, reject = mmd_from_gram(
            Kz, 40, 35, alpha=0.05, shuff=200, seed=11
        )

        assert stat == pytest.approx(ref.test_stat, abs=1e-12)
        assert p == pytest.approx(ref.p_value, abs=1e-12)
        assert reject == ref.reject

    def test_rejects_malformed_gram(self):
        with pytest.raises(ValueError, match="expected"):
            mmd_from_gram(np.eye(5), 3, 3, shuff=10)


# ---------------------------------------------------------------------------
# HSIC audit
# ---------------------------------------------------------------------------

class TestHSIC:

    @staticmethod
    def _grams(Z):
        A, B = Z[:, :1], Z[:, 1:]
        r = np.random.default_rng(0)
        return (_gaussian_gram(A, A, _resolve_bandwidth(A, A, -1, r)),
                _gaussian_gram(B, B, _resolve_bandwidth(B, B, -1, r)))

    def test_detects_dependence(self):
        rng = np.random.default_rng(8)
        Z = rng.multivariate_normal([0, 0], [[1, 0.8], [0.8, 1]], size=200)
        Ka, Kb = self._grams(Z)
        out = hsic_test(Ka, Kb, alpha=0.05, shuff=300, seed=3)
        assert out['reject']

    def test_does_not_reject_independence(self):
        rng = np.random.default_rng(9)
        Z = rng.normal(size=(200, 2))
        Ka, Kb = self._grams(Z)
        out = hsic_test(Ka, Kb, alpha=0.05, shuff=300, seed=3)
        assert not out['reject']

    def test_statistic_is_nonnegative_and_symmetric_in_arguments(self):
        rng = np.random.default_rng(10)
        Z = rng.multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], size=60)
        Ka, Kb = self._grams(Z)
        a = hsic_test(Ka, Kb, shuff=50, seed=1)
        b = hsic_test(Kb, Ka, shuff=50, seed=1)
        assert a['stat'] >= 0.0
        assert a['stat'] == pytest.approx(b['stat'], rel=1e-10)

    def test_p_value_never_zero(self):
        rng = np.random.default_rng(11)
        Z = rng.multivariate_normal([0, 0], [[1, 0.95], [0.95, 1]], size=150)
        Ka, Kb = self._grams(Z)
        out = hsic_test(Ka, Kb, shuff=100, seed=1)
        assert out['p_value'] >= 1.0 / 101.0

    def test_rejects_mismatched_shapes(self):
        with pytest.raises(ValueError, match="identically shaped"):
            hsic_test(np.eye(5), np.eye(4), shuff=10)


# ---------------------------------------------------------------------------
# The gated tree
# ---------------------------------------------------------------------------

class TestGatedTree:

    def test_no_discrepancy_costs_one_pass(self):
        rng = np.random.default_rng(12)
        T1, S1 = _planar(300, 0.3, rng=rng)
        T2, S2 = _planar(300, 0.3, rng=rng)
        out = gmmd(T1, S1, T2, S2, alpha=0.05, shuff=300, seed=7, verbose=False)

        assert out['H'] == 1
        assert out['leaf'] == 'no_discrepancy'
        assert out['passes'] == 1
        # the marginals are never consulted
        assert out['marginals'] is None
        assert out['H_t'] is None and out['H_l'] is None
        assert out['H_C'] is None

    @pytest.mark.parametrize("shift,expect", [
        (dict(mt=1.5), 'undulation'),
        (dict(ml=1.5), 'scale'),
    ])
    def test_marginal_discrepancy_is_explained(self, shift, expect):
        rng = np.random.default_rng(13)
        T1, S1 = _planar(300, 0.0, rng=rng)
        T2, S2 = _planar(300, 0.0, rng=rng, **shift)
        out = gmmd(T1, S1, T2, S2, alpha=0.05, shuff=300, seed=7, verbose=False)

        assert out['H'] == 0
        assert out['leaf'] == 'explained'
        assert expect in out['explanation']
        assert out['passes'] == 3
        # nothing is deduced where a marginal owns the discrepancy
        assert out['H_C'] is None
        assert out['H_C_deduced'] is False

    def test_pure_coupling_reaches_fte_and_deduces_H_C(self):
        """Opposite-sign correlation, identical marginals: the gate must fire,
        both marginals must not, and H_C must be assigned rather than tested."""
        rng = np.random.default_rng(14)
        T1, S1 = _planar(400, 0.75, rng=rng)
        T2, S2 = _planar(400, -0.75, rng=rng)
        out = gmmd(T1, S1, T2, S2, alpha=0.05, shuff=400, seed=7, verbose=False)

        assert out['leaf'] == 'FTE'
        assert out['H'] == 0
        assert out['H_t'] == 1 and out['H_l'] == 1
        assert out['H_C'] == 0
        assert out['H_C_deduced'] is True
        assert out['passes'] == 3
        # the leaf is a disjunction, never a bare coupling verdict
        assert 'or a marginal discrepancy' in out['explanation']

    def test_pmmd_alone_is_blind_to_pure_coupling(self):
        """The product metric cannot see what the gate just certified."""
        rng = np.random.default_rng(14)
        T1, S1 = _planar(400, 0.75, rng=rng)
        T2, S2 = _planar(400, -0.75, rng=rng)
        marg = pmmd(T1, S1, T2, S2, alpha=0.025, shuff=400, seed=7,
                    verbose=False)
        assert marg['accept_gr'] and marg['accept_spd']

    def test_audit_is_optional_and_costs_two_passes(self):
        rng = np.random.default_rng(14)
        T1, S1 = _planar(400, 0.75, rng=rng)
        T2, S2 = _planar(400, -0.75, rng=rng)

        without = gmmd(T1, S1, T2, S2, alpha=0.05, shuff=300, seed=7,
                       audit=False, verbose=False)
        assert without['audit'] is None
        assert without['audit_passes'] == 0
        assert without['audit_consistent'] is None

        with_audit = gmmd(T1, S1, T2, S2, alpha=0.05, shuff=300, seed=7,
                          audit=True, verbose=False)
        assert with_audit['audit_passes'] == 2
        # both ensembles are genuinely dependent here, so the leaf is coherent
        assert with_audit['audit_consistent'] is True
        # the decision itself is unchanged by the audit
        assert with_audit['leaf'] == without['leaf']
        assert with_audit['H_C'] == without['H_C']

    def test_bonferroni_is_applied_internally(self):
        """gmmd splits alpha itself; the caller passes the total."""
        rng = np.random.default_rng(15)
        T1, S1 = _planar(200, 0.0, rng=rng)
        T2, S2 = _planar(200, 0.0, mt=1.0, rng=rng)
        out = gmmd(T1, S1, T2, S2, alpha=0.05, shuff=300, seed=7, verbose=False)
        gr = out['marginals']['gr']
        # decision at alpha/2, not alpha
        assert gr.reject == (gr.p_value <= 0.025)

    def test_marginals_reuse_the_gate_bandwidths(self):
        """The marginal channels must run at the per-factor bandwidths that
        built K_f, otherwise the factorization the gate relies on is fiction."""
        rng = np.random.default_rng(16)
        T1, S1 = _planar(200, 0.0, rng=rng)
        T2, S2 = _planar(200, 0.0, mt=1.5, rng=rng)
        out = gmmd(T1, S1, T2, S2, alpha=0.05, shuff=200, seed=7, verbose=False)

        assert out['marginals']['gr'].sigma == pytest.approx(out['sigma_t'])
        assert out['marginals']['spd'].sigma == pytest.approx(out['sigma_s'])

    def test_explicit_bandwidths_are_honoured(self):
        rng = np.random.default_rng(17)
        T1, S1 = _planar(150, 0.0, rng=rng)
        T2, S2 = _planar(150, 0.0, rng=rng)
        out = gmmd(T1, S1, T2, S2, alpha=0.05, shuff=100, seed=7,
                   sig_t=1.25, sig_s=0.8, verbose=False)
        assert out['sigma_t'] == pytest.approx(1.25)
        assert out['sigma_s'] == pytest.approx(0.8)

    def test_rejects_unpaired_blocks(self):
        rng = np.random.default_rng(18)
        T1, S1 = _planar(50, 0.0, rng=rng)
        T2, S2 = _planar(40, 0.0, rng=rng)
        with pytest.raises(ValueError, match="same number of"):
            gmmd(T1, S1, T2, S2[:, :30], shuff=10)

    def test_rejects_bad_alpha(self):
        rng = np.random.default_rng(19)
        T1, S1 = _planar(20, 0.0, rng=rng)
        with pytest.raises(ValueError, match="alpha"):
            gmmd(T1, S1, T1, S1, alpha=1.5, shuff=10)


# ---------------------------------------------------------------------------
# The gated tree over an (r, n_re) grid
# ---------------------------------------------------------------------------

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


class TestGatedGrid:
    """``shape_gmmd``: the tree over a grid, and the contracts it must keep."""

    R_VALS = [4, 8]
    NRE_VALS = [60]

    def _params(self, **kw):
        base = dict(sig=-1, shuff=100, stnd=False, alpha=0.05)
        base.update(kw)
        return MMDParams(**base)

    def test_identical_ensembles_stop_at_the_gate(self):
        # The whole point of gating: when the gate fails to reject, the
        # marginals are never consulted, so exactly one pass is spent and the
        # marginal columns stay NaN.  A NaN here is information, not a gap.
        A = _ellipses(14, 1.0, 1.0, 1)
        B = _ellipses(14, 1.0, 1.0, 2)
        res = shape_gmmd(self.R_VALS, self.NRE_VALS, A, B, self._params(), seed=3)

        assert np.all(res.attribution[:, 0] == ATTR_NO_DISCREPANCY)
        assert np.all(res.rslt[:, 0, CH_GATE] == 1)          # H = 1, FTR
        assert np.all(res.passes[:, 0] == 1)
        assert np.all(np.isnan(res.MMD[:, :, [CH_T, CH_L]]))
        assert np.all(np.isnan(res.pvals[:, :, [CH_T, CH_L]]))

    def test_scale_discrepancy_is_attributed(self):
        A = _ellipses(14, 1.0, 1.0, 1)
        B = _ellipses(14, 1.6, 0.6, 2)
        res = shape_gmmd(self.R_VALS, self.NRE_VALS, A, B, self._params(), seed=3)

        assert np.all(res.rslt[:, 0, CH_GATE] == 0)          # H = 0, reject
        assert np.all(res.passes[:, 0] == 3)                 # gate + 2 marginals
        assert np.all(np.isin(res.attribution[:, 0],
                              [ATTR_EXPLAINED_T, ATTR_EXPLAINED_L,
                               ATTR_EXPLAINED_BOTH]))
        assert np.all(np.isfinite(res.MMD[:, 0, :]))

    def test_gate_channel_feeds_decision_land_unchanged(self):
        # The aggregate H is binary, so the existing landscape machinery needs
        # no gated-specific variant.  This is the contract that made the
        # integration additive rather than a refactor.
        A = _ellipses(12, 1.0, 1.0, 4)
        B = _ellipses(12, 1.5, 0.7, 5)
        res = shape_gmmd(self.R_VALS, self.NRE_VALS, A, B, self._params(), seed=2)

        land = decision_land(self.R_VALS, self.NRE_VALS,
                             res.MMD[:, :, CH_GATE], res.rslt[:, :, CH_GATE])
        assert land.ambig.shape == (len(self.R_VALS), 1)
        assert np.all(np.isfinite(land.ambig))

    def test_alpha_is_total_not_pre_halved(self):
        # gmmd applies the Bonferroni split itself, so a caller that pre-halves
        # would silently run the marginals at alpha/4.  Same data and seed: the
        # gate statistic and the bandwidths cannot depend on alpha at all --
        # only the level the p-value is compared against may.
        A = _ellipses(12, 1.0, 1.0, 6)
        B = _ellipses(12, 1.4, 0.8, 7)
        res = shape_gmmd([6], [60], A, B, self._params(alpha=0.05), seed=11)
        halved = shape_gmmd([6], [60], A, B, self._params(alpha=0.025), seed=11)

        assert res.pvals[0, 0, CH_GATE] == pytest.approx(halved.pvals[0, 0, CH_GATE])
        assert res.MMD[0, 0, CH_GATE] == pytest.approx(halved.MMD[0, 0, CH_GATE])
        assert res.sigma_t[0, 0] == pytest.approx(halved.sigma_t[0, 0])
        assert res.sigma_s[0, 0] == pytest.approx(halved.sigma_s[0, 0])

    def test_infeasible_r_is_skipped_not_computed(self):
        # r > d*(n_re - d) is not a representable Grassmannian truncation.
        A = _ellipses(10, 1.0, 1.0, 8)
        B = _ellipses(10, 1.3, 0.9, 9)
        n_re = 10
        r_cap = 2 * (n_re - 2)                     # planar d = 2
        res = shape_gmmd([r_cap, r_cap + 1], [n_re], A, B,
                         self._params(shuff=50), seed=1)

        assert np.isfinite(res.MMD[0, 0, CH_GATE])
        assert np.isnan(res.MMD[1, 0, CH_GATE])
        assert res.attribution[1, 0] == -1          # never visited

    def test_audit_does_not_fire_off_the_fte_leaf(self):
        # Ensembles differing in scale reach 'explained', not FTE, so the audit
        # must not run even when it is switched on.
        A = _ellipses(12, 1.0, 1.0, 12)
        B = _ellipses(12, 1.6, 0.6, 13)
        res = shape_gmmd([6], [60], A, B, self._params(), seed=5, audit=True)

        assert res.attribution[0, 0] != ATTR_FTE
        assert res.audit[0][0] is None

    def test_attribution_codes_cover_every_leaf(self):
        for code in (ATTR_NO_DISCREPANCY, ATTR_EXPLAINED_T, ATTR_EXPLAINED_L,
                     ATTR_EXPLAINED_BOTH, ATTR_FTE):
            assert code in ATTRIBUTION_LABELS

        assert attribution_code({'leaf': 'no_discrepancy'}) == ATTR_NO_DISCREPANCY
        assert attribution_code({'leaf': 'FTE'}) == ATTR_FTE
        assert attribution_code({'leaf': 'explained', 'H_t': 0, 'H_l': 1}) == ATTR_EXPLAINED_T
        assert attribution_code({'leaf': 'explained', 'H_t': 1, 'H_l': 0}) == ATTR_EXPLAINED_L
        assert attribution_code({'leaf': 'explained', 'H_t': 0, 'H_l': 0}) == ATTR_EXPLAINED_BOTH

    def test_gated_phase_total_sizes_the_worst_case(self):
        p = self._params(shuff=1000)
        chunks = pmmd_chunk_count(1000)
        assert gated_phase_total(4, p, audit=False) == 4 * 3 * chunks
        assert gated_phase_total(4, p, audit=True) == 4 * 5 * chunks
