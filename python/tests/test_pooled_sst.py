"""
``pooled_sst``: several ensembles in one shared SST chart.

What has to hold for distances to be comparable across ensembles:

* every curve is standardized against the SAME reference shape, so the pooled
  result for an ensemble equals ``srqd`` of that ensemble alone with that
  reference (SRQD is per-curve);
* one mean and one PGA basis per factor, from the pool -- a single ensemble
  "pooled" with itself reproduces the direct primitive sequence exactly;
* ``dProd`` is normalized by maxima over the POOL;
* with a fixed reference, the order of the ensembles does not change any
  sample's distances (beyond the Karcher iteration's tolerance).

Author: Claude Code
"""

import numpy as np
import pytest

from evie.grassmannian import Gr_intrinsicmean, Gr_PGA
from evie.planar_curves import PooledSST, chiral_reference, pooled_sst, srqd
from evie.spd import SPD_intrinsicmean, SPD_PGA

N_RE, R = 40, 4


def _blobs(n, seed, aspect):
    """Closed, noisy, anisotropic blobs -- distinct enough to separate."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 2 * np.pi, 80, endpoint=False)
    out = []
    for _ in range(n):
        a = aspect * (1 + 0.1 * rng.standard_normal())
        rad = 1 + 0.08 * np.sin(3 * t + rng.uniform(0, 2 * np.pi)) \
              + 0.02 * rng.standard_normal(t.size)
        c = np.column_stack([a * rad * np.cos(t), rad * np.sin(t)])
        out.append(np.vstack([c, c[:1]]))
    return out


def _template():
    # No rotational and no mirror symmetry, so neither the seam nor the
    # traversal of any curve can tie.  (A template like (1.6 cos t + 0.3 cos 2t,
    # sin t) would not do: it is its own mirror image across the x-axis.)
    return chiral_reference(N_RE)


ENS = [_blobs(12, 1, 1.5), _blobs(9, 2, 2.2), _blobs(10, 3, 1.1)]


def test_one_ensemble_reproduces_the_direct_sequence():
    curves = ENS[0]
    got = pooled_sst([curves], N_RE, R, ref_shape=_template(), n_jobs=1)
    s = srqd(curves, N_RE, "periodic", _template(), n_jobs=1)
    X0 = Gr_intrinsicmean(s.Xstnd, verbose=False)
    T = Gr_PGA(X0, s.Xstnd, R, verbose=False).gr_coords
    P0 = SPD_intrinsicmean(s.P, verbose=False)
    S = SPD_PGA(P0, s.P, 3, verbose=False).spd_coords
    dGr, dSPD = np.sqrt(np.sum(T ** 2, axis=0)), np.sqrt(np.sum(S ** 2, axis=0))
    dProd = np.sqrt((dGr / dGr.max()) ** 2 + (dSPD / dSPD.max()) ** 2)
    np.testing.assert_array_equal(got.dProd, dProd)
    np.testing.assert_array_equal(got.group, np.zeros(len(curves), dtype=int))


def test_each_ensemble_is_standardised_against_the_one_reference():
    got = pooled_sst(ENS, N_RE, R, ref_shape=_template(), n_jobs=1)
    for k, curves in enumerate(ENS):
        alone = srqd(curves, N_RE, "periodic", _template(), n_jobs=1)
        np.testing.assert_allclose(got.srqd.Xstnd[:, :, got.mask(k)], alone.Xstnd,
                                   rtol=0, atol=1e-12)
        np.testing.assert_allclose(got.srqd.P[:, :, got.mask(k)], alone.P,
                                   rtol=0, atol=1e-12)


def test_groups_and_shapes():
    got = pooled_sst(ENS, N_RE, R, ref_shape=_template(), n_jobs=1)
    assert isinstance(got, PooledSST)
    n = sum(len(e) for e in ENS)
    assert got.group.tolist() == [0] * 12 + [1] * 9 + [2] * 10
    assert got.gr_coords.shape == (R, n) and got.spd_coords.shape == (3, n)
    for a in (got.dGr, got.dSPD, got.dProd, got.dist):
        assert a.shape == (n,)


def test_dprod_is_normalised_over_the_pool():
    got = pooled_sst(ENS, N_RE, R, ref_shape=_template(), n_jobs=1)
    assert np.max(got.dGr / got.dGr.max()) == 1.0
    np.testing.assert_allclose(
        got.dProd, np.hypot(got.dGr / got.dGr.max(), got.dSPD / got.dSPD.max()))
    # The largest distance belongs to ONE ensemble; normalizing per ensemble
    # would have put a 1 in every ensemble instead.
    per_ens_max = [np.max(got.dGr[got.mask(k)]) for k in range(len(ENS))]
    assert sum(np.isclose(m, got.dGr.max()) for m in per_ens_max) == 1


def test_ensemble_order_does_not_change_distances_with_a_fixed_reference():
    a = pooled_sst(ENS, N_RE, R, ref_shape=_template(), n_jobs=1)
    b = pooled_sst(ENS[::-1], N_RE, R, ref_shape=_template(), n_jobs=1)
    # b's order is ensemble 2, 1, 0; map each back.
    for k in range(len(ENS)):
        np.testing.assert_allclose(b.dist[b.mask(len(ENS) - 1 - k)], a.dist[a.mask(k)],
                                   rtol=0, atol=1e-6)
        np.testing.assert_allclose(b.dSPD[b.mask(len(ENS) - 1 - k)], a.dSPD[a.mask(k)],
                                   rtol=0, atol=1e-6)


def test_a_reference_function_is_accepted_as_sst_tpca_accepts_it():
    """``ref_shape`` may be a function of n_re, so ``chiral_reference`` can be
    passed as it is to ``sst_tPCA``.  It raised a TypeError here before."""
    by_function = pooled_sst(ENS, N_RE, R, ref_shape=chiral_reference, n_jobs=1)
    by_array = pooled_sst(ENS, N_RE, R, ref_shape=_template(), n_jobs=1)
    np.testing.assert_array_equal(by_function.ref_shape, by_array.ref_shape)
    np.testing.assert_array_equal(by_function.dProd, by_array.dProd)


def test_bad_inputs_raise():
    with pytest.raises(ValueError):
        pooled_sst([ENS[0], []], N_RE, R)
    with pytest.raises(ValueError):
        pooled_sst([ENS[0][:2]], N_RE, R)
