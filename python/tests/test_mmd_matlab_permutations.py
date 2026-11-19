"""``permutations='matlab'``: replay MATLAB's permutation draws exactly.

MATLAB cannot run in CI, so these tests pin the two facts the replay rests on,
then check the whole test against an independent transcription of
``matlab/MMD/mmdTestBoot.m``:

* the generator: ``rng(42); rand(3,1)`` in MATLAB (run by the owner,
  2026-11-04) equals ``np.random.RandomState(42).random_sample(3)``;
* the order: ``[~, ord] = sort(rand(m+n, 1))`` is a stable sort, so a stable
  ``argsort`` gives MATLAB's ``ord`` minus one.

The default stream is untouched: ``permutations='evie'`` is what every existing
result was computed with.
"""

import numpy as np
import pytest
from scipy.spatial.distance import cdist, pdist

from evie.mmd import (
    MMDParams, draw_permutations_matlab, mmd_from_gram, mmd_test_boot, pmmd,
)

# MATLAB, run by the owner on 2026-11-04:  rng(42); rand(3,1)
MATLAB_RNG42_FIRST3 = [0.3745401188, 0.9507143064, 0.7319939418]


def test_generator_is_matlabs():
    u = np.random.RandomState(42).random_sample(3)
    assert np.allclose(u, MATLAB_RNG42_FIRST3, atol=5e-11)


def test_draw_order_is_matlabs_sort():
    # first five uniforms of seed 42: .3745 .9507 .7320 .5987 .1560
    # MATLAB: [~, ord] = sort(...) -> ord = [5 1 4 3 2]; 0-based [4 0 3 2 1]
    perms = draw_permutations_matlab(5, 2, 42)
    assert perms.dtype == np.int64
    assert perms[0].tolist() == [4, 0, 3, 2, 1]
    # each draw consumes the next m+n uniforms of the same stream
    u = np.random.RandomState(42).random_sample(10)
    assert perms[1].tolist() == np.argsort(u[5:], kind='stable').tolist()


def _matlab_mmd_test_boot(X, Y, alpha, shuff, seed):
    """mmdTestBoot.m transcribed, for pooled <= 1000 and sig = -1."""
    rs = np.random.RandomState(seed)                       # rng(seed)
    m, n = len(X), len(Y)
    Z = np.vstack([X, Y])
    scale = np.sqrt(np.median(pdist(Z, 'sqeuclidean')))    # no randsample
    Kz = np.exp(-cdist(Z, Z, 'sqeuclidean') / scale ** 2)
    stat = np.sqrt(max(0.0, Kz[:m, :m].mean() + Kz[m:, m:].mean()
                       - 2 * Kz[:m, m:].mean()))
    null = np.empty(shuff)
    for k in range(shuff):
        ord_ = np.argsort(rs.random_sample(m + n), kind='stable')
        Ks = Kz[np.ix_(ord_, ord_)]
        null[k] = np.sqrt(max(0.0, Ks[:m, :m].mean() + Ks[m:, m:].mean()
                              - 2 * Ks[:m, m:].mean()))
    kk = min(max(int(np.ceil((1 - alpha) * (shuff + 1))), 1), shuff)
    thresh = np.sort(null)[kk - 1]
    p = (1 + np.sum(null >= stat)) / (1 + shuff)
    return stat, thresh, p


@pytest.fixture(scope="module")
def coords():
    rng = np.random.default_rng(3)
    m, n = 14, 11
    T1, T2 = rng.standard_normal((4, m)), rng.standard_normal((4, n)) + 0.4
    S1, S2 = rng.standard_normal((3, m)), rng.standard_normal((3, n)) * 1.3
    return T1, S1, T2, S2


@pytest.mark.parametrize("shuff", [60, 240])   # sequential path; numba path
def test_pmmd_replays_matlab_on_both_channels(coords, shuff):
    """pMMD.m gives channel tst the seed 42 + tst - 1: 42 for gr, 43 for spd."""
    T1, S1, T2, S2 = coords
    got = pmmd(T1, S1, T2, S2, alpha=0.05, shuff=shuff, test='both',
               permutations='matlab', verbose=False)
    for name, (A, B), seed in (('gr', (T1, T2), 42), ('spd', (S1, S2), 43)):
        stat, thresh, p = _matlab_mmd_test_boot(A.T, B.T, 0.05, shuff, seed)
        r = got[name]
        assert r.test_stat == pytest.approx(stat, rel=1e-12)
        assert r.thresh == pytest.approx(thresh, rel=1e-12)
        assert r.p_value == p


def test_spd_alone_keeps_seed_43(coords):
    """An spd-only run is pMMD.m's tst = 2, so it keeps seed + 1 too."""
    T1, S1, T2, S2 = coords
    got = pmmd(T1, S1, T2, S2, shuff=60, test='spd', permutations='matlab',
               verbose=False)
    _, thresh, p = _matlab_mmd_test_boot(S1.T, S2.T, 0.05, 60, 43)
    assert got['spd'].p_value == p
    assert got['spd'].thresh == pytest.approx(thresh, rel=1e-12)


def test_default_stream_is_unchanged(coords):
    T1, S1, T2, S2 = coords
    a = pmmd(T1, S1, T2, S2, shuff=60, verbose=False)
    b = pmmd(T1, S1, T2, S2, shuff=60, permutations='evie', verbose=False)
    for name in ('gr', 'spd'):
        assert a[name].p_value == b[name].p_value
        assert a[name].thresh == b[name].thresh


def test_refuses_the_median_subsample_it_cannot_replay():
    rng = np.random.default_rng(0)
    X, Y = rng.standard_normal((600, 2)), rng.standard_normal((401, 2))
    with pytest.raises(ValueError, match="randsample"):
        mmd_test_boot(X, Y, params=MMDParams(sig=-1, shuff=10,
                                             permutations='matlab'))
    # an explicit bandwidth draws nothing, so the replay is exact again
    r = mmd_test_boot(X, Y, params=MMDParams(sig=1.0, shuff=10,
                                             permutations='matlab'))
    assert 0 < r.p_value <= 1


def test_bad_values_are_refused():
    Kz = np.eye(4)
    with pytest.raises(ValueError, match="permutations must be one of"):
        mmd_from_gram(Kz, 2, 2, shuff=5, permutations='mt19937')
    with pytest.raises(ValueError, match="live `rng`"):
        mmd_from_gram(Kz, 2, 2, shuff=5, permutations='matlab',
                      rng=np.random.default_rng(1))


def _closed_ensemble(n, seed, wobble):
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 2.0 * np.pi, 90)
    out = []
    for _ in range(n):
        rad = (1.0 + wobble * np.cos(2.0 * t + rng.uniform(0.0, 2.0 * np.pi))
               + 0.05 * rng.standard_normal())
        pts = np.column_stack([rad * np.cos(t), rad * np.sin(t)])
        out.append(pts - pts.mean(axis=0))
    return out


def test_shapemmd_passes_the_stream_and_can_return_matlabs_tthresh():
    """MATLAB's shapemmd returns critical values where evie returns p-values."""
    from evie.mmd import shapemmd
    from evie.planar_curves import chiral_reference
    X1, X2 = _closed_ensemble(10, 0, 0.25), _closed_ensemble(10, 100, 0.35)
    params = MMDParams(sig=-1, shuff=40, alpha=0.05, n_jobs=1, test='both',
                       permutations='matlab')
    _, _, tth, SST1, SST2, *_ = shapemmd([4], [24], X1, X2, params,
                                         ref_shape=chiral_reference,
                                         tthresh='thresh')
    ref = pmmd(SST1.gr_coords[:4], SST1.spd_coords, SST2.gr_coords[:4], SST2.spd_coords, shuff=40,
               permutations='matlab', verbose=False)
    assert tth[0, 0, 0] == ref['gr'].thresh
    assert tth[0, 0, 1] == ref['spd'].thresh
    with pytest.raises(ValueError, match="tthresh"):
        shapemmd([4], [24], X1, X2, params, tthresh='critical')
