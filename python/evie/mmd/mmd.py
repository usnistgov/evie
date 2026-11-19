"""
Maximum Mean Discrepancy (MMD) two-sample hypothesis testing.

Implements bootstrap-based MMD tests for comparing distributions on
product manifolds (Grassmannian x SPD).

Supports parallel permutation testing via:
- Numba JIT (if available)
- Multiprocessing fallback

Author: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
Python port: Claude Code
"""

import numpy as np
from scipy.spatial.distance import pdist, cdist
from dataclasses import dataclass
from typing import List, Optional, Literal
import warnings
from concurrent.futures import ThreadPoolExecutor
import os

# Check for numba availability
try:
    from numba import njit, prange
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False


@dataclass
class MMDResult:
    """Result container for MMD test."""
    test_stat: float       # MMD test statistic
    thresh: float          # Decision threshold (1-alpha quantile)
    p_value: float         # Empirical p-value
    reject: bool           # True if H0 rejected (distributions differ)
    sigma: float           # Kernel bandwidth used
    wit_x: Optional[np.ndarray] = None  # Witness function evaluations at X centers (m,)
    wit_y: Optional[np.ndarray] = None  # Witness function evaluations at Y centers (n,)


@dataclass
class MMDParams:
    """Parameters for MMD test.

    Used by both low-level ``pmmd``/``mmd_test_boot`` and the higher-level
    ``shapemmd`` pipeline.  Fields ``test`` and ``i_PGA`` are only relevant
    to ``shapemmd``; low-level callers may ignore them.
    """
    sig: float = -1        # Kernel bandwidth (-1 for median heuristic)
    shuff: int = 1000      # Number of bootstrap permutations
    stnd: bool = False     # Standardize coordinates
    alpha: float = 0.05    # Significance level
    n_jobs: int = -1       # Number of parallel workers (-1 = auto)
    test: Literal['gr', 'spd', 'both'] = 'both'  # Which manifold(s) to test
    i_PGA: Optional[np.ndarray] = None  # Sample indices for PGA subset
    # Permutation stream: 'evie' (default) or 'matlab', which replays the
    # draws of MATLAB's mmdTestBoot.m (see draw_permutations_matlab).
    permutations: Literal['evie', 'matlab'] = 'evie'


def draw_permutations(total, n_shuff, rng):
    """Draw every permutation up front, from ONE generator stream.

    **This is what makes the answer independent of the executor.** The three
    permutation loops below (numba, multiprocessing, sequential) used to draw
    their own permutations, and they drew them *differently*:

    * the numba loop must use the legacy global ``np.random`` -- ``@njit`` does
      not support the ``Generator`` API -- so it called
      ``np.random.seed(s); np.random.permutation(total)``;
    * the other two used ``default_rng(...).permutation(total)``.

    Legacy and ``Generator`` produce completely different permutations from the
    same integer seed (``np.random.seed(12345); np.random.permutation(10)`` is
    ``[0 7 3 9 6 4 1 8 5 2]`` where ``default_rng(12345).permutation(10)`` is
    ``[4 8 1 3 7 9 6 0 2 5]``), and the multiprocessing loop additionally
    re-seeded from ``seed`` instead of continuing the caller's ``rng``.

    So one call with one seed produced three different null distributions
    depending on which accelerator happened to be installed -- measured on a
    40/35 split at B=200: p = 0.00995, 0.00498 and 0.00995 from the three
    paths. None of them is statistically *wrong* (each is a valid uniform
    permutation null, and the spread is one draw crossing the threshold at a
    p-resolution of 1/201), but "the same seed gives the same answer" is not
    negotiable in a package whose output is a p-value. Installing an optional
    accelerator must not move a published number.

    Memory is ``n_shuff * total`` int64, which is smaller than the
    ``total**2`` Gram matrix already in hand whenever ``n_shuff < total``.

    Parameters
    ----------
    total : int
        Pooled sample size, ``m + n``.
    n_shuff : int
        Number of permutation draws, ``B``.
    rng : numpy Generator
        The single stream every draw comes from.

    Returns
    -------
    perms : ndarray, shape (n_shuff, total), dtype int64
    """
    perms = np.empty((n_shuff, total), dtype=np.int64)
    for i in range(n_shuff):
        perms[i] = rng.permutation(total)
    return perms


#: Accepted values of the ``permutations`` option: evie's own stream (the
#: default), or the stream MATLAB's ``mmdTestBoot.m`` draws.
PERMUTATION_STREAMS = ('evie', 'matlab')


def _check_permutations(permutations):
    if permutations not in PERMUTATION_STREAMS:
        raise ValueError(
            f"permutations must be one of {PERMUTATION_STREAMS}, "
            f"got {permutations!r}")
    return permutations


def draw_permutations_matlab(total, n_shuff, seed):
    """The permutations MATLAB's ``mmdTestBoot.m`` draws, for exact replay.

    ``mmdTestBoot.m`` calls ``rng(seed)`` on entry and then, for each draw in
    turn, ``[~, ord] = sort(rand(m+n, 1))``.  ``rng(seed)`` seeds MATLAB's
    default Mersenne Twister exactly as ``np.random.RandomState(seed)`` seeds
    NumPy's, and both make doubles the same way, so the uniforms agree: the
    owner checked ``rng(42); rand(3,1)`` in MATLAB on 2026-11-04 against
    ``RandomState(42).random_sample(3)`` (0.3745401188, 0.9507143064,
    0.7319939418).  ``sort`` is stable in MATLAB, so a stable ``argsort`` gives
    the same order, 0-based where MATLAB's is 1-based.

    Exact only when nothing else consumed MATLAB's stream first.  With
    ``sig = -1`` and more than 1000 pooled samples, ``mmdTestBoot.m`` calls
    ``randsample`` for the median-heuristic subsample before these draws, and
    that is not reproduced here; :func:`mmd_test_boot` refuses that case.

    Returns
    -------
    perms : ndarray, shape (n_shuff, total), dtype int64
    """
    rs = np.random.RandomState(int(seed))
    perms = np.empty((n_shuff, total), dtype=np.int64)
    for i in range(n_shuff):
        perms[i] = np.argsort(rs.random_sample(total), kind='stable')
    return perms


# Numba-accelerated permutation loop (if available)
if HAS_NUMBA:
    @njit(parallel=True, cache=True)
    def _permutation_loop_numba(Kz, m, n, n_shuff, perms):
        """
        Parallelized permutation loop using Numba.

        Consumes permutations drawn by :func:`draw_permutations` rather than
        generating its own -- see that function for why.

        Parameters
        ----------
        Kz : ndarray, shape (m+n, m+n)
            Combined kernel matrix.
        m : int
            Number of samples in X.
        n : int
            Number of samples in Y.
        n_shuff : int
            Number of permutations.
        perms : ndarray, shape (n_shuff, m+n)
            Pre-drawn permutation indices, one row per draw.

        Returns
        -------
        MMD_rnd : ndarray
            MMD values for each permutation.
        """
        total = m + n
        MMD_rnd = np.zeros(n_shuff)

        for i in prange(n_shuff):
            ind_shuff = perms[i]

            # Extract shuffled sub-blocks
            sum_kxx = 0.0
            sum_kyy = 0.0
            sum_kxy = 0.0

            for ii in range(m):
                for jj in range(m):
                    sum_kxx += Kz[ind_shuff[ii], ind_shuff[jj]]

            for ii in range(m, total):
                for jj in range(m, total):
                    sum_kyy += Kz[ind_shuff[ii], ind_shuff[jj]]

            for ii in range(m):
                for jj in range(m, total):
                    sum_kxy += Kz[ind_shuff[ii], ind_shuff[jj]]

            mean_kxx = sum_kxx / (m * m)
            mean_kyy = sum_kyy / (n * n)
            mean_kxy = sum_kxy / (m * n)

            # Clamp MMD^2 to >= 0 before sqrt.  The biased estimator can be
            # slightly negative from floating-point roundoff when the two
            # ensembles are nearly identical; without the clamp sqrt(-tiny)
            # returns NaN and downstream p-values become spuriously 0.
            mmd_sq = mean_kxx + mean_kyy - 2 * mean_kxy
            if mmd_sq < 0.0:
                mmd_sq = 0.0
            MMD_rnd[i] = np.sqrt(mmd_sq)

        return MMD_rnd


def _single_permutation(args):
    """Worker for the multiprocessing loop.

    Takes a pre-drawn permutation, not a seed: the draw belongs to the
    caller's single stream (see :func:`draw_permutations`), so a worker
    process cannot introduce its own randomness.
    """
    Kz, m, n, ind_shuff = args
    Kz_shuff = Kz[np.ix_(ind_shuff, ind_shuff)]

    kxx_shuff = Kz_shuff[:m, :m]
    kyy_shuff = Kz_shuff[m:, m:]
    kxy_shuff = Kz_shuff[:m, m:]

    # Clamp MMD^2 to >= 0 before sqrt (see _permutation_loop_numba for rationale).
    return np.sqrt(max(0.0, np.mean(kxx_shuff) + np.mean(kyy_shuff) - 2 * np.mean(kxy_shuff)))


# ---------------------------------------------------------------------------
# Chunked dispatch for progress reporting
# ---------------------------------------------------------------------------
#
# DELIBERATE TRADEOFF: the live MMD progress bar drives ``_permutation_loop_
# _numba`` in chunks instead of one monolithic call so a Python-level
# ``progress_callback`` can fire between chunks.  Inside a ``@njit(parallel=
# True)`` body Python callbacks would defeat the JIT.
#
# Estimated cost: ~5–10% throughput at the default ``n_shuff=200`` (twenty
# JIT re-entries pay a small fixed cost per call); the relative loss
# vanishes as ``n_shuff`` grows.  See memory note
# ``project_pmmd_chunking_tradeoff.md`` for the full rationale and a recipe
# for reverting to the monolithic call if pMMD becomes a bottleneck.

PMMD_PROGRESS_CHUNKS = 20  # max chunks per pmmd call


def pmmd_chunk_count(n_shuff: int) -> int:
    """How many chunks ``_permutation_loop_chunked`` will actually run.

    Used by callers (e.g. ``shapemmd``) to size a progress bar's total
    upfront so the bar fills exactly.  The chunk size is ``ceil(n_shuff /
    target_chunks)`` and the chunk count is ``ceil(n_shuff / chunk_size)``
    — must match the loop in ``_permutation_loop_chunked`` exactly,
    otherwise the bar's predicted total drifts from the number of ticks
    that actually fire.
    """
    if n_shuff <= 0:
        return 0
    target_chunks = min(PMMD_PROGRESS_CHUNKS, n_shuff)
    chunk_size = (n_shuff + target_chunks - 1) // target_chunks
    return (n_shuff + chunk_size - 1) // chunk_size


def _permutation_loop_chunked(Kz, m, n, n_shuff, perms,
                              progress_callback=None):
    """Chunked wrapper around the JIT'd permutation loop.

    Bit-equivalent to a single ``_permutation_loop_numba(Kz, m, n, n_shuff,
    perms)`` because the chunks are contiguous slices of a pre-drawn
    permutation array — nothing is generated per chunk.

    Calls ``progress_callback(chunk_size)`` after each chunk completes when
    a callback is supplied.  Use ``pmmd_chunk_count(n_shuff)`` to compute
    the total advances upfront.
    """
    n_chunks = pmmd_chunk_count(n_shuff)
    if n_chunks == 0:
        return np.zeros(0)

    chunk_size = (n_shuff + n_chunks - 1) // n_chunks  # ceil
    MMD_rnd = np.zeros(n_shuff)
    for c in range(n_chunks):
        lo = c * chunk_size
        hi = min(lo + chunk_size, n_shuff)
        if lo >= hi:
            break
        chunk_n = hi - lo
        MMD_rnd[lo:hi] = _permutation_loop_numba(
            Kz, m, n, chunk_n, perms[lo:hi]
        )
        if progress_callback is not None:
            progress_callback(1)
    return MMD_rnd


def _permutation_loop_sequential(Kz, m, n, n_shuff, perms):
    """Sequential permutation loop.

    Consumes the same pre-drawn ``perms`` every other loop does, so its
    output is identical to theirs -- only the speed differs.
    """
    MMD_rnd = np.zeros(n_shuff)

    for i in range(n_shuff):
        ind_shuff = perms[i]
        Kz_shuff = Kz[np.ix_(ind_shuff, ind_shuff)]

        kxx_shuff = Kz_shuff[:m, :m]
        kyy_shuff = Kz_shuff[m:, m:]
        kxy_shuff = Kz_shuff[:m, m:]

        # Clamp MMD^2 to >= 0 before sqrt (see _permutation_loop_numba for rationale).
        MMD_rnd[i] = np.sqrt(max(0.0, np.mean(kxx_shuff) + np.mean(kyy_shuff) - 2 * np.mean(kxy_shuff)))

    return MMD_rnd


def _permutation_loop_parallel(Kz, m, n, n_shuff, perms, n_jobs):
    """Threaded permutation loop.

    Takes pre-drawn permutations rather than a seed.  It previously built its
    own ``default_rng(seed)`` and ignored the caller's stream entirely, which
    was one of the two ways this function's answer could differ from the
    others'.
    """
    # Determine number of workers
    if n_jobs == -1:
        n_jobs = os.cpu_count() or 1
    n_jobs = min(n_jobs, n_shuff)

    # Use ThreadPoolExecutor (avoids pickling issues with shared Kz)
    args_list = [(Kz, m, n, perms[i]) for i in range(n_shuff)]

    with ThreadPoolExecutor(max_workers=n_jobs) as executor:
        MMD_rnd = np.array(list(executor.map(_single_permutation, args_list)))

    return MMD_rnd


# ---------------------------------------------------------------------------
# Shared scaling conventions
#
# These three helpers are the single source of truth for the conventions that
# every routine in this module must agree on.  They were factored out because
# ``mmd_test_boot`` and ``compute_witness`` previously duplicated them and were
# kept in step only by a docstring promise -- which is exactly how the
# MATLAB/Python ``stnd`` divergence (ddof) survived undetected.
#
# CONVENTIONS (matching matlab/MMD/mmdTestBoot.m):
#
#   standardization : reference is X (the FIRST ensemble) only; the mean is
#       taken to be 0, not the sample mean, because SST coordinates are
#       naturally centered.  Scale is the SAMPLE std with the N-1 denominator
#       (``ddof=1``), matching MATLAB's ``std(X,0,1)``.  Zero/non-finite scales
#       are replaced by 1.
#   bandwidth : median heuristic over the POOLED [X;Y] sample (not X alone),
#       subsampled to 1000 points without replacement when larger.  ``scale``
#       is sqrt(median(squared distances)).
#   kernel : exp(-d^2 / scale^2).  NOTE there is NO factor of 1/2 in the
#       exponent.  A kernel written exp(-d^2/(2*s^2)) corresponds to
#       s = scale/sqrt(2); see docs/mmd-conventions.md before quoting a
#       bandwidth in a manuscript.
#   estimator : BIASED (V-statistic) MMD^2, i.e. full block means including
#       the diagonal, clamped at 0 before the square root.
# ---------------------------------------------------------------------------

def _standardize_pair(X, Y, stnd):
    """Apply the shared standardization convention to a pair of ensembles.

    Returns ``(X, Y)`` unchanged when ``stnd`` is False.  Otherwise both are
    divided by the per-feature standard deviation of ``X`` (N-1 denominator),
    leaving the mean untouched.
    """
    if not stnd:
        return X, Y

    if X.shape[0] > 1:
        sigma_std = np.std(X, axis=0, ddof=1)
    else:
        # A single observation has no sample std; MATLAB's std() returns 0
        # here and the zero-guard below would map it to 1 anyway.
        sigma_std = np.zeros(X.shape[1])

    sigma_std = np.asarray(sigma_std, dtype=float).copy()
    sigma_std[~np.isfinite(sigma_std) | (sigma_std == 0)] = 1.0

    return X / sigma_std, Y / sigma_std


def _resolve_bandwidth(X, Y, sig, rng):
    """Resolve the Gaussian bandwidth under the shared convention.

    ``sig == -1`` selects the pooled median heuristic; any other value is
    returned unchanged (an explicitly supplied bandwidth).
    """
    if sig != -1:
        return float(sig)

    Z = np.vstack([X, Y])
    size1 = Z.shape[0]

    if size1 > 1000:
        idx = rng.choice(size1, 1000, replace=False)
        Z_med = Z[idx, :]
    else:
        Z_med = Z

    sq_dists = pdist(Z_med, 'sqeuclidean')
    scale = np.sqrt(np.median(sq_dists))

    if scale == 0:
        scale = 1.0
        warnings.warn("Median distance is zero, using scale=1.0")

    return float(scale)


def _gaussian_gram(A, B, scale):
    """Gaussian Gram block under the shared convention, ``exp(-d^2/scale^2)``.

    Note the absent factor of 1/2 in the exponent; see the convention block.
    """
    return np.exp(-cdist(A, B, 'sqeuclidean') / (scale ** 2))


def _permutation_p_value(null_stats, observed, n_draw):
    """Exact permutation p-value, ``(1 + #{null >= observed}) / (1 + B)``.

    This is the convention of Phipson and Smyth (2010), "Permutation P-values
    Should Never Be Zero", Stat. Appl. Genet. Mol. Biol. 9(1):39, and is proved
    exactly valid for randomly drawn permutations by Hemerik and Goeman (2018),
    "Exact testing with random permutations", TEST 27:811-825.

    The observed statistic is itself one of the ``B + 1`` values realizable
    under exchangeability, so it belongs in the reference set.  Omitting it --
    i.e. the plain ``mean(null >= observed)`` -- understates the p-value by
    about ``1/B``, permits an impossible p-value of exactly 0, and yields a
    test that is anti-conservative rather than exact.
    """
    b = int(np.sum(null_stats >= observed))
    return (1.0 + b) / (1.0 + float(n_draw))


def mmd_from_gram(
    Kz: np.ndarray,
    m: int,
    n: int,
    alpha: float = 0.05,
    shuff: int = 1000,
    seed: int = 42,
    n_jobs: int = -1,
    progress_callback=None,
    rng=None,
    permutations: str = 'evie',
):
    """Two-sample MMD test read directly off a precomputed Gram matrix.

    This is the block-average core shared by every channel of the gated tree:
    given the pooled Gram matrix partitioned conformally with the two
    ensembles, the squared MMD is

        mean(K^XX) + mean(K^YY) - 2 mean(K^XY),

    and a permutation draw re-indexes ``Kz`` symmetrically and re-averages --
    it evaluates no kernel.  Exposing this level is what lets ``gmmd`` build
    ``K_h``, ``K_q`` and ``K_f = K_h o K_q`` once and share them across the
    gate, the marginals, and the HSIC audit.

    Parameters
    ----------
    Kz : ndarray, shape (m + n, m + n)
        Pooled Gram matrix, first ``m`` rows/cols the first ensemble.
    m, n : int
        Ensemble sizes.
    alpha : float, optional
        Significance level for this channel.  Callers running several channels
        are responsible for splitting the budget (``gmmd`` does).
    shuff : int, optional
        Number of permutation draws, ``B``.
    seed : int, optional
        Seed for the permutation stream.
    n_jobs : int, optional
        Parallel workers; 0 forces the sequential path.
    rng : numpy Generator, optional
        Live generator to draw from.  When given it takes precedence over
        ``seed``; callers that already consumed draws from a stream (e.g. the
        median-heuristic subsample) pass it so the permutation stream stays
        bit-identical to the pre-refactor single-stream behavior.
    permutations : {'evie', 'matlab'}, optional
        ``'evie'`` (default) draws from evie's own stream.  ``'matlab'``
        replays the draws of MATLAB's ``mmdTestBoot.m`` for ``seed``
        (:func:`draw_permutations_matlab`); that stream is seeded, so ``rng``
        must not be given with it.

    Returns
    -------
    test_stat, thresh, p_value, reject
    """
    total = m + n
    if Kz.shape != (total, total):
        raise ValueError(
            f"Kz has shape {Kz.shape}, expected {(total, total)} for m={m}, n={n}"
        )
    _check_permutations(permutations)
    if permutations == 'matlab' and rng is not None:
        raise ValueError(
            "permutations='matlab' replays MATLAB's stream from `seed`; a live "
            "`rng` cannot be continued into it")

    if rng is None and permutations == 'evie':
        rng = np.random.default_rng(seed)

    kxx = Kz[:m, :m]
    kyy = Kz[m:, m:]
    kxy = Kz[:m, m:]

    # Biased (V-statistic) estimator, clamped before the root -- see the
    # convention block above.
    test_stat = np.sqrt(max(0.0, np.mean(kxx) + np.mean(kyy) - 2 * np.mean(kxy)))

    # EVERY path consumes the SAME permutations, drawn here from the caller's
    # single stream.  The branch below chooses only *who does the arithmetic*,
    # never *what arithmetic is done* -- installing or losing an accelerator
    # cannot move a p-value.  See draw_permutations() for what this replaced
    # and what it cost.
    if permutations == 'matlab':
        perms = draw_permutations_matlab(m + n, shuff, seed)
    else:
        perms = draw_permutations(m + n, shuff, rng)

    use_parallel = n_jobs != 0 and shuff >= 100

    if use_parallel and HAS_NUMBA:
        MMD_rnd = _permutation_loop_chunked(
            Kz, m, n, shuff, perms, progress_callback=progress_callback,
        )
    elif use_parallel:
        MMD_rnd = _permutation_loop_parallel(Kz, m, n, shuff, perms, n_jobs)
        if progress_callback is not None:
            progress_callback(pmmd_chunk_count(shuff))
    else:
        MMD_rnd = _permutation_loop_sequential(Kz, m, n, shuff, perms)
        if progress_callback is not None:
            progress_callback(pmmd_chunk_count(shuff))

    # Critical value consistent with the (1+b)/(1+B) p-value: reject when
    # p <= alpha, so the reported threshold is the corresponding order
    # statistic of the B draws.
    MMD_rnd_sorted = np.sort(MMD_rnd)
    k = int(np.ceil((1.0 - alpha) * (shuff + 1)))
    k = min(max(k, 1), shuff)
    thresh = MMD_rnd_sorted[k - 1]

    p_value = _permutation_p_value(MMD_rnd, test_stat, shuff)
    reject = p_value <= alpha

    return test_stat, thresh, p_value, reject


def _mmd_result_from_gram(
    Kz, m, n, alpha, params, seed, progress_callback=None, sigma=float('nan'),
):
    """``MMDResult`` from a precomputed Gram matrix, witnesses included.

    The witness vectors are the same block sums ``mmd_test_boot`` forms; they
    are recoverable from the Gram matrix alone, so a channel reading a shared
    matrix loses nothing relative to one that built its own.
    """
    kxx = Kz[:m, :m]
    kyy = Kz[m:, m:]
    kxy = Kz[:m, m:]

    wit_x = np.sum(kxx, axis=1) / m - np.sum(kxy, axis=1) / n
    wit_y = np.sum(kxy, axis=0) / m - np.sum(kyy, axis=1) / n

    test_stat, thresh, p_value, reject = mmd_from_gram(
        Kz, m, n,
        alpha=alpha,
        shuff=params.shuff,
        seed=seed,
        n_jobs=params.n_jobs,
        progress_callback=progress_callback,
        permutations=params.permutations,
    )

    return MMDResult(
        test_stat=test_stat,
        thresh=thresh,
        p_value=p_value,
        reject=reject,
        sigma=sigma,
        wit_x=wit_x,
        wit_y=wit_y,
    )


def hsic_test(
    Kh: np.ndarray,
    Kq: np.ndarray,
    alpha: float = 0.05,
    shuff: int = 1000,
    seed: int = 42,
):
    """Within-ensemble HSIC independence test from two precomputed Grams.

    Audits the FTE leaf of :func:`gmmd`.  Corollary "implicit coupling
    attribution" (ii) says the two ensembles cannot *both* carry independent
    ``(t, l)``, so a pure-coupling verdict predicts that at least one
    per-ensemble HSIC rejects; if neither does at adequate power the leaf is
    internally inconsistent and should be reported as a finite-sample error.

    The statistic is the biased estimator

        HSIC = tr(Kh H Kq H) / n^2,     H = I - (1/n) 11^T,

    computed on ONE ensemble -- pass the principal blocks ``Kh[E,E]`` and
    ``Kq[E,E]``.  No kernel is evaluated: the blocks are the ones the gate and
    the marginals already read.

    The null permutes the *pairing* inside the ensemble -- one permutation
    applied to the rows and columns of ``Kq`` only, with ``Kh`` held fixed.
    Unlike the rank transform a copula test would need, this leaves the
    observations exchangeable, so the null is exactly valid.

    Parameters
    ----------
    Kh, Kq : ndarray, shape (n, n)
        Within-ensemble Gram blocks for the two factors, same ordering.
    alpha : float, optional
        Significance level for this audit.
    shuff : int, optional
        Number of permutation draws.
    seed : int, optional
        Seed for the permutation stream.

    Returns
    -------
    dict with keys ``stat``, ``p_value``, ``reject``, ``thresh``.
    """
    Kh = np.asarray(Kh, dtype=float)
    Kq = np.asarray(Kq, dtype=float)

    if Kh.shape != Kq.shape or Kh.ndim != 2 or Kh.shape[0] != Kh.shape[1]:
        raise ValueError(
            f"Kh and Kq must be square and identically shaped; got "
            f"{Kh.shape} and {Kq.shape}"
        )

    n = Kh.shape[0]
    if n < 3:
        raise ValueError(f"HSIC needs at least 3 observations, got {n}")

    rng = np.random.default_rng(seed)

    # Double-centering: H K H, done by row/column mean subtraction rather than
    # forming H, which is the same operation at O(n^2) instead of O(n^3).
    def _center(K):
        row = K.mean(axis=0, keepdims=True)
        col = K.mean(axis=1, keepdims=True)
        return K - row - col + K.mean()

    Kh_c = _center(Kh)

    def _stat(Kq_mat):
        # tr(Kh H Kq H) / n^2 = sum((H Kh H) o (H Kq H)) / n^2, both symmetric.
        return float(np.sum(Kh_c * _center(Kq_mat)) / (n ** 2))

    stat = _stat(Kq)

    null = np.empty(shuff, dtype=float)
    for i in range(shuff):
        perm = rng.permutation(n)
        null[i] = _stat(Kq[np.ix_(perm, perm)])

    null_sorted = np.sort(null)
    k = int(np.ceil((1.0 - alpha) * (shuff + 1)))
    k = min(max(k, 1), shuff)

    p_value = _permutation_p_value(null, stat, shuff)

    return {
        'stat': stat,
        'thresh': null_sorted[k - 1],
        'p_value': p_value,
        'reject': p_value <= alpha,
    }


def mmd_test_boot(
    X: np.ndarray,
    Y: np.ndarray,
    alpha: float = 0.05,
    params: Optional[MMDParams] = None,
    seed: int = 42,
    progress_callback=None,
) -> MMDResult:
    """
    Two-sample MMD test with bootstrap permutation null.

    Performs a non-parametric two-sample test asking whether X and Y
    were drawn from the same distribution. The test statistic is the
    square-root of the biased MMD estimator computed with a Gaussian
    RBF kernel. A permutation null distribution is constructed by
    shuffling the pooled kernel matrix.

    Parameters
    ----------
    X : ndarray, shape (m, d)
        Data matrix; each row is an i.i.d. draw from distribution p.
    Y : ndarray, shape (n, d)
        Data matrix; each row is an i.i.d. draw from distribution q.
    alpha : float, optional
        Significance level. Default 0.05.
    params : MMDParams, optional
        Test parameters. If None, uses defaults.  ``params.permutations =
        'matlab'`` replays the permutation draws of MATLAB's
        ``mmdTestBoot.m`` for the same ``seed`` (:func:`draw_permutations_matlab`).
        It raises for ``sig = -1`` with more than 1000 pooled samples, where
        MATLAB's median-heuristic subsample (``randsample``) is not reproduced;
        pass the bandwidth explicitly there.
    seed : int, optional
        Random seed for reproducibility. Default 42.

    Returns
    -------
    result : MMDResult
        Test results including statistic, threshold, p-value, and decision.

    Notes
    -----
    - The RBF kernel is K(x) = exp(-||x-y||^2 / sigma^2)
    - Median heuristic: sigma = median of pairwise distances on pooled data
    - The p-value is (1 + #{null >= test_stat}) / (1 + shuff)

    Examples
    --------
    >>> np.random.seed(1)
    >>> X = np.random.randn(200, 2)
    >>> Y = np.random.randn(200, 2) + 0.5
    >>> result = mmd_test_boot(X, Y, alpha=0.05)
    >>> print(f"MMD = {result.test_stat:.4f}, p-value = {result.p_value:.4f}")
    """
    if params is None:
        params = MMDParams(alpha=alpha)

    m, d = X.shape
    n = Y.shape[0]

    permutations = _check_permutations(params.permutations)
    if permutations == 'matlab':
        if params.sig == -1 and m + n > 1000:
            raise ValueError(
                f"permutations='matlab' cannot replay MATLAB here: with sig=-1 "
                f"and {m + n} > 1000 pooled samples, mmdTestBoot.m draws the "
                f"median-heuristic subsample with randsample before its "
                f"permutations, and that draw is not reproduced.  Pass the "
                f"bandwidth explicitly (sig > 0)")
        rng = None          # nothing below draws: the stream is MATLAB's
    else:
        rng = np.random.default_rng(seed)

    # Make copies to avoid modifying inputs
    X = X.copy()
    Y = Y.copy()

    # Shared conventions -- see the convention block above _standardize_pair.
    X, Y = _standardize_pair(X, Y, params.stnd)
    scale = _resolve_bandwidth(X, Y, params.sig, rng)

    kxx = _gaussian_gram(X, X, scale)
    kyy = _gaussian_gram(Y, Y, scale)
    kxy = _gaussian_gram(X, Y, scale)

    # Witness function evaluations at distinct data centers
    wit_x = np.sum(kxx, axis=1) / m - np.sum(kxy, axis=1) / n
    wit_y = np.sum(kxy, axis=0) / m - np.sum(kyy, axis=1) / n

    Kz = np.block([[kxx, kxy], [kxy.T, kyy]])

    # The statistic, permutation null, threshold and p-value all live in
    # ``mmd_from_gram`` so the gated tree shares one implementation.  ``rng``
    # is passed live so the permutation stream continues the same sequence
    # the median-heuristic subsample drew from.
    test_stat, thresh, p_value, reject = mmd_from_gram(
        Kz, m, n,
        alpha=alpha,
        shuff=params.shuff,
        seed=seed,
        n_jobs=params.n_jobs,
        progress_callback=progress_callback,
        rng=rng,
        permutations=permutations,
    )

    return MMDResult(
        test_stat=test_stat,
        thresh=thresh,
        p_value=p_value,
        reject=reject,
        sigma=scale,
        wit_x=wit_x,
        wit_y=wit_y,
    )


def compute_witness(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    sig: float = -1,
    stnd: bool = False,
    seed: int = 42,
):
    """Compute MMD witness function evaluations at the data centers.

    Factored-out subset of :func:`mmd_test_boot` that produces only the
    witness vectors and the kernel bandwidth — skipping the permutation
    null computation entirely.  Used by the loaded-display workflow to
    re-derive witness values from saved coordinates without redoing the
    bootstrap test.

    The standardization, bandwidth selection, and witness math here are
    bit-identical to ``mmd_test_boot`` so the recomputed values match
    the live run exactly when called with the same ``sig``/``stnd``
    settings on the same coordinates.

    Parameters
    ----------
    X, Y : ndarray
        Coordinate arrays, shape ``(m, d)`` and ``(n, d)`` (e.g.
        ``T.T`` from saved Grassmannian PGA coordinates).
    sig : float, optional
        Kernel bandwidth (-1 for median heuristic).  Default -1.
    stnd : bool, optional
        Standardize using ``X``'s per-feature std.  Default False.
    seed : int, optional
        Random seed used for the median-heuristic subsample when
        ``size > 1000``.  Default 42 (matches ``mmd_test_boot``).

    Returns
    -------
    wit_x : ndarray, shape (m,)
    wit_y : ndarray, shape (n,)
    sigma : float
        Kernel bandwidth that was used.
    """
    rng = np.random.default_rng(seed)

    X = X.copy()
    Y = Y.copy()

    # Shared conventions, so this stays bit-identical to ``mmd_test_boot`` by
    # construction rather than by docstring promise.
    X, Y = _standardize_pair(X, Y, stnd)
    scale = _resolve_bandwidth(X, Y, sig, rng)

    kxx = _gaussian_gram(X, X, scale)
    kyy = _gaussian_gram(Y, Y, scale)
    kxy = _gaussian_gram(X, Y, scale)

    m, n = X.shape[0], Y.shape[0]
    wit_x = np.sum(kxx, axis=1) / m - np.sum(kxy, axis=1) / n
    wit_y = np.sum(kxy, axis=0) / m - np.sum(kyy, axis=1) / n

    return wit_x, wit_y, scale


#: Offset added to ``pmmd``'s ``seed`` for each channel.  The seed decides the
#: median-heuristic subsample once the pooled sample exceeds 1000 shapes, so a
#: witness recomputed for a channel must use that channel's seed to reproduce
#: the bandwidth, and so the witness, that ``pmmd`` used.
CHANNEL_SEED_OFFSET = {'gr': 0, 'spd': 1}


def witness_channels(test: str) -> List[str]:
    """The witness columns a test produces, in ``pmmd``'s order."""
    return [c for c in ('gr', 'spd') if test in (c, 'both')]


def channel_witness(
    channel: str,
    T1: Optional[np.ndarray],
    S1: Optional[np.ndarray],
    T2: Optional[np.ndarray],
    S2: Optional[np.ndarray],
    r: Optional[int] = None,
    *,
    sig: float = -1,
    stnd: bool = False,
    seed: int = 42,
):
    """One channel's witness values at a grid cell, exactly as ``pmmd`` makes them.

    The Grassmannian channel uses the first ``r`` rows of ``T1``/``T2``, as
    ``shapemmd`` passes them to ``pmmd``.  The SPD channel uses all of
    ``S1``/``S2`` and does not depend on ``r``: at a given ``n_re`` its witness
    is the same in every cell of the column.

    Both channels use ``seed + CHANNEL_SEED_OFFSET[channel]``, the seed ``pmmd``
    gives that channel.  ``compute_witness`` called with ``pmmd``'s ``seed``
    alone reproduces the Grassmannian witness but not the SPD one once the
    pooled sample exceeds 1000 shapes, because the median-heuristic subsample
    then differs.

    Returns ``(wit_x, wit_y)``, shapes ``(N1,)`` and ``(N2,)``.
    """
    if channel == 'gr':
        if r is None:
            raise ValueError("the Grassmannian witness needs r")
        X, Y = T1[:int(r), :].T, T2[:int(r), :].T
    elif channel == 'spd':
        X, Y = S1.T, S2.T
    else:
        raise ValueError(f"unknown witness channel {channel!r}")
    wx, wy, _ = compute_witness(X, Y, sig=sig, stnd=stnd,
                                seed=seed + CHANNEL_SEED_OFFSET[channel])
    return wx, wy


def cell_witness(
    T1: Optional[np.ndarray],
    S1: Optional[np.ndarray],
    T2: Optional[np.ndarray],
    S2: Optional[np.ndarray],
    r: Optional[int],
    *,
    test: Literal['gr', 'spd', 'both'] = 'both',
    sig: float = -1,
    stnd: bool = False,
    seed: int = 42,
):
    """Witness values at one ``(r, n_re)`` cell, as ``pmmd`` returns them.

    ``T*``/``S*`` are one ``n_re``'s coordinates (``SST.gr_coords``,
    ``SST.spd_coords``).  The
    result equals the ``wit1``/``wit2`` that ``pmmd`` returns for
    ``pmmd(T1[:r], S1, T2[:r], S2, test=test, sig=sig, stnd=stnd, seed=seed)``,
    without the permutation test.  See :func:`channel_witness`.

    Returns ``(wit1, wit2)``, shapes ``(N1, n_tests)`` and ``(N2, n_tests)``.
    """
    cols = [channel_witness(c, T1, S1, T2, S2, r, sig=sig, stnd=stnd,
                            seed=seed)
            for c in witness_channels(test)]
    wit1 = np.column_stack([c[0] for c in cols])
    wit2 = np.column_stack([c[1] for c in cols])
    return wit1, wit2


def pmmd(
    T1: np.ndarray,
    S1: np.ndarray,
    T2: np.ndarray,
    S2: np.ndarray,
    alpha: float = 0.05,
    test: Literal['gr', 'spd', 'both'] = 'both',
    shuff: int = 1000,
    stnd: bool = False,
    sig: float = -1,
    seed: int = 42,
    progress_callback=None,
    sig_t: Optional[float] = None,
    sig_s: Optional[float] = None,
    grams: Optional[tuple] = None,
    verbose: bool = True,
    permutations: str = 'evie',
) -> dict:
    """
    Two-sample hypothesis test on product-manifold shape coordinates.

    Compares two shape ensembles represented in Grassmannian coordinates
    (T1, T2) and SPD coordinates (S1, S2). Runs separate MMD tests on
    each coordinate block.

    Parameters
    ----------
    T1 : ndarray, shape (r, N1)
        Grassmannian normal coordinates for sample 1.
    S1 : ndarray, shape (d(d+1)/2, N1)
        SPD normal coordinates for sample 1 (3 rows for planar d=2; the MMD
        kernel treats them as generic feature vectors, so any d works).
    T2 : ndarray, shape (r, N2)
        Grassmannian normal coordinates for sample 2.
    S2 : ndarray, shape (d(d+1)/2, N2)
        SPD normal coordinates for sample 2.
    alpha : float, optional
        Significance level. Default 0.05.
    test : {'gr', 'spd', 'both'}, optional
        Which test(s) to run. Default 'both'.
    shuff : int, optional
        Number of bootstrap permutations. Default 1000.
    stnd : bool, optional
        Standardize coordinates. Default False.
    sig : float, optional
        Kernel bandwidth (-1 for median heuristic). Default -1.
    seed : int, optional
        Random seed. Default 42.
    sig_t, sig_s : float, optional
        Per-factor bandwidths overriding ``sig`` for the Grassmannian and SPD
        channels respectively.  ``gmmd`` passes these so the marginal channels
        use the very bandwidths that built ``K_f = K_h o K_q``; an isotropic
        median heuristic on the joint domain would forfeit the factorization.
    grams : tuple of ndarray, optional
        ``(Kh, Kq)`` pooled Gram matrices to read instead of rebuilding.  When
        supplied the marginal tests evaluate no kernel, which is what makes the
        gated tree's "one pair of Gram matrices" accounting literally true.
    verbose : bool, optional
        Print per-channel progress. Default True.
    permutations : {'evie', 'matlab'}, optional
        Permutation stream.  ``'matlab'`` replays MATLAB's ``pMMD.m`` draws
        exactly: each channel uses ``mmdTestBoot.m``'s stream for its seed
        (``seed`` for gr, ``seed + 1`` for spd, as ``pMMD.m`` gives channel
        ``tst`` the seed ``42 + tst - 1``).  See :func:`mmd_test_boot` for the
        one case it refuses.  Default ``'evie'``.

    Returns
    -------
    results : dict
        Dictionary with keys 'gr' and/or 'spd', each containing MMDResult.
        Also includes 'accept_gr', 'accept_spd' booleans (True = fail to reject).

    Notes
    -----
    - Test index 'gr' is Grassmannian only (undulation discrepancy)
    - Test index 'spd' is SPD only (scale discrepancy)
    - accept=True means "fail to reject H0" (samples indistinguishable)
    - ``alpha`` is applied to EACH channel as given.  Any multiplicity
      correction is the caller's contract: to run the two marginals under a
      Bonferroni split, pass ``alpha/2``.  ``gmmd`` does this internally.

    Examples
    --------
    >>> result = pmmd(T1, S1, T2, S2, alpha=0.05, test='gr')
    >>> if result['accept_gr']:
    ...     print("Fail to reject: shapes are similar")
    """
    _check_permutations(permutations)
    params_t = MMDParams(
        sig=sig if sig_t is None else sig_t,
        shuff=shuff, stnd=stnd, alpha=alpha, permutations=permutations,
    )
    params_s = MMDParams(
        sig=sig if sig_s is None else sig_s,
        shuff=shuff, stnd=stnd, alpha=alpha, permutations=permutations,
    )
    Kh, Kq = (None, None) if grams is None else grams

    results = {}

    N1 = T1.shape[1]
    N2 = T2.shape[1]

    # Determine which tests to run and preallocate witness arrays
    tests_to_run = []
    if test in ['gr', 'both']:
        tests_to_run.append('gr')
    if test in ['spd', 'both']:
        tests_to_run.append('spd')

    n_tests = len(tests_to_run)
    wit1 = np.zeros((N1, n_tests))
    wit2 = np.zeros((N2, n_tests))

    channels = {
        'gr': ("Testing Grassmannian coords ... (undulation discrepancy)",
               T1.T, T2.T, params_t, Kh, seed + CHANNEL_SEED_OFFSET['gr'],
               'accept_gr'),
        'spd': ("Testing SPD coords ... (scale discrepancy)",
                S1.T, S2.T, params_s, Kq, seed + CHANNEL_SEED_OFFSET['spd'],
                'accept_spd'),
    }

    for tst_idx, tst_name in enumerate(tests_to_run):
        label, Xc, Yc, params_c, Kc, seed_c, accept_key = channels[tst_name]
        if verbose:
            print(label)

        if Kc is None:
            tst_result = mmd_test_boot(
                Xc, Yc, alpha=alpha, params=params_c, seed=seed_c,
                progress_callback=progress_callback,
            )
        else:
            # Shared Gram supplied by ``gmmd``: this is the same matrix whose
            # Hadamard product built the gate's ``K_f``, so no kernel is
            # re-evaluated and the factorization is exact by construction.
            tst_result = _mmd_result_from_gram(
                Kc, N1, N2, alpha=alpha, params=params_c, seed=seed_c,
                progress_callback=progress_callback, sigma=params_c.sig,
            )

        results[tst_name] = tst_result
        results[accept_key] = not tst_result.reject

        # Collect witness evaluations
        if tst_result.wit_x is not None:
            wit1[:, tst_idx] = tst_result.wit_x
            wit2[:, tst_idx] = tst_result.wit_y

        if verbose:
            if tst_result.reject:
                print(f"  REJECT NULL (p != q), MMD = {tst_result.test_stat:.6f}, p-val = {tst_result.p_value:.4f}")
            else:
                print(f"  ACCEPT (fail to reject) NULL (p = q), MMD = {tst_result.test_stat:.6f}, p-val = {tst_result.p_value:.4f}")

            # Resolution of the permutation p-value is 1/(B+1) under the
            # (1+b)/(1+B) convention.
            if abs(tst_result.p_value - alpha) <= 1 / (shuff + 1):
                print(f"  WARNING: Possibly too close to call ... |p - alpha| = {abs(tst_result.p_value - alpha):.6f}")

    results['wit1'] = wit1
    results['wit2'] = wit2

    return results


def gmmd(
    T1: np.ndarray,
    S1: np.ndarray,
    T2: np.ndarray,
    S2: np.ndarray,
    alpha: float = 0.05,
    shuff: int = 1000,
    stnd: bool = False,
    sig_t: float = -1,
    sig_s: float = -1,
    seed: int = 42,
    audit: bool = False,
    n_jobs: int = -1,
    verbose: bool = True,
    progress_callback=None,
) -> dict:
    """Gated MMD: the gated explainable decision tree on separable coordinates.

    Implements the decision architecture of the PMD manuscript.  A single
    *gate* -- the joint MMD carrying the separable tensor-product kernel --
    asks at full ``alpha`` whether a discrepancy exists at all.  Only if it
    rejects do the marginals run, at ``alpha/2`` each, to say which component
    owns it.  If neither does, the leaf is **FTE** ("failed to explain"): the
    coupling channel is assigned ``H_C = 0`` by elimination rather than tested.

    All three channels read ONE pair of Gram matrices::

        K_h = h(t_i, t_j),   K_q = q(l_i, l_j),   K_f = K_h o K_q

    the Hadamard product being the finite realization of the tensor-product
    kernel on paired observations -- the separable shape tensor delivers one
    ``(t, l)`` per curve, so only the diagonal of the Kronecker product is
    ever populated.  This is why the gate costs no kernel evaluations.

    IMPORTANT (scaling): the factorization ``K_f = K_h o K_q`` is exact only
    under PER-FACTOR bandwidths.  Calling a joint MMD on concatenated
    ``[T; S]`` coordinates with the median heuristic would compute a single
    ISOTROPIC bandwidth on the product domain and silently forfeit it.  This
    routine resolves ``sigma_t`` and ``sigma_s`` separately, exactly as the two
    marginal tests would, and reuses them everywhere.

    Parameters
    ----------
    T1, S1 : ndarray, shape (r, N1) and (d(d+1)/2, N1)
        Undulation and scale coordinates for ensemble 1 (the reference).
    T2, S2 : ndarray
        The same for ensemble 2.
    alpha : float, optional
        Total significance level.  The gate spends all of it; the marginals
        split it Bonferroni-wise at ``alpha/2`` each.  Unlike ``pmmd``, the
        correction is applied HERE -- do not pre-halve it.
    shuff : int, optional
        Permutation draws ``B`` per calibration pass.
    stnd : bool, optional
        Standardize each block against ensemble 1 (N-1 denominator).  Applied
        once, per block, before any Gram is built.  Per-coordinate scaling on
        disjoint blocks commutes with the factorization, so ``K_f = K_h o K_q``
        survives it.
    sig_t, sig_s : float, optional
        Per-factor bandwidths; -1 selects the pooled median heuristic.
    seed : int, optional
        Base seed.  Channels use distinct offsets so no two share a stream.
    audit : bool, optional
        Run the per-ensemble HSIC audit when the FTE leaf is reached.  Default
        False: the audit is a diagnostic, not a step of the decision, and it
        costs two further calibration passes.
    verbose : bool, optional
        Print the descent.

    Returns
    -------
    dict with keys

        ``H``          aggregate decision, 1 = FTR (no discrepancy), 0 = reject
        ``leaf``       'no_discrepancy' | 'explained' | 'FTE'
        ``explanation``  human-readable attribution
        ``gate``       MMDResult for the joint channel
        ``H_t``, ``H_l``  1/0 marginal decisions (None if the gate did not fire)
        ``marginals``  the ``pmmd`` result dict (None if the gate did not fire)
        ``H_C``        0 when deduced on the FTE leaf, else None
        ``H_C_deduced``  True when ``H_C`` was assigned rather than measured
        ``audit``      per-ensemble HSIC results, or None
        ``audit_consistent``  None unless the audit ran; False flags a
                       finite-sample error -- the FTE leaf predicts at least
                       one ensemble rejects independence
        ``passes``     calibration passes actually spent (audit excluded)
        ``audit_passes``  passes spent on the audit
        ``sigma_t``, ``sigma_s``  the bandwidths used

    Notes
    -----
    The FTE leaf is reported as a DISJUNCTION -- a pure-coupling discrepancy,
    or a marginal discrepancy below the power of the marginal tests -- because
    it rests on one controlled rejection and two uncontrolled failures to
    reject.  Never report it as an unqualified coupling verdict.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    N1 = T1.shape[1]
    N2 = T2.shape[1]
    if S1.shape[1] != N1 or S2.shape[1] != N2:
        raise ValueError(
            "Undulation and scale blocks must carry the same number of "
            f"observations: got T1={T1.shape}, S1={S1.shape}, "
            f"T2={T2.shape}, S2={S2.shape}.  The pairing is what makes "
            "K_f = K_h o K_q the realization of the tensor-product kernel."
        )

    rng = np.random.default_rng(seed)

    # --- one standardization, one bandwidth per factor, three Grams --------
    Xt, Yt = _standardize_pair(T1.T.copy(), T2.T.copy(), stnd)
    Xs, Ys = _standardize_pair(S1.T.copy(), S2.T.copy(), stnd)

    sigma_t = _resolve_bandwidth(Xt, Yt, sig_t, rng)
    sigma_s = _resolve_bandwidth(Xs, Ys, sig_s, rng)

    Zt = np.vstack([Xt, Yt])
    Zs = np.vstack([Xs, Ys])

    Kh = _gaussian_gram(Zt, Zt, sigma_t)
    Kq = _gaussian_gram(Zs, Zs, sigma_s)
    Kf = Kh * Kq                     # Hadamard; Schur => PSD

    result = {
        'H': None, 'leaf': None, 'explanation': None,
        'gate': None, 'H_t': None, 'H_l': None, 'marginals': None,
        'H_C': None, 'H_C_deduced': False,
        'audit': None, 'audit_consistent': None,
        'passes': 0, 'audit_passes': 0,
        'sigma_t': sigma_t, 'sigma_s': sigma_s,
    }

    # --- the gate: does a discrepancy exist at all? ------------------------
    if verbose:
        print(f"Gate: joint MMD from K_f = K_h o K_q at alpha = {alpha:.4g}")

    gate = _mmd_result_from_gram(
        Kf, N1, N2, alpha=alpha,
        params=MMDParams(shuff=shuff, n_jobs=n_jobs),
        seed=seed + 2, progress_callback=progress_callback, sigma=float('nan'),
    )
    result['gate'] = gate
    result['passes'] = 1

    if not gate.reject:
        result.update({
            'H': 1, 'leaf': 'no_discrepancy',
            'explanation': 'no discrepancy (gate failed to reject)',
        })
        if verbose:
            print(f"  FTR, MMD = {gate.test_stat:.6f}, p = {gate.p_value:.4f}")
            print("  -> H = 1, no discrepancy.  Marginals not consulted.")
        return result

    if verbose:
        print(f"  REJECT, MMD = {gate.test_stat:.6f}, p = {gate.p_value:.4f}")
        print(f"  -> descend to marginals at alpha/2 = {alpha / 2:.4g}")

    # --- localize: which component owns it? -------------------------------
    marg = pmmd(
        T1, S1, T2, S2,
        alpha=alpha / 2.0,           # Bonferroni, applied here
        test='both', shuff=shuff, stnd=stnd,
        sig_t=sigma_t, sig_s=sigma_s,
        grams=(Kh, Kq),              # no kernel re-evaluation
        seed=seed, verbose=verbose,
        progress_callback=progress_callback,
    )
    result['marginals'] = marg
    result['passes'] += 2

    H_t = 1 if marg['accept_gr'] else 0
    H_l = 1 if marg['accept_spd'] else 0
    result['H_t'] = H_t
    result['H_l'] = H_l
    result['H'] = 0

    if (H_t & H_l) == 0:
        owners = []
        if H_t == 0:
            owners.append('undulation')
        if H_l == 0:
            owners.append('scale')
        result.update({
            'leaf': 'explained',
            'explanation': f"discrepancy explained by the {' and '.join(owners)} marginal(s)",
        })
        if verbose:
            print(f"  -> H = 0, {result['explanation']}.")
        return result

    # --- FTE: the marginals failed to explain a certified discrepancy -----
    result.update({
        'leaf': 'FTE',
        'H_C': 0,
        'H_C_deduced': True,
        'explanation': (
            'pure-coupling discrepancy, or a marginal discrepancy below the '
            'power of the marginal tests'
        ),
    })
    if verbose:
        print("  -> FTE: neither marginal explains the certified discrepancy.")
        print("     H_C = 0 deduced, not tested.")

    if audit:
        a_ref = hsic_test(Kh[:N1, :N1], Kq[:N1, :N1],
                          alpha=alpha, shuff=shuff, seed=seed + 3)
        a_qry = hsic_test(Kh[N1:, N1:], Kq[N1:, N1:],
                          alpha=alpha, shuff=shuff, seed=seed + 4)
        result['audit'] = {'ensemble_1': a_ref, 'ensemble_2': a_qry}
        result['audit_passes'] = 2
        result['audit_consistent'] = bool(a_ref['reject'] or a_qry['reject'])

        if verbose:
            print(f"     audit HSIC_1 = {a_ref['stat']:.6g} (p = {a_ref['p_value']:.4f}), "
                  f"HSIC_2 = {a_qry['stat']:.6g} (p = {a_qry['p_value']:.4f})")
            if not result['audit_consistent']:
                print("     WARNING: neither ensemble rejects independence; the FTE "
                      "leaf is internally inconsistent -- report a finite-sample "
                      "error (Type I at the gate, or Type II at the marginals).")

    return result
