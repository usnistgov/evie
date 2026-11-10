"""
An accelerator must not change the answer.

``mmd_from_gram`` has three permutation loops -- numba, threaded, sequential --
chosen by ``n_jobs``, ``shuff`` and whether numba imported. They used to draw
their **own** permutations, and drew them differently:

* the numba loop must use the legacy global ``np.random`` (``@njit`` has no
  ``Generator`` support), so it did ``np.random.seed(s); np.random.permutation``;
* the other two used ``default_rng(...).permutation``;
* and the threaded loop re-seeded from ``seed``, ignoring the caller's ``rng``
  entirely.

Legacy and ``Generator`` give completely different permutations from the same
integer seed, so **one call with one seed produced three different null
distributions depending on which optional package happened to be installed.**
Measured before the fix, 40/35 split at B=200: p = 0.00995, 0.00498, 0.00995.

None of those was statistically *invalid* -- each is a genuine uniform
permutation null, and the spread is one draw crossing the threshold at a
resolution of 1/201. That is exactly why it survived: nothing looked wrong.
But "the same seed gives the same p-value" is not negotiable in a package whose
output is a p-value, and this shipped: ``requirements.txt`` carried numba while
``pyproject.toml`` made it optional, so CI always had it and
``pip install evie`` never did.

The fix draws every permutation once, from one stream, and hands the same array
to whichever executor runs. These tests pin that.

Author: Claude Code
"""

import numpy as np
import pytest

from evie.mmd import mmd as M


def _fixture(m=40, n=35, sig=1.1, seed=7):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(m, 2))
    Y = rng.normal(size=(n, 2)) + 0.6
    Kz = M._gaussian_gram(np.vstack([X, Y]), np.vstack([X, Y]), sig)
    return X, Y, Kz


class TestPermutationDraw:
    def test_same_seed_gives_the_same_permutations(self):
        a = M.draw_permutations(75, 50, np.random.default_rng(11))
        b = M.draw_permutations(75, 50, np.random.default_rng(11))
        assert np.array_equal(a, b)

    def test_shape_and_validity(self):
        perms = M.draw_permutations(75, 20, np.random.default_rng(3))
        assert perms.shape == (20, 75)
        for row in perms:
            assert sorted(row.tolist()) == list(range(75))

    def test_draws_differ_from_each_other(self):
        """A null of 200 identical permutations would be silently useless."""
        perms = M.draw_permutations(75, 20, np.random.default_rng(3))
        assert not np.array_equal(perms[0], perms[1])


class TestExecutorEquivalence:
    """The invariant: who computes must not change what is computed."""

    @staticmethod
    def _nulls(Kz, m, n, shuff=200, seed=11):
        out = {}
        if M.HAS_NUMBA:
            perms = M.draw_permutations(m + n, shuff, np.random.default_rng(seed))
            out["numba"] = M._permutation_loop_chunked(Kz, m, n, shuff, perms)
        perms = M.draw_permutations(m + n, shuff, np.random.default_rng(seed))
        out["threaded"] = M._permutation_loop_parallel(Kz, m, n, shuff, perms, 2)
        perms = M.draw_permutations(m + n, shuff, np.random.default_rng(seed))
        out["sequential"] = M._permutation_loop_sequential(Kz, m, n, shuff, perms)
        return out

    def test_all_executors_give_the_same_null(self):
        _, _, Kz = _fixture()
        nulls = self._nulls(Kz, 40, 35)
        ref = nulls["sequential"]
        for name, null in nulls.items():
            # 1e-12 not exact equality: the numba loop accumulates in explicit
            # nested loops while numpy uses pairwise summation, so the two
            # differ by summation ORDER. Measured residual 7.2e-15 absolute,
            # 5.8e-14 relative -- tens of ULPs, inherent to the loop structure
            # and not something a seed can control. The permutations underneath
            # are bit-identical, which is the property that matters.
            assert np.allclose(null, ref, atol=1e-12), f"{name} diverged"

    def test_all_executors_give_the_same_p_value(self):
        """The number that actually leaves the function."""
        _, _, Kz = _fixture()
        nulls = self._nulls(Kz, 40, 35)
        stat = np.sqrt(max(0.0, np.mean(Kz[:40, :40]) + np.mean(Kz[40:, 40:])
                           - 2 * np.mean(Kz[:40, 40:])))
        ps = {k: M._permutation_p_value(v, stat, 200) for k, v in nulls.items()}
        assert len(set(ps.values())) == 1, f"p-values disagree: {ps}"

    @pytest.mark.parametrize("n_jobs,shuff", [(-1, 200), (0, 200), (-1, 50)])
    def test_mmd_from_gram_is_stable_across_dispatch_choices(self, n_jobs, shuff):
        """n_jobs and shuff select the executor; neither may move the answer.

        ``use_parallel = n_jobs != 0 and shuff >= 100``, so these three cover
        the parallel and sequential branches.
        """
        _, _, Kz = _fixture()
        ref = M.mmd_from_gram(Kz, 40, 35, alpha=0.05, shuff=shuff, seed=11,
                              n_jobs=-1)
        got = M.mmd_from_gram(Kz, 40, 35, alpha=0.05, shuff=shuff, seed=11,
                              n_jobs=n_jobs)
        assert got[0] == pytest.approx(ref[0], abs=1e-12)   # statistic
        assert got[2] == pytest.approx(ref[2], abs=1e-12)   # p-value

    def test_threaded_loop_honours_the_callers_stream(self):
        """It used to build its own default_rng(seed) and ignore ``rng``.

        A caller that has already consumed draws (the median-heuristic
        subsample does) would then silently get a different null from the one
        its stream implied.
        """
        _, _, Kz = _fixture()
        shared = np.random.default_rng(11)
        shared.normal(size=17)          # consume, as _resolve_bandwidth may
        perms = M.draw_permutations(75, 200, shared)

        again = np.random.default_rng(11)
        again.normal(size=17)
        perms2 = M.draw_permutations(75, 200, again)
        assert np.array_equal(perms, perms2)

        a = M._permutation_loop_parallel(Kz, 40, 35, 200, perms, 2)
        b = M._permutation_loop_sequential(Kz, 40, 35, 200, perms2)
        assert np.allclose(a, b, atol=1e-12)


class TestNumbaIsMandatory:
    def test_numba_is_importable(self):
        """It is a core dependency, not an optional accelerator.

        Optionality is what let the divergence above ship: CI installed numba
        via requirements.txt while ``pip install evie`` did not, so the two
        environments computed different p-values and only one of them was ever
        tested.
        """
        import numba  # noqa: F401
        assert M.HAS_NUMBA, (
            "numba imported but HAS_NUMBA is False -- the guard in "
            "evie/mmd/mmd.py is out of step with the dependency"
        )

    def test_declared_as_a_core_dependency(self):
        import tomllib
        from pathlib import Path
        pj = Path(__file__).resolve().parents[1] / "pyproject.toml"
        with open(pj, "rb") as f:
            cfg = tomllib.load(f)
        core = " ".join(cfg["project"]["dependencies"])
        assert "numba" in core, (
            "numba must be a core dependency. Making it optional is what "
            "allowed two environments to return different p-values."
        )
