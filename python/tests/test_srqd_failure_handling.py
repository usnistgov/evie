"""SRQD must fail loudly, and identically, on both backends.

``_srqd_multiprocess`` used to catch every worker exception, emit a
``UserWarning`` and carry on -- leaving that curve's slot at the ``np.zeros``
pre-allocation.  A zero matrix is **not** a valid SPD element: it flows into
``SPD_intrinsicmean``, which returns NaN, and dies inside ``SPD_PGA`` as
``LinAlgError: SVD did not converge``, hundreds of lines from the cause and
naming nothing useful.  With only a few bad curves it may not crash at all, and
instead quietly biases the Karcher mean and every distance derived from it,
behind a scrolling warning.

``_srqd_sequential`` never had such a handler -- a failing curve simply
propagates.  So the same input failed differently depending on ``n_jobs``:
loudly at 1, silently in parallel.  That is an inconsistency, not a
partial-results policy, and these tests pin both backends to one contract.

The bad curve here is **degenerate data, not a patched function**: a boundary
whose points are all coincident, which is what a collapsed grain or a
one-pixel segment actually looks like.  Monkeypatching would not do -- workers
run in separate processes and never see the parent's patches.

Author: Claude Code
"""

import numpy as np
import pytest

from evie.planar_curves import srqd


BAD_INDEX = 3


def _good_curve(m=64, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 2.0 * np.pi, m)
    rad = 1.0 + 0.2 * np.cos(2.0 * t + rng.uniform(0, 2 * np.pi))
    pts = np.column_stack([rad * np.cos(t), rad * np.sin(t)])
    return pts - pts.mean(axis=0)


def _ensemble(n=6, with_bad=True):
    """n curves; index BAD_INDEX is degenerate when with_bad."""
    curves = [_good_curve(seed=i) for i in range(n)]
    if with_bad:
        # Every point coincident: zero arc length, no reparameterization
        # possible. Raises ValueError inside _process_single_curve.
        curves[BAD_INDEX] = np.zeros((64, 2))
    return curves


def _run(curves, backend, n_jobs):
    return srqd(curves, 32, "periodic", n_jobs=n_jobs, backend=backend,
                verbose=False)


class TestSrqdFailureHandling:
    def test_multiprocess_raises_instead_of_zero_filling(self):
        """The regression this file exists for.

        Before the fix this returned an SRQDResult whose P was all zeros for
        the bad curve, and only warned.
        """
        with pytest.raises(RuntimeError, match="SRQD failed on"):
            _run(_ensemble(), "multiprocess", 2)

    def test_error_names_the_failed_index_and_keeps_the_cause(self):
        """An error that does not say which curve is barely better than silence."""
        with pytest.raises(RuntimeError) as exc:
            _run(_ensemble(), "multiprocess", 2)
        msg = str(exc.value)
        assert "of 6 curves" in msg
        assert str(BAD_INDEX) in msg, "the failing index must be named"
        assert exc.value.__cause__ is not None, "underlying cause was swallowed"

    def test_both_backends_reject_the_same_input(self):
        """Sequential already raised; parallel now does too.

        The contract is that neither backend returns a result built on invalid
        manifold elements -- not that they raise the same class.
        """
        with pytest.raises(Exception):
            _run(_ensemble(), "sequential", 1)
        with pytest.raises(Exception):
            _run(_ensemble(), "multiprocess", 2)

    def test_no_zero_filled_spd_can_escape(self):
        """Guards the invariant, not the error text.

        A zero matrix looks structurally valid and only detonates much later,
        so the thing to assert is that one never reaches a caller.
        """
        try:
            res = _run(_ensemble(), "multiprocess", 2)
        except Exception:
            return                      # raising is the correct outcome
        P = np.moveaxis(res.P, -1, 0)
        eig = np.linalg.eigvalsh((P + np.moveaxis(P, 1, 2)) / 2)
        assert np.all(eig.min(axis=1) > 0), "returned a non-positive-definite P"

    def test_success_path_is_untouched(self):
        """The fix must not disturb the ordinary case."""
        curves = _ensemble(with_bad=False)
        res = _run(curves, "multiprocess", 2)
        assert res.P.shape[-1] == len(curves)
        P = np.moveaxis(res.P, -1, 0)
        eig = np.linalg.eigvalsh((P + np.moveaxis(P, 1, 2)) / 2)
        assert np.all(eig.min(axis=1) > 0)

    def test_backends_agree_when_every_curve_succeeds(self):
        """One contract on the happy path too, not only on failure."""
        curves = _ensemble(with_bad=False)
        seq = _run(curves, "sequential", 1)
        par = _run(curves, "multiprocess", 2)
        assert np.allclose(seq.Xstnd, par.Xstnd)
        assert np.allclose(seq.P, par.P)
