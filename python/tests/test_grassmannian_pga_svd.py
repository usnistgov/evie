"""
``Gr_PGA`` when LAPACK's divide-and-conquer SVD refuses a finite matrix.

``np.linalg.svd`` (LAPACK ``gesdd``) can stop with "SVD did not converge" on a
finite, well-scaled PGA matrix; a PMD separation-study rerun at 128 landmarks
lost a comparison that way.  ``Gr_PGA`` then decomposes with ``gesvd``.

**What these tests guard against.** A fallback that changes the answer, and a
fallback that hides a genuine fault.  The first test makes ``gesdd`` refuse the
PGA matrix and checks that the basis, singular values, coordinates and
distances agree with the unrefused result; the second checks that a
non-finite matrix still raises, as it always did.

Author: Claude Code
"""

import numpy as np
import pytest

from evie.grassmannian import Gr_exp, Gr_intrinsicmean, Gr_PGA
from evie.grassmannian import grassmannian as gm


def _cluster(n=12, p=2, N=40, spread=0.3, seed=3):
    """Shapes at geodesic distance ``spread`` from a base point."""
    rng = np.random.default_rng(seed)
    base, _ = np.linalg.qr(rng.standard_normal((n, p)))

    def horiz():
        B = rng.standard_normal((n, p))
        H = B - base @ (base.T @ B)
        return H / np.linalg.norm(H)

    return np.stack([Gr_exp(spread, base, horiz()) for _ in range(N)], axis=-1)


def test_fallback_matches_the_unrefused_decomposition(monkeypatch):
    X = _cluster()
    n, p, N = X.shape
    X0 = Gr_intrinsicmean(X, verbose=False)
    ref = Gr_PGA(X0, X, 4, verbose=False)

    real = np.linalg.svd

    def refuse_pga(a, *args, **kwargs):
        # The PGA matrix is the only 2-D input with p*n rows; the batched log
        # map's (N, n, p) SVDs pass through.
        if np.ndim(a) == 2 and np.shape(a)[0] == p * n:
            raise np.linalg.LinAlgError("SVD did not converge")
        return real(a, *args, **kwargs)

    monkeypatch.setattr(np.linalg, "svd", refuse_pga)
    with pytest.warns(RuntimeWarning, match="gesdd did not converge"):
        got = Gr_PGA(X0, X, 4, verbose=False)

    np.testing.assert_allclose(got.Sigma, ref.Sigma, rtol=1e-10, atol=1e-14)
    # Same directions up to the sign of each singular vector.
    cos = np.diag(ref.U_r.T @ got.U_r)
    np.testing.assert_allclose(np.abs(cos), 1.0, atol=1e-10)
    np.testing.assert_allclose(got.gr_coords, np.sign(cos)[:, None] * ref.gr_coords, atol=1e-10)
    np.testing.assert_allclose(got.dist, ref.dist)


def test_nonfinite_matrix_still_raises():
    M = np.ones((6, 4))
    M[2, 1] = np.nan
    with pytest.raises(np.linalg.LinAlgError):
        gm._pga_svd(M)
