"""Tests for evie.spd: the spd_vec / spd_unvec round trip (batched and
per-sample), the isometric spd_svec, and the definition of SPD_PGA's normal
coordinates.

1. ``spd_vec`` and ``spd_unvec`` are the named primitives the MATLAB pipeline
   uses to vectorize symmetric matrices; this suite locks their convention.
2. ``SPD_PGA`` returns normal coordinates for the affine-invariant metric:
   whitened by the symmetric X0^(-1/2), vectorized by ``spd_svec``.  Their
   radius is the geodesic distance, they are invariant under congruence, and
   they map back to the matrices exactly.  Pinned by definition, not by a
   snapshot of numbers.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evie.spd.spd import (
    SPD_PGA,
    SPD_exp,
    SPD_intrinsicmean,
    SPD_log,
    _batched_SPD_log,
    _upper_tri_indices,
    dist_SPD,
    spd_svec,
    spd_unvec,
    spd_vec,
)


def _random_spd(n: int, rng: np.random.Generator) -> np.ndarray:
    """Build a random n-by-n SPD matrix."""
    A = rng.standard_normal((n, n))
    return A @ A.T + n * np.eye(n)


# ---------------------------------------------------------------------------
# spd_vec / spd_unvec — column-major upper-triangle convention
# ---------------------------------------------------------------------------

class TestUpperTriIndices:
    def test_n2_layout(self):
        rows, cols = _upper_tri_indices(2)
        # Expected order: (0,0), (0,1), (1,1)
        assert rows.tolist() == [0, 0, 1]
        assert cols.tolist() == [0, 1, 1]

    def test_n3_layout(self):
        rows, cols = _upper_tri_indices(3)
        # (0,0), (0,1), (1,1), (0,2), (1,2), (2,2)
        assert rows.tolist() == [0, 0, 1, 0, 1, 2]
        assert cols.tolist() == [0, 1, 1, 2, 2, 2]


class TestSpdVec:
    def test_2d_returns_vec_dim(self):
        rng = np.random.default_rng(0)
        P = _random_spd(3, rng)
        v = spd_vec(P)
        assert v.shape == (6,)
        # Round-trip via spd_unvec
        Q = spd_unvec(v, 3)
        np.testing.assert_allclose(Q, P)

    def test_2d_picks_column_major_upper_triangle(self):
        # Hand-crafted symmetric matrix so we can read off the expected vec.
        P = np.array([[1.0, 2.0, 3.0],
                      [2.0, 4.0, 5.0],
                      [3.0, 5.0, 6.0]])
        v = spd_vec(P)
        # Column-major upper triangle: P[0,0], P[0,1], P[1,1], P[0,2], P[1,2], P[2,2]
        np.testing.assert_array_equal(v, np.array([1.0, 2.0, 4.0, 3.0, 5.0, 6.0]))

    def test_3d_returns_batch_first(self):
        rng = np.random.default_rng(1)
        N, n = 5, 4
        P_batch = np.stack([_random_spd(n, rng) for _ in range(N)], axis=0)
        V = spd_vec(P_batch)
        assert V.shape == (N, n * (n + 1) // 2)

    def test_3d_matches_per_sample(self):
        rng = np.random.default_rng(2)
        N, n = 7, 3
        P_batch = np.stack([_random_spd(n, rng) for _ in range(N)], axis=0)
        V = spd_vec(P_batch)
        for k in range(N):
            np.testing.assert_allclose(V[k], spd_vec(P_batch[k]))

    def test_rejects_other_ndims(self):
        with pytest.raises(ValueError, match="2-D matrix or 3-D batch"):
            spd_vec(np.zeros(5))
        with pytest.raises(ValueError, match="2-D matrix or 3-D batch"):
            spd_vec(np.zeros((2, 2, 2, 2)))


class TestSpdUnvec:
    def test_1d_round_trip(self):
        rng = np.random.default_rng(3)
        P = _random_spd(4, rng)
        v = spd_vec(P)
        Q = spd_unvec(v, 4)
        np.testing.assert_allclose(Q, P)
        # Result is symmetric
        np.testing.assert_allclose(Q, Q.T)

    def test_2d_batched_round_trip(self):
        rng = np.random.default_rng(4)
        N, n = 6, 3
        P_batch = np.stack([_random_spd(n, rng) for _ in range(N)], axis=0)
        V = spd_vec(P_batch)
        Q = spd_unvec(V, n)
        assert Q.shape == (N, n, n)
        np.testing.assert_allclose(Q, P_batch)
        # Each result is symmetric
        for k in range(N):
            np.testing.assert_allclose(Q[k], Q[k].T)

    def test_rejects_other_ndims(self):
        with pytest.raises(ValueError, match="1-D vector or 2-D batch"):
            spd_unvec(np.zeros((2, 2, 2)), n=2)


# ---------------------------------------------------------------------------
# spd_svec — the isometric vectorization
# ---------------------------------------------------------------------------

class TestSpdSvec:
    def test_norm_is_frobenius(self):
        rng = np.random.default_rng(0)
        A = rng.standard_normal((3, 3)); A = A + A.T
        assert np.linalg.norm(spd_svec(A)) == pytest.approx(np.linalg.norm(A, "fro"))

    def test_inner_product_is_trace(self):
        rng = np.random.default_rng(1)
        A = rng.standard_normal((3, 3)); A = A + A.T
        B = rng.standard_normal((3, 3)); B = B + B.T
        assert spd_svec(A) @ spd_svec(B) == pytest.approx(np.trace(A @ B))

    def test_order_and_weights_n2(self):
        A = np.array([[1.0, 2.0], [2.0, 3.0]])
        np.testing.assert_allclose(spd_svec(A), [1.0, 2.0 * np.sqrt(2.0), 3.0])

    def test_batch_matches_single(self):
        rng = np.random.default_rng(2)
        B = np.stack([_random_spd(3, rng) for _ in range(4)])
        V = spd_svec(B)
        for k in range(4):
            np.testing.assert_allclose(V[k], spd_svec(B[k]))


# ---------------------------------------------------------------------------
# SPD_PGA — normal coordinates for the affine-invariant metric
# ---------------------------------------------------------------------------

def _ensemble(seed, N=12, n=3):
    rng = np.random.default_rng(seed)
    X = np.stack([_random_spd(n, rng) for _ in range(N)], axis=-1)
    return X, SPD_intrinsicmean(X, verbose=False)


class TestSPDPGANormalCoordinates:
    """The radius of a sample's SPD coordinates is its geodesic distance from
    the mean.  Before 2026-09 the coordinates were the upper triangle of the
    UN-whitened log map, whose norm was 3-7x the distance and ranked samples
    differently; these tests pin the definition, not a snapshot of numbers."""

    def test_full_rank_radius_is_the_geodesic_distance(self):
        X, X0 = _ensemble(42)
        n = X.shape[0]
        res = SPD_PGA(X0, X, n * (n + 1) // 2, verbose=False)
        np.testing.assert_allclose(np.linalg.norm(res.spd_coords, axis=0),
                                   dist_SPD(X0, X), rtol=1e-12)

    def test_coordinates_match_an_independent_logm(self):
        """Delta_k = svec(logm(X0^-1/2 X_k X0^-1/2)), checked with scipy's
        own sqrtm/logm rather than the implementation's eigendecompositions."""
        from scipy.linalg import logm, sqrtm
        X, X0 = _ensemble(7, N=8)
        n, _, N = X.shape
        res = SPD_PGA(X0, X, n * (n + 1) // 2, verbose=False)
        isq = np.linalg.inv(np.real(sqrtm(X0)))
        ref = np.stack([spd_svec(np.real(logm(isq @ X[:, :, k] @ isq)))
                        for k in range(N)], axis=1)                    # (m, N)
        # Same frame up to the PGA basis: compare Gram matrices (sign-free).
        np.testing.assert_allclose(res.spd_coords.T @ res.spd_coords, ref.T @ ref,
                                   atol=1e-10)

    def test_affine_invariance(self):
        """Congruence X_k -> A X_k A' moves the mean to A X0 A' and leaves every
        distance and inner product between normal coordinates unchanged.  The
        un-whitened coordinates failed this."""
        X, X0 = _ensemble(3)
        n, _, N = X.shape
        m = n * (n + 1) // 2
        A = np.array([[2.0, 0.3, 0.0], [-0.4, 1.1, 0.2], [0.1, 0.0, 0.6]])
        XA = np.einsum("ij,jkn,lk->iln", A, X, A)
        X0A = SPD_intrinsicmean(XA, verbose=False)
        G = SPD_PGA(X0, X, m, verbose=False).spd_coords
        GA = SPD_PGA(X0A, XA, m, verbose=False).spd_coords
        np.testing.assert_allclose(GA.T @ GA, G.T @ G, atol=1e-8)

    def test_coordinates_map_back_to_the_matrices(self):
        """Full-rank coordinates are complete: undo the basis, the sqrt 2
        weights and the whitening, then SPD_exp recovers every sample."""
        X, X0 = _ensemble(11, N=6)
        n, _, N = X.shape
        m = n * (n + 1) // 2
        res = SPD_PGA(X0, X, m, verbose=False)
        Delta = res.U_r @ res.spd_coords                                # (m, N)
        rows, cols = _upper_tri_indices(n)
        Delta = Delta / np.where(rows == cols, 1.0, np.sqrt(2.0))[:, None]
        W = spd_unvec(Delta.T, n)                                       # whitened logs
        w0, V0 = np.linalg.eigh(X0)
        sq = (V0 * np.sqrt(w0)) @ V0.T                                  # X0^(1/2)
        for k in range(N):
            back = SPD_exp(1.0, X0, sq @ W[k] @ sq)
            np.testing.assert_allclose(back, X[:, :, k], rtol=1e-10, atol=1e-10)
