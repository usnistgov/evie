"""Tests for affine_trans (weighted SVD / polar decomposition)."""

import numpy as np
import pytest

from evie.planar_curves.affine_trans import affine_trans


def _random_landmarks(n=50, seed=42):
    rng = np.random.RandomState(seed)
    return rng.randn(n, 2)


class TestBackwardCompat:
    """Weighted with uniform must match unweighted exactly."""

    def test_uniform_weights_evals(self):
        X = _random_landmarks()
        r1 = affine_trans(X)
        r2 = affine_trans(X, np.full(50, 1.0 / 50))
        np.testing.assert_allclose(r1.evals, r2.evals, atol=1e-14)

    def test_uniform_weights_P(self):
        X = _random_landmarks()
        r1 = affine_trans(X)
        r2 = affine_trans(X, np.full(50, 1.0 / 50))
        np.testing.assert_allclose(r1.P, r2.P, atol=1e-14)

    def test_uniform_weights_b(self):
        X = _random_landmarks()
        r1 = affine_trans(X)
        r2 = affine_trans(X, np.full(50, 1.0 / 50))
        np.testing.assert_allclose(r1.b, r2.b, atol=1e-14)

    def test_uniform_weights_M(self):
        X = _random_landmarks()
        r1 = affine_trans(X)
        r2 = affine_trans(X, np.full(50, 1.0 / 50))
        np.testing.assert_allclose(r1.M, r2.M, atol=1e-14)


class TestWeightedSVD:
    """Non-uniform weights should change the decomposition."""

    def test_nonuniform_changes_evals(self):
        X = _random_landmarks()
        r1 = affine_trans(X)
        w = np.arange(1, 51, dtype=float)
        w /= w.sum()
        r2 = affine_trans(X, w)
        assert not np.allclose(r1.evals, r2.evals, atol=1e-6)

    def test_nonuniform_changes_b(self):
        X = _random_landmarks()
        r1 = affine_trans(X)
        w = np.arange(1, 51, dtype=float)
        w /= w.sum()
        r2 = affine_trans(X, w)
        assert not np.allclose(r1.b, r2.b, atol=1e-6)

    def test_Xla_orthonormal(self):
        """X_la columns should be orthonormal regardless of weights."""
        X = _random_landmarks()
        w = np.arange(1, 51, dtype=float)
        w /= w.sum()
        r = affine_trans(X, w)
        # V^T V = I_p
        np.testing.assert_allclose(r.X_la.T @ r.X_la, np.eye(2), atol=1e-12)

    def test_P_symmetric(self):
        """P should be symmetric regardless of weights."""
        X = _random_landmarks()
        w = np.arange(1, 51, dtype=float)
        w /= w.sum()
        r = affine_trans(X, w)
        np.testing.assert_allclose(r.P, r.P.T, atol=1e-14)


class TestSRQDDefaultRefShp:
    """SRQD should work without explicit ref_shp."""

    def test_periodic_no_ref(self):
        """SRQD with periodic stype should auto-generate ref_shp."""
        from evie.planar_curves import chiral_reference
        from evie.planar_curves.srqd import srqd
        # The first curve becomes the reference, so the ensemble traces the
        # chiral archetype rather than a circle.
        base = chiral_reference(99)
        curves = []
        rng = np.random.RandomState(0)
        for _ in range(5):
            r = 1 + 0.05 * rng.randn()
            curves.append(r * base + 0.01 * rng.randn(*base.shape))
        result = srqd(curves, 50, 'periodic')
        assert result.Xstnd.shape == (50, 2, 5)
        assert result.closed is True

    def test_natural_no_ref(self):
        """SRQD with natural stype should auto-generate ref_shp."""
        from evie.planar_curves import chiral_reference
        from evie.planar_curves.srqd import srqd
        # Half the chiral archetype: a semicircle is its own reversal up to a
        # reflection, so as the reference it would leave the traversal to
        # rounding.
        arc = chiral_reference(198)[:100]
        curves = [arc.copy() for _ in range(3)]
        result = srqd(curves, 30, 'natural')
        assert result.Xstnd.shape == (30, 2, 3)
        assert result.closed is False

    def test_explicit_ref_matches_legacy(self):
        """Explicit ref_shp should still work (backward compat).  The
        reference is chiral_reference, never a circle: a circle's symmetries
        leave the seam and the traversal to rounding."""
        from evie.planar_curves import chiral_reference
        from evie.planar_curves.srqd import srqd
        t = np.linspace(0, 2 * np.pi, 100)
        rng = np.random.RandomState(7)
        curves = []
        for _ in range(4):
            r = 1 + 0.02 * rng.randn()
            curves.append(np.column_stack([r * np.cos(t), r * np.sin(t)]))
        ref = chiral_reference(50)
        result = srqd(curves, 50, 'periodic', ref)
        assert result.Xstnd.shape == (50, 2, 4)
