"""
Grassmannian parallel transport (Edelman, Arias & Smith 1998, Thm. 2.4).

``Gr_parallel_trans`` carries a tangent vector along a geodesic.  Its defining
properties are (i) it is a linear isometry between tangent spaces — preserving
the Frobenius inner product (hence norms and angles) — and (ii) the result is
horizontal at the geodesic endpoint (``Y_end^T Delta0 = 0``).  The ``p = 1``
case is great-circle parallel transport on the sphere ``S^{n-1} = Gr(1, n)``,
for which there is a closed form we check against.

Author: Claude Code
"""

import numpy as np
import pytest

from evie.grassmannian import Gr_exp, Gr_parallel_trans


def _random_point(n, p, rng):
    """Random Stiefel representative (orthonormal columns) of a point on Gr(p, n)."""
    Q, _ = np.linalg.qr(rng.standard_normal((n, p)))
    return Q[:, :p]


def _random_tangent(Y, rng, scale=1.0):
    """Random horizontal tangent vector at Y: Delta = (I - Y Y^T) B."""
    B = rng.standard_normal(Y.shape)
    return scale * (B - Y @ (Y.T @ B))


@pytest.mark.parametrize("n,p", [(3, 1), (5, 2), (7, 3)])
def test_parallel_trans_is_isometry(n, p):
    # Parallel transport preserves the Frobenius inner product (and norms).
    rng = np.random.default_rng(0)
    Y = _random_point(n, p, rng)
    H = _random_tangent(Y, rng, scale=0.3)      # small step -> within injectivity radius
    D1, D2 = _random_tangent(Y, rng), _random_tangent(Y, rng)
    t = 0.7
    T1 = Gr_parallel_trans(t, Y, H, D1)
    T2 = Gr_parallel_trans(t, Y, H, D2)
    assert np.isclose(np.sum(T1 * T2), np.sum(D1 * D2), atol=1e-10)
    assert np.isclose(np.linalg.norm(T1), np.linalg.norm(D1), atol=1e-10)


@pytest.mark.parametrize("n,p", [(3, 1), (5, 2), (7, 3)])
def test_parallel_trans_horizontal_at_endpoint(n, p):
    # The transported vector is tangent (horizontal) at the geodesic endpoint.
    rng = np.random.default_rng(1)
    Y = _random_point(n, p, rng)
    H = _random_tangent(Y, rng, scale=0.4)
    D = _random_tangent(Y, rng)
    t = 0.9
    Yend = Gr_exp(t, Y, H)
    Dt = Gr_parallel_trans(t, Y, H, D)
    assert np.allclose(Yend.T @ Dt, 0.0, atol=1e-10)


def test_parallel_trans_identity_at_zero():
    # Zero distance leaves the vector unchanged.
    rng = np.random.default_rng(2)
    Y = _random_point(5, 2, rng)
    H = _random_tangent(Y, rng, scale=0.5)
    D = _random_tangent(Y, rng)
    assert np.allclose(Gr_parallel_trans(0.0, Y, H, D), D, atol=1e-12)


def test_parallel_trans_sphere_matches_closed_form():
    # p = 1: great-circle transport of D from p along unit u a distance theta = |H|.
    #   Pt(D) = D - (u . D) [ (1 - cos th) u + sin th p ]
    rng = np.random.default_rng(4)
    p = _random_point(3, 1, rng)
    H = _random_tangent(p, rng, scale=0.5)
    D = _random_tangent(p, rng)
    Dt = Gr_parallel_trans(1.0, p, H, D).ravel()

    pv, uv, dv = p.ravel(), H.ravel(), D.ravel()
    th = np.linalg.norm(uv)
    uv = uv / th
    Dclosed = dv - (uv @ dv) * ((1 - np.cos(th)) * uv + np.sin(th) * pv)
    assert np.allclose(Dt, Dclosed, atol=1e-10)
