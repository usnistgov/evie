"""Closed curves refuse uneven quadrature nodes and non-uniform weights.

A closed curve is registered by shifting its landmark rows cyclically, which
moves the seam along the curve only when the rows sit at evenly spaced nodes
with equal weights (the periodic trapezoid rule). Uneven nodes or weights would
travel with the rows and end up attached to the wrong points, silently. The
owner's launch decision PAR-5 (2026-11-18): refuse them, in both languages,
with an error that explains why. The MATLAB twin is checked in
``matlab/Planar_Curves/check_srqd_traversal.m`` (Part E).
"""

import numpy as np
import pytest

from evie.planar_curves import chiral_reference, srqd

N_RE = 32


def _closed_curves(n=4):
    t = np.linspace(0.0, 2.0 * np.pi, 200, endpoint=False)
    out = []
    for k in range(n):
        r = 1.0 + 0.2 * np.cos(2 * t + k) + 0.1 * np.sin(3 * t)
        c = np.column_stack([r * np.cos(t), r * np.sin(t)])
        out.append(np.vstack([c, c[:1]]))
    return out


REF = chiral_reference(N_RE)


def test_uneven_nodes_are_refused_for_closed_curves():
    nodes = (np.arange(N_RE) / N_RE) ** 1.2
    with pytest.raises(ValueError, match="evenly spaced quadrature nodes"):
        srqd(_closed_curves(), N_RE, "periodic", REF, quad_nodes=nodes)


def test_the_open_curve_default_is_not_the_closed_one():
    # linspace(0, 1, n_re) ends on 1, the seam point again: wrong for a closed curve.
    with pytest.raises(ValueError, match="evenly spaced quadrature nodes"):
        srqd(_closed_curves(), N_RE, "periodic", REF,
             quad_nodes=np.linspace(0.0, 1.0, N_RE))


def test_non_uniform_weights_are_refused_for_closed_curves():
    w = np.linspace(1.0, 2.0, N_RE)
    with pytest.raises(ValueError, match="uniform quadrature weights"):
        srqd(_closed_curves(), N_RE, "periodic", REF, quad_weights=w / w.sum())


def test_the_even_default_spelled_out_is_accepted_and_agrees():
    curves = _closed_curves()
    a = srqd(curves, N_RE, "periodic", REF)
    b = srqd(curves, N_RE, "periodic", REF, quad_nodes=np.arange(N_RE) / N_RE,
             quad_weights=np.full(N_RE, 1.0 / N_RE))
    np.testing.assert_allclose(b.Xstnd, a.Xstnd, rtol=0.0, atol=1e-10)
