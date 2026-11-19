"""Tests for arc_length_reparam (planar_reparam Python port)."""

import numpy as np
import pytest

from evie.planar_curves.arc_length_reparam import arc_length_reparam, ReparamResult


def _unit_circle(n=200):
    """Generate a unit circle with n points."""
    theta = np.linspace(0, 2 * np.pi, n, endpoint=True)
    return np.column_stack([np.cos(theta), np.sin(theta)])


def _ellipse(a=2.0, b=1.0, n=200):
    """Generate an ellipse with semi-axes a, b."""
    theta = np.linspace(0, 2 * np.pi, n, endpoint=True)
    return np.column_stack([a * np.cos(theta), b * np.sin(theta)])


class TestBasicReparam:
    """Basic arc-length reparameterization tests."""

    def test_circle_length(self):
        """Unit circle should have arc-length ≈ 2π."""
        X = _unit_circle(200)
        X_re, L, t_re, srvf = arc_length_reparam(100, X, 'periodic')
        assert L == pytest.approx(2 * np.pi, rel=1e-3)

    def test_output_shapes(self):
        """Check output shapes match n_re."""
        X = _unit_circle(200)
        X_re, L, t_re, srvf = arc_length_reparam(50, X, 'periodic')
        assert X_re.shape == (50, 2)
        assert t_re.shape == (50,)
        assert callable(srvf)

    def test_length_normalized(self):
        """Reparameterized points should be length-normalized (L*Xre ~ original)."""
        X = _unit_circle(200)
        X_re, L, _, _ = arc_length_reparam(100, X, 'periodic')
        # Radius of length-normalized circle should be ~1/(2π) * 2π = 1
        radii = np.linalg.norm(L * X_re, axis=1)
        np.testing.assert_allclose(radii, 1.0, atol=0.02)

    def test_srvf_callable(self):
        """SRVF should return unit-speed vectors."""
        X = _unit_circle(200)
        _, _, _, srvf = arc_length_reparam(50, X, 'periodic')
        s = np.linspace(0, 1, 20)
        vals = srvf(s)
        assert vals.shape == (20, 2)
        norms = np.linalg.norm(vals, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=0.05)

    def test_open_curve(self):
        """Test with an open curve (natural boundary conditions)."""
        t = np.linspace(0, np.pi, 100)
        X = np.column_stack([np.cos(t), np.sin(t)])
        X_re, L, t_re, _ = arc_length_reparam(50, X, 'natural')
        assert X_re.shape == (50, 2)
        assert L == pytest.approx(np.pi, rel=1e-2)


class TestFullOutput:
    """Tests for full_output=True (geometric quantities)."""

    def test_returns_reparam_result(self):
        """full_output=True returns ReparamResult."""
        X = _unit_circle(200)
        result = arc_length_reparam(50, X, 'periodic', full_output=True)
        assert isinstance(result, ReparamResult)
        assert result.X_re.shape == (50, 2)
        assert result.nml.shape == (50, 2)
        assert result.kappa.shape == (50,)
        assert result.gauge > 0

    def test_normals_unit_length(self):
        """Normals should have unit length."""
        X = _unit_circle(200)
        result = arc_length_reparam(80, X, 'periodic', full_output=True)
        norms = np.linalg.norm(result.nml, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-6)

    def test_circle_curvature(self):
        """Curvature of a unit circle should be ~1 (before length normalization)."""
        X = _unit_circle(300)
        result = arc_length_reparam(100, X, 'periodic', full_output=True)
        # After length normalization, curvature scales by L
        # For unit circle: L ≈ 2π, original κ = 1, so κ_normalized ≈ 2π
        np.testing.assert_allclose(result.kappa, 2 * np.pi, rtol=0.1)

    def test_backward_compat(self):
        """full_output=False returns the same 4-tuple as before."""
        X = _unit_circle(200)
        out = arc_length_reparam(50, X, 'periodic', full_output=False)
        assert isinstance(out, tuple)
        assert len(out) == 4

    def test_xre_matches(self):
        """full_output and default should give identical X_re."""
        X = _ellipse(2.0, 1.0, 200)
        X_re, L, t_re, _ = arc_length_reparam(60, X, 'periodic')
        result = arc_length_reparam(60, X, 'periodic', full_output=True)
        np.testing.assert_allclose(result.X_re, X_re, atol=1e-12)
        assert result.L == pytest.approx(L, abs=1e-12)


class TestCustomNodes:
    """Tests for custom arc-length-space nodes."""

    def test_custom_nodes_shape(self):
        """Custom nodes should produce matching output shape."""
        X = _unit_circle(200)
        nodes = np.array([0.0, 0.25, 0.5, 0.75])
        X_re, L, t_re, _ = arc_length_reparam(4, X, 'periodic', nodes=nodes)
        assert X_re.shape == (4, 2)
        np.testing.assert_array_equal(t_re, nodes)

    def test_gauss_legendre_nodes(self):
        """Gauss-Legendre nodes should work as custom nodes."""
        from evie.planar_curves.utils import gauss_legendre
        X = _unit_circle(200)
        xi, wi = gauss_legendre(25)
        nodes_gl = (xi + 1) / 2  # map [-1,1] -> [0,1]
        X_re, L, _, _ = arc_length_reparam(25, X, 'periodic', nodes=nodes_gl)
        assert X_re.shape == (25, 2)

    def test_custom_vs_default_same_length(self):
        """Custom and default nodes should give the same arc-length."""
        X = _ellipse(3.0, 1.0, 200)
        _, L_default, _, _ = arc_length_reparam(50, X, 'periodic')
        nodes = np.linspace(0, 1, 30)
        _, L_custom, _, _ = arc_length_reparam(30, X, 'periodic', nodes=nodes)
        assert L_default == pytest.approx(L_custom, abs=1e-10)

    def test_custom_nodes_full_output(self):
        """Custom nodes with full_output should return geometric quantities."""
        X = _unit_circle(200)
        nodes = np.linspace(0.1, 0.9, 20)
        result = arc_length_reparam(20, X, 'periodic', nodes=nodes, full_output=True)
        assert result.X_re.shape == (20, 2)
        assert result.nml.shape == (20, 2)
        assert result.kappa.shape == (20,)

class TestClosureConvention:
    """The RAW-or-IMPLIED closure convention, and its parity with MATLAB.

    Closure is either RAW -- the caller supplied the (n+1)'th point duplicating
    the first -- or IMPLIED by selecting a periodic spline. There is no third
    state. ``planar_reparam.m:93-131`` has enforced this deliberately for a
    while; the Python twin used to reach the same answers by accident, closing
    only ``if conds == 'periodic'`` and only after dedup, with no ``raw_closed``
    concept and no post-condition. These pin the convention in Python.
    """

    def test_seam_survives_dedup(self):
        """The accident the old code relied on, now asserted rather than assumed.

        ``unique_arc`` removes *consecutive* duplicates; the seam duplicates the
        FIRST point, not the previous one, so it is preserved. Nothing in that
        routine knows the seam is special, which is exactly why the invariant is
        re-asserted in arc_length_reparam rather than inherited.
        """
        from evie.planar_curves.utils import unique_arc
        X = _unit_circle(41)
        Xd, _, _ = unique_arc(X, 1e-7)
        assert np.linalg.norm(Xd[0] - Xd[-1]) < 1e-12

    @pytest.mark.parametrize("conds", ["natural", "clamped", "periodic"])
    def test_raw_closed_curve_stays_closed(self, conds):
        """A curve that ARRIVES closed stays closed under every spline type."""
        theta = np.linspace(0, 2 * np.pi, 40, endpoint=False)
        closed_in = np.vstack([np.column_stack([np.cos(theta), np.sin(theta)]),
                               [[1.0, 0.0]]])
        X_re, _, _, _ = arc_length_reparam(200, closed_in, conds)
        assert np.linalg.norm(X_re[0] - X_re[-1]) < 1e-9

    def test_periodic_closes_an_open_curve(self):
        """IMPLIED closure: a periodic request closes an open curve."""
        theta = np.linspace(0, 2 * np.pi, 40, endpoint=False)
        open_in = np.column_stack([np.cos(theta), np.sin(theta)])
        assert np.linalg.norm(open_in[0] - open_in[-1]) > 0.1
        X_re, _, _, _ = arc_length_reparam(200, open_in, 'periodic')
        assert np.linalg.norm(X_re[0] - X_re[-1]) < 1e-9

    def test_periodic_on_a_genuine_arc_changes_the_length(self):
        """Not a bug -- the documented consequence, pinned so it stays visible.

        'periodic' on an open arc closes it, and the arc length grows. Any
        curve-ensemble loader must therefore refuse to let a caller's stype
        disagree with the geometry, because this failure is otherwise silent.

        Note the closed length is NOT ``pi + 2``. Closing does not append the
        straight chord between the endpoints -- the periodic spline returns
        along a smooth segment that bulges past it. ``gauge`` is chordal and
        does see the 2.0 diameter; ``L`` follows the spline, giving 5.560
        against 5.142 for a chord. Both languages agree here to 12 figures.
        """
        ta = np.linspace(0, np.pi, 40)
        arc = np.column_stack([np.cos(ta), np.sin(ta)])
        _, L_open, _, _ = arc_length_reparam(200, arc, 'natural')
        _, L_closed, _, _ = arc_length_reparam(200, arc, 'periodic')
        assert L_open == pytest.approx(np.pi, abs=1e-4)
        # Octave planar_reparam on this input: 5.559810724674
        assert L_closed == pytest.approx(5.559810724674, abs=1e-9)
        assert L_closed > np.pi + 2.0          # a chord would be the minimum

    def test_gauge_includes_the_seam_segment(self):
        """Parity between the languages, verified against Octave.

        planar_reparam.m takes ``gauge = max(dt)`` at L138, AFTER its closure
        block, so the seam segment counts. Python used to take it before
        closing and never recompute, reporting a gauge that excluded the very
        segment closure had just added.

        Measured on this exact input: Octave 2.000000000000, Python after the
        fix 2.000000000000, Python before the fix 0.080531880219 -- a 25x
        divergence on the one case that distinguishes them.
        """
        ta = np.linspace(0, np.pi, 40)
        arc = np.column_stack([np.cos(ta), np.sin(ta)])
        res = arc_length_reparam(200, arc, 'periodic', full_output=True)
        # The seam of a closed unit semicircle is its diameter.
        assert res.gauge == pytest.approx(2.0, abs=1e-9)

    def test_open_curve_gauge_unaffected(self):
        """The fix must touch only the closed case."""
        ta = np.linspace(0, np.pi, 40)
        arc = np.column_stack([np.cos(ta), np.sin(ta)])
        res = arc_length_reparam(200, arc, 'natural', full_output=True)
        assert res.gauge == pytest.approx(0.080531880219, abs=1e-9)
