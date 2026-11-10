"""Reparameterization invariants: closure convention and order of accuracy.

These two gates exist because a fixed-tolerance test would have caught neither
of the defects they pin.

* The **closure invariant** catches a routine that treats an open periodic
  curve as open.  MATLAB's ``planar_reparam`` did exactly that, silently
  dropping the closing segment -- 0.8% of arc length on a 60-point ellipse.
* The **order-of-accuracy** gate catches a routine that still converges, but
  one order too slowly.  The Octave ``csape`` shim faked periodic end
  conditions with a clamped spline whose end slope was a first-order forward
  difference, costing the pipeline O(h^4) -> O(h^3).  Any absolute tolerance
  loose enough to pass at one sampling would have absorbed that silently.

The Octave twin is ``matlab/Planar_Curves/check_reparam_convergence.m``; the two
must stay in step.
"""

import numpy as np
import pytest

from evie.planar_curves.arc_length_reparam import arc_length_reparam

# Ellipse semi-axes and the analytically exact perimeter,
# 4*a*E(e) with e^2 = 1 - b^2/a^2, evaluated to machine precision.
A, B = 1.4, 0.5
TRUE_PERIMETER = 6.3088385350476734


def _ellipse(m, closed=False):
    """Ellipse sampled uniformly in the ANGLE parameter (non-uniform in arc)."""
    t = np.linspace(0, 2 * np.pi, m, endpoint=False)
    X = np.column_stack([A * np.cos(t), B * np.sin(t)])
    return np.vstack([X, X[0:1]]) if closed else X


class TestClosureConvention:
    """periodic ⇒ closed, with no precondition on how the caller supplied it."""

    def test_open_and_closed_input_agree_exactly(self):
        # The convention is that closure is raw (the n+1'th point duplicates
        # the first) OR implied by periodic selection.  Both spellings must
        # describe the same curve, so they must produce identical output.
        Xo, Lo, to, _ = arc_length_reparam(40, _ellipse(60, closed=False), 'periodic')
        Xc, Lc, tc, _ = arc_length_reparam(40, _ellipse(60, closed=True), 'periodic')

        assert Lo == pytest.approx(Lc, rel=0, abs=0)
        np.testing.assert_array_equal(Xo, Xc)
        np.testing.assert_array_equal(to, tc)

    def test_periodic_arc_length_is_the_full_perimeter(self):
        # A dropped closing segment shows up here as ~1/m of the perimeter.
        _, L, _, _ = arc_length_reparam(40, _ellipse(60), 'periodic')
        assert abs(L - TRUE_PERIMETER) / TRUE_PERIMETER < 1e-5

    def test_reparameterized_curve_is_closed(self):
        # n+1 landmarks over a closed curve: the last duplicates the first.
        X, _, _, _ = arc_length_reparam(41, _ellipse(60), 'periodic')
        assert np.linalg.norm(X[0] - X[-1]) < 1e-12


class TestOrderOfAccuracy:
    """Arc length must converge at the cubic-spline rate, O(h^4)."""

    SAMPLES = (60, 120, 240, 480)

    def _errors(self):
        errs = []
        for m in self.SAMPLES:
            _, L, _, _ = arc_length_reparam(40, _ellipse(m), 'periodic')
            errs.append(abs(L - TRUE_PERIMETER) / TRUE_PERIMETER)
        return errs

    def test_converges_at_fourth_order(self):
        # Ratio per doubling: 2^4 = 16 for O(h^4), 2^3 = 8 for O(h^3).  The
        # threshold sits between them so an order regression fails outright
        # rather than being absorbed into a tolerance.
        errs = self._errors()
        ratios = [errs[i] / errs[i + 1] for i in range(len(errs) - 1)]

        assert all(r > 12.0 for r in ratios), (
            f"expected O(h^4) (ratio ~16 per doubling), got {ratios}; "
            f"a ratio near 8 means one order was lost at the seam"
        )

    def test_errors_are_monotonically_decreasing(self):
        errs = self._errors()
        assert all(errs[i] > errs[i + 1] for i in range(len(errs) - 1))

    def test_absolute_accuracy_floor(self):
        # Guards against a change that keeps the RATE but shifts the constant.
        _, L, _, _ = arc_length_reparam(40, _ellipse(240), 'periodic')
        assert abs(L - TRUE_PERIMETER) / TRUE_PERIMETER < 5e-9
