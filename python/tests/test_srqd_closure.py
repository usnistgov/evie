"""
``srqd(..., closed=...)`` -- an ensemble is one chart, so it is one closure type.

Closed and open curves are different objects satisfying different constraints.
The Karcher mean of a set containing both would average across a constraint
boundary that the submanifold structure exists to respect, so it has no
theoretical interpretation. ``srqd`` therefore **refuses** a mixed ensemble
rather than returning coordinates that look like one chart and are not.

This matters in practice, not just in principle: ``evie.ebsd`` produces mixed
input naturally. Grain polygons are closed, the wall segments between triple
points are open, and island walls -- a grain enclosed by a single neighbour, so
its boundary carries no junction -- are closed again. On PIL176 that is 1,861
closed and 2,435 open curves describing one microstructure.

The other half of this is backward compatibility. ``periodic`` implying closure,
and closing an unclosed polygon automatically, is *documented* behaviour and
deliberate: geometry alone cannot distinguish a polygon missing its seam point
from a genuine arc. So the guard keys off a **supplied** flag, never inference,
and ``closed=None`` leaves every historical path untouched.

Author: Claude Code
"""

import numpy as np
import pytest

from evie.planar_curves import chiral_reference, srqd


# The first curve is the default reference, so both fixtures trace the chiral
# archetype: a circle or semicircle would leave the traversal to rounding.
def _closed(n=4, k=30):
    base = chiral_reference(k)[:k]
    return [base + [i * 0.01, 0.0] for i in range(n)]


def _open(n=3, k=30):
    arc = chiral_reference(2 * (k - 1))[:k]
    return [arc + [i * 0.01, 0.0] for i in range(n)]


class TestBackwardCompatibility:
    """closed=None must change nothing. These are the historical paths."""

    def test_closed_curves_periodic(self):
        assert srqd(_closed(), 40, 'periodic').Xstnd.shape[2] == 4

    def test_periodic_still_closes_an_open_curve(self):
        """Documented and deliberate -- an unclosed polygon is meant to close.

        Do NOT 'fix' this into an error. Geometry cannot tell a polygon missing
        its seam point from a genuine arc, which is exactly why `closed=` was
        added rather than inferring.
        """
        assert srqd(_open(), 40, 'periodic').Xstnd.shape[2] == 3

    def test_open_curves_natural(self):
        assert srqd(_open(), 40, 'natural').Xstnd.shape[2] == 3


class TestSuppliedFlags:
    def test_scalar_true_with_periodic(self):
        assert srqd(_closed(), 40, 'periodic', closed=True).Xstnd.shape[2] == 4

    def test_scalar_false_with_natural(self):
        assert srqd(_open(), 40, 'natural', closed=False).Xstnd.shape[2] == 3

    def test_uniform_array_is_accepted(self):
        assert srqd(_closed(), 40, 'periodic', closed=[True] * 4).Xstnd.shape[2] == 4

    def test_wrong_flag_count_raises(self):
        with pytest.raises(ValueError, match="one flag per curve"):
            srqd(_closed(), 40, 'periodic', closed=[True, False])


class TestContradictionsRaise:
    """A supplied flag is authoritative, so a clashing stype is a caller error."""

    def test_open_flag_with_periodic_spline(self):
        """The expensive one. 'periodic' on a genuine arc closes it and
        inflates arc length -- pi -> 5.56 on a unit semicircle, +77% -- and
        every downstream number is then computed on a shape nobody supplied."""
        with pytest.raises(ValueError, match="silently close"):
            srqd(_open(), 40, 'periodic', closed=False)

    def test_closed_flag_with_open_spline(self):
        """Closed curves are aligned by cyclic Procrustes, which only runs on
        the periodic branch; a non-periodic stype would skip seam alignment."""
        with pytest.raises(ValueError, match="cyclic Procrustes"):
            srqd(_closed(), 40, 'natural', closed=True)


class TestMixedEnsembleRefused:
    def test_mixed_flags_raise(self):
        with pytest.raises(ValueError, match="mixed-closure ensemble"):
            srqd(_closed(), 40, 'periodic', closed=[True, True, False, False])

    def test_error_names_the_counts_and_the_offenders(self):
        """A useful error says which curves, not just that something is wrong."""
        with pytest.raises(ValueError) as exc:
            srqd(_closed(), 40, 'periodic', closed=[True, True, False, False])
        msg = str(exc.value)
        assert "2 closed and 2 open" in msg
        assert "[2, 3]" in msg
        assert "Split by closure" in msg

    def test_the_ebsd_case_is_refused(self):
        """The real shape of the problem: grain polygons plus wall segments."""
        curves = _closed(3) + _open(2)
        flags = [True] * 3 + [False] * 2
        with pytest.raises(ValueError, match="cannot share a chart"):
            srqd(curves, 40, 'periodic', closed=flags)

    def test_splitting_by_closure_is_the_documented_remedy(self):
        """Each part is homogeneous and each gets its own chart."""
        curves = _closed(3) + _open(2)
        flags = np.array([True] * 3 + [False] * 2)

        sst_c = srqd([c for c, f in zip(curves, flags) if f], 40,
                     'periodic', closed=True)
        sst_o = srqd([c for c, f in zip(curves, flags) if not f], 40,
                     'natural', closed=False)

        assert sst_c.Xstnd.shape[2] == 3 and sst_o.Xstnd.shape[2] == 2
        assert sst_c.closed and not sst_o.closed
        # Two charts, deliberately: no shared mean, no shared basis.
        assert sst_c.Xstnd.shape[2] != sst_o.Xstnd.shape[2]

