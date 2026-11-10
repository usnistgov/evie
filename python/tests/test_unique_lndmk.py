"""Coverage for the v1.1.1 unique_lndmk changes.

The default method changed from 'pairwise' to 'arc' and the pairwise
implementation was rewritten to stream against the kept set rather than
materialise an O(M^2) distance matrix.  These tests pin both behaviours.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evie.planar_curves.utils import unique_arc, unique_lndmk, unique_points


class TestPairwiseStreaming:
    """The streaming pairwise impl must reproduce the old squareform answers."""

    def test_basic_duplicates_removed(self):
        P = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
        out, n, removed = unique_points(P)
        assert n == 3
        assert removed == 1
        np.testing.assert_array_equal(out, [[0, 0], [1, 0], [2, 0]])

    def test_first_point_always_kept(self):
        # Three coincident points at the start.
        P = np.array([[0.0, 0.0], [1e-12, 0.0], [2e-12, 0.0], [1.0, 0.0]])
        out, n, removed = unique_points(P)
        assert n == 2
        assert removed == 2
        # First point is the one kept.
        np.testing.assert_array_equal(out[0], [0.0, 0.0])

    def test_non_consecutive_duplicates_caught(self):
        # The whole point of pairwise: catch coincident points that aren't
        # adjacent in the sequence.
        P = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.0, 0.0]])
        out, n, removed = unique_points(P)
        assert n == 3
        assert removed == 1

    def test_single_point_passthrough(self):
        P = np.array([[1.5, -2.7]])
        out, n, removed = unique_points(P)
        assert n == 1
        assert removed == 0
        np.testing.assert_array_equal(out, P)

    def test_empty_input(self):
        P = np.zeros((0, 2))
        out, n, removed = unique_points(P)
        assert n == 0
        assert removed == 0
        assert out.shape == (0, 2)

    def test_no_duplicates(self):
        P = np.arange(20).reshape(10, 2).astype(float)
        out, n, removed = unique_points(P)
        assert n == 10
        assert removed == 0
        np.testing.assert_array_equal(out, P)

    def test_higher_dim(self):
        # Pairwise should work on D > 2.
        P = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0],
                      [1.0, 1.0, 1.0], [2.0, 0.0, 0.0]])
        out, n, removed = unique_points(P)
        assert n == 3
        assert removed == 1


class TestArcDedup:
    def test_consecutive_duplicates_removed(self):
        P = np.array([[0.0, 0.0], [1e-9, 0.0], [1.0, 0.0], [2.0, 0.0]])
        out, n, removed = unique_arc(P, 1e-6)
        assert n == 3
        assert removed == 1

    def test_non_consecutive_duplicates_preserved(self):
        # Closing-point case: first == last but they aren't adjacent.
        P = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.0, 0.0]])
        out, n, removed = unique_arc(P, 1e-6)
        # Arc only checks consecutive segments; the closure stays.
        assert n == 4
        assert removed == 0


class TestDispatcherDefaults:
    def test_default_is_arc(self):
        # A closing duplicate should be preserved (arc keeps it; pairwise
        # would remove it).  This pins the new v1.1.1 default.
        P = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.0, 0.0]])
        out, n, removed = unique_lndmk(P)
        assert n == 4, "default method should be 'arc' (closing point preserved)"

    def test_explicit_pairwise_still_drops_closing(self):
        P = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.0, 0.0]])
        out, n, removed = unique_lndmk(P, method="pairwise")
        assert n == 3, "explicit pairwise should drop the non-consecutive duplicate"

    def test_arc_uses_default_tol(self):
        # tol=1e-7 default for arc — no error raised when omitted.
        P = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
        out, n, _ = unique_lndmk(P, method="arc")
        assert n == 3

    def test_pairwise_uses_default_tol(self):
        P = np.array([[0.0, 0.0], [1e-12, 0.0], [1.0, 0.0]])
        out, n, removed = unique_lndmk(P, method="pairwise")
        assert n == 2  # the 1e-12-displaced point is below 1e-10 default

    def test_unknown_method_raises(self):
        P = np.array([[0.0, 0.0]])
        with pytest.raises(ValueError, match="Unknown method"):
            unique_lndmk(P, method="bogus")


class TestPairwiseMemoryFootprint:
    """Smoke test for the squareform-free implementation.

    This test would have OOMed on a 1 GB-RAM box under the v1.1.0 squareform
    implementation (5000^2 * 8 bytes = 200 MB just for D).  It must finish
    in seconds with the streaming impl.  We don't measure peak RSS; the test
    passes by completing.
    """

    def test_large_input_does_not_oom(self):
        rng = np.random.default_rng(0)
        # 5000 points in 2-D, no duplicates.
        P = rng.standard_normal((5000, 2))
        out, n, removed = unique_points(P, tol=1e-12)
        assert n == 5000
        assert removed == 0
