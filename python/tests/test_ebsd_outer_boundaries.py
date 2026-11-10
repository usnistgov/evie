"""
``grain_boundaries(..., outer_only=True)``: one curve per grain.

A grain that surrounds an inclusion traces two contours, its outer boundary
and the boundary of the hole.  For shape analysis a grain is one sample, so
``outer_only`` keeps the contour enclosing the largest area.  The grain map is
built directly from a label array, so these tests need neither orix nor a
reconstruction.

Author: Claude Code
"""

import numpy as np
import pytest

from evie.ebsd.boundaries import grain_boundaries
from evie.ebsd.grains import GrainMap
from evie.img_seg import SegParams
from evie.planar_curves import polygon_centroid


def _gm(g):
    labs = [int(x) for x in np.unique(g) if x]
    return GrainMap(grain_id=g, sizes={l: int((g == l).sum()) for l in labs},
                    phases={l: 1 for l in labs}, step=(1.0, 1.0))


def _area(c):
    x, y = c[:, 0], c[:, 1]
    return 0.5 * abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _ring_with_inclusion(n=80):
    """Grain 1 is a 40x40 square with a 14x14 hole; grain 2 fills the hole."""
    g = np.zeros((n, n), dtype=int)
    g[20:60, 20:60] = 1
    g[33:47, 33:47] = 2
    return g


PARAMS = SegParams(scale=1.0, min_arc=5.0)


def test_a_grain_with_an_inclusion_traces_two_contours_by_default():
    curves, labs = grain_boundaries(_gm(_ring_with_inclusion()), PARAMS, return_labels=True)
    assert labs.count(1) == 2, labs
    assert labs.count(2) == 1, labs


def test_outer_only_keeps_the_outer_boundary():
    g = _ring_with_inclusion()
    curves, labs = grain_boundaries(_gm(g), PARAMS, return_labels=True, outer_only=True)
    assert sorted(labs) == [1, 2]
    outer = curves[labs.index(1)]
    # The outer boundary of grain 1 encloses the whole 40x40 square, hole
    # included -- not the 14x14 hole.
    assert _area(outer) == pytest.approx(40 * 40, rel=0.1)
    # ...and it surrounds the inclusion.
    from matplotlib.path import Path
    inner_centre = polygon_centroid(curves[labs.index(2)])
    assert Path(outer).contains_point(inner_centre)


def test_outer_only_changes_nothing_for_simple_grains():
    g = np.zeros((60, 60), dtype=int)
    g[10:30, 10:30] = 1
    g[35:55, 12:50] = 2
    a, la = grain_boundaries(_gm(g), PARAMS, return_labels=True)
    b, lb = grain_boundaries(_gm(g), PARAMS, return_labels=True, outer_only=True)
    assert la == lb
    for ca, cb in zip(a, b):
        np.testing.assert_array_equal(ca, cb)
