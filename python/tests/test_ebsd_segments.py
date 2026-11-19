"""
Boundary-network extraction: triple points and the segments between them.

Synthetic maps only -- no orix, no .ctf -- because the geometry is exact and
checkable here in a way it never is on a real scan. The real-scan numbers that
motivated the design live in the module docstring and in
``fill_background``'s.

**What these guard.** Three synthetic cases all passed while the extraction was
badly wrong on real data: PIL176 is 22.9% unindexed, and traced raw that turned
22,826 single background pixels into 22,826 closed loops -- 44,202 segments,
median length 2 px, and the genuine grain network collapsed because grains
mostly do not touch. ``test_noise_pixels_do_not_become_segments`` is the
regression for that; the rest pin the geometry the synthetic cases did get right.

Author: Claude Code
"""

import numpy as np
import pytest

from evie.ebsd.grains import GrainMap
from evie.ebsd.segments import (
    BACKGROUND,
    SegmentSet,
    TriplePoints,
    boundary_segments,
    fill_background,
    triple_points,
)


def _gm(g, grid="square"):
    labs = [int(x) for x in np.unique(g) if x]
    return GrainMap(
        grain_id=g,
        sizes={l: int((g == l).sum()) for l in labs},
        phases={l: 1 for l in labs},
        grid=grid,
        step=(1.0, 1.0),
    )


def _three_grains(n=60):
    """Left half | upper-right | lower-right. One interior triple point."""
    g = np.zeros((n, n), dtype=int)
    g[:, : n // 2] = 1
    g[: n // 2, n // 2:] = 2
    g[n // 2:, n // 2:] = 3
    return g


def _total_length(segs):
    return sum(np.sum(np.linalg.norm(np.diff(c, axis=0), axis=1)) for c in segs.curves)


class TestTriplePoints:
    def test_one_interior_junction(self):
        tp = triple_points(_gm(_three_grains()))
        interior = [c for c in tp.coords if 0 < c[0] < 59 and 0 < c[1] < 59]
        assert len(interior) == 1
        assert interior[0] == pytest.approx([29.5, 29.5])

    def test_junction_records_which_grains_meet(self):
        tp = triple_points(_gm(_three_grains()))
        k = int(np.argmin(np.linalg.norm(tp.coords - np.array([29.5, 29.5]), axis=1)))
        assert tp.grains[k] == frozenset({1, 2, 3})
        assert tp.order[k] == 3

    def test_quadruple_point_is_detected_and_flagged(self):
        """Four grains at one corner. On a square lattice this is normally a
        discretization artifact -- two triple points closer than one step."""
        g = np.zeros((40, 40), dtype=int)
        g[:20, :20], g[:20, 20:] = 1, 2
        g[20:, :20], g[20:, 20:] = 3, 4
        tp = triple_points(_gm(g))
        assert tp.n_quadruple == 1
        assert 4 in tp.order

    def test_island_has_no_junction(self):
        g = np.ones((40, 40), dtype=int)
        g[15:25, 15:25] = 2
        assert len(triple_points(_gm(g)).coords) == 0


class TestSegments:
    def test_internal_walls_only_and_exact_length(self):
        """Three grains: the internal walls are 30+30+30 = 90 units exactly.

        The closed-polygon representation traces the same microstructure at
        410 units because every internal wall is traced twice, once per
        adjacent grain. That factor is the reason this module exists.
        """
        segs, _ = boundary_segments(_gm(_three_grains()))
        assert len(segs) == 3
        assert segs.n_closed == 0
        assert _total_length(segs) == pytest.approx(90.0)

    def test_pairs_name_the_two_grains_separated(self):
        segs, _ = boundary_segments(_gm(_three_grains()))
        assert sorted(segs.pair) == [(1, 2), (1, 3), (2, 3)]

    def test_island_comes_back_closed(self):
        """The reason closure is per curve and not per ensemble."""
        g = np.ones((40, 40), dtype=int)
        g[15:25, 15:25] = 2
        segs, _ = boundary_segments(_gm(g))
        assert len(segs) == 1
        assert segs.closed[0]
        assert segs.pair[0] == (1, 2)
        assert _total_length(segs) == pytest.approx(40.0)   # 10x10 perimeter

    def test_a_single_ensemble_carries_both_closure_states(self):
        """Island plus a junction region -> genuinely mixed, in one call."""
        g = np.ones((60, 90), dtype=int)
        g[:30, 45:], g[30:, 45:] = 2, 3
        g[10:20, 10:20] = 4
        segs, _ = boundary_segments(_gm(g))
        assert segs.n_open > 0 and segs.n_closed > 0
        assert segs.closed.shape == (len(segs),)
        assert segs.closed.dtype == bool

    def test_endpoints_index_into_the_junctions(self):
        segs, tp = boundary_segments(_gm(_three_grains()))
        for k in range(len(segs)):
            if not segs.closed[k]:
                a, b = segs.endpoints[k]
                assert 0 <= a < len(tp.coords) and 0 <= b < len(tp.coords)

    def test_closed_segments_have_no_endpoints(self):
        g = np.ones((40, 40), dtype=int)
        g[15:25, 15:25] = 2
        segs, _ = boundary_segments(_gm(g))
        assert (segs.endpoints[segs.closed] == -1).all()


class TestBackgroundHandling:
    def test_noise_pixels_do_not_become_segments(self):
        """The real-data regression.

        Scattered unindexed pixels are the normal state of an EBSD scan --
        22.9% of PIL176, 22,826 of them isolated. Traced raw, each becomes its
        own closed 4-unit loop. Filling absorbs them.
        """
        g = _three_grains()
        rng = np.random.default_rng(0)
        holes = rng.choice(g.size, size=200, replace=False)
        g.flat[holes] = BACKGROUND

        raw, _ = boundary_segments(_gm(g), fill=False, grain_grain_only=False)
        filled, _ = boundary_segments(_gm(g))

        assert raw.n_closed > 100, "fixture did not produce noise loops"
        assert filled.n_closed == 0
        assert len(filled) == 3
        assert _total_length(filled) == pytest.approx(90.0, abs=2.0)

    def test_fill_is_the_default(self):
        g = _three_grains()
        g[5, 5] = BACKGROUND
        assert len(boundary_segments(_gm(g))[0]) == 3

    def test_max_fill_component_preserves_a_genuine_void(self):
        """A large unindexed region is a hole in the data, not noise.

        Filling across it invents walls; on PIL176 the largest such component
        is 102,491 px, an eighth of the map.
        """
        g = _three_grains()
        g[40:55, 5:20] = BACKGROUND          # 225 px void
        g[5, 5] = BACKGROUND                 # 1 px of noise

        assert (fill_background(g, max_component=10) == BACKGROUND).sum() == 225
        assert (fill_background(g) == BACKGROUND).sum() == 0

    def test_grain_grain_only_excludes_walls_against_nothing(self):
        """A wall against unindexed space or the frame is the edge of the
        DATA, not a grain boundary."""
        g = _three_grains()
        with_frame, _ = boundary_segments(_gm(g), grain_grain_only=False)
        without, _ = boundary_segments(_gm(g))
        assert len(with_frame) > len(without)
        assert all(BACKGROUND not in p for p in without.pair)
        assert any(BACKGROUND in p for p in with_frame.pair)


class TestTessellationSanity:
    def test_counts_track_the_planar_graph_expectation(self):
        """A 2-D tessellation of N grains has about 2N junctions and 3N edges.

        On PIL176 (871 grains) the module measures 1,689 and 2,456 against
        1,742 and 2,613 expected. Here on a clean 5x4 grid of rectangles the
        agreement should be tighter.
        """
        g = np.zeros((100, 80), dtype=int)
        lab = 1
        for i in range(5):
            for j in range(4):
                g[i * 20:(i + 1) * 20, j * 20:(j + 1) * 20] = lab
                lab += 1
        N = 20
        segs, tp = boundary_segments(_gm(g))
        # Interior junctions of a 5x4 grid: 4x3 = 12
        assert len(tp.coords) >= 12
        # Interior walls: 4 horizontal rows x 4 cols + 5 rows x 3 vertical = 31
        assert len(segs) == 31
        assert segs.n_closed == 0

    def test_hex_grid_warns_before_rasterising(self):
        from evie.ebsd.io import GRID_HEX, HexGridWarning
        g = _three_grains(20)
        with pytest.warns(HexGridWarning, match="rasterised"):
            boundary_segments(_gm(g, grid=GRID_HEX))
