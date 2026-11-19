"""
Correctness gates for the EBSD modality.

The standard here is **scientific equivalence, not MTEX parity** (owner decision
3): no MTEX is available on this machine or on any CI runner, so these assert
analytic answers on synthetic fixtures rather than diffing against a vendor
implementation.  That is the stronger test anyway -- a bicrystal with a
constructed 9.9 deg misorientation has a known grain count, and no reference
implementation is needed to check it.

Every test skips cleanly when the optional ``[ebsd]`` extra is absent, which is
itself part of the contract: the core must import and test clean without orix.
"""

import numpy as np
import pytest

from evie.ebsd import (
    EBSDParams,
    OrientationMap,
    grain_boundaries,
    laue_max_angle,
    misorientation_angles,
    reconstruct_grains,
)
from evie.ebsd.io import GRID_HEX, GRID_SQUARE, HexGridWarning

orix = pytest.importorskip("orix", reason="EBSD tests need the optional [ebsd] extra")

CUBIC = 'm-3m'
HEX_PG = '6/mmm'


# ---------------------------------------------------------------------------
# fixture helpers
# ---------------------------------------------------------------------------

def axis_angle_quat(axis, angle_deg):
    """Unit quaternion for a rotation of *angle_deg* about *axis*."""
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    half = np.deg2rad(angle_deg) / 2.0
    return np.concatenate([[np.cos(half)], np.sin(half) * axis])


def map_from_labels(label_map, quats_by_label, grid=GRID_SQUARE, symbol=CUBIC, ci=None):
    """Build an OrientationMap where every point of a label carries one orientation."""
    label_map = np.asarray(label_map)
    n_rows, n_cols = label_map.shape
    q = np.zeros((n_rows, n_cols, 4), dtype=float)
    phase = np.zeros((n_rows, n_cols), dtype=int)
    for lab, quat in quats_by_label.items():
        sel = label_map == lab
        q[sel] = quat
        phase[sel] = 1
    return OrientationMap(
        quaternions=q,
        step=(1.0, 1.0),
        phase_id=phase,
        phase_symmetry={1: symbol},
        ci=ci,
        grid=grid,
    )


def bicrystal(mis_deg, shape=(20, 20), axis=(1.0, 2.0, 3.0), symbol=CUBIC, grid=GRID_SQUARE):
    """Left half identity, right half rotated by *mis_deg* about a general axis."""
    n_rows, n_cols = shape
    labels = np.zeros(shape, dtype=int)
    labels[:, n_cols // 2:] = 1
    quats = {
        0: axis_angle_quat(axis, 0.0),
        1: axis_angle_quat(axis, mis_deg),
    }
    return map_from_labels(labels, quats, grid=grid, symbol=symbol)


# ---------------------------------------------------------------------------
# symmetry algebra -- the part we deliberately did not hand-roll
# ---------------------------------------------------------------------------

class TestSymmetryAlgebra:

    def test_cubic_reduced_angle_never_exceeds_laue_maximum(self):
        """The 62.8 deg cubic bound, asserted on random pairs.

        This is the test that catches the orix API trap: ``(~o1) * o2`` on two
        ``Orientation`` objects silently resets the symmetry to the trivial
        group, after which reduction is a no-op and angles run to 180 deg.
        Wrong by ~3x, with no error and no warning.  If
        ``misorientation_angles`` ever loses its explicit symmetry, this fails.
        """
        rng = np.random.default_rng(0)
        n = 500
        qa = rng.normal(size=(n, 4)); qa /= np.linalg.norm(qa, axis=1, keepdims=True)
        qb = rng.normal(size=(n, 4)); qb /= np.linalg.norm(qb, axis=1, keepdims=True)

        ang = misorientation_angles(qa, qb, CUBIC)
        assert ang.min() >= 0.0
        assert ang.max() <= laue_max_angle(CUBIC) + 1e-6, (
            f"reduced misorientation {ang.max():.3f} deg exceeds the cubic "
            f"maximum {laue_max_angle(CUBIC)} deg -- symmetry was lost"
        )

    def test_hexagonal_reduced_angle_never_exceeds_laue_maximum(self):
        rng = np.random.default_rng(1)
        n = 500
        qa = rng.normal(size=(n, 4)); qa /= np.linalg.norm(qa, axis=1, keepdims=True)
        qb = rng.normal(size=(n, 4)); qb /= np.linalg.norm(qb, axis=1, keepdims=True)
        ang = misorientation_angles(qa, qb, HEX_PG)
        assert ang.max() <= laue_max_angle(HEX_PG) + 1e-6

    def test_invariant_under_all_24_proper_cubic_operators(self):
        """Misorientation is a property of the pair, not of the representatives.

        **Side matters, and it is not arbitrary.**  An orientation maps crystal
        to sample, so the crystal symmetry acts on the *right*: ``g ~ g @ S``.
        The misorientation then transforms two-sidedly,
        ``g1^-1 g2 -> S1^-1 (g1^-1 g2) S2``, which is exactly what
        ``Misorientation(..., symmetry=(s, s)).reduce()`` minimizes over.
        Perturbing on the left instead is a *sample* symmetry, is not a crystal
        symmetry at all, and measurably changes the angle -- ~50 deg here.
        Verified empirically 2026-08-13: right-multiplication is invariant to
        1.0e-13 deg, left-multiplication to 5.3e+01 deg.
        """
        from orix.quaternion import Rotation, symmetry as osym

        rng = np.random.default_rng(2)
        n = 40
        qa = rng.normal(size=(n, 4)); qa /= np.linalg.norm(qa, axis=1, keepdims=True)
        qb = rng.normal(size=(n, 4)); qb /= np.linalg.norm(qb, axis=1, keepdims=True)
        base = misorientation_angles(qa, qb, CUBIC)

        worst = 0.0
        for op in osym.O:
            rotated = np.asarray((Rotation(qa) * op).data, dtype=float).reshape(n, 4)
            worst = max(worst, np.abs(misorientation_angles(rotated, qb, CUBIC) - base).max())
        assert worst < 1e-6, f"symmetry-equivalent representative changed the angle by {worst:.3e} deg"

    def test_left_multiplication_is_not_a_crystal_symmetry(self):
        """Guards the convention above by asserting the *negative* case.

        If a future change made left-multiplication invariant too, the symmetry
        group being applied would be wrong (over-symmetrized), and grain
        boundaries would silently disappear.  A test that only checks the
        positive case cannot see that.
        """
        from orix.quaternion import Rotation, symmetry as osym

        rng = np.random.default_rng(2)
        n = 40
        qa = rng.normal(size=(n, 4)); qa /= np.linalg.norm(qa, axis=1, keepdims=True)
        qb = rng.normal(size=(n, 4)); qb /= np.linalg.norm(qb, axis=1, keepdims=True)
        base = misorientation_angles(qa, qb, CUBIC)

        worst = 0.0
        for op in osym.O:
            rotated = np.asarray((op * Rotation(qa)).data, dtype=float).reshape(n, 4)
            worst = max(worst, np.abs(misorientation_angles(rotated, qb, CUBIC) - base).max())
        assert worst > 1.0, (
            "left-multiplication left the misorientation unchanged; the symmetry "
            "group being reduced over is wrong"
        )

    def test_small_angle_is_recovered_exactly(self):
        """A constructed 7 deg misorientation must read back as 7 deg."""
        q0 = axis_angle_quat((1, 2, 3), 0.0)
        q1 = axis_angle_quat((1, 2, 3), 7.0)
        ang = misorientation_angles(q0[None, :], q1[None, :], CUBIC)
        assert ang[0] == pytest.approx(7.0, abs=1e-6)


# ---------------------------------------------------------------------------
# grain reconstruction on analytic fixtures
# ---------------------------------------------------------------------------

class TestReconstruction:

    def test_bicrystal_splits_into_two_grains(self):
        omap = bicrystal(30.0)
        grains = reconstruct_grains(
            omap, EBSDParams(misorientation_threshold=10.0, min_pixels=5,
                             keep_border=True, drop_irregular=False)
        )
        assert grains.n_grains == 2
        assert sorted(grains.sizes.values()) == [200, 200]

    def test_single_crystal_is_one_grain(self):
        omap = bicrystal(0.0)
        grains = reconstruct_grains(
            omap, EBSDParams(min_pixels=5, keep_border=True, drop_irregular=False)
        )
        assert grains.n_grains == 1

    @pytest.mark.parametrize("mis_deg,expected", [(9.9, 1), (10.1, 2)])
    def test_threshold_straddle(self, mis_deg, expected):
        """9.9 and 10.1 deg must land on opposite sides of a 10 deg cut.

        This is the sharpest statement of what the threshold means, and it needs
        no reference implementation to check.
        """
        omap = bicrystal(mis_deg)
        grains = reconstruct_grains(
            omap, EBSDParams(misorientation_threshold=10.0, min_pixels=5,
                             keep_border=True, drop_irregular=False)
        )
        assert grains.n_grains == expected

    def test_tricrystal_grain_areas(self):
        labels = np.zeros((30, 30), dtype=int)
        labels[:, 10:20] = 1
        labels[:, 20:] = 2
        quats = {
            0: axis_angle_quat((1, 0, 0), 0.0),
            1: axis_angle_quat((1, 2, 3), 25.0),
            2: axis_angle_quat((3, 1, 2), 50.0),
        }
        omap = map_from_labels(labels, quats)
        grains = reconstruct_grains(
            omap, EBSDParams(min_pixels=5, keep_border=True, drop_irregular=False)
        )
        assert grains.n_grains == 3
        assert sorted(grains.sizes.values()) == [300, 300, 300]

    def test_min_pixels_drops_small_grains(self):
        labels = np.zeros((20, 20), dtype=int)
        labels[0:2, 0:2] = 1          # 4 px speck
        quats = {0: axis_angle_quat((1, 0, 0), 0.0),
                 1: axis_angle_quat((1, 2, 3), 40.0)}
        omap = map_from_labels(labels, quats)
        grains = reconstruct_grains(
            omap, EBSDParams(min_pixels=10, keep_border=True, drop_irregular=False)
        )
        assert grains.n_grains == 1
        assert 4 not in grains.sizes.values()

    def test_non_indexed_points_join_no_grain(self):
        omap = bicrystal(30.0)
        omap.phase_id[:, :3] = 0          # mark a strip non-indexed
        grains = reconstruct_grains(
            omap, EBSDParams(min_pixels=5, keep_border=True, drop_irregular=False)
        )
        assert (grains.grain_id[:, :3] == 0).all()

    def test_ci_floor_direction_respects_metric_sense(self):
        """A CI floor keeps high values; a MAD floor keeps low ones.

        Applying one rule to both would silently invert the filter on half the
        supported file formats.
        """
        base = bicrystal(30.0)
        quality = np.full(base.shape, 0.9)
        quality[:, :4] = 0.1

        conf = OrientationMap(base.quaternions, base.step, base.phase_id,
                              base.phase_symmetry, ci=quality, ci_is_error=False)
        err = OrientationMap(base.quaternions, base.step, base.phase_id,
                             base.phase_symmetry, ci=quality, ci_is_error=True)
        p = EBSDParams(ci_floor=0.5, min_pixels=1, keep_border=True, drop_irregular=False)

        assert (reconstruct_grains(conf, p).grain_id[:, :4] == 0).all()
        assert (reconstruct_grains(err, p).grain_id[:, :4] != 0).any()

    def test_border_grains_dropped_by_default(self):
        omap = bicrystal(30.0)
        kept = reconstruct_grains(
            omap, EBSDParams(min_pixels=5, keep_border=True, drop_irregular=False))
        dropped = reconstruct_grains(
            omap, EBSDParams(min_pixels=5, keep_border=False, drop_irregular=False))
        assert kept.n_grains == 2
        assert dropped.n_grains == 0      # both halves touch the frame
        assert all(kept.touches_border.values())


# ---------------------------------------------------------------------------
# hex vs square
# ---------------------------------------------------------------------------

class TestHexGrid:

    def test_hex_bicrystal_reconstructs(self):
        omap = bicrystal(30.0, shape=(21, 21), grid=GRID_HEX)
        grains = reconstruct_grains(
            omap, EBSDParams(min_pixels=5, keep_border=True, drop_irregular=False))
        assert grains.n_grains == 2

    def test_hex_uses_six_neighbours_not_four(self):
        from evie.ebsd.grains import _neighbour_edges
        shape = (9, 9)
        sq = _neighbour_edges(shape, GRID_SQUARE)
        hx = _neighbour_edges(shape, GRID_HEX)
        assert hx.shape[0] > sq.shape[0], (
            "hex connectivity must add the diagonal neighbours a square lattice "
            "does not have; equal counts mean hex was silently treated as square"
        )

    def test_hex_boundary_extraction_warns(self):
        omap = bicrystal(30.0, shape=(21, 21), grid=GRID_HEX)
        grains = reconstruct_grains(
            omap, EBSDParams(min_pixels=5, keep_border=True, drop_irregular=False))
        with pytest.warns(HexGridWarning):
            grain_boundaries(grains)

    def test_hex_and_square_agree_within_a_step(self):
        """The same synthetic grain on both grids gives the same size scale."""
        sq = reconstruct_grains(
            bicrystal(30.0, shape=(21, 21), grid=GRID_SQUARE),
            EBSDParams(min_pixels=5, keep_border=True, drop_irregular=False))
        hx = reconstruct_grains(
            bicrystal(30.0, shape=(21, 21), grid=GRID_HEX),
            EBSDParams(min_pixels=5, keep_border=True, drop_irregular=False))
        assert sq.n_grains == hx.n_grains == 2
        for a, b in zip(sorted(sq.sizes.values()), sorted(hx.sizes.values())):
            assert abs(a - b) <= 21, "grain areas differ by more than one scan row"


# ---------------------------------------------------------------------------
# boundaries, and the round trip into the existing pipeline
# ---------------------------------------------------------------------------

class TestBoundaries:

    def test_boundaries_are_closed_curves(self):
        labels = np.zeros((40, 40), dtype=int)
        labels[10:30, 10:30] = 1           # interior square, no frame contact
        quats = {0: axis_angle_quat((1, 0, 0), 0.0),
                 1: axis_angle_quat((1, 2, 3), 40.0)}
        omap = map_from_labels(labels, quats)
        grains = reconstruct_grains(
            omap, EBSDParams(min_pixels=5, keep_border=True, drop_irregular=False))

        from evie.img_seg import SegParams
        curves = grain_boundaries(grains, SegParams(scale=2.0, min_arc=5.0))
        assert len(curves) >= 1
        for c in curves:
            assert c.ndim == 2 and c.shape[1] == 2
            assert np.linalg.norm(c[0] - c[-1]) < 1e-8, "curve is not closed"

    def test_boundary_encloses_roughly_the_grain_area(self):
        labels = np.zeros((40, 40), dtype=int)
        labels[10:30, 10:30] = 1           # 400 px
        quats = {0: axis_angle_quat((1, 0, 0), 0.0),
                 1: axis_angle_quat((1, 2, 3), 40.0)}
        omap = map_from_labels(labels, quats)
        grains = reconstruct_grains(
            omap, EBSDParams(min_pixels=5, keep_border=True, drop_irregular=False))

        from evie.img_seg import SegParams
        curves, labs = grain_boundaries(
            grains, SegParams(scale=1.0, min_arc=5.0), return_labels=True)
        target = [c for c, l in zip(curves, labs) if grains.sizes[l] == 400]
        assert target, "the 400-px grain produced no curve"
        c = target[0]
        area = 0.5 * abs(np.sum(c[:-1, 0] * c[1:, 1] - c[1:, 0] * c[:-1, 1]))
        assert area == pytest.approx(400, rel=0.25)

    def test_round_trip_through_srqd_and_pga(self):
        """Grain boundaries must be consumable by the existing SST pipeline
        with no special-casing -- that is the whole architectural claim."""
        from evie.grassmannian import Gr_intrinsicmean, Gr_PGA
        from evie.planar_curves import srqd

        rng = np.random.default_rng(3)
        curves = []
        for k in range(6):
            labels = np.zeros((40, 40), dtype=int)
            r0, c0 = rng.integers(8, 14, size=2)
            labels[r0:r0 + 18, c0:c0 + 18] = 1
            quats = {0: axis_angle_quat((1, 0, 0), 0.0),
                     1: axis_angle_quat((1, 2, 3), 40.0)}
            omap = map_from_labels(labels, quats)
            grains = reconstruct_grains(
                omap, EBSDParams(min_pixels=5, keep_border=True, drop_irregular=False))
            from evie.img_seg import SegParams
            got = grain_boundaries(grains, SegParams(scale=2.0, min_arc=5.0))
            if got:
                curves.append(max(got, key=len))

        assert len(curves) >= 3
        sst = srqd(curves, n_re=100, stype='periodic')
        assert sst.Xstnd.shape[0] == 100
        assert sst.Xstnd.shape[2] == len(curves)

        r = 3
        X0 = Gr_intrinsicmean(sst.Xstnd, verbose=False)
        gr = Gr_PGA(X0, sst.Xstnd, r, verbose=False)
        assert X0.shape == (100, 2)
        assert gr.U_r.shape == (2 * 100, r)
        assert gr.gr_coords.shape == (r, len(curves))
        assert np.isfinite(gr.gr_coords).all()


class TestEarlyAcceptShortcut:
    """`below_threshold` skips the symmetry search when the raw angle already
    clears it.  ~20x faster on real scans, and it must stay EXACT."""

    @staticmethod
    def random_pairs(n, seed):
        rng = np.random.default_rng(seed)
        qa = rng.normal(size=(n, 4)); qa /= np.linalg.norm(qa, axis=1, keepdims=True)
        qb = rng.normal(size=(n, 4)); qb /= np.linalg.norm(qb, axis=1, keepdims=True)
        return qa, qb

    @pytest.mark.parametrize("symbol", [CUBIC, HEX_PG])
    def test_reduced_never_exceeds_raw(self, symbol):
        """The premise the whole shortcut rests on.

        The reduced angle is a minimum over the symmetry group and the identity
        is in that group, so it can never exceed the raw angle.  If this ever
        fails, `below_threshold` is silently wrong and every grain boundary
        moves -- so it is asserted directly rather than assumed.
        """
        from evie.ebsd import raw_misorientation_angles
        qa, qb = self.random_pairs(400, seed=10)
        raw = raw_misorientation_angles(qa, qb)
        reduced = misorientation_angles(qa, qb, symbol)
        assert np.all(reduced <= raw + 1e-9)

    @pytest.mark.parametrize("symbol", [CUBIC, HEX_PG])
    @pytest.mark.parametrize("threshold", [1.0, 5.0, 10.0, 30.0, 55.0])
    def test_identical_to_the_slow_path(self, symbol, threshold):
        """Bit-identical decisions against `misorientation_angles(...) <= t`."""
        from evie.ebsd import below_threshold
        qa, qb = self.random_pairs(400, seed=11)
        fast = below_threshold(qa, qb, symbol, threshold)
        slow = misorientation_angles(qa, qb, symbol) <= threshold
        assert np.array_equal(fast, slow)

    def test_identical_on_near_threshold_pairs(self):
        """Random pairs are mostly far from the cut; this targets the boundary.

        Pairs constructed at 9.9 and 10.1 degrees exercise exactly the region
        where an off-by-epsilon in the shortcut would change a grain.
        """
        from evie.ebsd import below_threshold
        angles = np.concatenate([
            np.linspace(9.0, 11.0, 60), [10.0 - 1e-9, 10.0, 10.0 + 1e-9],
        ])
        qa = np.tile(axis_angle_quat((1, 0, 0), 0.0), (angles.size, 1))
        qb = np.stack([axis_angle_quat((1, 2, 3), a) for a in angles])
        fast = below_threshold(qa, qb, CUBIC, 10.0)
        slow = misorientation_angles(qa, qb, CUBIC) <= 10.0
        assert np.array_equal(fast, slow)

    def test_empty_input(self):
        from evie.ebsd import below_threshold
        assert below_threshold(np.zeros((0, 4)), np.zeros((0, 4)), CUBIC, 10.0).shape == (0,)

    def test_quaternion_double_cover_is_handled(self):
        """q and -q are the same rotation; the raw bound must not be fooled."""
        from evie.ebsd import raw_misorientation_angles
        q = axis_angle_quat((1, 2, 3), 5.0)[None, :]
        assert raw_misorientation_angles(q, q)[0] == pytest.approx(0.0, abs=1e-9)
        assert raw_misorientation_angles(q, -q)[0] == pytest.approx(0.0, abs=1e-9)

    def test_reconstruction_unchanged_by_the_shortcut(self):
        """End to end: the grain map itself must be identical.

        Patches `below_threshold` at its consumer with the slow formulation and
        asserts the resulting grain map is element-wise equal.
        """
        from unittest.mock import patch

        import evie.ebsd.grains as G

        omap = bicrystal(30.0, shape=(24, 24))
        params = EBSDParams(misorientation_threshold=10.0, min_pixels=5,
                            keep_border=True, drop_irregular=False)
        fast = reconstruct_grains(omap, params)

        def slow(q_a, q_b, symbol, threshold_deg):
            return G.misorientation_angles(q_a, q_b, symbol) <= threshold_deg

        with patch.object(G, 'below_threshold', slow):
            reference = reconstruct_grains(omap, params)

        assert np.array_equal(fast.grain_id, reference.grain_id)
        assert fast.sizes == reference.sizes


class TestBoundaryCropEquivalence:
    """Cropping to the grain bounding box must not move a boundary."""

    @staticmethod
    def scene():
        labels = np.zeros((60, 60), dtype=int)
        labels[8:20, 8:20] = 1
        labels[30:52, 12:28] = 2
        labels[24:32, 40:50] = 3
        quats = {
            0: axis_angle_quat((1, 0, 0), 0.0),
            1: axis_angle_quat((1, 2, 3), 40.0),
            2: axis_angle_quat((3, 1, 2), 25.0),
            3: axis_angle_quat((2, 3, 1), 55.0),
        }
        omap = map_from_labels(labels, quats)
        return reconstruct_grains(omap, EBSDParams(
            min_pixels=5, keep_border=True, drop_irregular=False))

    @pytest.mark.parametrize("scale", [0.0, 1.0, 2.0, 4.0])
    def test_matches_the_uncropped_computation(self, scale):
        """Reference: smooth and trace the FULL array, as the code used to."""
        from evie.img_seg import SegParams
        from evie.img_seg.segmentation import crit_ensemble, mask_level_set

        grains = self.scene()
        params = SegParams(scale=scale, min_arc=5.0)
        got = grain_boundaries(grains, params)

        expected = []
        for lab in grains.labels:
            mask = (grains.grain_id == lab)
            padded = np.pad(mask, 1, constant_values=False)
            if scale > 0:
                traced, _ = mask_level_set(padded, sigma=scale)
            else:
                from skimage.measure import find_contours
                traced = [c[:, ::-1] for c in find_contours(padded.astype(float), 0.5)]
            traced = [c - 1.0 for c in traced]
            expected += crit_ensemble(traced, min_arc=params.min_arc,
                                      tol_int=params.tol_int, min_area=params.min_area)

        assert len(got) == len(expected)
        for a, b in zip(got, expected):
            assert a.shape == b.shape
            assert np.abs(a - b).max() < 1e-9

    def test_grain_touching_the_frame_still_closes(self):
        """The crop clamps at the array edge; a frame-hugging grain must not
        become an open arc."""
        from evie.img_seg import SegParams
        labels = np.zeros((40, 40), dtype=int)
        labels[0:15, 0:15] = 1          # hard against two edges
        quats = {0: axis_angle_quat((1, 0, 0), 0.0),
                 1: axis_angle_quat((1, 2, 3), 40.0)}
        omap = map_from_labels(labels, quats)
        grains = reconstruct_grains(omap, EBSDParams(
            min_pixels=5, keep_border=True, drop_irregular=False))
        curves = grain_boundaries(grains, SegParams(scale=2.0, min_arc=5.0))
        assert curves
        for c in curves:
            assert np.linalg.norm(c[0] - c[-1]) < 1e-8


class TestPhaseSelection:
    """``phase`` restricts reconstruction to one phase id."""

    @staticmethod
    def two_phase_map():
        """Left half phase 1, right half phase 2, same orientation throughout.

        Identical orientations everywhere means any split can only come from the
        phase logic, never from a misorientation.
        """
        shape = (20, 20)
        q = np.zeros(shape + (4,), dtype=float)
        q[:] = axis_angle_quat((1, 0, 0), 0.0)
        phase = np.ones(shape, dtype=int)
        phase[:, 10:] = 2
        return OrientationMap(
            quaternions=q, step=(1.0, 1.0), phase_id=phase,
            phase_symmetry={1: CUBIC, 2: CUBIC},
        )

    def test_phase_boundary_splits_grains_even_at_zero_misorientation(self):
        omap = self.two_phase_map()
        grains = reconstruct_grains(
            omap, EBSDParams(min_pixels=5, keep_border=True, drop_irregular=False))
        assert grains.n_grains == 2, "a phase boundary must cut the neighbour graph"
        assert sorted(grains.phases.values()) == [1, 2]

    def test_selecting_a_phase_excludes_the_other(self):
        omap = self.two_phase_map()
        grains = reconstruct_grains(
            omap, EBSDParams(phase=1, min_pixels=5, keep_border=True,
                             drop_irregular=False))
        assert grains.n_grains == 1
        assert set(grains.phases.values()) == {1}
        assert (grains.grain_id[:, 10:] == 0).all(), "phase 2 should be excluded"
        assert (grains.grain_id[:, :10] != 0).all()

    def test_selecting_the_other_phase_mirrors_it(self):
        omap = self.two_phase_map()
        grains = reconstruct_grains(
            omap, EBSDParams(phase=2, min_pixels=5, keep_border=True,
                             drop_irregular=False))
        assert grains.n_grains == 1
        assert (grains.grain_id[:, :10] == 0).all()


class TestTwoPass:
    """``two_pass`` re-runs after sub-threshold grains are removed."""

    @staticmethod
    def speck_map():
        """A large grain with a small foreign speck that min_pixels will drop."""
        labels = np.zeros((24, 24), dtype=int)
        labels[10:13, 10:13] = 1          # 9 px, below min_pixels=10
        quats = {0: axis_angle_quat((1, 0, 0), 0.0),
                 1: axis_angle_quat((1, 2, 3), 40.0)}
        return map_from_labels(labels, quats)

    def test_single_pass_leaves_the_speck_unassigned(self):
        grains = reconstruct_grains(
            self.speck_map(),
            EBSDParams(min_pixels=10, two_pass=False, keep_border=True,
                       drop_irregular=False))
        assert grains.n_grains == 1
        assert grains.sizes[1] == 24 * 24 - 9

    def test_two_pass_keeps_dropped_points_dropped(self):
        """The second pass must not readmit what the first pass filtered out."""
        grains = reconstruct_grains(
            self.speck_map(),
            EBSDParams(min_pixels=10, two_pass=True, keep_border=True,
                       drop_irregular=False))
        assert grains.n_grains == 1
        assert grains.sizes[1] == 24 * 24 - 9
        assert (grains.grain_id[10:13, 10:13] == 0).all()

    def test_two_pass_never_grows_the_assigned_area(self):
        """Monotonicity: pass two runs on a subset, so coverage cannot increase.

        This is the invariant worth pinning -- if it ever fails, the second pass
        is being fed the original mask rather than the survivors.
        """
        omap = self.speck_map()
        one = reconstruct_grains(omap, EBSDParams(
            min_pixels=10, two_pass=False, keep_border=True, drop_irregular=False))
        two = reconstruct_grains(omap, EBSDParams(
            min_pixels=10, two_pass=True, keep_border=True, drop_irregular=False))
        assert (two.grain_id > 0).sum() <= (one.grain_id > 0).sum()

    def test_two_pass_is_a_no_op_when_nothing_is_filtered(self):
        omap = bicrystal(30.0)
        p = dict(min_pixels=1, keep_border=True, drop_irregular=False)
        one = reconstruct_grains(omap, EBSDParams(two_pass=False, **p))
        two = reconstruct_grains(omap, EBSDParams(two_pass=True, **p))
        assert one.n_grains == two.n_grains
        assert np.array_equal(one.grain_id, two.grain_id)


class TestParamValidation:

    @pytest.mark.parametrize("bad", [0.0, -5.0, 180.0, 200.0])
    def test_threshold_must_be_a_real_angle(self, bad):
        with pytest.raises(ValueError, match="misorientation_threshold"):
            EBSDParams(misorientation_threshold=bad)

    def test_min_pixels_must_be_positive(self):
        with pytest.raises(ValueError, match="min_pixels"):
            EBSDParams(min_pixels=0)

    def test_orientation_map_rejects_shape_mismatch(self):
        with pytest.raises(ValueError, match="phase_id"):
            OrientationMap(
                quaternions=np.zeros((4, 4, 4)),
                step=(1.0, 1.0),
                phase_id=np.zeros((3, 3), dtype=int),
            )

    def test_orientation_map_rejects_bad_quaternion_shape(self):
        with pytest.raises(ValueError, match="quaternions"):
            OrientationMap(
                quaternions=np.zeros((4, 4, 3)),
                step=(1.0, 1.0),
                phase_id=np.zeros((4, 4), dtype=int),
            )
