"""Which grid cell a witness belongs to, and recomputing it exactly.

``shapemmd`` tests a grid of (r, n_re) cells and returns ONE witness, the one
from the last cell it tested.  The dashboard names that cell and lets the user
pick another r at the same n_re, so two things must hold:

* ``witness_cell`` names the cell ``shapemmd``'s witness really came from,
  including when the last cells of the grid were skipped as infeasible;
* ``cell_witness`` reproduces ``pmmd``'s witness at a cell exactly, for both
  channels.  The SPD channel is the trap: ``pmmd`` seeds it with ``seed + 1``,
  and the seed picks the median-heuristic subsample once the pooled sample
  exceeds 1000 shapes.
"""

import numpy as np
import pytest

from evie.mmd import (
    MMDParams, cell_witness, compute_witness, pmmd, shapemmd, r_tested_at,
    witness_cell,
)
from evie.planar_curves import chiral_reference

NAN = np.nan


def _grid(cells):
    """rslt for a 3 (r) x 2 (n_re) grid; ``cells`` = the tested (i_r, i_nre)."""
    rslt = np.full((3, 2, 2), NAN)
    for i_r, i_nre in cells:
        rslt[i_r, i_nre, :] = 1.0
    return rslt


R_VALS, NRE_VALS = [10, 25, 75], [500, 1000]
FULL = [(i, j) for i in range(3) for j in range(2)]


class TestWitnessCell:
    def test_full_grid_is_the_last_cell(self):
        assert witness_cell(R_VALS, NRE_VALS, _grid(FULL)) == (75, 1000)

    def test_infeasible_last_r_steps_back_to_the_previous_r(self):
        cells = [c for c in FULL if c != (2, 1)]
        assert witness_cell(R_VALS, NRE_VALS, _grid(cells)) == (25, 1000)

    def test_a_column_with_nothing_tested_is_skipped(self):
        # the whole last column skipped (shapemmd's INSUFFICIENT SAMPLE SIZE)
        cells = [(0, 0), (1, 0)]
        assert witness_cell(R_VALS, NRE_VALS, _grid(cells)) == (25, 500)

    def test_nothing_tested_is_none(self):
        assert witness_cell(R_VALS, NRE_VALS, _grid([])) is None

    def test_loop_order_not_value_order(self):
        # shapemmd's witness follows its loop, so an unsorted grid's last
        # cell is the last LISTED one, not the largest
        assert witness_cell([75, 10], [1000, 500], np.ones((2, 2, 1))) == (10, 500)

    def test_single_channel_and_2d_rslt(self):
        assert witness_cell([2, 3], [40], np.array([[1.0], [NAN]])) == (2, 40)

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="rslt has shape"):
            witness_cell([2, 3], [40, 60], np.ones((2, 1, 1)))


class TestRTestedAt:
    def test_lists_the_tested_r_at_one_n_re(self):
        cells = [c for c in FULL if c != (2, 1)]
        assert r_tested_at(R_VALS, NRE_VALS, _grid(cells), 1000) == [10, 25]
        assert r_tested_at(R_VALS, NRE_VALS, _grid(cells), 500) == [10, 25, 75]

    def test_unknown_n_re_is_empty(self):
        assert r_tested_at(R_VALS, NRE_VALS, _grid(FULL), 30) == []


def test_cell_witness_reproduces_pmmd_past_the_subsample_threshold():
    """Both channels match pmmd bit for bit, pooled N > 1000.

    The second assertion is the reason ``cell_witness`` exists: the reload
    paths used to call ``compute_witness`` with pmmd's ``seed`` for the SPD
    channel too, which draws a different median-heuristic subsample there.
    """
    rng = np.random.default_rng(7)
    N1, N2, r = 560, 540, 5
    T1, T2 = rng.standard_normal((8, N1)), rng.standard_normal((8, N2)) + 0.1
    S1, S2 = rng.standard_normal((3, N1)), rng.standard_normal((3, N2))
    live = pmmd(T1[:r], S1, T2[:r], S2, shuff=5, test="both", verbose=False)
    w1, w2 = cell_witness(T1, S1, T2, S2, r, test="both")
    assert np.array_equal(w1, live["wit1"])
    assert np.array_equal(w2, live["wit2"])

    spd_with_gr_seed, _, _ = compute_witness(S1.T, S2.T, seed=42)
    assert not np.array_equal(spd_with_gr_seed, live["wit1"][:, 1])


def _closed_ensemble(n, seed, wobble=0.25, m=90):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        t = np.linspace(0.0, 2.0 * np.pi, m)
        rad = (1.0 + wobble * np.cos(2.0 * t + rng.uniform(0.0, 2.0 * np.pi))
               + 0.05 * rng.standard_normal())
        pts = np.column_stack([rad * np.cos(t), rad * np.sin(t)])
        out.append(pts - pts.mean(axis=0))
    return out


def test_shapemmd_witness_is_cell_witness_at_witness_cell():
    """Ties the helper to the loop it describes, with infeasible last cells.

    d = 2, so r_cap = 2 (n_re - 2): 16 at n_re = 10, 20 at n_re = 12.  r = 25
    exceeds both and is skipped in each column, so the witness shapemmd
    returns belongs to (r 4, n_re 12), and the SST it returns is n_re 12's.
    """
    X1 = _closed_ensemble(10, seed=0)
    X2 = _closed_ensemble(10, seed=100, wobble=0.35)
    params = MMDParams(sig=-1, shuff=10, alpha=0.05, n_jobs=1, test="both")
    r_vals, nre_vals = [2, 4, 25], [10, 12]
    _, rslt, _, SST1, SST2, _, _, wit1, wit2 = shapemmd(
        r_vals, nre_vals, X1, X2, params, ref_shape=chiral_reference)

    cell = witness_cell(r_vals, nre_vals, rslt)
    assert cell == (4, 12)
    assert SST1.n_re == cell[1]
    assert r_tested_at(r_vals, nre_vals, rslt, SST1.n_re) == [2, 4]
    w1, w2 = cell_witness(SST1.gr_coords, SST1.spd_coords,
                          SST2.gr_coords, SST2.spd_coords, cell[0],
                          test="both", sig=params.sig, stnd=params.stnd)
    assert np.array_equal(w1, wit1)
    assert np.array_equal(w2, wit2)
