"""ResultStore's witness: which cell it shows, and when it has none.

Built from synthetic SSTs so each rule is checked without running a pipeline:
the run's own witness seeds the cache (no recompute at the default cell), the
SPD witness is shared by every r, an untested r is refused, a witness from an
n_re whose coordinates were not kept is never shown, and sinking new inputs
drops the cache.
"""

import numpy as np
import pytest

from evie.engine.store import ResultStore, seg_scale
from evie.mmd import cell_witness
from evie.planar_curves import SSTResult

N1, N2, N_RE, R_MAX = 6, 5, 12, 6


def _sst(n, n_re, rng, labels=None, T=None, S=None):
    return SSTResult(
        Xre=rng.standard_normal((n_re, 2, n)), b=np.zeros((n, 2)),
        Xstnd=rng.standard_normal((n_re, 2, n)),
        P=np.repeat(np.eye(2)[:, :, None], n, axis=2), evals=np.ones((n, 2)),
        labels=labels,
        gr_coords=rng.standard_normal((R_MAX, n)) if T is None else T,
        spd_coords=rng.standard_normal((3, n)) if S is None else S)


def _store(rslt, wit=None, n_re=N_RE, test="both", sig=-1.0):
    """A store as the mmd runner leaves it, grid r_vals=[2, 4], nre_vals=[12]."""
    rng = np.random.default_rng(3)
    s1, s2 = _sst(N1, n_re, rng), _sst(N2, n_re, rng)
    labels = np.array(["a", "b", "a", "b", "a", "a", "b", "a", "b", "b", "a"])
    comb = _sst(N1 + N2, n_re, rng, labels=labels)
    st = ResultStore()
    st.sink("mmd", {"SST1": s1, "SST2": s2, "rslt": rslt,
                    "r_vals": [2, 4], "nre_vals": [N_RE], "test": test,
                    "sig": sig, "stnd": False, "lbl": ["a", "b"],
                    "seg_scale": 2.0,
                    "wit1": None if wit is None else wit[0],
                    "wit2": None if wit is None else wit[1]})
    st.sink("mmd_samples", {"SST": comb, "r": R_MAX})
    return st, s1, s2, labels


FULL = np.ones((2, 1, 2))


def _sentinel():
    """Values no kernel would produce: shows a cell was served from the run."""
    return np.full((N1, 2), 0.125), np.full((N2, 2), -0.25)


def test_the_runs_own_witness_is_served_at_its_cell():
    st, *_ = _store(FULL, wit=_sentinel())
    w = st.witness()
    assert w["wit_cell"] == {"r": 4, "n_re": N_RE, "scale": 2.0}
    assert w["wit_names"] == ["gr", "spd"]
    cols = np.asarray(w["wit_cols"])
    assert set(np.round(cols.ravel(), 6)) == {0.125, -0.25}


def test_another_r_recomputes_gr_and_reuses_the_runs_spd():
    st, s1, s2, labels = _store(FULL, wit=_sentinel())
    cols = np.asarray(st.witness(r=2)["wit_cols"])
    gr1, _ = cell_witness(s1.gr_coords, s1.spd_coords, s2.gr_coords, s2.spd_coords, 2, test="gr")
    assert np.allclose(cols[labels == "a", 0], gr1[:, 0], atol=1e-6)
    assert np.allclose(cols[labels == "a", 1], 0.125)   # spd: from the run


def test_untested_r_is_refused():
    rslt = FULL.copy()
    rslt[1] = np.nan                                       # r = 4 skipped
    st, *_ = _store(rslt)
    assert st.witness()["wit_cell"]["r"] == 2
    with pytest.raises(ValueError, match="r = 4 was not tested"):
        st.witness(r=4)


def test_witness_from_another_n_re_is_never_shown():
    """The kept coordinates are n_re 12's, but nothing was tested there.

    shapemmd's witness then comes from an earlier column; painting it over
    n_re 12's shapes would name a cell whose coordinates the run no longer
    has, and a reloaded session could not reproduce it.
    """
    rslt = np.full((2, 2, 2), np.nan)
    rslt[:, 0, :] = 1.0                    # only n_re 30 (first column) tested
    st = ResultStore()
    rng = np.random.default_rng(0)
    st.sink("mmd", {"SST1": _sst(N1, N_RE, rng), "SST2": _sst(N2, N_RE, rng),
                    "rslt": rslt, "r_vals": [2, 4], "nre_vals": [30, N_RE],
                    "test": "both", "wit1": np.ones((N1, 2)),
                    "wit2": np.ones((N2, 2)), "lbl": ["a", "b"]})
    labels = np.array(["a"] * N1 + ["b"] * N2)
    st.sink("mmd_samples", {"SST": _sst(N1 + N2, N_RE, rng, labels=labels)})
    assert st.witness() is None
    table = st.sample_table()
    assert table["wit"] is None and table["wit_cell"] is None
    assert table["wit_grid"]["r"] == []


def test_sinking_new_inputs_drops_the_cache():
    st, *_ = _store(FULL, wit=_sentinel())
    st.witness(r=2)
    assert "_wit_cache" in st._d
    st.sink("mmd", {"sig": 0.5})
    assert "_wit_cache" not in st._d


@pytest.mark.parametrize("seg_kw, per_label, want", [
    ({"scale": 2}, None, 2.0),
    ({}, None, None),
    ({"scale": 2}, {"a": {"scale": 2}, "b": {"scale": 2}}, 2.0),
    ({"scale": 2}, {"a": {"scale": 2}, "b": {"scale": 3}},
     {"a": 2.0, "b": 3.0}),
    ({"scale": 5}, {"a": {}, "b": {"scale": 3}}, {"a": 5.0, "b": 3.0}),
])
def test_seg_scale(seg_kw, per_label, want):
    assert seg_scale(seg_kw, per_label) == want
