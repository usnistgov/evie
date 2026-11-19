"""The terminal's witness figures name the test cell, live and reloaded.

The dashboard labels its witness with the (r, n_re) test cell it came from;
the terminal's matplotlib figures say the same, so the two languages agree.  A
reloaded session recomputes the witness at an r tested at the saved n_re, and
offers only those r values.
"""

import json
import os
from unittest.mock import patch

import numpy as np
import pytest

os.environ.setdefault("MPLBACKEND", "Agg")

from evie.mmd import cell_witness  # noqa: E402
from evie.plots.plot_witness import (  # noqa: E402
    plot_witness_hist, plot_witness_shapes, witness_cell_text,
)


class TestWitnessCellText:
    def test_gr_names_r_n_re_and_scale(self):
        cell = {"r": 75, "n_re": 1000, "scale": 2.0}
        assert witness_cell_text("Grassmannian", cell) == \
            "r 75 · n_re 1000 · scale 2"

    def test_spd_leaves_r_out(self):
        # the SPD witness uses every SPD coordinate: it does not depend on r
        assert witness_cell_text("SPD", (75, 1000)) == "n_re 1000"

    def test_per_label_scales(self):
        cell = {"r": 3, "n_re": 40, "scale": {"new": 2.0, "old": 3.0}}
        assert witness_cell_text("Grassmannian", cell) == \
            "r 3 · n_re 40 · scale new 2, old 3"

    def test_no_cell(self):
        assert witness_cell_text("SPD", None) is None


def test_figure_titles_name_the_cell():
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(0)
    w1, w2 = rng.standard_normal((6, 2)), rng.standard_normal((5, 2))
    figs = plot_witness_hist(w1, w2, test="both", cell=(4, 12, 2.0))
    titles = [f.axes[0].get_title() for f in figs]
    assert titles == [
        "Grassmannian Witness Distribution — r 4 · n_re 12 · scale 2",
        "SPD Witness Distribution — n_re 12 · scale 2"]
    plain = plot_witness_hist(w1, w2, test="gr")
    assert plain[0].axes[0].get_title() == "Grassmannian Witness Distribution"
    plt.close("all")


def test_shapes_title_falls_back_without_a_cell():
    import matplotlib.pyplot as plt
    from evie.planar_curves import SSTResult
    rng = np.random.default_rng(1)

    def sst(n):
        X = rng.standard_normal((8, 2, n))
        return SSTResult(Xre=X, b=np.zeros((n, 2)), Xstnd=X,
                         P=np.repeat(np.eye(2)[:, :, None], n, axis=2),
                         evals=np.ones((n, 2)), Xapprx=X)

    from matplotlib.text import Text

    def texts(fig):
        # Figure.get_suptitle() needs matplotlib >= 3.8, above our floor
        return {t.get_text() for t in fig.findobj(Text)}

    w1, w2 = rng.standard_normal((4, 1)), rng.standard_normal((3, 1))
    a = plot_witness_shapes(sst(4), sst(3), w1, w2, test="gr")
    b = plot_witness_shapes(sst(4), sst(3), w1, w2, test="gr",
                            cell={"r": 2, "n_re": 8})
    assert "Grassmannian witness — last feasible grid point" in texts(a[0])
    assert "Grassmannian witness — r 2 · n_re 8" in texts(b[0])
    plt.close("all")


def test_live_menu_names_shapemmds_cell():
    """The live TUI menu names the cell shapemmd's wit1/wit2 came from."""
    from evie.workflows.mmd_g2_image import _build_mmd_plot_options

    class _SST:
        def __init__(self, n):
            self.dGr = self.dSPD = self.dProd = np.random.rand(n)

    rslt = np.ones((2, 2, 1))
    rslt[1, 1, 0] = np.nan                 # r 20 skipped at n_re 500
    opts = _build_mmd_plot_options(
        img_info=None, img_params=None, SST1=_SST(10), SST2=_SST(10),
        X0=np.random.randn(50, 2), U_r=np.random.randn(50, 30),
        wit1=np.random.randn(10, 1), wit2=np.random.randn(10, 1),
        X1=list(range(10)), X2=list(range(10)), lbl=("A", "B"),
        r_vals=[10, 20], nre_vals=[250, 500], MMD=np.zeros((2, 2, 1)),
        rslt=rslt, params=type("P", (), {"test": "gr"})(),
        seg_kw={"scale": 5.0})
    hist = dict(opts)["Witness function histogram"]
    with patch("evie.plots.plot_witness_hist") as fake:
        hist()
    assert fake.call_args.kwargs["cell"] == {"r": 10, "n_re": 500,
                                             "scale": 5.0}


def _saved_mmd(rng, n1=6, n2=5, n_re=12, r_max=6):
    def arr(*shape):
        return rng.standard_normal(shape)
    return {
        "sst1_gr_coords": arr(r_max, n1), "sst2_gr_coords": arr(r_max, n2) + 0.3,
        "sst1_spd_coords": arr(3, n1), "sst2_spd_coords": arr(3, n2),
        "sst1_Xapprx": arr(n_re, 2, n1), "sst2_Xapprx": arr(n_re, 2, n2),
        "sst1_P": np.repeat(np.eye(2)[:, :, None], n1, axis=2),
        "sst2_P": np.repeat(np.eye(2)[:, :, None], n2, axis=2),
        "sst1_b": arr(n1, 2), "sst2_b": arr(n2, 2),
        "sig": np.array(-1.0), "stnd": np.array(False),
        "seg_kw_json": np.array(json.dumps({"scale": 3})),
    }


def test_reload_offers_only_tested_r_and_names_the_cell():
    from evie.load_display import _build_loaded_mmd_plot_options
    from evie.theme import make_console
    rng = np.random.default_rng(5)
    data = _saved_mmd(rng)
    r_vals, nre_vals = np.array([2, 4, 9]), np.array([12])
    rslt = np.ones((3, 1, 2))
    rslt[2] = np.nan                       # the r = 9 cell was not tested
    console = make_console()
    opts = _build_loaded_mmd_plot_options(
        data, lbl0="a", lbl1="b", scale=3.0, test="both",
        r_vals=r_vals, nre_vals=nre_vals, MMD=np.zeros((3, 1, 2)),
        rslt=rslt, sst1_dProd=None, sst2_dProd=None, console=console)
    hist = {o[0]: o[1] for o in opts}["Witness function histogram"]
    with patch("rich.prompt.Prompt.ask", return_value="4") as ask, \
            patch("evie.plots.plot_witness_hist") as fake:
        hist(console)
    assert ask.call_args.kwargs["choices"] == ["2", "4"]
    assert ask.call_args.kwargs["default"] == "4"
    kw = fake.call_args.kwargs
    assert kw["cell"] == {"r": 4, "n_re": 12, "scale": 3.0}
    w1, w2 = cell_witness(data["sst1_gr_coords"], data["sst1_spd_coords"], data["sst2_gr_coords"],
                          data["sst2_spd_coords"], 4, test="both")
    got1, got2 = fake.call_args.args[:2]
    assert np.array_equal(got1, w1) and np.array_equal(got2, w2)
