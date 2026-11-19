"""Tests for the post-summary plot menu helpers and the MMD plot-option
builder.

The menu helpers live in ``evie.workflows.__init__`` and are reused by the
live ``mmd_g2_image`` workflow.  ``_build_mmd_plot_options`` filters the
option list to whatever data the run actually produced.
"""

from io import StringIO
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from rich.console import Console

from evie.theme import EVIE_THEME
from evie.workflows import offer_plot_menu, render_plots_with_spinner


def _capture_console():
    buf = StringIO()
    console = Console(
        file=buf, theme=EVIE_THEME, width=120, color_system=None,
    )
    return console, buf


# ---------------------------------------------------------------------------
# offer_plot_menu
# ---------------------------------------------------------------------------

class TestOfferPlotMenu:
    def test_empty_options_returns_none(self):
        console, _ = _capture_console()
        assert offer_plot_menu(console, []) is None

    def test_all_returns_every_index(self):
        console, _ = _capture_console()
        opts = [("a", lambda: None), ("b", lambda: None), ("c", lambda: None)]
        with patch("rich.prompt.Prompt.ask", return_value="all"):
            assert offer_plot_menu(console, opts) == [0, 1, 2]

    def test_empty_input_uses_default_all(self):
        console, _ = _capture_console()
        opts = [("a", lambda: None), ("b", lambda: None)]
        with patch("rich.prompt.Prompt.ask", return_value=""):
            assert offer_plot_menu(console, opts) == [0, 1]

    def test_q_returns_none(self):
        console, _ = _capture_console()
        opts = [("a", lambda: None), ("b", lambda: None)]
        with patch("rich.prompt.Prompt.ask", return_value="q"):
            assert offer_plot_menu(console, opts) is None

    def test_comma_separated_indices(self):
        console, _ = _capture_console()
        opts = [(f"opt{i}", lambda: None) for i in range(5)]
        with patch("rich.prompt.Prompt.ask", return_value="1,3,5"):
            assert offer_plot_menu(console, opts) == [0, 2, 4]

    def test_out_of_range_indices_dropped(self):
        console, buf = _capture_console()
        opts = [("a", lambda: None), ("b", lambda: None)]
        # 5 is out of range; 1 is valid -> [0]
        with patch("rich.prompt.Prompt.ask", return_value="1,5"):
            assert offer_plot_menu(console, opts) == [0]

    def test_fully_invalid_returns_none_and_warns(self):
        console, buf = _capture_console()
        opts = [("a", lambda: None)]
        with patch("rich.prompt.Prompt.ask", return_value="99,100"):
            assert offer_plot_menu(console, opts) is None
        assert "skipping" in buf.getvalue().lower()


# ---------------------------------------------------------------------------
# render_plots_with_spinner
# ---------------------------------------------------------------------------

class TestRenderPlotsWithSpinner:
    def test_none_indices_short_circuit(self):
        console, _ = _capture_console()
        called = []
        opts = [("a", lambda: called.append("a"))]
        assert render_plots_with_spinner(console, opts, None) is False
        assert called == []

    def test_empty_indices_short_circuit(self):
        console, _ = _capture_console()
        called = []
        opts = [("a", lambda: called.append("a"))]
        assert render_plots_with_spinner(console, opts, []) is False
        assert called == []

    def test_renders_in_index_order(self):
        console, _ = _capture_console()
        called = []
        opts = [
            ("a", lambda: called.append("a")),
            ("b", lambda: called.append("b")),
            ("c", lambda: called.append("c")),
        ]
        with patch("matplotlib.pyplot.show"):
            ok = render_plots_with_spinner(console, opts, [0, 2])
        assert ok is True
        assert called == ["a", "c"]

    def test_continues_past_failure(self):
        console, buf = _capture_console()
        called = []

        def boom():
            raise RuntimeError("boom")

        opts = [
            ("good", lambda: called.append("good")),
            ("bad", boom),
            ("after", lambda: called.append("after")),
        ]
        with patch("matplotlib.pyplot.show"):
            ok = render_plots_with_spinner(console, opts, [0, 1, 2])
        # Two of three rendered; one failed.  Helper still reports success.
        assert ok is True
        assert called == ["good", "after"]
        assert "'bad' failed" in buf.getvalue()

    def test_interactive_option_skips_progress_wrap(self):
        """3-tuple (title, fn, True) closures must NOT be wrapped in Progress.

        The loaded-mode segimg closure issues ``Prompt.ask`` for an
        enumerated image-selection table.  Inside a Rich ``Progress``
        live display the spinner column overdraws the prompt line and
        the call hangs while waiting on stdin.  This test patches
        ``rich.progress.Progress`` to verify it is not instantiated when
        the menu loop dispatches an interactive option.
        """
        console, _ = _capture_console()
        called = {"closure": 0}

        def _closure():
            called["closure"] += 1

        opts = [("interactive plot", _closure, True)]
        with patch("rich.progress.Progress") as MockProgress, \
             patch("matplotlib.pyplot.show"):
            render_plots_with_spinner(console, opts, [0])

        assert called["closure"] == 1
        MockProgress.assert_not_called()

    def test_non_interactive_option_uses_progress_wrap(self):
        """2-tuple closures still get a spinner (regression guard)."""
        console, _ = _capture_console()
        called = {"closure": 0}

        def _closure():
            called["closure"] += 1

        opts = [("plain plot", _closure)]
        with patch("rich.progress.Progress") as MockProgress, \
             patch("matplotlib.pyplot.show"):
            # MockProgress must behave as a context manager.
            MockProgress.return_value.__enter__.return_value = MagicMock()
            render_plots_with_spinner(console, opts, [0])

        assert called["closure"] == 1
        assert MockProgress.call_count >= 1


# ---------------------------------------------------------------------------
# _build_mmd_plot_options
# ---------------------------------------------------------------------------

class _FakeSST:
    """Stand-in for SSTResult — only fields the plot closures touch."""
    def __init__(self, n=10):
        self.dGr = np.random.rand(n)
        self.dSPD = np.random.rand(n)
        self.dProd = np.random.rand(n)


def _common_kw(**overrides):
    """Minimal kwargs for ``_build_mmd_plot_options``."""
    base = dict(
        img_info=None, img_params=None,
        SST1=None, SST2=None, X0=None, U_r=None,
        wit1=None, wit2=None,
        X1=[], X2=[], lbl=("A", "B"),
        r_vals=[10, 20], nre_vals=[250, 500],
        MMD=np.zeros((2, 2, 1)), rslt=np.zeros((2, 2, 1)),
        params=type("P", (), {"test": "gr"})(),
        seg_kw={"scale": 5.0},
    )
    base.update(overrides)
    return base


class TestBuildMmdPlotOptions:
    def test_empty_run_returns_decision_only(self):
        """No img_info, no SST, but grid >= 2x2 -> decision landscape only."""
        from evie.workflows.mmd_g2_image import _build_mmd_plot_options
        opts = _build_mmd_plot_options(**_common_kw())
        titles = [opt[0] for opt in opts]
        assert any("Decision landscape" in t for t in titles)
        assert not any("SST plots" in t for t in titles)
        assert not any("Witness" in t for t in titles)

    def test_full_run_includes_witness_when_present(self):
        from evie.workflows.mmd_g2_image import _build_mmd_plot_options
        SST1, SST2 = _FakeSST(), _FakeSST()
        n = 50
        X0 = np.random.randn(n, 2)
        U_r = np.random.randn(n, 30)
        wit1 = np.random.randn(10)
        wit2 = np.random.randn(10)
        opts = _build_mmd_plot_options(**_common_kw(
            SST1=SST1, SST2=SST2, X0=X0, U_r=U_r,
            wit1=wit1, wit2=wit2,
            X1=list(range(8)), X2=list(range(12)),
        ))
        titles = [opt[0] for opt in opts]
        assert any("Distance scatter" in t for t in titles)
        assert any("Product distance histogram" in t for t in titles)
        assert any("SST plots — A" in t and "8 shapes" in t for t in titles)
        assert any("SST plots — B" in t and "12 shapes" in t for t in titles)
        assert any("Witness function shapes" in t for t in titles)
        assert any("Witness function histogram" in t for t in titles)
        assert any("Decision landscape" in t for t in titles)

    def test_no_overlay_without_X0_or_Ur(self):
        """SST present but X0/U_r missing -> scatter+hist only, no overlays."""
        from evie.workflows.mmd_g2_image import _build_mmd_plot_options
        SST1, SST2 = _FakeSST(), _FakeSST()
        opts = _build_mmd_plot_options(**_common_kw(SST1=SST1, SST2=SST2))
        titles = [opt[0] for opt in opts]
        assert any("Distance scatter" in t for t in titles)
        assert not any("SST plots" in t for t in titles)
        assert not any("Witness" in t for t in titles)

    def test_no_decision_for_small_grid(self):
        """Grid < 2x2 -> no decision landscape option."""
        from evie.workflows.mmd_g2_image import _build_mmd_plot_options
        opts = _build_mmd_plot_options(**_common_kw(
            r_vals=[10], nre_vals=[250],
        ))
        titles = [opt[0] for opt in opts]
        assert not any("Decision landscape" in t for t in titles)


# ---------------------------------------------------------------------------
# _build_loaded_mmd_plot_options
# ---------------------------------------------------------------------------

class TestBuildLoadedMmdPlotOptions:
    def _common(self, **overrides):
        base = dict(
            data={}, lbl0="A", lbl1="B", scale=5.0, test="gr",
            r_vals=None, nre_vals=None, MMD=None, rslt=None,
            sst1_dProd=None, sst2_dProd=None,
        )
        base.update(overrides)
        return base

    def test_empty_data_returns_empty(self):
        from evie.load_display import _build_loaded_mmd_plot_options
        opts = _build_loaded_mmd_plot_options(**self._common())
        assert opts == []

    def test_scatter_requires_dgr_dspd_dprod(self):
        from evie.load_display import _build_loaded_mmd_plot_options
        n = 5
        data = {
            "sst1_dGr": np.random.rand(n), "sst1_dSPD": np.random.rand(n),
            "sst2_dGr": np.random.rand(n), "sst2_dSPD": np.random.rand(n),
        }
        sst1_dProd = np.random.rand(n); sst2_dProd = np.random.rand(n)
        opts = _build_loaded_mmd_plot_options(**self._common(
            data=data, sst1_dProd=sst1_dProd, sst2_dProd=sst2_dProd,
        ))
        titles = [opt[0] for opt in opts]
        assert any("Distance scatter" in t for t in titles)
        assert any("Product distance histogram" in t for t in titles)

    def test_overlay_uses_n_from_xapprx(self):
        from evie.load_display import _build_loaded_mmd_plot_options
        n_re, _, n = 30, 2, 7
        data = {
            "sst1_Xapprx": np.random.randn(n_re, 2, n),
            "sst1_P": np.random.randn(2, 2, n),
            "sst1_b": np.random.randn(n, 2),
            "sst1_dProd": np.random.rand(n),
        }
        opts = _build_loaded_mmd_plot_options(**self._common(
            data=data, sst1_dProd=np.random.rand(n),
            sst2_dProd=np.random.rand(n),
        ))
        titles = [opt[0] for opt in opts]
        assert any(f"SST plots — A ({n} shapes)" in t for t in titles)

    def test_decision_gated_on_grid_size(self):
        from evie.load_display import _build_loaded_mmd_plot_options
        opts = _build_loaded_mmd_plot_options(**self._common(
            r_vals=np.array([10, 50]), nre_vals=np.array([250, 500]),
            MMD=np.zeros((2, 2)), rslt=np.zeros((2, 2)),
        ))
        titles = [opt[0] for opt in opts]
        assert any("Decision landscape" in t for t in titles)

    def test_decision_landscape_actually_renders(self):
        """Listing an option is not drawing it: this one once raised NameError
        when chosen, while the test above (titles only) stayed green."""
        import matplotlib.pyplot as plt
        from evie.load_display import _build_loaded_mmd_plot_options
        opts = _build_loaded_mmd_plot_options(**self._common(
            r_vals=np.array([10, 50]), nre_vals=np.array([250, 500]),
            MMD=np.zeros((2, 2)), rslt=np.zeros((2, 2)),
        ))
        (render,) = [opt[1] for opt in opts if "Decision landscape" in opt[0]]
        before = len(plt.get_fignums())
        render()
        assert len(plt.get_fignums()) > before
        plt.close("all")


# ---------------------------------------------------------------------------
# _build_loaded_g2_plot_options
# ---------------------------------------------------------------------------

class TestBuildLoadedG2PlotOptions:
    def test_empty_data_returns_empty(self):
        from evie.load_display import _build_loaded_g2_plot_options
        assert _build_loaded_g2_plot_options({}) == []

    def test_full_data_includes_all_options(self):
        from evie.load_display import _build_loaded_g2_plot_options
        n_re, _, n = 30, 2, 8
        data = {
            "evals": np.random.rand(n, 2),
            "dGr": np.random.rand(n), "dSPD": np.random.rand(n),
            "dProd": np.random.rand(n),
            "Xapprx": np.random.randn(n_re, 2, n),
            "P": np.random.randn(2, 2, n),
            "b": np.random.randn(n, 2),
            "err_dim": np.random.rand(20, n),
        }
        opts = _build_loaded_g2_plot_options(data)
        titles = [opt[0] for opt in opts]
        assert any("Shape eigenvalues" in t for t in titles)
        assert any("Product distance histogram" in t for t in titles)
        assert any("Distance scatter" in t for t in titles)
        assert any(f"SST plots — all shapes ({n} shapes)" in t
                   for t in titles)
        assert any("Per-cluster" in t for t in titles)
        assert any("Reconstruction error convergence" in t for t in titles)

    def test_no_overlay_without_xapprx(self):
        from evie.load_display import _build_loaded_g2_plot_options
        data = {"dProd": np.random.rand(5), "evals": np.random.rand(5, 2)}
        opts = _build_loaded_g2_plot_options(data)
        titles = [opt[0] for opt in opts]
        assert not any("SST plots" in t for t in titles)
        assert not any("Per-cluster" in t for t in titles)


# ---------------------------------------------------------------------------
# _build_g2_plot_options (live workflow)
# ---------------------------------------------------------------------------

class _FakeRMSE:
    def __init__(self, n=10, R=20):
        self.err_dim = np.random.rand(R, n)


class _FakeFullSST:
    def __init__(self, n=10):
        self.evals = np.random.rand(n, 2)
    def subset(self, mask):
        return self


def _g2_kw(**overrides):
    n = 10
    base = dict(
        img_info=None, img_params=None,
        SST=_FakeFullSST(n), N=n,
        dGr=np.random.rand(n), dSPD=np.random.rand(n),
        dProd=np.random.rand(n),
        dGr_max=1.0, dSPD_max=1.0,
        rmse_result=_FakeRMSE(n=n),
    )
    base.update(overrides)
    return base


class TestBuildG2PlotOptions:
    def test_per_cluster_always_listed_when_dgr_dspd_present(self):
        """Clustering is deferred — option always listed when distances exist."""
        from evie.workflows.g2_image import _build_g2_plot_options
        opts = _build_g2_plot_options(**_g2_kw())
        titles = [opt[0] for opt in opts]
        assert any("SST plots" in t for t in titles)
        assert any("Per-cluster" in t for t in titles)

    def test_per_cluster_title_does_not_depend_on_cluster_count(self):
        """Title is fixed regardless of where the deferred linkage lands."""
        from evie.workflows.g2_image import _build_g2_plot_options
        opts = _build_g2_plot_options(**_g2_kw())
        titles = [opt[0] for opt in opts]
        assert any(
            "Per-cluster shape overlays (re-clusters on demand)" in t
            for t in titles
        )

    def test_includes_segimg_when_img_info_present(self):
        """Live segimg is interactive (asks which images) — mirrors load."""
        from evie.workflows.g2_image import _build_g2_plot_options
        from evie.workflows import _option_is_interactive
        opts = _build_g2_plot_options(**_g2_kw(
            img_info=[object()],
            img_params=type("P", (), {"sub_reg": None})(),
        ))
        titles = [opt[0] for opt in opts]
        assert any("Segmented image overlays" in t for t in titles)
        # Interactive-flag parity with the load path: the live closure
        # prompts for indices and must not be wrapped in the outer
        # Progress.  Catch regressions where someone forgets to mark it.
        seg_opt = next(opt for opt in opts
                       if "Segmented image overlays" in opt[0])
        assert _option_is_interactive(seg_opt)


# ---------------------------------------------------------------------------
# Live ↔ loaded menu parity
#
# After the post-v2.0.1 plot-menu parity work, every option offered by the
# live menu must also appear in the loaded menu when the saved arrays
# support it.  These tests build both menus from a fully-populated run /
# fully-populated saved data and compare the canonical category tags
# (substring keys, since the trailing parenthetical legitimately differs:
# the live segimg shows the in-memory ``img_info`` whereas the loaded
# closure re-segments the source directory on demand).
# ---------------------------------------------------------------------------

# Canonical category tags shared by live and loaded menus.  Order matches
# the construction order in both builders so a failure is easy to localize.
_MMD_CATEGORIES = (
    "Segmented image overlays",
    "Distance scatter (Gr vs SPD)",
    "Product distance histogram",
    "SST plots — A",
    "SST plots — B",
    "Witness function shapes",
    "Witness function histogram",
    "Decision landscape",
)

_G2_CATEGORIES = (
    "Segmented image overlays",
    "Shape eigenvalues",
    "Product distance histogram",
    "Distance scatter (Gr vs SPD)",
    "SST plots — all shapes",
    "Per-cluster shape overlays",
    "Reconstruction error convergence",
)


def _categories_present(titles, categories):
    """Return the subset of *categories* present as substrings in *titles*."""
    return tuple(c for c in categories if any(c in t for t in titles))


class TestMenuParity:
    """Live ↔ loaded plot-menu parity for fully-populated runs."""

    def test_mmd_full_run_parity(self):
        """Every live MMD option must appear in the loaded MMD menu."""
        from evie.workflows.mmd_g2_image import _build_mmd_plot_options
        from evie.load_display import _build_loaded_mmd_plot_options
        console, _ = _capture_console()

        n_re, _, n = 30, 2, 8
        SST1, SST2 = _FakeSST(n=n), _FakeSST(n=n)
        X0 = np.random.randn(n_re, 2)
        U_r = np.random.randn(n_re * 2, 30)
        wit1 = np.random.randn(n, 1)
        wit2 = np.random.randn(n, 1)
        img_info = [object()]
        img_params = type("P", (), {"sub_reg": None})()

        # Live menu — fully populated
        live_opts = _build_mmd_plot_options(
            img_info=img_info, img_params=img_params,
            SST1=SST1, SST2=SST2, X0=X0, U_r=U_r,
            wit1=wit1, wit2=wit2,
            X1=list(range(n)), X2=list(range(n)),
            lbl=("A", "B"),
            r_vals=[10, 20], nre_vals=[250, 500],
            MMD=np.zeros((2, 2, 1)), rslt=np.zeros((2, 2, 1)),
            params=type("P", (), {"test": "gr"})(),
            seg_kw={"scale": 5.0},
        )

        # Loaded menu — fully populated saved data.  Witness arrays are
        # NOT in the save dict (recomputed on load); the closures need
        # ``sst{1,2}_gr_coords``/``sst{1,2}_spd_coords`` plus ``sig``/``stnd``
        # to reconstruct them, per the SST-as-compression contract.
        r_max = 20
        data = {
            "img_dir": np.array("/tmp/some_dir"),
            "sst1_dGr": np.random.rand(n), "sst1_dSPD": np.random.rand(n),
            "sst2_dGr": np.random.rand(n), "sst2_dSPD": np.random.rand(n),
            "sst1_Xapprx": np.random.randn(n_re, 2, n),
            "sst2_Xapprx": np.random.randn(n_re, 2, n),
            "sst1_P": np.random.randn(2, 2, n),
            "sst2_P": np.random.randn(2, 2, n),
            "sst1_b": np.random.randn(n, 2),
            "sst2_b": np.random.randn(n, 2),
            "sst1_dProd": np.random.rand(n),
            "sst2_dProd": np.random.rand(n),
            "sst1_gr_coords": np.random.randn(r_max, n),
            "sst2_gr_coords": np.random.randn(r_max, n),
            "sst1_spd_coords": np.random.randn(3, n),
            "sst2_spd_coords": np.random.randn(3, n),
            "sig": np.array(-1.0),
            "stnd": np.array(False),
        }
        loaded_opts = _build_loaded_mmd_plot_options(
            data, lbl0="A", lbl1="B", scale=5.0, test="gr",
            r_vals=np.array([10, 20]), nre_vals=np.array([250, 500]),
            MMD=np.zeros((2, 2)), rslt=np.zeros((2, 2)),
            sst1_dProd=np.random.rand(n), sst2_dProd=np.random.rand(n),
            console=console,
        )

        live_titles = [opt[0] for opt in live_opts]
        loaded_titles = [opt[0] for opt in loaded_opts]
        live_cats = _categories_present(live_titles, _MMD_CATEGORIES)
        loaded_cats = _categories_present(loaded_titles, _MMD_CATEGORIES)
        assert live_cats == _MMD_CATEGORIES, (
            f"Live menu missing categories: "
            f"{set(_MMD_CATEGORIES) - set(live_cats)}"
        )
        assert loaded_cats == _MMD_CATEGORIES, (
            f"Loaded menu missing categories: "
            f"{set(_MMD_CATEGORIES) - set(loaded_cats)}"
        )

    def test_g2_full_run_parity(self):
        """Every live G2 option must appear in the loaded G2 menu."""
        from evie.workflows.g2_image import _build_g2_plot_options
        from evie.load_display import _build_loaded_g2_plot_options
        console, _ = _capture_console()

        n_re, _, n = 30, 2, 8
        # Live menu — fully populated, including img_info so segimg appears
        live_opts = _build_g2_plot_options(**_g2_kw(
            img_info=[object()],
            img_params=type("P", (), {"sub_reg": None})(),
        ))

        # Loaded menu — fully populated, plus img_dir so segimg appears
        data = {
            "img_dir": np.array("/tmp/some_dir"),
            "evals": np.random.rand(n, 2),
            "dGr": np.random.rand(n), "dSPD": np.random.rand(n),
            "dProd": np.random.rand(n),
            "Xapprx": np.random.randn(n_re, 2, n),
            "P": np.random.randn(2, 2, n),
            "b": np.random.randn(n, 2),
            "err_dim": np.random.rand(20, n),
        }
        loaded_opts = _build_loaded_g2_plot_options(data, console=console)

        live_titles = [opt[0] for opt in live_opts]
        loaded_titles = [opt[0] for opt in loaded_opts]
        live_cats = _categories_present(live_titles, _G2_CATEGORIES)
        loaded_cats = _categories_present(loaded_titles, _G2_CATEGORIES)
        assert live_cats == _G2_CATEGORIES, (
            f"Live menu missing categories: "
            f"{set(_G2_CATEGORIES) - set(live_cats)}"
        )
        assert loaded_cats == _G2_CATEGORIES, (
            f"Loaded menu missing categories: "
            f"{set(_G2_CATEGORIES) - set(loaded_cats)}"
        )


# ---------------------------------------------------------------------------
# Witness recompute round-trip
#
# Per the SST-as-compression contract, witness functions are not saved.
# The loaded menu's witness closures call ``evie.mmd.compute_witness`` on
# the saved Grassmannian/SPD coordinates with the saved bandwidth/std
# settings.  The recomputed values must match what the live ``mmd_test_boot``
# computed at the same (r, n_re) cell — otherwise the loaded plots would
# disagree with the live ones.
# ---------------------------------------------------------------------------

class TestWitnessRecompute:
    def test_compute_witness_matches_mmd_test_boot(self):
        """compute_witness must produce the same wit_x/wit_y as mmd_test_boot."""
        from evie.mmd import compute_witness, mmd_test_boot, MMDParams

        rng = np.random.default_rng(0)
        X = rng.normal(0, 1, (40, 5))
        Y = rng.normal(0.3, 1, (50, 5))

        ref = mmd_test_boot(X, Y, params=MMDParams(sig=-1, stnd=False, shuff=10))
        wx, wy, scale = compute_witness(X, Y, sig=-1, stnd=False)

        np.testing.assert_allclose(wx, ref.wit_x, rtol=0, atol=0)
        np.testing.assert_allclose(wy, ref.wit_y, rtol=0, atol=0)
        assert scale == ref.sigma

    def test_compute_witness_respects_stnd(self):
        """Standardization toggle changes both bandwidth and witness."""
        from evie.mmd import compute_witness

        rng = np.random.default_rng(1)
        X = rng.normal(0, 1, (30, 3))
        Y = rng.normal(0.5, 2, (30, 3))

        wx_off, _, sig_off = compute_witness(X, Y, sig=-1, stnd=False)
        wx_on, _, sig_on = compute_witness(X, Y, sig=-1, stnd=True)

        # Standardization rescales the inputs; bandwidth differs and the
        # witness values differ accordingly.
        assert not np.allclose(wx_off, wx_on)
        assert sig_off != sig_on

    def test_compute_witness_explicit_bandwidth(self):
        """Explicit sig overrides the median heuristic."""
        from evie.mmd import compute_witness

        rng = np.random.default_rng(2)
        X = rng.normal(0, 1, (20, 4))
        Y = rng.normal(0, 1, (20, 4))

        wx, wy, scale = compute_witness(X, Y, sig=2.5, stnd=False)
        assert scale == 2.5
        assert wx.shape == (20,)
        assert wy.shape == (20,)
