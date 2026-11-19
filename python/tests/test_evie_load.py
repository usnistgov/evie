"""Tests for evie.load — result discovery, loading, and display."""

import json
import os
import sys
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# Force non-interactive matplotlib backend before any mpl import
os.environ.setdefault("MPLBACKEND", "Agg")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evie.load import (
    discover_results,
    infer_workflow,
    load_results,
    display_g2,
    display_mmd,
    display_mmd_sweep,
    _get_scalar,
    _reconstruct_seg_kw,
    _parse_index_selection,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_g2_npz(path, **overrides):
    """Create a minimal G2Image .npz file."""
    N, n_re, r = 5, 20, 3
    data = {
        "Xre": np.random.randn(n_re, 2, N),
        "Xstnd": np.random.randn(n_re, 2, N),
        "P": np.random.randn(2, 2, N),
        "b": np.random.randn(N, 2),
        "evals": np.abs(np.random.randn(N, 2)) + 0.1,
        "gr_coords": np.random.randn(r, N),
        "spd_coords": np.random.randn(3, N),
        "dGr": np.abs(np.random.randn(N)),
        "dSPD": np.abs(np.random.randn(N)),
        "dProd": np.abs(np.random.randn(N)),
        "Xapprx": np.random.randn(n_re, 2, N),
        "labels": np.array(["a"] * N),
        "X0": np.random.randn(n_re, 2),
        "P0": np.eye(2),
        "U_r": np.random.randn(2 * n_re, r),
        "Sigma": np.random.randn(r),
        "r": np.array(r),
        "n_re": np.array(n_re),
        "cut": np.array(False),
        "seg_type": np.array("morph"),
        "scale": np.array(5.0),
        "min_arc": np.array(20.0),
        "img_dir": np.array("/data/test"),
        "workflow": np.array("g2_image"),
    }
    data.update(overrides)
    np.savez_compressed(str(path), **data)


def _make_mmd_npz(path, **overrides):
    """Create a minimal mmdG2Image .npz file."""
    N, n_re = 5, 20
    data = {
        "sst1_dGr": np.abs(np.random.randn(N)),
        "sst1_dSPD": np.abs(np.random.randn(N)),
        "sst1_dProd": np.abs(np.random.randn(N)),
        "sst2_dGr": np.abs(np.random.randn(N)),
        "sst2_dSPD": np.abs(np.random.randn(N)),
        "sst2_dProd": np.abs(np.random.randn(N)),
        "MMD": np.array([[0.1, 0.2], [0.15, 0.25]]),
        "rslt": np.array([[[0, 1], [1, 0]], [[0, 0], [1, 1]]]),
        "tThresh": np.array([[0.05, 0.05], [0.05, 0.05]]),
        "r_vals": np.array([10, 50]),
        "nre_vals": np.array([250, 500]),
        "alpha": np.array(0.05),
        "shuff": np.array(200),
        "test": np.array("both"),
        "seg_type": np.array("morph"),
        "scale": np.array(5.0),
        "min_arc": np.array(20.0),
        "img_dir": np.array("/data/compare"),
        "workflow": np.array("mmd_g2_image"),
        "lbl0": np.array("groupA"),
        "lbl1": np.array("groupB"),
    }
    data.update(overrides)
    np.savez_compressed(str(path), **data)


def _mock_console():
    from evie.theme import make_console
    return make_console()


# ---------------------------------------------------------------------------
# discover_results
# ---------------------------------------------------------------------------

class TestDiscoverResults:
    def test_finds_npz_files(self, tmp_path):
        _make_g2_npz(tmp_path / "evie_g2_image_battery_20260330_120000.npz")
        _make_mmd_npz(tmp_path / "evie_mmd_g2_image_test_20260330_130000.npz")

        results = discover_results(str(tmp_path))
        assert len(results) == 2
        # Newest first
        assert results[0]["workflow"] == "mmd_g2_image"
        assert results[1]["workflow"] == "g2_image"

    def test_empty_dir(self, tmp_path):
        results = discover_results(str(tmp_path))
        assert results == []

    def test_nonexistent_dir(self):
        results = discover_results("/nonexistent/path")
        assert results == []

    def test_discovers_non_evie_npz(self, tmp_path):
        np.savez_compressed(str(tmp_path / "other_file.npz"), x=np.array([1]))
        _make_g2_npz(tmp_path / "evie_g2_image_test_20260330_120000.npz")

        results = discover_results(str(tmp_path))
        assert len(results) == 2
        filenames = [r["filename"] for r in results]
        assert "evie_g2_image_test_20260330_120000.npz" in filenames
        assert "other_file.npz" in filenames

    def test_parses_metadata(self, tmp_path):
        _make_g2_npz(tmp_path / "evie_g2_image_battery_20260330_143025.npz")

        results = discover_results(str(tmp_path))
        assert len(results) == 1
        r = results[0]
        assert r["workflow"] == "g2_image"
        assert r["dataset"] == "battery"
        assert r["timestamp"] == "20260330_143025"
        assert r["size_mb"] > 0


# ---------------------------------------------------------------------------
# infer_workflow
# ---------------------------------------------------------------------------

class TestInferWorkflow:
    def test_explicit_g2(self):
        assert infer_workflow({"workflow": np.array("g2_image")}) == "g2_image"

    def test_explicit_mmd(self):
        assert infer_workflow({"workflow": np.array("mmd_g2_image")}) == "mmd_g2_image"

    def test_infer_from_sst1_keys(self):
        data = {"sst1_dGr": np.array([1.0]), "sst1_dSPD": np.array([2.0])}
        assert infer_workflow(data) == "mmd_g2_image"

    def test_infer_g2_no_prefix(self):
        data = {"dGr": np.array([1.0]), "r": np.array(10)}
        assert infer_workflow(data) == "g2_image"

    def test_explicit_overrides_keys(self):
        # Has sst1_ keys but explicit workflow says g2_image
        data = {"workflow": np.array("g2_image"), "sst1_dGr": np.array([1.0])}
        assert infer_workflow(data) == "g2_image"

    def test_infer_scale_sweep(self):
        data = {
            "MMD_all": np.zeros((3, 2, 2)),
            "rslt_all": np.zeros((3, 2, 2)),
            "scale_vals": np.array([0, 5, 10]),
        }
        assert infer_workflow(data) == "mmd_scale_sweep"

    def test_explicit_scale_sweep(self):
        data = {"workflow": np.array("mmd_scale_sweep")}
        assert infer_workflow(data) == "mmd_scale_sweep"


# ---------------------------------------------------------------------------
# load_results
# ---------------------------------------------------------------------------

class TestLoadResults:
    def test_loads_valid_npz(self, tmp_path):
        fpath = tmp_path / "test.npz"
        _make_g2_npz(fpath)
        data = load_results(str(fpath))
        assert "r" in data
        assert "dGr" in data

    def test_nonexistent_raises(self):
        with pytest.raises(FileNotFoundError):
            load_results("/nonexistent/file.npz")


# ---------------------------------------------------------------------------
# _get_scalar / _reconstruct_seg_kw
# ---------------------------------------------------------------------------

class TestHelpers:
    def test_get_scalar_0d(self):
        assert _get_scalar({"x": np.array(42)}, "x") == 42

    def test_get_scalar_string(self):
        assert _get_scalar({"x": np.array("hello")}, "x") == "hello"

    def test_get_scalar_missing(self):
        assert _get_scalar({}, "x", "default") == "default"

    def test_reconstruct_from_json(self):
        seg_kw = {"seg_type": "morph", "scale": 5.0, "min_arc": 20.0}
        data = {"seg_kw_json": np.array(json.dumps(seg_kw))}
        result = _reconstruct_seg_kw(data)
        assert result["seg_type"] == "morph"
        assert result["scale"] == 5.0

    def test_reconstruct_musketeer_from_json(self):
        seg_kw = {
            "seg_type": "musketeer",
            "musketeer_methods": ["morph", "watershed"],
            "musketeer_mode": "vote",
            "musketeer_overrides": {"0": {"morph_radius": 30}},
        }
        data = {"seg_kw_json": np.array(json.dumps(seg_kw))}
        result = _reconstruct_seg_kw(data)
        assert result["seg_type"] == "musketeer"
        assert result["musketeer_methods"] == ("morph", "watershed")
        assert result["musketeer_overrides"] == {0: {"morph_radius": 30}}

    def test_reconstruct_legacy_fallback(self):
        data = {
            "seg_type": np.array("edge"),
            "scale": np.array(3.0),
            "min_arc": np.array(10.0),
        }
        result = _reconstruct_seg_kw(data)
        assert result["seg_type"] == "edge"
        assert result["scale"] == 3.0

    def test_reconstruct_with_sub_reg(self):
        data = {
            "seg_type": np.array("morph"),
            "scale": np.array(5.0),
            "min_arc": np.array(20.0),
            "sub_reg": np.array([[150, 850], [0, 1000]]),
        }
        result = _reconstruct_seg_kw(data)
        assert result["sub_reg"] == ((150, 850), (0, 1000))


# ---------------------------------------------------------------------------
# display_g2
# ---------------------------------------------------------------------------

class TestDisplayG2:
    def test_renders_summary_table(self, tmp_path):
        fpath = tmp_path / "g2.npz"
        _make_g2_npz(fpath)
        data = load_results(str(fpath))

        console = _mock_console()
        with patch("matplotlib.pyplot.show"), \
             patch("matplotlib.pyplot.colorbar"), \
             patch("rich.prompt.Prompt.ask", return_value="q"):
            display_g2(console, data)
        # Should not raise

    def test_missing_optional_fields(self, tmp_path):
        """Old saves without err_dim/evals should skip gracefully."""
        fpath = tmp_path / "g2_minimal.npz"
        data = {
            "r": np.array(10),
            "n_re": np.array(500),
            "cut": np.array(False),
            "img_dir": np.array("/data/test"),
            "seg_type": np.array("morph"),
            "scale": np.array(5.0),
            "workflow": np.array("g2_image"),
        }
        np.savez_compressed(str(fpath), **data)
        loaded = load_results(str(fpath))

        console = _mock_console()
        # The segmented-image overlay menu option is now offered whenever
        # ``img_dir`` is recorded (post-parity), so the menu is presented
        # even with minimal data.  Mock the prompt to skip plots.
        with patch("rich.prompt.Prompt.ask", return_value="q"):
            display_g2(console, loaded)

    def test_seg_params_subtable_renders_for_g2(self, tmp_path):
        """display_g2 prints the Segmentation Parameters subtable too."""
        import json
        fpath = tmp_path / "g2_subtable.npz"
        seg_kw = {
            "seg_type": "morph", "scale": 5.0, "min_arc": 20.0,
            "morph_radius": 30, "erosion_radius": 1,
        }
        _make_g2_npz(fpath, seg_kw_json=np.array(json.dumps(seg_kw)),
                     morph_radius=np.array(30), erosion_radius=np.array(1))

        from rich.console import Console
        from io import StringIO
        from evie.theme import EVIE_THEME
        buf = StringIO()
        console = Console(file=buf, width=140, color_system=None,
                          theme=EVIE_THEME, record=False)
        with patch("rich.prompt.Prompt.ask", return_value="q"):
            display_g2(console, load_results(str(fpath)))
        out = buf.getvalue()
        assert "Segmentation Parameters" in out
        # Block below the table renders ``key = value`` lines (space-separated).
        # G2Image runs are single-method, so the header omits "Subdirectory".
        assert "Method morph" in out
        assert "Subdirectory" not in out
        assert "Parameters for: morph" in out
        assert "morph_radius = 30" in out
        assert "erosion_radius = 1" in out
        # Single-method runs use "(all)" subdir label
        assert "(all)" in out


# ---------------------------------------------------------------------------
# display_mmd
# ---------------------------------------------------------------------------

class TestDisplayMmd:
    def test_renders_decision_table(self, tmp_path):
        fpath = tmp_path / "mmd.npz"
        _make_mmd_npz(fpath)
        data = load_results(str(fpath))

        console = _mock_console()
        with patch("matplotlib.pyplot.show"), \
             patch("matplotlib.pyplot.colorbar"), \
             patch("rich.prompt.Prompt.ask", return_value="q"):
            display_mmd(console, data)

    def test_generic_labels_fallback(self, tmp_path):
        """When lbl0/lbl1 are missing, should use generic labels."""
        fpath = tmp_path / "mmd_nolbl.npz"
        data = {
            "sst1_dProd": np.array([1.0, 2.0]),
            "sst2_dProd": np.array([3.0, 4.0]),
            "MMD": np.array([[0.1]]),
            "rslt": np.array([[[0]]]),
            "tThresh": np.array([[0.05]]),
            "r_vals": np.array([10]),
            "nre_vals": np.array([250]),
            "alpha": np.array(0.05),
            "shuff": np.array(200),
            "test": np.array("gr"),
            "seg_type": np.array("morph"),
            "scale": np.array(5.0),
            "img_dir": np.array("/data"),
            "workflow": np.array("mmd_g2_image"),
        }
        np.savez_compressed(str(fpath), **data)
        loaded = load_results(str(fpath))

        console = _mock_console()
        with patch("rich.prompt.Prompt.ask", return_value="q"):
            display_mmd(console, loaded)
        # Should render with "Ensemble 1" / "Ensemble 2" — no error

    def test_per_subdir_methods_render(self, tmp_path, capsys):
        """Per-subdir saved run displays one Segmentation row per subdir."""
        import json
        fpath = tmp_path / "mmd_per_label.npz"
        per_label = {
            "binary": {"seg_type": "mask", "scale": 0.0, "min_arc": 5.0},
            "gray": {"seg_type": "musketeer", "scale": 3.0, "min_arc": 5.0,
                     "musketeer_methods": ["morph", "edge"],
                     "musketeer_overrides": {"0": {"morph_radius": 30}}},
        }
        _make_mmd_npz(fpath, seg_kw_per_label_json=np.array(json.dumps(per_label)))
        data = load_results(str(fpath))

        # Force a real (non-mock) console with file capture so we can grep output
        from rich.console import Console
        from io import StringIO
        from evie.theme import EVIE_THEME
        buf = StringIO()
        console = Console(file=buf, width=120, color_system=None,
                          theme=EVIE_THEME, record=False)
        with patch("matplotlib.pyplot.show"), \
             patch("matplotlib.pyplot.colorbar"), \
             patch("rich.prompt.Prompt.ask", return_value="q"):
            display_mmd(console, data)

        out = buf.getvalue()
        assert "Segmentation (binary)" in out
        assert "Segmentation (gray)" in out
        assert "mask" in out
        assert "musketeer" in out

    def test_no_per_subdir_renders_single_row(self, tmp_path):
        """Without per-subdir field, falls back to single Segmentation row."""
        fpath = tmp_path / "mmd_single.npz"
        _make_mmd_npz(fpath)
        data = load_results(str(fpath))

        from rich.console import Console
        from io import StringIO
        from evie.theme import EVIE_THEME
        buf = StringIO()
        console = Console(file=buf, width=120, color_system=None,
                          theme=EVIE_THEME, record=False)
        with patch("matplotlib.pyplot.show"), \
             patch("matplotlib.pyplot.colorbar"), \
             patch("rich.prompt.Prompt.ask", return_value="q"):
            display_mmd(console, data)

        out = buf.getvalue()
        # Single-method row, no per-subdir tags
        assert "Segmentation" in out
        assert "Segmentation (" not in out

    def test_reconstruct_seg_kw_per_label_helper(self, tmp_path):
        """Helper round-trips JSON, restores tuple methods + int override keys."""
        import json
        from evie.load import _reconstruct_seg_kw_per_label
        fpath = tmp_path / "mmd_helper.npz"
        per_label = {
            "A": {"seg_type": "musketeer", "scale": 3.0,
                  "musketeer_methods": ["morph", "edge"],
                  "musketeer_overrides": {"0": {"morph_radius": 30}}},
            "B": {"seg_type": "mask", "scale": 0.0},
        }
        _make_mmd_npz(fpath, seg_kw_per_label_json=np.array(json.dumps(per_label)))
        data = load_results(str(fpath))
        out = _reconstruct_seg_kw_per_label(data)
        assert set(out.keys()) == {"A", "B"}
        # Tuple restored from JSON list
        assert out["A"]["musketeer_methods"] == ("morph", "edge")
        # Int keys restored on overrides dict
        assert out["A"]["musketeer_overrides"] == {0: {"morph_radius": 30}}

    def test_reconstruct_seg_kw_per_label_missing_returns_none(self, tmp_path):
        """Helper returns None when the field isn't present."""
        from evie.load import _reconstruct_seg_kw_per_label
        fpath = tmp_path / "mmd_no_field.npz"
        _make_mmd_npz(fpath)
        data = load_results(str(fpath))
        assert _reconstruct_seg_kw_per_label(data) is None

    def test_seg_params_subtable_renders_method_blocks(self, tmp_path):
        """Subtable: no Method-specific column; per-row blocks below."""
        import json
        fpath = tmp_path / "mmd_subtable.npz"
        per_label = {
            "binary": {"seg_type": "mask", "scale": 0.0, "min_arc": 5.0},
            "gray":   {"seg_type": "musketeer", "scale": 3.0, "min_arc": 5.0,
                       "musketeer_methods": ["morph", "edge"],
                       "musketeer_mode": "union",
                       "morph_radius": 30, "canny_sigma": 1.5},
        }
        _make_mmd_npz(fpath, seg_kw_per_label_json=np.array(json.dumps(per_label)))
        data = load_results(str(fpath))

        from rich.console import Console
        from io import StringIO
        from evie.theme import EVIE_THEME
        from evie.load_display import _print_seg_param_subtable
        buf = StringIO()
        console = Console(file=buf, width=140, color_system=None,
                          theme=EVIE_THEME, record=False)
        _print_seg_param_subtable(console, data)
        out = buf.getvalue()

        # Table: no Method-specific column anymore
        assert "Method-specific" not in out
        # Common params still in the table
        assert "binary" in out and "mask" in out
        assert "gray" in out and "musketeer" in out
        # Per-row HEADER lines
        assert "Subdirectory binary, Method mask" in out
        assert "Subdirectory gray, Method musketeer" in out
        # mask: SUBHEADER + placeholder (no method-specific knobs)
        assert "Parameters for: mask" in out
        assert "(no method-specific parameters)" in out
        # musketeer top-level block
        assert "Parameters for: musketeer" in out
        assert "mode = union" in out
        assert "selected methods = morph, edge" in out
        # one sub-block per selected method, with values from parent dict
        assert "Parameters for: morph" in out
        assert "Parameters for: edge" in out
        assert "morph_radius = 30" in out
        assert "canny_sigma = 1.5" in out

    def test_seg_params_subtable_single_method(self, tmp_path):
        """Without per-subdir, header is 'Method X:' (no 'Subdirectory')."""
        fpath = tmp_path / "mmd_single_block.npz"
        _make_mmd_npz(fpath)
        data = load_results(str(fpath))

        from rich.console import Console
        from io import StringIO
        from evie.theme import EVIE_THEME
        from evie.load_display import _print_seg_param_subtable
        buf = StringIO()
        console = Console(file=buf, width=140, color_system=None,
                          theme=EVIE_THEME, record=False)
        _print_seg_param_subtable(console, data)
        out = buf.getvalue()

        assert "Method-specific" not in out
        assert "Subdirectory" not in out
        # Single-method header should still appear
        assert "Method " in out
        # And the SUBHEADER for the single method
        assert "Parameters for:" in out

    def test_seg_params_subtable_musketeer_defaults_render(self, tmp_path):
        """Musketeer with empty overrides: sub-method values fall back to
        SegParams class defaults instead of '(no method-specific parameters)'.

        This mirrors what ``prompt_seg_params`` actually saves: only changed
        values land in ``musketeer_overrides[idx]``, so a default-accepting
        sub-method has neither an override entry nor a parent-dict entry.
        """
        import json
        from evie.img_seg import SegParams
        defaults = SegParams()
        fpath = tmp_path / "mmd_musk_defaults.npz"
        # Real-shape save: musketeer_overrides absent (all defaults kept)
        per_label = {
            "gray": {"seg_type": "musketeer", "scale": 3.0, "min_arc": 5.0,
                     "musketeer_methods": ["morph", "edge"],
                     "musketeer_mode": "union"},
        }
        _make_mmd_npz(fpath, seg_kw_per_label_json=np.array(json.dumps(per_label)))
        data = load_results(str(fpath))

        from rich.console import Console
        from io import StringIO
        from evie.theme import EVIE_THEME
        from evie.load_display import _print_seg_param_subtable
        buf = StringIO()
        console = Console(file=buf, width=140, color_system=None,
                          theme=EVIE_THEME, record=False)
        _print_seg_param_subtable(console, data)
        out = buf.getvalue()

        # Sub-method blocks render their SegParams defaults, marked '(default)'
        assert "(no method-specific parameters)" not in out
        assert f"morph_radius = {defaults.morph_radius}" in out
        assert f"erosion_radius = {defaults.erosion_radius}" in out
        assert f"canny_sigma = {defaults.canny_sigma}" in out
        assert "(default)" in out

    def test_seg_params_subtable_musketeer_overrides(self, tmp_path):
        """Per-sub-method overrides take precedence over parent values."""
        import json
        fpath = tmp_path / "mmd_overrides.npz"
        per_label = {
            "A": {"seg_type": "musketeer", "scale": 3.0, "min_arc": 5.0,
                  "morph_radius": 50,
                  "musketeer_methods": ["morph", "morph"],
                  "musketeer_mode": "union",
                  "musketeer_overrides": {"0": {"morph_radius": 10},
                                          "1": {"morph_radius": 30}}},
        }
        _make_mmd_npz(fpath, seg_kw_per_label_json=np.array(json.dumps(per_label)))
        data = load_results(str(fpath))

        from rich.console import Console
        from io import StringIO
        from evie.theme import EVIE_THEME
        from evie.load_display import _print_seg_param_subtable
        buf = StringIO()
        console = Console(file=buf, width=140, color_system=None,
                          theme=EVIE_THEME, record=False)
        _print_seg_param_subtable(console, data)
        out = buf.getvalue()

        # Both override values appear in their respective sub-blocks
        assert "morph_radius = 10" in out
        assert "morph_radius = 30" in out
        # Parent default 50 should NOT appear in any sub-method block
        assert "morph_radius = 50" not in out


class TestParseIndexInput:
    """_parse_index_input parser for the 'Which images?' prompt."""

    def test_all_returns_none(self):
        from evie.load import _parse_index_input
        assert _parse_index_input("all", 5) is None
        assert _parse_index_input("ALL", 5) is None
        assert _parse_index_input("", 5) is None
        assert _parse_index_input("  ", 5) is None

    def test_valid_indices(self):
        from evie.load import _parse_index_input
        assert _parse_index_input("1,3,5", 10) == [0, 2, 4]

    def test_out_of_range_silently_dropped(self):
        from evie.load import _parse_index_input
        assert _parse_index_input("1,99,3", 10) == [0, 2]

    def test_invalid_returns_empty(self):
        from evie.load import _parse_index_input
        assert _parse_index_input("abc", 10) == []

    def test_extra_whitespace(self):
        from evie.load import _parse_index_input
        assert _parse_index_input(" 1 , 2 , 3 ", 10) == [0, 1, 2]


class TestResolveMethodPerIndex:
    """_resolve_method_per_index dispatch."""

    def test_single_method_all_same(self):
        from pathlib import Path
        from evie.load import _resolve_method_per_index
        pairs = [(Path("a.png"), "x"), (Path("b.png"), "x")]
        assert _resolve_method_per_index(
            pairs, {"seg_type": "morph"}, None,
        ) == ["morph", "morph"]

    def test_per_subdir_methods(self):
        from pathlib import Path
        from evie.load import _resolve_method_per_index
        pairs = [
            (Path("a.png"), "binary"),
            (Path("b.png"), "binary"),
            (Path("c.png"), "gray"),
        ]
        per_label = {
            "binary": {"seg_type": "mask"},
            "gray": {"seg_type": "musketeer"},
        }
        assert _resolve_method_per_index(
            pairs, {"seg_type": "morph"}, per_label,
        ) == ["mask", "mask", "musketeer"]

    def test_label_missing_from_per_label_falls_back(self):
        """A label absent from per_label dict falls back to main seg_kw."""
        from pathlib import Path
        from evie.load import _resolve_method_per_index
        pairs = [(Path("a.png"), "binary"), (Path("b.png"), "ghost")]
        per_label = {"binary": {"seg_type": "mask"}}
        assert _resolve_method_per_index(
            pairs, {"seg_type": "morph"}, per_label,
        ) == ["mask", "morph"]


class TestOfferReseg:
    """offer_reseg: per-subdir dispatch + index respect."""

    @pytest.fixture()
    def mixed_data_dir(self, tmp_path):
        from PIL import Image
        bdir = tmp_path / "binary"
        bdir.mkdir()
        gdir = tmp_path / "gray"
        gdir.mkdir()
        for i in range(2):
            arr = np.zeros((40, 40), dtype=np.uint8)
            arr[10:30, 10:30] = 255
            Image.fromarray(arr).save(bdir / f"b_{i}.png")
        for i in range(2):
            rng = np.random.RandomState(i)
            arr = rng.normal(80, 20, (40, 40)).clip(0, 255).astype(np.uint8)
            arr[12:25, 12:25] = 220
            Image.fromarray(arr).save(gdir / f"g_{i}.png")
        return tmp_path

    def test_per_subdir_indices_dispatch(self, tmp_path, mixed_data_dir, monkeypatch):
        """Selecting indices spanning both subdirs re-segments each with its method."""
        import json
        from evie.load import offer_reseg, load_results
        per_label = {
            "binary": {"seg_type": "mask", "scale": 0.0, "min_arc": 5.0,
                       "tol_int": 1e-8, "check_criteria": True},
            "gray":   {"seg_type": "morph", "scale": 0.0, "min_arc": 5.0,
                       "tol_int": 1e-8, "check_criteria": True,
                       "morph_radius": 10},
        }
        fpath = tmp_path / "mmd_reseg.npz"
        _make_mmd_npz(
            fpath,
            img_dir=np.array(str(mixed_data_dir)),
            seg_kw_per_label_json=np.array(json.dumps(per_label)),
        )
        data = load_results(str(fpath))

        from rich.prompt import Confirm, Prompt
        monkeypatch.setattr(Confirm, "ask",
                            staticmethod(lambda *a, **k: True))
        monkeypatch.setattr(Prompt, "ask",
                            staticmethod(lambda *a, **k: "1,3"))

        captured = {}
        def _fake_plot(img_info, **kw):
            captured["img_info"] = img_info
        monkeypatch.setattr("evie.plots.plot_segimg", _fake_plot)
        monkeypatch.setattr("matplotlib.pyplot.show", lambda *a, **k: None)

        console = _mock_console()
        offer_reseg(console, data)

        infos = captured.get("img_info", [])
        assert len(infos) == 2
        labels_used = sorted(i.label for i in infos)
        assert labels_used == ["binary", "gray"]
        m_by_label = {i.label: i.method_used for i in infos}
        assert m_by_label["binary"] == "mask"
        assert m_by_label["gray"] == "morph"

    def test_single_method_indices_pass_through(self, tmp_path, mixed_data_dir,
                                                monkeypatch):
        """Single-method save: indices flow into import_and_segment."""
        from evie.load import offer_reseg, load_results
        fpath = tmp_path / "mmd_single.npz"
        _make_mmd_npz(fpath, img_dir=np.array(str(mixed_data_dir)),
                      seg_type=np.array("mask"))
        data = load_results(str(fpath))

        from rich.prompt import Confirm, Prompt
        monkeypatch.setattr(Confirm, "ask",
                            staticmethod(lambda *a, **k: True))
        monkeypatch.setattr(Prompt, "ask",
                            staticmethod(lambda *a, **k: "2"))

        captured = {}
        def _fake_plot(img_info, **kw):
            captured["img_info"] = img_info
        monkeypatch.setattr("evie.plots.plot_segimg", _fake_plot)
        monkeypatch.setattr("matplotlib.pyplot.show", lambda *a, **k: None)

        console = _mock_console()
        offer_reseg(console, data)

        infos = captured.get("img_info", [])
        assert len(infos) == 1

    def test_invalid_indices_bails(self, tmp_path, mixed_data_dir, monkeypatch):
        from evie.load import offer_reseg, load_results
        fpath = tmp_path / "mmd_bail.npz"
        _make_mmd_npz(fpath, img_dir=np.array(str(mixed_data_dir)))
        data = load_results(str(fpath))

        from rich.prompt import Confirm, Prompt
        monkeypatch.setattr(Confirm, "ask",
                            staticmethod(lambda *a, **k: True))
        monkeypatch.setattr(Prompt, "ask",
                            staticmethod(lambda *a, **k: "abc"))

        captured = {}
        def _fake_plot(img_info, **kw):
            captured["img_info"] = img_info
        monkeypatch.setattr("evie.plots.plot_segimg", _fake_plot)
        monkeypatch.setattr("matplotlib.pyplot.show", lambda *a, **k: None)

        console = _mock_console()
        offer_reseg(console, data)
        assert "img_info" not in captured


# ---------------------------------------------------------------------------
# Backward compatibility
# ---------------------------------------------------------------------------

class TestRunLoad:
    """``run_load`` must dispatch to the right display function without
    NameError.  Regression: PEP 562 ``__getattr__`` re-exports in
    ``evie.load`` cover external attribute access only — bare-name lookups
    inside ``run_load`` itself need an explicit import."""

    def test_run_load_dispatches_to_display_mmd(self, tmp_path):
        from evie.load import run_load
        fpath = tmp_path / "evie_mmd_g2_image_x_20260101_000000.npz"
        np.savez_compressed(str(fpath), **{
            "sst1_dProd": np.array([1.0]),
            "workflow": np.array("mmd_g2_image"),
            "seg_type": np.array("morph"),
            "scale": np.array(5.0),
            "img_dir": np.array("/nope"),
        })
        console = _mock_console()
        with patch("matplotlib.pyplot.show"), \
             patch("matplotlib.pyplot.colorbar"), \
             patch("rich.prompt.Prompt.ask", return_value="q"), \
             patch("rich.prompt.Confirm.ask", return_value=False):
            run_load(console, load_path=str(fpath))
        # Should not raise NameError.

    def test_run_load_dispatches_to_display_g2(self, tmp_path):
        from evie.load import run_load
        fpath = tmp_path / "evie_g2_image_x_20260101_000000.npz"
        _make_g2_npz(fpath)
        console = _mock_console()
        with patch("matplotlib.pyplot.show"), \
             patch("matplotlib.pyplot.colorbar"), \
             patch("rich.prompt.Prompt.ask", return_value="q"), \
             patch("rich.prompt.Confirm.ask", return_value=False):
            run_load(console, load_path=str(fpath))


class TestBackwardCompat:
    def test_old_format_without_new_fields(self, tmp_path):
        """Old .npz without seg_kw_json, workflow, err_dim loads fine."""
        fpath = tmp_path / "old_g2.npz"
        N = 5
        data = {
            "dGr": np.abs(np.random.randn(N)),
            "dSPD": np.abs(np.random.randn(N)),
            "dProd": np.abs(np.random.randn(N)),
            "r": np.array(10),
            "n_re": np.array(500),
            "cut": np.array(False),
            "seg_type": np.array("morph"),
            "scale": np.array(5.0),
            "min_arc": np.array(20.0),
            "img_dir": np.array("/data/old"),
        }
        np.savez_compressed(str(fpath), **data)
        loaded = load_results(str(fpath))

        # Workflow should be inferred
        assert infer_workflow(loaded) == "g2_image"

        # Seg params should reconstruct from legacy fields
        seg_kw = _reconstruct_seg_kw(loaded)
        assert seg_kw["seg_type"] == "morph"

        # Display should not crash
        console = _mock_console()
        with patch("matplotlib.pyplot.show"), \
             patch("matplotlib.pyplot.colorbar"), \
             patch("rich.prompt.Prompt.ask", return_value="q"):
            display_g2(console, loaded)


# ---------------------------------------------------------------------------
# Scale sweep display
# ---------------------------------------------------------------------------

def _make_sweep_npz(path, n_scales=3, n_r=4, n_nre=2, n_tests=1):
    """Create a minimal scale sweep .npz for testing."""
    data = {
        "scale_vals": np.linspace(0, 10, n_scales),
        "r_vals": np.arange(5, 5 + 5 * n_r, 5),
        "nre_vals": np.array([100, 500][:n_nre]),
        "alpha": np.array(0.01),
        "shuff": np.array(1000),
        "MMD_all": np.random.rand(n_scales, n_r, n_nre, n_tests),
        "rslt_all": np.random.choice([0, 1], size=(n_scales, n_r, n_nre, n_tests)).astype(float),
        "tThresh_all": np.random.rand(n_scales, n_r, n_nre, n_tests),
        "Nshp": np.full((n_scales, 2), [50, 60]),
    }
    np.savez_compressed(str(path), **data)
    return data


class TestDisplayMmdSweep:
    def test_renders_summary_and_table(self, tmp_path, monkeypatch):
        fpath = tmp_path / "sweep.npz"
        _make_sweep_npz(fpath)
        loaded = load_results(str(fpath))

        console = _mock_console()
        # Skip the interactive scale-landscape prompt
        monkeypatch.setattr("evie.load_display.prompt_scale_landscape", lambda *a, **kw: None)
        display_mmd_sweep(console, loaded)
        # Should not crash — tables rendered via Rich

    def test_inferred_as_scale_sweep(self, tmp_path):
        fpath = tmp_path / "sweep.npz"
        _make_sweep_npz(fpath)
        loaded = load_results(str(fpath))
        assert infer_workflow(loaded) == "mmd_scale_sweep"

    def test_discover_finds_sweep_file(self, tmp_path):
        fpath = tmp_path / "fig12_scale_sweep.npz"
        _make_sweep_npz(fpath)
        results = discover_results(str(tmp_path))
        assert len(results) == 1
        assert results[0]["workflow"] == "mmd_scale_sweep"
        assert results[0]["dataset"] == "fig12_scale_sweep"


class TestParseIndexSelection:
    """Tests for _parse_index_selection used by scale landscape prompt."""

    def test_comma_separated(self):
        assert _parse_index_selection("1,3,5", 10) == [0, 2, 4]

    def test_range_two_part(self):
        # 1:5 → indices 1..5 (1-based) → 0..4 (0-based)
        assert _parse_index_selection("1:5", 10) == [0, 1, 2, 3, 4]

    def test_range_three_part(self):
        # 1:2:10 → 1,3,5,7,9 (1-based) → 0,2,4,6,8 (0-based)
        assert _parse_index_selection("1:2:10", 10) == [0, 2, 4, 6, 8]

    def test_out_of_bounds_clipped(self):
        assert _parse_index_selection("1,5,20", 5) == [0, 4]

    def test_deduplicates(self):
        assert _parse_index_selection("3,3,3", 5) == [2]

    def test_invalid_returns_empty(self):
        assert _parse_index_selection("abc", 5) == []

    def test_empty_string(self):
        assert _parse_index_selection("", 5) == []


class TestSavedImageDirectory:
    """The overlays re-open the image directory the results FILE names, and a
    results file is as often a colleague's as your own.  A directory outside
    the data root is shown and asked about before anything touches it."""

    @staticmethod
    def _asked(monkeypatch, answer):
        from rich.prompt import Confirm
        questions = []

        def ask(prompt, *a, **k):
            questions.append(prompt)
            return answer
        monkeypatch.setattr(Confirm, "ask", staticmethod(ask))
        return questions

    def test_inside_the_data_root_opens_without_asking(self, tmp_path,
                                                       monkeypatch):
        from evie.load import _may_open_saved_dir
        (tmp_path / "data" / "imgs").mkdir(parents=True)
        monkeypatch.setattr("evie.validation._data_root",
                            lambda: tmp_path / "data")
        questions = self._asked(monkeypatch, False)
        assert _may_open_saved_dir(_mock_console(),
                                   str(tmp_path / "data" / "imgs")) is True
        assert questions == []

    @pytest.mark.parametrize("answer", [False, True])
    def test_outside_the_data_root_is_the_users_decision(self, tmp_path,
                                                         monkeypatch, answer,
                                                         capsys):
        from evie.load import _may_open_saved_dir
        (tmp_path / "data").mkdir()
        (tmp_path / "elsewhere").mkdir()
        monkeypatch.setattr("evie.validation._data_root",
                            lambda: tmp_path / "data")
        questions = self._asked(monkeypatch, answer)
        assert _may_open_saved_dir(_mock_console(),
                                   str(tmp_path / "elsewhere")) is answer
        assert len(questions) == 1
        # the path is named (the console wraps it, so compare without spaces)
        shown = "".join(capsys.readouterr().out.split())
        assert "".join(str(tmp_path / "elsewhere").split()) in shown

    def test_declining_leaves_the_directory_untouched(self, tmp_path,
                                                      monkeypatch):
        """No listing, no segmentation, not even an existence check."""
        from evie.load import _reseg_and_plot_segimg, load_results
        (tmp_path / "data").mkdir()
        outside = tmp_path / "elsewhere"
        outside.mkdir()
        monkeypatch.setattr("evie.validation._data_root",
                            lambda: tmp_path / "data")
        fpath = tmp_path / "from_a_colleague.npz"
        _make_mmd_npz(fpath, img_dir=np.array(str(outside)))
        data = load_results(str(fpath))
        self._asked(monkeypatch, False)

        touched = []
        monkeypatch.setattr(
            "evie.img_seg.image_io._discover_file_label_pairs",
            lambda *a, **k: touched.append("listed") or [])
        real_is_dir = Path.is_dir

        def is_dir(self):
            if str(self) == str(outside):
                touched.append("is_dir")
            return real_is_dir(self)
        monkeypatch.setattr(Path, "is_dir", is_dir)

        _reseg_and_plot_segimg(_mock_console(), data)
        assert touched == []

    def test_a_set_inside_the_root_naming_outside_sources_is_asked_about(
            self, tmp_path, monkeypatch):
        import json
        from evie.load import _may_open_saved_dir
        root, outside = tmp_path / "data", tmp_path / "elsewhere"
        ens = root / "given.ensemble"
        ens.mkdir(parents=True)
        outside.mkdir()
        (ens / "manifest.json").write_text(json.dumps({
            "schema": 1, "ensembles": [
                {"label": "a", "sources": [{"dir": str(outside)}]},
                {"label": "b", "sources": [{"dir": str(outside)}]}]}),
            encoding="utf-8")
        monkeypatch.setattr("evie.validation._data_root", lambda: root)
        questions = self._asked(monkeypatch, False)
        assert _may_open_saved_dir(_mock_console(), str(ens)) is False
        assert len(questions) == 1
