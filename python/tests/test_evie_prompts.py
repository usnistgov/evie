"""Tests for evie.prompts utility functions (non-interactive)."""

import os
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

# Ensure python/ is on sys.path so evie is importable
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evie.prompts import (
    _scan_data_dirs, _get_image_extents, _parse_range, _parse_sweep_values,
    _METHOD_PARAMS, _METHOD_ORDER, _METHOD_DESCRIPTIONS,
    _build_param_items, prompt_seg_params,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def data_tree(tmp_path):
    """Create a temporary Data/-like directory tree with image files."""
    # battery_images/ with two subfolders
    bat = tmp_path / "battery_images"
    (bat / "new").mkdir(parents=True)
    (bat / "old").mkdir(parents=True)
    for i in range(3):
        (bat / "new" / f"img_{i}.tif").write_bytes(b"fake")
        (bat / "old" / f"img_{i}.tif").write_bytes(b"fake")

    # sun/ with top-level images
    sun = tmp_path / "sun"
    sun.mkdir()
    (sun / "photo.jpg").write_bytes(b"fake")

    # empty_dir/ with no images
    (tmp_path / "empty_dir").mkdir()

    # __pycache__/ should be skipped
    cache = tmp_path / "__pycache__"
    cache.mkdir()
    (cache / "module.pyc").write_bytes(b"fake")

    # .hidden/ should be skipped
    hidden = tmp_path / ".hidden"
    hidden.mkdir()
    (hidden / "secret.png").write_bytes(b"fake")

    # mixed/ — images at top level AND in a subfolder
    mixed = tmp_path / "mixed"
    mixed.mkdir()
    (mixed / "top.png").write_bytes(b"fake")
    (mixed / "sub").mkdir()
    (mixed / "sub" / "deep.bmp").write_bytes(b"fake")

    return tmp_path


@pytest.fixture
def real_image_dir(tmp_path):
    """Create a temp dir with actual loadable images (grayscale PNGs)."""
    try:
        import numpy as np
        from PIL import Image
    except ImportError:
        pytest.skip("Pillow/numpy required for image extent tests")

    d = tmp_path / "imgs"
    d.mkdir()

    # 100x200 image
    img1 = Image.fromarray(np.zeros((100, 200), dtype=np.uint8))
    img1.save(d / "small.png")

    # 300x400 image
    img2 = Image.fromarray(np.zeros((300, 400), dtype=np.uint8))
    img2.save(d / "big.png")

    return d


# ---------------------------------------------------------------------------
# _scan_data_dirs
# ---------------------------------------------------------------------------

class TestScanDataDirs:
    def test_finds_dirs_with_images(self, data_tree):
        results = _scan_data_dirs(str(data_tree))
        names = [Path(r[0]).name for r in results]
        assert "battery_images" in names
        assert "sun" in names

    def test_skips_empty_dirs(self, data_tree):
        results = _scan_data_dirs(str(data_tree))
        names = [Path(r[0]).name for r in results]
        assert "empty_dir" not in names

    def test_skips_pycache(self, data_tree):
        results = _scan_data_dirs(str(data_tree))
        names = [Path(r[0]).name for r in results]
        assert "__pycache__" not in names

    def test_skips_hidden(self, data_tree):
        results = _scan_data_dirs(str(data_tree))
        names = [Path(r[0]).name for r in results]
        assert ".hidden" not in names

    def test_counts_images_in_subfolders(self, data_tree):
        results = _scan_data_dirs(str(data_tree))
        bat = [r for r in results if Path(r[0]).name == "battery_images"][0]
        path, n_images, subfolder_names = bat
        assert n_images == 6
        assert set(subfolder_names) == {"new", "old"}

    def test_counts_top_level_images(self, data_tree):
        results = _scan_data_dirs(str(data_tree))
        sun = [r for r in results if Path(r[0]).name == "sun"][0]
        _, n_images, subfolder_names = sun
        assert n_images == 1
        assert subfolder_names == []

    def test_counts_mixed_top_and_sub(self, data_tree):
        results = _scan_data_dirs(str(data_tree))
        mixed = [r for r in results if Path(r[0]).name == "mixed"][0]
        _, n_images, subfolder_names = mixed
        assert n_images == 2  # 1 top-level + 1 in sub/
        assert subfolder_names == ["sub"]

    def test_returns_sorted(self, data_tree):
        results = _scan_data_dirs(str(data_tree))
        names = [Path(r[0]).name for r in results]
        assert names == sorted(names)

    def test_nonexistent_path(self):
        results = _scan_data_dirs("/nonexistent/path/that/does/not/exist")
        assert results == []

    def test_returns_full_paths(self, data_tree):
        results = _scan_data_dirs(str(data_tree))
        for path, _, _ in results:
            assert os.path.isabs(path) or Path(path).is_absolute()
            assert str(data_tree) in path


# ---------------------------------------------------------------------------
# _get_image_extents
# ---------------------------------------------------------------------------

class TestGetImageExtents:
    def test_returns_extents_for_real_images(self, real_image_dir):
        result = _get_image_extents(str(real_image_dir))
        assert result is not None
        min_h, max_h, min_w, max_w = result
        assert min_h == 100
        assert max_h == 300
        assert min_w == 200
        assert max_w == 400

    def test_returns_none_for_empty_dir(self, tmp_path):
        result = _get_image_extents(str(tmp_path))
        assert result is None

    def test_returns_none_for_nonexistent_dir(self):
        result = _get_image_extents("/nonexistent/path")
        assert result is None

    def test_uniform_size(self, tmp_path):
        """All images same size -> min == max for both dimensions."""
        try:
            import numpy as np
            from PIL import Image
        except ImportError:
            pytest.skip("Pillow/numpy required")

        d = tmp_path / "uniform"
        d.mkdir()
        for i in range(3):
            img = Image.fromarray(np.zeros((50, 80), dtype=np.uint8))
            img.save(d / f"img_{i}.png")

        result = _get_image_extents(str(d))
        assert result == (50, 50, 80, 80)


# ---------------------------------------------------------------------------
# _parse_range
# ---------------------------------------------------------------------------

class TestParseRange:
    def test_bracket_space(self):
        assert _parse_range("[0 1024]") == (0, 1024)

    def test_no_brackets(self):
        assert _parse_range("0 1024") == (0, 1024)

    def test_comma_separated(self):
        assert _parse_range("0,1024") == (0, 1024)

    def test_comma_space(self):
        assert _parse_range("0, 1024") == (0, 1024)

    def test_bracket_comma(self):
        assert _parse_range("[100, 500]") == (100, 500)

    def test_extra_whitespace(self):
        assert _parse_range("  [ 10   200 ]  ") == (10, 200)

    def test_single_number_raises(self):
        with pytest.raises(ValueError, match="two integers"):
            _parse_range("100")

    def test_three_numbers_raises(self):
        with pytest.raises(ValueError, match="two integers"):
            _parse_range("1 2 3")

    def test_non_integer_raises(self):
        with pytest.raises(ValueError):
            _parse_range("abc def")


# ---------------------------------------------------------------------------
# _METHOD_PARAMS registry
# ---------------------------------------------------------------------------

class TestMethodParamsRegistry:
    def test_all_methods_present(self):
        """Every method in _METHOD_ORDER has an entry in _METHOD_PARAMS."""
        for method in _METHOD_ORDER:
            assert method in _METHOD_PARAMS

    def test_all_methods_have_descriptions(self):
        for method in _METHOD_ORDER:
            assert method in _METHOD_DESCRIPTIONS
            assert len(_METHOD_DESCRIPTIONS[method]) > 0

    def test_param_tuples_are_valid(self):
        """Each param entry is a 3-tuple (str, str, int|float|str)."""
        for method, params in _METHOD_PARAMS.items():
            for entry in params:
                assert len(entry) == 3
                label, key, default = entry
                assert isinstance(label, str)
                assert isinstance(key, str)
                assert isinstance(default, (int, float, str))

    def test_morph_has_expected_params(self):
        keys = [k for _, k, _ in _METHOD_PARAMS["morph"]]
        assert "morph_radius" in keys
        assert "erosion_radius" in keys

    def test_slic_has_rag_thresh(self):
        keys = [k for _, k, _ in _METHOD_PARAMS["slic"]]
        assert "slic_rag_thresh" in keys
        assert "slic_compactness" in keys
        assert "slic_n_segments" in keys

    def test_methods_without_params(self):
        assert _METHOD_PARAMS["watershed"] == []
        assert _METHOD_PARAMS["mask"] == []


# ---------------------------------------------------------------------------
# _build_param_items
# ---------------------------------------------------------------------------

class TestBuildParamItems:
    def test_morph_has_separator(self):
        items = _build_param_items("morph", {})
        labels = [label for label, _, _ in items]
        assert "---" in labels

    def test_watershed_has_separator(self):
        """Methods with no specific params still get separator before common params."""
        items = _build_param_items("watershed", {})
        labels = [label for label, _, _ in items]
        assert "---" in labels
        assert labels[0] == "---"  # separator is first (no method params)

    def test_common_params_always_present(self):
        items = _build_param_items("watershed", {})
        keys = [key for _, key, _ in items]
        assert "scale" in keys
        assert "min_arc" in keys
        assert "sub_reg" in keys

    def test_mask_has_separator(self):
        """Mask method (no method params) still gets separator — regression test."""
        items = _build_param_items("mask", {})
        labels = [label for label, _, _ in items]
        assert "---" in labels
        # Only common params after separator, no method params before
        sep_idx = labels.index("---")
        assert sep_idx == 0

    def test_current_values_override_defaults(self):
        items = _build_param_items("morph", {"morph_radius": 99, "scale": 2.0})
        item_dict = {key: val for _, key, val in items if key is not None}
        assert item_dict["morph_radius"] == 99
        assert item_dict["scale"] == 2.0


# ---------------------------------------------------------------------------
# prompt_seg_params (mocked interactive)
# ---------------------------------------------------------------------------

class TestPromptSegParams:
    def test_accept_defaults(self):
        """Selecting method 1 (morph) then pressing Enter accepts defaults."""
        console = MagicMock()
        console.print = MagicMock()

        with patch("evie.prompts.Prompt") as mock_prompt:
            # First call: method selection -> "1" (morph)
            # Second call: edit loop -> "" (accept)
            mock_prompt.ask = MagicMock(side_effect=["1", ""])

            result = prompt_seg_params(console)

        from evie.img_seg import SegParams
        assert result["seg_type"] == "morph"
        # The TUI offers the library's defaults, not a copy of them
        assert result["scale"] == SegParams.scale
        assert result["min_arc"] == SegParams.min_arc
        assert result["tol_int"] == 1e-8
        assert result["check_criteria"] is True
        assert result["sub_reg"] is None
        # Method-specific defaults should be included
        assert result["morph_radius"] == 50
        assert result["erosion_radius"] == 2

    def test_select_method_by_name(self):
        """Selecting method by name string works."""
        console = MagicMock()
        console.print = MagicMock()

        with patch("evie.prompts.Prompt") as mock_prompt:
            mock_prompt.ask = MagicMock(side_effect=["edge", ""])

            result = prompt_seg_params(console)

        assert result["seg_type"] == "edge"
        assert result["canny_sigma"] == 1.0

    def test_edit_single_param(self):
        """Selecting a parameter number and entering a new value."""
        console = MagicMock()
        console.print = MagicMock()

        with patch("evie.prompts.Prompt") as mock_prompt, \
             patch("evie.prompts.FloatPrompt") as mock_float:
            # Method selection -> "1" (morph)
            # First edit loop -> "3" (scale is item 3 for morph)
            # Second edit loop -> "" (accept)
            mock_prompt.ask = MagicMock(side_effect=["1", "3", ""])
            mock_float.ask = MagicMock(return_value=2.5)

            result = prompt_seg_params(console)

        assert result["scale"] == 2.5

    def test_slic_includes_all_params(self):
        """SLIC method includes its 3 specific params."""
        console = MagicMock()
        console.print = MagicMock()

        with patch("evie.prompts.Prompt") as mock_prompt:
            mock_prompt.ask = MagicMock(side_effect=["8", ""])  # 8 = slic

            result = prompt_seg_params(console)

        assert result["seg_type"] == "slic"
        assert result["slic_n_segments"] == 200
        assert result["slic_compactness"] == 0.1
        assert result["slic_rag_thresh"] == 0.08

    def test_watershed_no_extra_params(self):
        """Watershed has no method-specific params in output."""
        console = MagicMock()
        console.print = MagicMock()

        with patch("evie.prompts.Prompt") as mock_prompt:
            mock_prompt.ask = MagicMock(side_effect=["2", ""])  # 2 = watershed

            result = prompt_seg_params(console)

        assert result["seg_type"] == "watershed"
        # Only standard keys, no method-specific ones
        expected_keys = {"seg_type", "scale", "min_arc", "tol_int",
                         "check_criteria", "sub_reg",
                         "keep_border", "frame_frac_warn"}
        assert set(result.keys()) == expected_keys


# ---------------------------------------------------------------------------
# _parse_sweep_values — shared comma / start:step:stop parser
# (used by the r, n_re, and scale prompts)
# ---------------------------------------------------------------------------

class TestParseSweepValues:
    def test_comma_separated_ints(self):
        assert _parse_sweep_values("50,100,150", as_int=True) == [50, 100, 150]

    def test_comma_separated_floats(self):
        assert _parse_sweep_values("0,1.5,3") == [0.0, 1.5, 3.0]

    def test_single_value(self):
        assert _parse_sweep_values("50", as_int=True) == [50]

    def test_range_three_part_inclusive_stop(self):
        # start:step:stop includes the endpoint
        assert _parse_sweep_values("50:50:200", as_int=True) == [50, 100, 150, 200]

    def test_range_two_part_unit_step(self):
        assert _parse_sweep_values("5:8", as_int=True) == [5, 6, 7, 8]

    def test_range_float_scales(self):
        assert _parse_sweep_values("0:5:20") == [0.0, 5.0, 10.0, 15.0, 20.0]

    def test_int_rounding_guards_arange_drift(self):
        # arange can yield 99.99999...; as_int must round, not truncate
        vals = _parse_sweep_values("1:1:100", as_int=True)
        assert vals[-1] == 100
        assert all(isinstance(v, int) for v in vals)

    def test_whitespace_tolerated(self):
        assert _parse_sweep_values(" 10 , 20 , 30 ", as_int=True) == [10, 20, 30]

    def test_mixed_separators_are_invalid(self):
        # range notation requires a bare colon spec; comma present -> parsed as a
        # comma list, where a "20:30" token is not a float (matches scale sweep).
        with pytest.raises(ValueError):
            _parse_sweep_values("10,20:30")

    def test_a_huge_range_is_refused_before_it_is_built(self):
        # 1e9 values would take about 8 GB; the count is checked first.
        with pytest.raises(ValueError, match="at most 2000 values"):
            _parse_sweep_values("1:1:1e9", as_int=True)

    def test_the_cap_admits_every_allowed_n_re(self):
        assert len(_parse_sweep_values("1:1:2000", as_int=True)) == 2000

    def test_a_long_comma_list_is_refused(self):
        with pytest.raises(ValueError, match="at most 2000 values"):
            _parse_sweep_values(",".join(["1"] * 2001))

    def test_a_zero_step_is_refused(self):
        with pytest.raises(ValueError, match="cannot be 0"):
            _parse_sweep_values("1:0:5")

    def test_a_descending_range_still_works(self):
        assert _parse_sweep_values("5:-1:1", as_int=True) == [5, 4, 3, 2, 1]

    def test_non_finite_values_are_refused(self):
        with pytest.raises(ValueError, match="finite"):
            _parse_sweep_values("1:1:inf")
