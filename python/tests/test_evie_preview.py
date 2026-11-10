"""Tests for evie.preview utility functions (non-interactive)."""

from pathlib import Path

import pytest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evie.preview import _pick_preview_indices, _discover_image_files


# ---------------------------------------------------------------------------
# _pick_preview_indices
# ---------------------------------------------------------------------------

class TestPickPreviewIndices:
    def test_empty(self):
        assert _pick_preview_indices(0) == []

    def test_fewer_than_requested(self):
        assert _pick_preview_indices(2, n_preview=5) == [0, 1]

    def test_exact_match(self):
        assert _pick_preview_indices(3, n_preview=3) == [0, 1, 2]

    def test_evenly_spaced(self):
        result = _pick_preview_indices(10, n_preview=3)
        assert len(result) == 3
        assert result[0] == 0       # first
        assert result[-1] == 9      # last
        assert result[1] in (4, 5)  # middle: round(4.5) = 4 (banker's rounding)

    def test_single_file(self):
        assert _pick_preview_indices(1, n_preview=3) == [0]

    def test_two_files_three_requested(self):
        assert _pick_preview_indices(2, n_preview=3) == [0, 1]

    def test_large_set(self):
        result = _pick_preview_indices(100, n_preview=4)
        assert len(result) == 4
        assert result[0] == 0
        assert result[-1] == 99

    def test_indices_are_sorted(self):
        for n in [5, 10, 20, 50]:
            result = _pick_preview_indices(n, n_preview=3)
            assert result == sorted(result)

    def test_no_duplicates(self):
        for n in range(1, 20):
            result = _pick_preview_indices(n, n_preview=3)
            assert len(result) == len(set(result))


# ---------------------------------------------------------------------------
# _discover_image_files
# ---------------------------------------------------------------------------

class TestDiscoverImageFiles:
    @pytest.fixture
    def img_tree(self, tmp_path):
        """Mimic battery_images/ layout."""
        (tmp_path / "sub1").mkdir()
        (tmp_path / "sub2").mkdir()
        (tmp_path / "sub1" / "a.tif").write_bytes(b"x")
        (tmp_path / "sub1" / "b.tif").write_bytes(b"x")
        (tmp_path / "sub2" / "c.png").write_bytes(b"x")
        # top-level image
        (tmp_path / "top.jpg").write_bytes(b"x")
        # non-image file (should be excluded)
        (tmp_path / "readme.txt").write_text("hello")
        return tmp_path

    def test_finds_all_images(self, img_tree):
        files = _discover_image_files(str(img_tree))
        names = [f.name for f in files]
        assert "a.tif" in names
        assert "b.tif" in names
        assert "c.png" in names
        assert "top.jpg" in names
        assert len(files) == 4

    def test_excludes_non_images(self, img_tree):
        files = _discover_image_files(str(img_tree))
        names = [f.name for f in files]
        assert "readme.txt" not in names

    def test_subdirs_come_first(self, img_tree):
        """Subdirectory images should appear before top-level images."""
        files = _discover_image_files(str(img_tree))
        names = [f.name for f in files]
        top_idx = names.index("top.jpg")
        # All subdir images should have lower indices
        assert names.index("a.tif") < top_idx
        assert names.index("c.png") < top_idx

    def test_empty_dir(self, tmp_path):
        assert _discover_image_files(str(tmp_path)) == []

    def test_skips_hidden_subdirs(self, tmp_path):
        hidden = tmp_path / ".hidden"
        hidden.mkdir()
        (hidden / "secret.png").write_bytes(b"x")
        files = _discover_image_files(str(tmp_path))
        assert len(files) == 0

    def test_returns_path_objects(self, img_tree):
        files = _discover_image_files(str(img_tree))
        for f in files:
            assert isinstance(f, Path)
