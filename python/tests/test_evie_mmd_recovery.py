"""Tests for MMD single-group recovery flow."""

import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

# Ensure python/ is on sys.path so evie is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evie.prompts import prompt_subreg_pair


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_console():
    """A mock Rich Console that auto-answers prompts."""
    return MagicMock()


@pytest.fixture
def real_image_dir(tmp_path):
    """Create a temp dir with actual loadable images (grayscale PNGs)."""
    try:
        import numpy as np
        from PIL import Image
    except ImportError:
        pytest.skip("Pillow/numpy required for image tests")

    d = tmp_path / "imgs"
    d.mkdir()

    img = Image.fromarray(np.zeros((200, 400), dtype=np.uint8))
    img.save(d / "test.png")

    return d


# ---------------------------------------------------------------------------
# prompt_subreg_pair
# ---------------------------------------------------------------------------

class TestPromptSubregPair:
    def test_defaults_split_image_in_half(self, real_image_dir):
        """Default regions should split the image into left/right halves."""
        # Images are 100x200 and 300x400 -> max_h=300, max_w=400, half_w=200
        # 4 Prompt.ask calls: rows_a="0 300", cols_a="0 200",
        #                     rows_b="0 300", cols_b="200 400"
        responses = ["0 300", "0 200", "0 300", "200 400"]

        with patch("evie.prompts.Prompt.ask", side_effect=responses):
            console = MagicMock()
            reg_a, reg_b = prompt_subreg_pair(console, str(real_image_dir))

        assert reg_a == ((0, 300), (0, 200))
        assert reg_b == ((0, 300), (200, 400))

    def test_returns_correct_format(self, mock_console):
        """Return format is ((y1,y2),(x1,x2)) for each region."""
        # 4 Prompt.ask calls: rows_a, cols_a, rows_b, cols_b
        responses = ["10 90", "0 50", "10 90", "50 100"]

        with patch("evie.prompts.Prompt.ask", side_effect=responses), \
             patch("evie.prompts._get_image_extents", return_value=None):
            reg_a, reg_b = prompt_subreg_pair(mock_console)

        assert reg_a == ((10, 90), (0, 50))
        assert reg_b == ((10, 90), (50, 100))
        assert len(reg_a) == 2
        assert len(reg_a[0]) == 2
        assert len(reg_a[1]) == 2

    def test_no_image_dir_uses_fallback_defaults(self, mock_console):
        """When no image dir given, defaults to 0-1000 range."""
        # Fallback: half_w=500, rows 0-1000
        # 4 Prompt.ask calls: rows_a, cols_a, rows_b, cols_b
        responses = ["0 1000", "0 500", "0 1000", "500 1000"]

        with patch("evie.prompts.Prompt.ask", side_effect=responses):
            reg_a, reg_b = prompt_subreg_pair(mock_console)

        assert reg_a == ((0, 1000), (0, 500))
        assert reg_b == ((0, 1000), (500, 1000))


# ---------------------------------------------------------------------------
# _recover_subreg_partition
# ---------------------------------------------------------------------------

class TestRecoverSubregPartition:
    def test_produces_two_groups(self):
        """Mocking import_and_segment, verify X1/X2 are populated."""
        import numpy as np
        import evie.img_seg as _img_seg_mod

        fake_bnd_a = [np.random.rand(50, 2) for _ in range(3)]
        fake_bnd_b = [np.random.rand(50, 2) for _ in range(5)]

        call_count = [0]

        def mock_import(img_dir, params):
            idx = call_count[0]
            call_count[0] += 1
            if idx == 0:
                return fake_bnd_a, ["A"] * 3, []
            else:
                return fake_bnd_b, ["B"] * 5, []

        seg_kw = dict(seg_type="morph", scale=5.0, min_arc=5.0,
                      tol_int=1e-8, check_criteria=True, sub_reg=None,
                      min_area=0.0)

        from evie.img_seg import SegParams
        img_params = SegParams(**seg_kw)

        with patch.object(_img_seg_mod, "import_and_segment", mock_import), \
             patch("evie.workflows.mmd_g2_image.prompt_subreg_pair",
                   return_value=(((0, 100), (0, 50)), ((0, 100), (50, 100)))):

            from evie.workflows.mmd_g2_image import _recover_subreg_partition
            console = MagicMock()
            X1, X2, lbl = _recover_subreg_partition(
                console, "/fake/dir", seg_kw, img_params,
            )

        assert len(X1) == 3
        assert len(X2) == 5
        assert lbl == ["Region A", "Region B"]


# ---------------------------------------------------------------------------
# _recover_second_directory
# ---------------------------------------------------------------------------

def _accept_any_dir(path, **_kw):
    """Stand-in for validate_input_dir: these tests use a path that does not
    exist and mock the segmentation, so only the merge logic is under test."""
    return path


class TestRecoverSecondDirectory:
    def test_second_directory_goes_through_the_same_check_as_the_first(
            self, tmp_path):
        """A second ensemble from outside the data root is refused unless the
        run allows external paths.  It was not checked at all before, so the
        second ensemble could come from where the first could not."""
        import numpy as np
        import evie.img_seg as _img_seg_mod
        from evie.img_seg import SegParams
        from evie.workflows.mmd_g2_image import _recover_second_directory

        data_root = tmp_path / "data"
        outside = tmp_path / "elsewhere"
        data_root.mkdir()
        outside.mkdir()
        seg_kw = dict(seg_type="morph", scale=5.0, min_arc=5.0)
        bnd1 = [np.random.rand(50, 2) for _ in range(4)]
        console = MagicMock()

        with patch("evie.validation._data_root", return_value=data_root), \
             patch("evie.workflows.mmd_g2_image.prompt_data_directory",
                   return_value=str(outside)), \
             patch("rich.prompt.Confirm.ask", return_value=False), \
             patch("evie.preview.preview_seg_loop") as preview, \
             patch.object(_img_seg_mod, "import_and_segment") as segment:
            got = _recover_second_directory(
                console, str(data_root), bnd1, ["a"] * 4,
                SegParams(**seg_kw), [], seg_kw)

        assert got == (None, None, None, None, None)
        assert not preview.called and not segment.called
        assert "outside the allowed" in console.print.call_args[0][0]

    def test_merges_labels_same_params(self):
        """Verify label naming and seg_kw2 when user keeps same params."""
        import numpy as np
        import evie.img_seg as _img_seg_mod

        bnd1 = [np.random.rand(50, 2) for _ in range(4)]
        labels1 = ["original"] * 4
        bnd2 = [np.random.rand(50, 2) for _ in range(3)]

        seg_kw = dict(seg_type="morph", scale=5.0, min_arc=5.0,
                      tol_int=1e-8, check_criteria=True, sub_reg=None,
                      min_area=0.0)

        from evie.img_seg import SegParams
        img_params = SegParams(**seg_kw)

        def mock_preview(console, img_dir, kw):
            return kw, None, None, None, [], 0

        with patch("evie.workflows.mmd_g2_image.prompt_data_directory",
                   return_value="/data/second_dir"), \
             patch("evie.workflows.mmd_g2_image.validate_input_dir",
                   side_effect=_accept_any_dir), \
             patch("rich.prompt.Confirm.ask",
                   return_value=False), \
             patch("evie.preview.preview_seg_loop", side_effect=mock_preview), \
             patch.object(_img_seg_mod, "import_and_segment",
                          return_value=(bnd2, ["second_dir"] * 3, [])):

            from evie.workflows.mmd_g2_image import _recover_second_directory
            console = MagicMock()
            X1, X2, lbl, dir2, seg_kw2 = _recover_second_directory(
                console, "/data", bnd1, labels1, img_params, [], seg_kw,
            )

        assert len(X1) == 4
        assert len(X2) == 3
        assert lbl[0] == "original"
        assert lbl[1] == "second_dir"
        assert dir2 == "/data/second_dir"
        # Same params since user declined different params
        assert seg_kw2["seg_type"] == "morph"
        assert seg_kw2["scale"] == 5.0

    def test_different_seg_params(self):
        """Verify seg_kw2 differs when user chooses different params."""
        import numpy as np
        import evie.img_seg as _img_seg_mod

        bnd1 = [np.random.rand(50, 2) for _ in range(4)]
        labels1 = ["original"] * 4
        bnd2 = [np.random.rand(50, 2) for _ in range(3)]

        seg_kw = dict(seg_type="morph", scale=5.0, min_arc=5.0,
                      tol_int=1e-8, check_criteria=True, sub_reg=None,
                      min_area=0.0)

        from evie.img_seg import SegParams
        img_params = SegParams(**seg_kw)

        new_seg_kw = dict(seg_type="watershed", scale=3.0, min_arc=10.0,
                          tol_int=1e-8, check_criteria=True, sub_reg=None)

        def mock_preview(console, img_dir, kw):
            return kw, None, None, None, [], 0

        with patch("evie.workflows.mmd_g2_image.prompt_data_directory",
                   return_value="/data/second_dir"), \
             patch("evie.workflows.mmd_g2_image.validate_input_dir",
                   side_effect=_accept_any_dir), \
             patch("rich.prompt.Confirm.ask",
                   return_value=True), \
             patch("evie.workflows.mmd_g2_image.prompt_seg_params",
                   return_value=new_seg_kw), \
             patch("evie.preview.preview_seg_loop", side_effect=mock_preview), \
             patch.object(_img_seg_mod, "import_and_segment",
                          return_value=(bnd2, ["second_dir"] * 3, [])):

            from evie.workflows.mmd_g2_image import _recover_second_directory
            console = MagicMock()
            X1, X2, lbl, dir2, seg_kw2 = _recover_second_directory(
                console, "/data", bnd1, labels1, img_params, [], seg_kw,
            )

        assert len(X2) == 3
        assert seg_kw2["seg_type"] == "watershed"
        assert seg_kw2["scale"] == 3.0
