"""
Dashboard-side EBSD integration: modality reporting and categorical rendering.

No ``[ebsd]`` extra needed — these cover the dispatch and drawing rules, not the
orientation algebra.
"""

import numpy as np
import pytest

from evie.engine.store import _LABEL_HUES, _label_map_png
from evie.gui.api_common import _ALL_EXTS, _EBSD_EXTS, _count_images, _dataset_modality


class TestDatasetModality:

    def test_ebsd_directory_is_counted(self, tmp_path):
        """Counting only image extensions hid EBSD datasets entirely.

        ``_describe_dataset`` drops directories reporting zero images, so an
        undercount here does not degrade gracefully — the dataset vanishes from
        the picker with no error anywhere.
        """
        (tmp_path / "a.ctf").write_text("x")
        (tmp_path / "b.ang").write_text("x")
        assert _count_images(tmp_path) == 2
        assert _dataset_modality(tmp_path) == "ebsd"

    def test_grayscale_directory_unchanged(self, tmp_path):
        (tmp_path / "a.png").write_text("x")
        (tmp_path / "b.tif").write_text("x")
        assert _count_images(tmp_path) == 2
        assert _dataset_modality(tmp_path) == "grayscale"

    def test_nested_ensembles_are_counted(self, tmp_path):
        (tmp_path / "def").mkdir()
        (tmp_path / "undef").mkdir()
        (tmp_path / "def" / "a.ctf").write_text("x")
        (tmp_path / "undef" / "b.ctf").write_text("x")
        assert _count_images(tmp_path) == 2
        assert _dataset_modality(tmp_path) == "ebsd"

    def test_mixed_is_reported_not_raised(self, tmp_path):
        """The picker must be able to *show* a mixed dataset and explain it.

        Raising here would break listing the whole data root because one
        directory is malformed; the run still refuses via MixedModalityError.
        """
        (tmp_path / "a.png").write_text("x")
        (tmp_path / "b.ctf").write_text("x")
        assert _dataset_modality(tmp_path) == "mixed"

    def test_empty_directory_is_grayscale(self, tmp_path):
        assert _dataset_modality(tmp_path) == "grayscale"

    def test_extension_sets_are_shared_not_recopied(self):
        """api_common imports the sets; it used to keep a third handwritten copy."""
        from evie.img_seg.image_io import _ALL_EXTS as canon_all
        from evie.img_seg.image_io import _EBSD_EXTS as canon_ebsd
        assert _ALL_EXTS is canon_all
        assert _EBSD_EXTS is canon_ebsd


class TestLabelMapRendering:

    @staticmethod
    def checkerboard(n=8, block=4):
        lab = np.zeros((n * block, n * block), dtype=int)
        for i in range(n):
            for j in range(n):
                lab[i * block:(i + 1) * block, j * block:(j + 1) * block] = i * n + j + 1
        return lab

    def decode(self, png):
        import io

        from PIL import Image
        return np.array(Image.open(io.BytesIO(png)).convert("RGB"))

    def test_renders_rgb_not_greyscale(self):
        """Grain IDs are categorical; a grey ramp over them invents an order."""
        rgb = self.decode(_label_map_png(self.checkerboard()))
        assert rgb.ndim == 3 and rgb.shape[2] == 3
        flat = rgb.reshape(-1, 3)
        assert not np.all(flat[:, 0] == flat[:, 1]), "output is greyscale"

    def test_no_two_adjacent_grains_share_a_hue(self):
        """The whole point of the colouring: every boundary must be visible."""
        lab = self.checkerboard()
        rgb = self.decode(_label_map_png(lab))
        for a, b, ra, rb in (
            (lab[:, :-1], lab[:, 1:], rgb[:, :-1], rgb[:, 1:]),
            (lab[:-1, :], lab[1:, :], rgb[:-1, :], rgb[1:, :]),
        ):
            differing = (a != b) & (a > 0) & (b > 0)
            collide = (ra == rb).all(axis=2) & differing
            assert collide.sum() == 0, f"{collide.sum()} adjacent pixels share a hue"

    def test_label_zero_is_distinct_from_every_grain_hue(self):
        lab = np.zeros((8, 8), dtype=int)
        lab[2:6, 2:6] = 1
        rgb = self.decode(_label_map_png(lab))
        assert tuple(rgb[0, 0]) not in {tuple(h) for h in _LABEL_HUES}
        assert tuple(rgb[4, 4]) in {tuple(h) for h in _LABEL_HUES}

    def test_uses_only_the_validated_palette(self):
        rgb = self.decode(_label_map_png(self.checkerboard()))
        used = {tuple(c) for c in rgb.reshape(-1, 3)}
        allowed = {tuple(h) for h in _LABEL_HUES} | {(0x2a, 0x2a, 0x2a)}
        assert used <= allowed, f"unexpected colours: {used - allowed}"

    def test_downscale_does_not_fabricate_colours(self):
        """NEAREST only — interpolating labels would blend into non-grain hues."""
        lab = self.checkerboard(n=16, block=40)      # 640 px, forces a resize
        rgb = self.decode(_label_map_png(lab, max_px=100))
        used = {tuple(c) for c in rgb.reshape(-1, 3)}
        allowed = {tuple(h) for h in _LABEL_HUES} | {(0x2a, 0x2a, 0x2a)}
        assert used <= allowed, f"resampling invented colours: {used - allowed}"

    def test_rejects_non_2d_input(self):
        with pytest.raises(ValueError, match="2-D"):
            _label_map_png(np.zeros((4, 4, 3), dtype=int))

    def test_empty_label_map_renders(self):
        rgb = self.decode(_label_map_png(np.zeros((4, 4), dtype=int)))
        assert rgb.shape == (4, 4, 3)


class TestSegParamsCarryEbsdFields:

    def test_defaults_match_ebsd_params(self):
        """SegParams is the transport; EBSDParams is the consumer.

        Divergent defaults would mean the dashboard silently runs something
        other than what `reconstruct_grains()` does by default.
        """
        pytest.importorskip("orix")
        from evie.ebsd import EBSDParams
        from evie.img_seg import SegParams
        sp, ep = SegParams(), EBSDParams()
        for f in ("misorientation_threshold", "min_pixels", "ci_floor",
                  "phase", "two_pass", "drop_irregular"):
            assert getattr(sp, f) == getattr(ep, f), f"default mismatch on {f}"

    def test_validation_accepts_the_ebsd_block(self):
        from evie.validation import validate_seg_params
        validate_seg_params({
            "misorientation_threshold": 15.0, "min_pixels": 25,
            "ci_floor": 0.1, "phase": 1, "two_pass": True,
            "drop_irregular": False,
        })

    @pytest.mark.parametrize("params,msg", [
        ({"misorientation_threshold": 0}, "misorientation_threshold"),
        ({"misorientation_threshold": 180}, "misorientation_threshold"),
        ({"min_pixels": 0}, "min_pixels"),
        ({"min_pixels": 1.5}, "min_pixels"),
        ({"phase": 0}, "phase"),
        ({"two_pass": "yes"}, "two_pass"),
    ])
    def test_validation_rejects_bad_ebsd_values(self, params, msg):
        from evie.validation import validate_seg_params
        with pytest.raises(ValueError, match=msg):
            validate_seg_params(params)
