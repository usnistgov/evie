"""Phase 2 — EVIE integration tests for the keep_border feature.

Covers validation, defaults, the workflow-level border-tag computation
(``compute_border_tags``, including crop handling), save serialization of the
SST tag arrays, and the help glossary entries.
"""

import numpy as np
import pytest

from evie.img_seg.segmentation import SegParams
from evie.validation import validate_seg_params
from evie.workflows import default_seg_kw, compute_border_tags


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

class TestValidation:
    def test_keep_border_bool_ok(self):
        validate_seg_params({"keep_border": True})
        validate_seg_params({"keep_border": False})

    def test_keep_border_non_bool_rejected(self):
        with pytest.raises(ValueError):
            validate_seg_params({"keep_border": "yes"})

    def test_frame_frac_warn_in_range(self):
        validate_seg_params({"frame_frac_warn": 0.0})
        validate_seg_params({"frame_frac_warn": 1.0})

    def test_frame_frac_warn_out_of_range(self):
        with pytest.raises(ValueError):
            validate_seg_params({"frame_frac_warn": 1.5})
        with pytest.raises(ValueError):
            validate_seg_params({"frame_frac_warn": -0.1})


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

class TestDefaults:
    def test_default_seg_kw_carries_flag(self):
        d = default_seg_kw()
        assert d["keep_border"] is False
        assert d["frame_frac_warn"] == pytest.approx(0.15)


# ---------------------------------------------------------------------------
# compute_border_tags (workflow-level, from img_info + sub_reg)
# ---------------------------------------------------------------------------

class TestComputeBorderTags:
    def _info(self, img_shape, boundaries):
        from evie.img_seg.image_io import ImageInfo
        return ImageInfo(
            img=np.zeros(img_shape, dtype=np.uint8),
            boundaries=boundaries, dx=0.0, dy=0.0,
            label="g", name="x", method_used="mask",
        )

    def test_interior_vs_edge(self):
        size = 200
        interior = np.array([[60, 40], [140, 40], [140, 160], [60, 160], [60, 40]], float)
        edge = np.array([[70, 0], [130, 0], [130, 60], [70, 60], [70, 0]], float)  # y=0
        info = self._info((size, size), [interior, edge])
        touches, fracs = compute_border_tags([info], SegParams(keep_border=True))
        assert touches.tolist() == [False, True]
        assert fracs[0] == pytest.approx(0.0)
        assert fracs[1] > 0.0

    def test_alignment_across_multiple_images(self):
        size = 200
        interior = np.array([[60, 40], [140, 40], [140, 160], [60, 160], [60, 40]], float)
        edge = np.array([[70, 0], [130, 0], [130, 60], [70, 60], [70, 0]], float)
        infos = [self._info((size, size), [interior]),
                 self._info((size, size), [edge, interior])]
        touches, _ = compute_border_tags(infos, SegParams(keep_border=True))
        # order == concatenation of img_info boundaries
        assert touches.tolist() == [False, True, False]

    def test_respects_sub_reg(self):
        # x up to 99: interior to a 400-px image, but on the right frame of a
        # 100-px crop. Confirms tags use the cropped extent, not img.shape.
        bnd = np.array([[99, 10], [99, 50], [80, 50], [80, 10], [99, 10]], float)
        info = self._info((400, 400), [bnd])
        t0, _ = compute_border_tags([info], SegParams(keep_border=True))
        assert t0.tolist() == [False]
        t1, _ = compute_border_tags(
            [info], SegParams(keep_border=True, sub_reg=((0, 100), (0, 100)))
        )
        assert t1.tolist() == [True]


# ---------------------------------------------------------------------------
# Save serialization of the SST tag arrays
# ---------------------------------------------------------------------------

class TestSaveSerialization:
    def _sst(self, touches=None, fracs=None):
        from evie.planar_curves.sst_result import SSTResult
        N, n_re, p = 4, 5, 2
        return SSTResult(
            Xre=np.zeros((n_re, p, N)), b=np.zeros((N, p)),
            Xstnd=np.zeros((n_re, p, N)), P=np.zeros((p, p, N)),
            evals=np.zeros((N, p)),
            touches_border=touches, frame_frac=fracs,
        )

    def test_fields_registered(self):
        from evie.save import _SST_FIELDS
        assert "touches_border" in _SST_FIELDS
        assert "frame_frac" in _SST_FIELDS

    def test_serialize_includes_tags(self):
        from evie.save import _serialize_sst
        sst = self._sst(
            touches=np.array([True, False, True, False]),
            fracs=np.array([0.3, 0.0, 0.2, 0.0]),
        )
        d = _serialize_sst(sst)
        assert "touches_border" in d and "frame_frac" in d
        np.testing.assert_array_equal(d["touches_border"], [True, False, True, False])

    def test_serialize_omits_tags_when_none(self):
        from evie.save import _serialize_sst
        d = _serialize_sst(self._sst())  # tags None (keep_border off)
        assert "touches_border" not in d
        assert "frame_frac" not in d


# ---------------------------------------------------------------------------
# Help glossary
# ---------------------------------------------------------------------------

class TestHelpGlossary:
    def test_glossary_has_border_terms(self):
        from evie.help import get
        assert get("keep_border") is not None
        assert get("touches_border") is not None
        assert get("frame_frac").id == "touches_border"      # alias


# ---------------------------------------------------------------------------
# Loaded-results plot menu: border-highlight option
# ---------------------------------------------------------------------------

class TestLoadedPlotOption:
    def test_border_option_present_with_tags(self):
        from evie.load_display import _build_loaded_g2_plot_options
        data = {
            "touches_border": np.array([True, False, True]),
            "Xapprx": np.zeros((5, 2, 3)),
        }
        titles = [o[0] for o in _build_loaded_g2_plot_options(data)]
        assert any("Border-touching" in t for t in titles)

    def test_border_option_absent_without_tags(self):
        from evie.load_display import _build_loaded_g2_plot_options
        data = {"Xapprx": np.zeros((5, 2, 3))}
        titles = [o[0] for o in _build_loaded_g2_plot_options(data)]
        assert not any("Border-touching" in t for t in titles)
