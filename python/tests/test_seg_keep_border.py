"""Phase 0 (tests-first) executable spec for the ``keep_border`` feature.

These tests encode the INTENDED behavior and were written to FAIL until the
implementation landed:

  * ``SegParams.keep_border`` / ``frame_frac_warn`` fields
  * ``grey_seg`` keeping frame-touching shapes (closed, via pad-and-trace) when
    the flag is on, and an opt-in ``return_meta`` 4th output carrying per-contour
    ``touches_border`` / ``frame_frac`` tags
  * a frame-fraction warning for heavily-clipped shapes
  * ``import_and_segment`` opt-in ``return_meta`` 4th output (per-boundary tags)
  * ``SSTResult`` carrying the tags and pruning them aligned in ``subset``

The default (``keep_border=False``) path must stay byte-for-byte unchanged, so
the back-compat signature tests should keep passing throughout.
"""

import warnings

import numpy as np
import pytest

pytest.importorskip("skimage")  # grey_seg / import_and_segment need scikit-image

from evie.img_seg.segmentation import grey_seg, SegParams


# ---------------------------------------------------------------------------
# Synthetic fixtures (binary so 'mask' segmentation is deterministic)
# ---------------------------------------------------------------------------

def _interior_rect(size=200):
    """White rect fully inside the frame (touches no edge)."""
    img = np.zeros((size, size), dtype=np.uint8)
    img[40:160, 60:140] = 255
    return img


def _edge_rect(size=200):
    """White rect flush against the TOP border (touches row 0)."""
    img = np.zeros((size, size), dtype=np.uint8)
    img[0:60, 70:130] = 255
    return img


def _mask_params(**kw):
    """Deterministic binary-mask segmentation params."""
    base = dict(seg_type='mask', scale=3.0)
    base.update(kw)
    return SegParams(**base)


def _polygon_area(c):
    x, y = c[:, 0], c[:, 1]
    return 0.5 * np.abs(np.dot(x[:-1], y[1:]) - np.dot(x[1:], y[:-1])
                        + x[-1] * y[0] - x[0] * y[-1])


def _largest(boundaries):
    return max(boundaries, key=len)


# ---------------------------------------------------------------------------
# SegParams fields
# ---------------------------------------------------------------------------

class TestSegParamsKeepBorder:
    def test_keep_border_defaults_false(self):
        p = SegParams()
        assert p.keep_border is False
        assert p.frame_frac_warn == pytest.approx(0.15)

    def test_keep_border_settable(self):
        p = SegParams(keep_border=True, frame_frac_warn=0.3)
        assert p.keep_border is True
        assert p.frame_frac_warn == pytest.approx(0.3)


# ---------------------------------------------------------------------------
# Keep / drop behavior + frame-hugging closure + offset correctness
# ---------------------------------------------------------------------------

class TestKeepBorderSegmentation:
    def test_edge_shape_dropped_by_default(self):
        boundaries, _, _ = grey_seg(_edge_rect(), _mask_params())
        assert len(boundaries) == 0  # cleared by clear_border (current behavior)

    def test_edge_shape_kept_when_flag_on(self):
        boundaries, _, _ = grey_seg(_edge_rect(), _mask_params(keep_border=True))
        assert len(boundaries) >= 1
        # must be closed (first == last) so critEnsemble / SST accept it
        b = _largest(boundaries)
        assert np.allclose(b[0], b[-1])

    def test_kept_contour_within_original_extent(self):
        """Pad offset must be removed — coords align to the original image,
        not shifted +1 by the 1-px pad."""
        size = 200
        boundaries, _, _ = grey_seg(_edge_rect(size), _mask_params(keep_border=True))
        b = np.vstack(boundaries)
        assert b.min() >= -1.0
        assert b[:, 0].max() <= size
        assert b[:, 1].max() <= size

    def test_interior_geometry_matches_with_flag(self):
        """An interior shape is unaffected by the flag; bounding box matches to
        sub-pixel (catches an un-removed +1 pad offset)."""
        b_off = _largest(grey_seg(_interior_rect(), _mask_params())[0])
        b_on = _largest(grey_seg(_interior_rect(), _mask_params(keep_border=True))[0])
        np.testing.assert_allclose(b_off.min(0), b_on.min(0), atol=0.6)
        np.testing.assert_allclose(b_off.max(0), b_on.max(0), atol=0.6)
        assert _polygon_area(b_on) == pytest.approx(_polygon_area(b_off), rel=0.02)


# ---------------------------------------------------------------------------
# Per-contour tags via opt-in return_meta
# ---------------------------------------------------------------------------

class TestBorderTags:
    def test_default_signature_is_three_tuple(self):
        result = grey_seg(_interior_rect(), _mask_params())
        assert len(result) == 3  # back-compat: (boundaries, dx, dy)

    def test_return_meta_interior(self):
        boundaries, _dx, _dy, meta = grey_seg(
            _interior_rect(), _mask_params(keep_border=True), return_meta=True
        )
        assert len(meta.touches_border) == len(boundaries)
        assert len(meta.frame_frac) == len(boundaries)
        assert not np.any(meta.touches_border)
        np.testing.assert_allclose(meta.frame_frac, 0.0, atol=1e-9)

    def test_return_meta_edge(self):
        boundaries, _dx, _dy, meta = grey_seg(
            _edge_rect(), _mask_params(keep_border=True), return_meta=True
        )
        assert len(boundaries) >= 1
        assert np.any(meta.touches_border)
        assert np.max(meta.frame_frac) > 0.0


# ---------------------------------------------------------------------------
# Frame-fraction warning
# ---------------------------------------------------------------------------

class TestFrameFractionWarning:
    def test_warns_on_heavily_clipped(self):
        with pytest.warns(UserWarning, match="(?i)frame"):
            grey_seg(_edge_rect(), _mask_params(keep_border=True))

    def test_no_frame_warning_when_threshold_high(self):
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            grey_seg(_edge_rect(), _mask_params(keep_border=True, frame_frac_warn=0.99))
        assert not any("frame" in str(w.message).lower() for w in rec)

    def test_no_frame_warning_for_interior(self):
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            grey_seg(_interior_rect(), _mask_params(keep_border=True))
        assert not any("frame" in str(w.message).lower() for w in rec)


# ---------------------------------------------------------------------------
# import_and_segment opt-in 4th output (per-boundary tag arrays)
# ---------------------------------------------------------------------------

class TestImportAndSegmentMeta:
    def _write(self, tmp_path):
        from skimage.io import imsave
        imsave(str(tmp_path / "interior.png"), _interior_rect(), check_contrast=False)
        imsave(str(tmp_path / "edge.png"), _edge_rect(), check_contrast=False)

    def test_default_signature_three_tuple(self, tmp_path):
        from evie.img_seg.image_io import import_and_segment
        self._write(tmp_path)
        result = import_and_segment(str(tmp_path), _mask_params())
        assert len(result) == 3

    def test_return_meta_aligned_with_boundaries(self, tmp_path):
        from evie.img_seg.image_io import import_and_segment
        self._write(tmp_path)
        bnd, labels, info, meta = import_and_segment(
            str(tmp_path), _mask_params(keep_border=True), return_meta=True
        )
        assert len(meta.touches_border) == len(bnd)
        assert len(meta.frame_frac) == len(bnd)
        assert np.any(meta.touches_border)  # the edge image contributes one


# ---------------------------------------------------------------------------
# SSTResult carries the tags and prunes them aligned in subset()
# ---------------------------------------------------------------------------

class TestSSTTagAlignment:
    def _toy_sst(self, touches):
        from evie.planar_curves.sst_result import SSTResult
        touches = np.asarray(touches, dtype=bool)
        N = touches.size
        n_re, p = 6, 2
        rng = np.random.RandomState(0)
        return SSTResult(
            Xre=rng.rand(n_re, p, N),
            b=rng.rand(N, p),
            Xstnd=rng.rand(n_re, p, N),
            P=rng.rand(p, p, N),
            evals=rng.rand(N, p),
            touches_border=touches,
            frame_frac=touches.astype(float) * 0.5,
        )

    def test_sstresult_carries_tags(self):
        sst = self._toy_sst([True, False, False, True, False])
        assert sst.touches_border.shape == (5,)
        assert sst.frame_frac.shape == (5,)

    def test_subset_prunes_tags_aligned(self):
        sst = self._toy_sst([True, False, False, True, False])
        keep = np.array([True, True, False, True, False])
        sub = sst.subset(keep)
        assert sub.Xstnd.shape[2] == 3
        np.testing.assert_array_equal(sub.touches_border, sst.touches_border[keep])
        np.testing.assert_array_equal(sub.frame_frac, sst.frame_frac[keep])
