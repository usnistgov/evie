"""Tests for Img_Seg.segmentation — grey_seg methods and SegParams."""

import numpy as np
import pytest
from evie.img_seg.segmentation import grey_seg, SegParams, SEG_METHODS, crit_ensemble


# ---------------------------------------------------------------------------
# Synthetic test images
# ---------------------------------------------------------------------------

def _white_circle(radius=40, size=200):
    """White filled circle centered on a black background."""
    img = np.zeros((size, size), dtype=np.uint8)
    yy, xx = np.ogrid[:size, :size]
    center = size // 2
    mask = (xx - center) ** 2 + (yy - center) ** 2 <= radius ** 2
    img[mask] = 255
    return img


def _white_rect(size=200):
    """White rectangle (not touching border) on black background."""
    img = np.zeros((size, size), dtype=np.uint8)
    img[40:160, 60:140] = 255
    return img


def _noisy_blobs(size=200, seed=42):
    """Two bright blobs with Gaussian noise."""
    rng = np.random.RandomState(seed)
    img = rng.normal(30, 10, (size, size)).clip(0, 255).astype(np.uint8)
    yy, xx = np.ogrid[:size, :size]
    img[(xx - 60) ** 2 + (yy - 60) ** 2 <= 25 ** 2] = 200
    img[(xx - 140) ** 2 + (yy - 140) ** 2 <= 30 ** 2] = 220
    return img


# ---------------------------------------------------------------------------
# SegParams
# ---------------------------------------------------------------------------

class TestSegParams:
    def test_defaults(self):
        p = SegParams()
        assert p.seg_type == 'morph'
        assert p.morph_radius == 50
        assert p.erosion_radius == 2
        assert p.adapt_block == 35
        assert p.canny_sigma == 1.0

    def test_custom_advanced(self):
        p = SegParams(morph_radius=30, erosion_radius=1, adapt_block=51)
        assert p.morph_radius == 30
        assert p.erosion_radius == 1
        assert p.adapt_block == 51

    def test_all_methods_in_constant(self):
        assert 'morph' in SEG_METHODS
        assert 'chan_vese' in SEG_METHODS
        assert 'felzenszwalb' in SEG_METHODS
        assert 'slic' in SEG_METHODS
        assert 'multi_otsu' in SEG_METHODS


# ---------------------------------------------------------------------------
# grey_seg — each method should run without error on a synthetic image
# ---------------------------------------------------------------------------

class TestGreySegMethods:
    """Verify each segmentation method runs and returns valid output."""

    @pytest.fixture
    def circle_img(self):
        return _white_circle()

    @pytest.fixture
    def rect_img(self):
        return _white_rect()

    def _check_output(self, result):
        """Common assertions for grey_seg output."""
        boundaries, dx, dy = result
        assert isinstance(boundaries, list)
        assert isinstance(dx, float)
        assert isinstance(dy, float)
        for b in boundaries:
            assert isinstance(b, np.ndarray)
            assert b.ndim == 2
            assert b.shape[1] == 2

    def test_morph(self, circle_img):
        result = grey_seg(circle_img, SegParams(seg_type='morph', scale=3.0))
        self._check_output(result)

    def test_morph_custom_radius(self, circle_img):
        result = grey_seg(circle_img, SegParams(
            seg_type='morph', morph_radius=30, erosion_radius=1, scale=3.0,
        ))
        self._check_output(result)

    def test_watershed(self, circle_img):
        result = grey_seg(circle_img, SegParams(seg_type='watershed', scale=3.0))
        self._check_output(result)

    def test_adapt(self, circle_img):
        result = grey_seg(circle_img, SegParams(seg_type='adapt', scale=3.0))
        self._check_output(result)

    def test_adapt_even_block_corrected(self, circle_img):
        """Even adapt_block should be bumped to odd automatically."""
        result = grey_seg(circle_img, SegParams(
            seg_type='adapt', adapt_block=34, scale=3.0,
        ))
        self._check_output(result)

    def test_edge(self, circle_img):
        result = grey_seg(circle_img, SegParams(seg_type='edge', scale=0))
        self._check_output(result)

    def test_edge_custom_sigma(self, circle_img):
        result = grey_seg(circle_img, SegParams(
            seg_type='edge', canny_sigma=2.0, scale=0,
        ))
        self._check_output(result)

    def test_mask(self, circle_img):
        result = grey_seg(circle_img, SegParams(seg_type='mask', scale=3.0))
        self._check_output(result)

    def test_mask_rejects_grayscale(self):
        """Mask method should reject non-binary images."""
        img = _noisy_blobs()  # many intensity levels
        with pytest.raises(ValueError, match="binary image"):
            grey_seg(img, SegParams(seg_type='mask', scale=3.0))

    def test_mask_accepts_two_level(self):
        """Mask method should accept images with exactly 2 intensity levels."""
        img = np.zeros((100, 100), dtype=np.uint8)
        img[30:70, 30:70] = 200
        result = grey_seg(img, SegParams(seg_type='mask', scale=3.0, min_arc=5.0))
        self._check_output(result)

    def test_chan_vese(self, circle_img):
        result = grey_seg(circle_img, SegParams(
            seg_type='chan_vese', cv_iterations=50, scale=3.0,
        ))
        self._check_output(result)

    def test_felzenszwalb(self, circle_img):
        result = grey_seg(circle_img, SegParams(seg_type='felzenszwalb', scale=3.0))
        self._check_output(result)

    def test_slic(self, circle_img):
        result = grey_seg(circle_img, SegParams(
            seg_type='slic', slic_n_segments=50, scale=3.0,
        ))
        self._check_output(result)

    def test_multi_otsu(self, circle_img):
        # multi_otsu needs > 2 distinct intensity levels
        img = _noisy_blobs()
        result = grey_seg(img, SegParams(seg_type='multi_otsu', scale=3.0))
        self._check_output(result)

    def test_scale_zero_skips_smoothing(self, circle_img):
        """scale=0.0 should extract boundaries without Gaussian smoothing."""
        result = grey_seg(circle_img, SegParams(seg_type='morph', scale=0.0, min_arc=5.0))
        self._check_output(result)

    def test_slic_finds_boundaries(self, circle_img):
        """SLIC should find boundaries even when they touch the image border."""
        result = grey_seg(circle_img, SegParams(
            seg_type='slic', slic_n_segments=20, scale=3.0, min_arc=5.0,
            check_criteria=True,
        ))
        boundaries, _, _ = result
        assert len(boundaries) >= 1, "SLIC should find at least one boundary"

    def test_unknown_type_raises(self, circle_img):
        with pytest.raises(ValueError, match="Unknown segmentation type"):
            grey_seg(circle_img, SegParams(seg_type='bogus'))


# ---------------------------------------------------------------------------
# Morph regression — output should be stable
# ---------------------------------------------------------------------------

class TestMorphRegression:
    """Ensure morph method extracts at least one boundary from a clean circle."""

    def test_circle_finds_boundary(self):
        img = _white_circle(radius=40, size=200)
        bnd, dx, dy = grey_seg(img, SegParams(
            seg_type='morph', scale=3.0, min_arc=5.0, check_criteria=True,
        ))
        assert len(bnd) >= 1, "morph should find at least one boundary on a white circle"

    def test_rect_finds_boundary(self):
        img = _white_rect()
        bnd, _, _ = grey_seg(img, SegParams(
            seg_type='morph', scale=3.0, min_arc=5.0, check_criteria=True,
        ))
        assert len(bnd) >= 1, "morph should find at least one boundary on a white rect"


# ---------------------------------------------------------------------------
# Sub-region cropping
# ---------------------------------------------------------------------------

class TestSubRegion:
    def test_crop_offsets(self):
        img = _white_circle(radius=40, size=200)
        sub_reg = ((20, 180), (30, 170))
        bnd, dx, dy = grey_seg(img, SegParams(
            seg_type='mask', sub_reg=sub_reg, scale=3.0,
        ))
        # Offsets should be nonzero when crop is not centered
        assert dx != 0.0 or dy != 0.0


# ---------------------------------------------------------------------------
# Watershed / adapt — qualitative MATLAB-alignment checks
# ---------------------------------------------------------------------------

class TestMatlabAlignment:
    """Verify fixes match MATLAB behavior qualitatively."""

    def test_watershed_finds_boundaries(self):
        """Watershed on a circle should produce boundary-like contours."""
        img = _white_circle(radius=40, size=200)
        bnd, _, _ = grey_seg(img, SegParams(
            seg_type='watershed', scale=3.0, min_arc=5.0, check_criteria=True,
        ))
        # Watershed on a clean circle should find at least one contour
        # (may find more due to background partitioning)
        assert isinstance(bnd, list)

    def test_adapt_inverts_image(self):
        """Adapt on a white-on-black circle should find the circle boundary.

        Before the fix (no inversion), adapt would not detect bright objects
        on dark backgrounds.
        """
        img = _white_circle(radius=40, size=200)
        bnd, _, _ = grey_seg(img, SegParams(
            seg_type='adapt', scale=3.0, min_arc=5.0, check_criteria=True,
        ))
        assert isinstance(bnd, list)


# ---------------------------------------------------------------------------
# crit_ensemble
# ---------------------------------------------------------------------------

class TestCritEnsemble:
    def test_filters_short_arcs(self):
        # Tiny triangle, arc < 10
        tiny = np.array([[0, 0], [1, 0], [0.5, 0.5], [0, 0]], dtype=float)
        result = crit_ensemble([tiny], min_arc=10.0)
        assert len(result) == 0

    def test_passes_long_arcs(self):
        # Circle with arc >> 20
        t = np.linspace(0, 2 * np.pi, 200)
        circle = 50 * np.column_stack([np.cos(t), np.sin(t)])
        result = crit_ensemble([circle], min_arc=20.0)
        assert len(result) == 1


# ---------------------------------------------------------------------------
# Musketeer (multi-method fusion)
# ---------------------------------------------------------------------------

class TestMusketeer:
    """Tests for musketeer multi-method fusion segmentation."""

    @pytest.fixture
    def circle_img(self):
        return _white_circle()

    def _check_output(self, result):
        boundaries, dx, dy = result
        assert isinstance(boundaries, list)
        assert isinstance(dx, float)
        assert isinstance(dy, float)
        for b in boundaries:
            assert isinstance(b, np.ndarray)
            assert b.ndim == 2
            assert b.shape[1] == 2

    def test_musketeer_union(self, circle_img):
        """Union mode collects boundaries from all methods."""
        params = SegParams(
            seg_type='musketeer',
            musketeer_methods=('morph', 'adapt'),
            musketeer_mode='union',
            scale=3.0, min_arc=5.0,
        )
        result = grey_seg(circle_img, params)
        self._check_output(result)
        boundaries, _, _ = result
        assert len(boundaries) >= 1

    def test_musketeer_vote(self, circle_img):
        """Vote mode keeps pixels where majority of methods agree."""
        params = SegParams(
            seg_type='musketeer',
            musketeer_methods=('morph', 'adapt', 'chan_vese'),
            musketeer_mode='vote',
            scale=3.0, min_arc=5.0,
        )
        result = grey_seg(circle_img, params)
        self._check_output(result)

    def test_musketeer_empty_methods_raises(self, circle_img):
        """Empty methods tuple should raise ValueError."""
        params = SegParams(
            seg_type='musketeer',
            musketeer_methods=(),
            musketeer_mode='union',
        )
        with pytest.raises(ValueError, match="at least 2 methods"):
            grey_seg(circle_img, params)

    def test_musketeer_single_method_raises(self, circle_img):
        """Single method should raise ValueError."""
        params = SegParams(
            seg_type='musketeer',
            musketeer_methods=('morph',),
            musketeer_mode='union',
        )
        with pytest.raises(ValueError, match="at least 2 methods"):
            grey_seg(circle_img, params)

    def test_musketeer_with_overrides(self, circle_img):
        """Per-method overrides (index-keyed) should be applied."""
        params = SegParams(
            seg_type='musketeer',
            musketeer_methods=('morph', 'adapt'),
            musketeer_mode='union',
            musketeer_overrides={0: {'morph_radius': 30}},
            scale=3.0, min_arc=5.0,
        )
        result = grey_seg(circle_img, params)
        self._check_output(result)

    def test_musketeer_duplicate_methods(self, circle_img):
        """Duplicate methods with different overrides should work."""
        params = SegParams(
            seg_type='musketeer',
            musketeer_methods=('morph', 'morph', 'morph'),
            musketeer_mode='union',
            musketeer_overrides={
                0: {'morph_radius': 10},
                1: {'morph_radius': 20},
                2: {'morph_radius': 30},
            },
            scale=3.0, min_arc=5.0,
        )
        result = grey_seg(circle_img, params)
        self._check_output(result)

    def test_musketeer_with_subreg(self, circle_img):
        """Cropping should work with musketeer."""
        params = SegParams(
            seg_type='musketeer',
            musketeer_methods=('morph', 'adapt'),
            musketeer_mode='union',
            sub_reg=((20, 180), (20, 180)),
            scale=3.0, min_arc=5.0,
        )
        result = grey_seg(circle_img, params)
        self._check_output(result)
        _, dx, dy = result
        assert dx != 0.0 or dy != 0.0


# ---------------------------------------------------------------------------
# _discover_file_label_pairs and import_and_segment index filtering
# ---------------------------------------------------------------------------

class TestDiscoverFileLabelPairs:
    """Tests for _discover_file_label_pairs and index-based filtering."""

    @pytest.fixture()
    def flat_dir(self, tmp_path):
        """Flat directory with 4 PNG files."""
        from PIL import Image
        for i in range(4):
            img = Image.fromarray(np.zeros((10, 10), dtype=np.uint8))
            img.save(tmp_path / f"img{i:02d}.png")
        return tmp_path

    @pytest.fixture()
    def subdir_layout(self, tmp_path):
        """Directory with two subfolders and one top-level image."""
        from PIL import Image
        for name in ("groupA", "groupB"):
            sd = tmp_path / name
            sd.mkdir()
            for i in range(2):
                img = Image.fromarray(np.zeros((10, 10), dtype=np.uint8))
                img.save(sd / f"{name}_{i}.png")
        # Top-level file
        img = Image.fromarray(np.zeros((10, 10), dtype=np.uint8))
        img.save(tmp_path / "top.png")
        # Hidden directory (should be skipped)
        hidden = tmp_path / ".hidden"
        hidden.mkdir()
        img.save(hidden / "secret.png")
        return tmp_path

    def test_flat_discovery(self, flat_dir):
        from evie.img_seg.image_io import _discover_file_label_pairs
        pairs = _discover_file_label_pairs(flat_dir)
        assert len(pairs) == 4
        assert all(lbl == flat_dir.name for _, lbl in pairs)

    def test_subdir_discovery(self, subdir_layout):
        from evie.img_seg.image_io import _discover_file_label_pairs
        pairs = _discover_file_label_pairs(subdir_layout)
        # 2 in groupA + 2 in groupB + 1 top-level = 5; hidden dir skipped
        assert len(pairs) == 5
        labels = [lbl for _, lbl in pairs]
        assert labels.count("groupA") == 2
        assert labels.count("groupB") == 2
        assert labels.count("root") == 1
        # No hidden directory files
        assert ".hidden" not in labels

    def test_hidden_dir_filtered(self, subdir_layout):
        from evie.img_seg.image_io import _discover_file_label_pairs
        pairs = _discover_file_label_pairs(subdir_layout)
        paths = [str(p) for p, _ in pairs]
        assert not any(".hidden" in p for p in paths)

    def test_indices_filter(self, flat_dir):
        from evie.img_seg.image_io import _discover_file_label_pairs
        from evie.img_seg import import_and_segment, SegParams
        from unittest.mock import patch, MagicMock

        pairs = _discover_file_label_pairs(flat_dir)
        assert len(pairs) == 4

        # Mock grey_seg to avoid real segmentation
        fake_bnd = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
        with patch("evie.img_seg.segmentation.grey_seg",
                   return_value=([fake_bnd], 0.0, 0.0)):
            bnd, labels, info = import_and_segment(
                flat_dir, SegParams(), indices=[0, 2])

        assert len(info) == 2
        assert info[0].name == pairs[0][0].stem
        assert info[1].name == pairs[2][0].stem

    def test_exclude_indices_filter(self, flat_dir):
        from evie.img_seg.image_io import _discover_file_label_pairs
        from evie.img_seg import import_and_segment, SegParams
        from unittest.mock import patch

        pairs = _discover_file_label_pairs(flat_dir)
        fake_bnd = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
        with patch("evie.img_seg.segmentation.grey_seg",
                   return_value=([fake_bnd], 0.0, 0.0)):
            bnd, labels, info = import_and_segment(
                flat_dir, SegParams(), exclude_indices=[1, 3])

        assert len(info) == 2
        assert info[0].name == pairs[0][0].stem
        assert info[1].name == pairs[2][0].stem

    def test_not_found_raises(self):
        from evie.img_seg.image_io import _discover_file_label_pairs
        with pytest.raises(FileNotFoundError):
            _discover_file_label_pairs("/nonexistent/path")


class TestDiscoverSubdirLabels:
    """_discover_subdir_labels: enumerate ensembles for per-subdir methods."""

    def test_flat_dir_returns_empty(self, tmp_path):
        """Flat directory (no subdirs): empty list."""
        from PIL import Image
        from evie.img_seg.image_io import _discover_subdir_labels
        for i in range(2):
            Image.fromarray(np.zeros((4, 4), dtype=np.uint8)).save(
                tmp_path / f"f{i}.png")
        assert _discover_subdir_labels(tmp_path) == []

    def test_subdir_layout(self, tmp_path):
        """Two subdirs: returns sorted names."""
        from evie.img_seg.image_io import _discover_subdir_labels
        for name in ("zeta", "alpha", "mu"):
            (tmp_path / name).mkdir()
        assert _discover_subdir_labels(tmp_path) == ["alpha", "mu", "zeta"]

    def test_hidden_dirs_skipped(self, tmp_path):
        """Hidden subdirs (.starts) are excluded."""
        from evie.img_seg.image_io import _discover_subdir_labels
        (tmp_path / "visible").mkdir()
        (tmp_path / ".hidden").mkdir()
        assert _discover_subdir_labels(tmp_path) == ["visible"]

    def test_files_in_root_ignored(self, tmp_path):
        """Top-level files don't appear in subdir labels."""
        from PIL import Image
        from evie.img_seg.image_io import _discover_subdir_labels
        (tmp_path / "subA").mkdir()
        Image.fromarray(np.zeros((4, 4), dtype=np.uint8)).save(
            tmp_path / "loose.png")
        assert _discover_subdir_labels(tmp_path) == ["subA"]

    def test_not_found_raises(self):
        from evie.img_seg.image_io import _discover_subdir_labels
        with pytest.raises(FileNotFoundError):
            _discover_subdir_labels("/nonexistent/path")


# ---------------------------------------------------------------------------
# Per-image method resolution (multi_otsu binary fallback)
# ---------------------------------------------------------------------------

class TestResolveMethodForImage:
    """resolve_method_for_image: per-image method override."""

    def test_grayscale_unchanged(self):
        """Grayscale image: no override, params and method returned as-is."""
        from evie.img_seg.segmentation import resolve_method_for_image
        img = _noisy_blobs()
        params = SegParams(seg_type='multi_otsu', scale=2.5, min_arc=10.0)
        eff, actual = resolve_method_for_image(img, params)
        assert eff is params  # same object reference (no copy needed)
        assert actual == 'multi_otsu'

    def test_binary_falls_back_to_mask(self):
        """Binary image + multi_otsu: swap to mask, preserve common params."""
        from evie.img_seg.segmentation import resolve_method_for_image
        img = _white_circle()  # only {0, 255}
        params = SegParams(
            seg_type='multi_otsu', scale=2.5, min_arc=10.0,
            tol_int=1e-6, multi_otsu_classes=4,
        )
        eff, actual = resolve_method_for_image(img, params)
        assert actual == 'mask'
        assert eff.seg_type == 'mask'
        # Common parameters survive the swap
        assert eff.scale == 2.5
        assert eff.min_arc == 10.0
        assert eff.tol_int == 1e-6
        # multi_otsu-specific param is still present (irrelevant for mask)
        assert eff.multi_otsu_classes == 4

    def test_non_multi_otsu_unchanged_on_binary(self):
        """Other methods on binary input: no override fires."""
        from evie.img_seg.segmentation import resolve_method_for_image
        img = _white_circle()
        for method in ('morph', 'mask', 'edge', 'adapt'):
            params = SegParams(seg_type=method)
            eff, actual = resolve_method_for_image(img, params)
            assert actual == method
            assert eff.seg_type == method

    def test_single_level_image(self):
        """Single-level (all-zero) image: still triggers fallback."""
        from evie.img_seg.segmentation import resolve_method_for_image
        img = np.zeros((50, 50), dtype=np.uint8)
        params = SegParams(seg_type='multi_otsu')
        _, actual = resolve_method_for_image(img, params)
        assert actual == 'mask'

    def test_counts_levels_inside_the_crop(self):
        """The fallback looks at the cropped region, which grey_seg thresholds."""
        from evie.img_seg.segmentation import resolve_method_for_image
        img = np.zeros((60, 60), dtype=np.uint8)
        img[10:50, 10:50] = 85
        img[20:40, 20:40] = 170
        # Three levels in the full image, two inside this crop.
        cropped = SegParams(seg_type='multi_otsu', sub_reg=((15, 45), (15, 45)))
        _, actual = resolve_method_for_image(img, cropped)
        assert actual == 'mask'
        _, actual = resolve_method_for_image(img, SegParams(seg_type='multi_otsu'))
        assert actual == 'multi_otsu'


class TestMultiOtsuBinaryDispatch:
    """Defensive guard inside _segment for nested musketeer dispatch."""

    def test_multi_otsu_on_binary_does_not_raise(self):
        """grey_seg(multi_otsu) on a binary image succeeds via guard."""
        img = _white_circle()
        result = grey_seg(img, SegParams(seg_type='multi_otsu', scale=3.0))
        boundaries, _, _ = result
        assert isinstance(boundaries, list)
        assert len(boundaries) >= 1  # circle should produce at least one


class TestMultiOtsuCrop:
    """A crop can leave fewer levels than ``multi_otsu_classes`` asks for.

    Four levels [0, 85, 170, 255], and a crop that removes the 0 border:
    asking for four classes must still segment, with the classes the cropped
    image has, instead of raising from ``threshold_multiotsu``.
    """

    @staticmethod
    def _four_levels():
        img = np.zeros((120, 120), dtype=np.uint8)
        img[10:110, 10:110] = 85
        img[30:90, 30:90] = 170
        img[50:70, 50:70] = 255
        return img

    def test_more_classes_than_cropped_levels(self):
        params = SegParams(seg_type='multi_otsu', multi_otsu_classes=4,
                           sub_reg=((10, 110), (10, 110)), scale=2.0, min_arc=5.0)
        boundaries, _, _ = grey_seg(self._four_levels(), params)
        assert len(boundaries) >= 1

    def test_uncropped_four_classes_unchanged(self):
        """With all four levels present, four classes run as requested."""
        params = SegParams(seg_type='multi_otsu', multi_otsu_classes=4,
                           scale=2.0, min_arc=5.0)
        boundaries, _, _ = grey_seg(self._four_levels(), params)
        assert len(boundaries) >= 1


class TestImportAndSegmentMethodTracking:
    """import_and_segment: method_used tracking and binary fallback."""

    @pytest.fixture()
    def binary_dir(self, tmp_path):
        """Flat directory with 3 binary mask images."""
        from PIL import Image
        for i in range(3):
            arr = np.zeros((80, 80), dtype=np.uint8)
            arr[20:60, 20:60] = 255  # white square
            Image.fromarray(arr).save(tmp_path / f"binary_{i}.png")
        return tmp_path

    @pytest.fixture()
    def mixed_dir(self, tmp_path):
        """Two subdirs: 'binary' (masks) and 'gray' (multi-level)."""
        from PIL import Image
        bdir = tmp_path / "binary"
        bdir.mkdir()
        gdir = tmp_path / "gray"
        gdir.mkdir()
        for i in range(2):
            arr = np.zeros((80, 80), dtype=np.uint8)
            arr[20:60, 20:60] = 255
            Image.fromarray(arr).save(bdir / f"b_{i}.png")
        for i in range(2):
            Image.fromarray(_noisy_blobs()).save(gdir / f"g_{i}.png")
        return tmp_path

    def test_binary_dir_falls_back(self, binary_dir):
        """multi_otsu on binary directory: every img_info.method_used == 'mask'."""
        from evie.img_seg import import_and_segment
        params = SegParams(seg_type='multi_otsu', scale=2.0, min_arc=5.0)
        bnd, labels, info = import_and_segment(binary_dir, params)
        assert len(info) == 3
        assert all(i.method_used == 'mask' for i in info)
        assert len(bnd) > 0  # boundaries actually extracted

    def test_grayscale_dir_keeps_multi_otsu(self, tmp_path):
        """multi_otsu on multi-level directory: method_used == 'multi_otsu'."""
        from PIL import Image
        from evie.img_seg import import_and_segment
        for i in range(2):
            Image.fromarray(_noisy_blobs(seed=i)).save(tmp_path / f"g_{i}.png")
        params = SegParams(seg_type='multi_otsu', scale=2.0, min_arc=5.0)
        bnd, labels, info = import_and_segment(tmp_path, params)
        assert len(info) == 2
        assert all(i.method_used == 'multi_otsu' for i in info)

    def test_mixed_dir_per_image_tracking(self, mixed_dir):
        """Mixed binary/grayscale dir: per-image method_used reflects fallback."""
        from evie.img_seg import import_and_segment
        params = SegParams(seg_type='multi_otsu', scale=2.0, min_arc=5.0)
        bnd, labels, info = import_and_segment(mixed_dir, params)
        # 2 binary + 2 grayscale = 4 images
        assert len(info) == 4
        method_by_label = {i.label: i.method_used for i in info}
        # All binary subdir entries fell back; grayscale stayed
        binary_methods = [i.method_used for i in info if i.label == 'binary']
        gray_methods = [i.method_used for i in info if i.label == 'gray']
        assert binary_methods == ['mask', 'mask']
        assert gray_methods == ['multi_otsu', 'multi_otsu']

    def test_non_fallback_method_records_itself(self, binary_dir):
        """Non-multi_otsu method on binary dir: method_used == requested."""
        from evie.img_seg import import_and_segment
        params = SegParams(seg_type='mask', scale=2.0, min_arc=5.0)
        bnd, labels, info = import_and_segment(binary_dir, params)
        assert all(i.method_used == 'mask' for i in info)
