"""
Modality gating: EBSD files must route to the EBSD path, and grayscale-only
settings must be refused rather than silently discarded.

These tests do not need the ``[ebsd]`` extra -- they exercise the dispatch
rules, not the orientation algebra -- which is itself the point: the gate has to
work on a machine that has never installed orix.
"""

import numpy as np
import pytest

from evie.img_seg import SegParams
from evie.img_seg.image_io import (
    _ALL_EXTS,
    _EBSD_EXTS,
    _IMG_EXTS,
    _apply_index_selection,
    _classify_modality,
    _reject_grayscale_params,
    MixedModalityError,
)


def pairs(*names):
    from pathlib import Path
    return [(Path(n), 'g') for n in names]


class TestExtensionSets:

    def test_extension_sets_agree(self):
        """image_io mirrors evie.ebsd.io's canonical extension set.

        The duplication is deliberate (importing evie.ebsd from image_io would
        create a cycle), so this test is what stops the two drifting apart.
        """
        from evie.ebsd.io import EBSD_EXTS
        assert set(EBSD_EXTS) == set(_EBSD_EXTS)

    def test_modalities_do_not_overlap(self):
        from evie.img_seg.image_io import _CURVE_EXTS
        assert not (_IMG_EXTS & _EBSD_EXTS)
        assert not (_IMG_EXTS & _CURVE_EXTS)
        assert not (_EBSD_EXTS & _CURVE_EXTS)
        # Curve ensembles joined as a third modality 2026-08-28.
        assert _ALL_EXTS == _IMG_EXTS | _EBSD_EXTS | _CURVE_EXTS


class TestModalityClassification:

    def test_images_classify_as_grayscale(self):
        assert _classify_modality(pairs('a.png', 'b.tif')) == 'grayscale'

    @pytest.mark.parametrize("name", ['scan.ctf', 'scan.ang', 'SCAN.CTF'])
    def test_orientation_maps_classify_as_ebsd(self, name):
        assert _classify_modality(pairs(name)) == 'ebsd'

    def test_empty_is_grayscale(self):
        assert _classify_modality([]) == 'grayscale'

    def test_mixed_modality_refuses(self):
        """Half photographs and half orientation maps is not one ensemble."""
        with pytest.raises(MixedModalityError, match="mixes modalities"):
            _classify_modality(pairs('a.png', 'scan.ctf'))

    def test_mixed_modality_message_names_both_sides(self):
        with pytest.raises(MixedModalityError) as exc:
            _classify_modality(pairs('a.png', 'scan.ang'))
        msg = str(exc.value)
        assert '.ang' in msg and '.png' in msg


class TestGrayscaleParamRejection:

    def test_defaults_are_accepted(self):
        _reject_grayscale_params(SegParams())          # must not raise

    def test_shared_params_are_accepted(self):
        """scale / min_arc / tol_int / sub_reg / keep_border apply to both."""
        _reject_grayscale_params(SegParams(
            scale=7.0, min_arc=3.0, tol_int=1e-6,
            sub_reg=((0, 10), (0, 10)), keep_border=True,
        ))

    @pytest.mark.parametrize("field,value", [
        ('seg_type', 'slic'),
        ('morph_radius', 12),
        ('erosion_radius', 5),
        ('adapt_block', 21),
        ('canny_sigma', 3.0),
    ])
    def test_grayscale_only_params_are_refused(self, field, value):
        """Refused, not ignored: a discarded setting is a silent wrong answer."""
        params = SegParams(**{field: value})
        with pytest.raises(ValueError, match=field):
            _reject_grayscale_params(params)

    def test_message_lists_every_offender(self):
        params = SegParams(seg_type='slic', canny_sigma=3.0)
        with pytest.raises(ValueError) as exc:
            _reject_grayscale_params(params)
        assert 'seg_type' in str(exc.value) and 'canny_sigma' in str(exc.value)


class TestIndexSelection:
    """The helper both modality arms share, so subsetting cannot diverge."""

    def test_indices_select_positionally(self):
        p = pairs('a.png', 'b.png', 'c.png')
        assert _apply_index_selection(p, [0, 2], None) == [p[0], p[2]]

    def test_exclude_indices_removes(self):
        p = pairs('a.png', 'b.png', 'c.png')
        assert _apply_index_selection(p, None, [1]) == [p[0], p[2]]

    def test_none_returns_a_copy_not_the_original(self):
        p = pairs('a.png')
        out = _apply_index_selection(p, None, None)
        assert out == p and out is not p
