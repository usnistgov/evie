"""
Img_Seg - Image segmentation for extracting shape boundaries.

This module provides image segmentation methods to extract closed
boundaries from grayscale images, suitable for downstream shape analysis.

Core Functions:
    grey_seg        - Multi-method image segmentation dispatcher
    crit_ensemble   - Filter boundaries by arc-length and self-intersection
    mask_level_set  - Smooth binary masks with Gaussian level-set

Author: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
Python port: Claude Code
"""

from .segmentation import (
    grey_seg, crit_ensemble, mask_level_set, SegParams, FrameFractionWarning,
)
from .image_io import (
    load_image, load_tiff_volume, import_and_segment,
    _discover_file_label_pairs, discover_groups, ROOT_LABEL, ImageInfo,
)

__all__ = [
    'grey_seg',
    'crit_ensemble',
    'mask_level_set',
    'SegParams',
    'FrameFractionWarning',
    'load_image',
    'load_tiff_volume',
    'import_and_segment',
    '_discover_file_label_pairs',
    'discover_groups',
    'ROOT_LABEL',
    'ImageInfo',
]
