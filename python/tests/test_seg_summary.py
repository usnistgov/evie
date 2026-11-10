"""Tests for evie.workflows.print_segmentation_summary."""

import io

import numpy as np
import pytest
from rich.console import Console

from evie.img_seg.image_io import ImageInfo
from evie.theme import EVIE_THEME
from evie.workflows import print_segmentation_summary


def _info(label: str, method: str, n_shapes: int, name: str = "img") -> ImageInfo:
    """Build a minimal ImageInfo for summary aggregation."""
    return ImageInfo(
        img=np.zeros((4, 4), dtype=np.uint8),
        boundaries=[np.zeros((3, 2)) for _ in range(n_shapes)],
        dx=0.0,
        dy=0.0,
        label=label,
        name=name,
        method_used=method,
    )


def _capture(infos, requested) -> str:
    """Render the summary into a string for assertion."""
    buf = io.StringIO()
    console = Console(file=buf, width=120, color_system=None,
                      theme=EVIE_THEME, record=False)
    print_segmentation_summary(console, infos, requested)
    return buf.getvalue()


class TestPrintSegmentationSummary:
    def test_empty_input(self):
        out = _capture([], "morph")
        assert "no images" in out.lower()

    def test_single_method_single_subdir(self):
        infos = [_info("groupA", "morph", 5), _info("groupA", "morph", 3)]
        out = _capture(infos, "morph")
        # One method/subdir row + Total
        assert "morph" in out
        assert "groupA" in out
        assert "Total" in out
        # 2 images, 8 shapes
        assert "2" in out and "8" in out
        # No fallback tag because requested == used
        assert "fallback" not in out.lower()

    def test_single_method_two_subdirs(self):
        infos = [
            _info("new", "morph", 4),
            _info("new", "morph", 2),
            _info("old", "morph", 5),
        ]
        out = _capture(infos, "morph")
        assert "new" in out
        assert "old" in out
        assert "Total" in out
        assert "fallback" not in out.lower()

    def test_fallback_tagged(self):
        """User asked for multi_otsu, all images fell back to mask."""
        infos = [
            _info("binary", "mask", 3),
            _info("binary", "mask", 2),
        ]
        out = _capture(infos, "multi_otsu")
        assert "mask" in out
        assert "fallback" in out.lower()

    def test_partial_fallback(self):
        """Some images fell back, others ran the requested method."""
        infos = [
            _info("gray", "multi_otsu", 4),
            _info("gray", "multi_otsu", 3),
            _info("binary", "mask", 5),  # this one fell back
        ]
        out = _capture(infos, "multi_otsu")
        # Both rows present
        assert "multi_otsu" in out
        assert "mask" in out
        # Only the fallback row is tagged
        lines = [ln for ln in out.splitlines() if "fallback" in ln.lower()]
        assert len(lines) == 1
        assert "binary" in lines[0]

    def test_per_subdir_methods_dict(self):
        """requested_method as a dict (per-subdir) — no fallback when matched."""
        infos = [
            _info("gray", "musketeer", 4),
            _info("binary", "mask", 6),
        ]
        out = _capture(infos, {"gray": "musketeer", "binary": "mask"})
        assert "musketeer" in out
        assert "mask" in out
        assert "fallback" not in out.lower()

    def test_per_subdir_with_fallback(self):
        """Per-subdir requested + a fallback within one of them."""
        infos = [
            _info("gray", "musketeer", 4),
            _info("binary", "mask", 6),  # asked for multi_otsu, fell back
        ]
        out = _capture(infos, {"gray": "musketeer", "binary": "multi_otsu"})
        # Only the binary row should be tagged as fallback
        lines = [ln for ln in out.splitlines() if "fallback" in ln.lower()]
        assert len(lines) == 1
        assert "binary" in lines[0]
        assert "mask" in lines[0]

    def test_total_row_aggregates(self):
        infos = [
            _info("a", "morph", 3),
            _info("a", "morph", 4),
            _info("b", "edge", 2),
        ]
        out = _capture(infos, "morph")
        # Total row should sum to 3 images, 9 shapes
        total_line = [ln for ln in out.splitlines() if "Total" in ln][0]
        assert "3" in total_line
        assert "9" in total_line

    def test_unknown_method_handled(self):
        """ImageInfo with empty method_used (legacy) renders as '(unknown)'."""
        infos = [_info("a", "", 2)]
        out = _capture(infos, "morph")
        assert "(unknown)" in out
