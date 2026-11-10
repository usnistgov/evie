"""Tests for per-subdirectory segmentation methods in mmd_g2_image workflow."""

import numpy as np
import pytest
from PIL import Image


def _save_binary(path, size=80):
    arr = np.zeros((size, size), dtype=np.uint8)
    arr[20:60, 20:60] = 255
    Image.fromarray(arr).save(path)


def _save_gray(path, seed=0, size=80):
    rng = np.random.RandomState(seed)
    arr = rng.normal(80, 20, (size, size)).clip(0, 255).astype(np.uint8)
    arr[25:50, 25:50] = 220
    Image.fromarray(arr).save(path)


@pytest.fixture()
def mixed_layout(tmp_path):
    """Two subdirs: 'binary' (masks) and 'gray' (multi-level)."""
    bdir = tmp_path / "binary"
    bdir.mkdir()
    gdir = tmp_path / "gray"
    gdir.mkdir()
    for i in range(2):
        _save_binary(bdir / f"b_{i}.png")
        _save_gray(gdir / f"g_{i}.png", seed=i)
    return tmp_path


class TestSegmentPerLabel:
    """_segment_per_label: per-subdir segmentation with distinct methods."""

    def test_distinct_methods_per_subdir(self, mixed_layout):
        from evie.workflows.mmd_g2_image import _segment_per_label
        from rich.console import Console
        console = Console(quiet=True)

        seg_kw_per_label = {
            "binary": {
                "seg_type": "mask", "scale": 0.0, "min_arc": 5.0,
                "tol_int": 1e-8, "check_criteria": True,
            },
            "gray": {
                "seg_type": "morph", "scale": 2.0, "min_arc": 5.0,
                "tol_int": 1e-8, "check_criteria": True,
                "morph_radius": 20,
            },
        }

        bnd, labels, info = _segment_per_label(
            console, str(mixed_layout), seg_kw_per_label, prev_per_label=None,
        )

        # Both subdirs contributed
        assert len(info) == 4
        assert "binary" in set(labels)
        assert "gray" in set(labels)
        # Per-subdir method tracking
        binary_info = [i for i in info if i.label == "binary"]
        gray_info = [i for i in info if i.label == "gray"]
        assert all(i.method_used == "mask" for i in binary_info)
        assert all(i.method_used == "morph" for i in gray_info)

    def test_label_order_preserved(self, mixed_layout):
        """Subdir order in seg_kw_per_label dict drives output order."""
        from evie.workflows.mmd_g2_image import _segment_per_label
        from rich.console import Console
        console = Console(quiet=True)

        # Reverse insertion order
        seg_kw_per_label = {
            "gray": {
                "seg_type": "morph", "scale": 2.0, "min_arc": 5.0,
                "tol_int": 1e-8, "check_criteria": True,
                "morph_radius": 20,
            },
            "binary": {
                "seg_type": "mask", "scale": 0.0, "min_arc": 5.0,
                "tol_int": 1e-8, "check_criteria": True,
            },
        }

        bnd, labels, info = _segment_per_label(
            console, str(mixed_layout), seg_kw_per_label, prev_per_label=None,
        )
        # Insertion-order: gray first, then binary
        first_gray = next(idx for idx, lbl in enumerate(labels) if lbl == "gray")
        first_binary = next(idx for idx, lbl in enumerate(labels) if lbl == "binary")
        assert first_gray < first_binary

    def test_summary_table_tags_per_label_fallback(self, mixed_layout):
        """Per-subdir multi_otsu request on binary subdir → fallback row."""
        from evie.workflows.mmd_g2_image import _segment_per_label
        from evie.workflows import print_segmentation_summary
        from evie.theme import EVIE_THEME
        from rich.console import Console
        import io

        seg_kw_per_label = {
            "binary": {
                "seg_type": "multi_otsu", "scale": 0.0, "min_arc": 5.0,
                "tol_int": 1e-8, "check_criteria": True,
                "multi_otsu_classes": 3,
            },
            "gray": {
                "seg_type": "multi_otsu", "scale": 2.0, "min_arc": 5.0,
                "tol_int": 1e-8, "check_criteria": True,
                "multi_otsu_classes": 3,
            },
        }
        capture_console = Console(quiet=True)
        bnd, labels, info = _segment_per_label(
            capture_console, str(mixed_layout), seg_kw_per_label,
            prev_per_label=None,
        )
        # Binary subdir fell back to mask, gray ran multi_otsu
        binary_methods = [i.method_used for i in info if i.label == "binary"]
        gray_methods = [i.method_used for i in info if i.label == "gray"]
        assert binary_methods == ["mask", "mask"]
        assert gray_methods == ["multi_otsu", "multi_otsu"]

        # Summary table with per-label requested methods tags only the binary row
        buf = io.StringIO()
        out_console = Console(file=buf, width=120, color_system=None,
                              theme=EVIE_THEME)
        requested = {"binary": "multi_otsu", "gray": "multi_otsu"}
        print_segmentation_summary(out_console, info, requested)
        out = buf.getvalue()
        fallback_lines = [ln for ln in out.splitlines()
                          if "fallback" in ln.lower()]
        assert len(fallback_lines) == 1
        assert "binary" in fallback_lines[0]
        assert "mask" in fallback_lines[0]
