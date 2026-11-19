"""The segmentation defaults have one source, and every entry point follows it.

``scale`` and ``min_arc`` had drifted to four different pairs across the
library (3 / 20), the TUI and engine (5 / 20), and the two CLI scripts (5 / 5
and 5 / 200), so the same data segmented differently depending on the door it
came in by.  ``SegParams`` is now the single source; these tests fail if any
entry point stops following it.
"""

import inspect
import re
from pathlib import Path

import numpy as np

from evie.img_seg import SegParams, crit_ensemble
from evie.workflows import default_seg_kw

APP_JS = Path(__file__).resolve().parents[1] / "evie" / "gui" / "static" / "app.js"


def test_owner_chosen_values():
    """2 / 5 is a deliberate choice (owner, 2026-09-28), not an accident of
    refactoring: they are the values used in practice on every dataset."""
    assert SegParams.scale == 2.0
    assert SegParams.min_arc == 5.0


def test_engine_and_tui_follow_segparams():
    kw = default_seg_kw()
    assert kw["scale"] == SegParams.scale
    assert kw["min_arc"] == SegParams.min_arc


def test_crit_ensemble_follows_segparams():
    default = inspect.signature(crit_ensemble).parameters["min_arc"].default
    assert default == SegParams.min_arc


def test_dashboard_form_follows_segparams():
    """The form's literals are the one copy that cannot import Python."""
    src = APP_JS.read_text(encoding="utf-8")
    m = re.search(r"const FORM=\{seg_type:'morph',scale:([\d.]+),min_arc:([\d.]+),",
                  src)
    assert m, "FORM initialiser not found in app.js -- update this test's pattern"
    assert float(m.group(1)) == SegParams.scale
    assert float(m.group(2)) == SegParams.min_arc


def test_battery_crop_is_the_same_pixels_on_both_surfaces():
    """Python writes the crop ((row_start, row_end), (col_start, col_end)),
    0-based and end-exclusive; MATLAB writes [x1 y1; x2 y2], 1-based and
    inclusive.  The same pixels therefore look different on each side, which
    is how the MATLAB scripts drifted to [1 150; 1024 850] -- 24 extra columns
    and one extra row -- without anyone noticing."""
    from evie.workflows import BATTERY_SUB_REG
    matlab = APP_JS.parents[4] / "matlab"
    scripts = [matlab / "G2Image.m", matlab / "EBC" / "mmdG2Image.m",
               matlab / "EBC" / "timings_mmdG2Image.m"]
    found = []
    for script in (s for s in scripts if s.is_file()):
        for x1, y1, x2, y2 in re.findall(
                r"sub_reg\s*=\s*\[(\d+)\s+(\d+);\s*(\d+)\s+(\d+)\]",
                script.read_text(encoding="utf-8")):
            as_python = ((int(y1) - 1, int(y2)), (int(x1) - 1, int(x2)))
            found.append((script.name, as_python))
    assert found, "no MATLAB battery crop found -- update this test's pattern"
    for name, crop in found:
        assert crop == BATTERY_SUB_REG, (
            f"{name}: MATLAB crop is {crop} in Python terms, "
            f"not BATTERY_SUB_REG {BATTERY_SUB_REG}")


def test_legacy_load_fallback_keeps_the_old_defaults():
    """A legacy .npz without these keys was written under 5 / 20.  Following
    SegParams here would misreport what an old run actually used."""
    from evie.load import _reconstruct_seg_kw
    seg_kw = _reconstruct_seg_kw({"seg_type": np.array("morph")})
    assert seg_kw["scale"] == 5.0
    assert seg_kw["min_arc"] == 20.0
