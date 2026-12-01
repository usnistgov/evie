"""The terminal's conversation: one Call event per pipeline routine.

The dashboard reads these as ``srqd(n_re=500, stype=periodic) -> curves=565``,
with each routine name a link to its help page.  These tests pin what a
reader relies on: the calls come in pipeline order, they name routines that
have help pages, they carry plain JSON values, every two-sample grid cell is
reported, and nothing else about the run changes.
"""

import json
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image as PILImage

from evie.engine import (Call, Engine, RunCompleted, RunSpec, RunStarted,
                         drive, to_wire)

SEG = {"seg_type": "mask", "scale": 0, "min_arc": 10}
LAYOUTS = [[(32, 32), (32, 96), (96, 64)], [(30, 60), (90, 30), (90, 95)]]


def _blob(size, centers, r):
    yy, xx = np.mgrid[0:size, 0:size]
    img = np.zeros((size, size), np.uint8)
    for cy, cx in centers:
        img[(yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2] = 255
    return img


@pytest.fixture(scope="module")
def two_groups(tmp_path_factory):
    root = tmp_path_factory.mktemp("conv")
    for label, r in (("new", 13), ("old", 17)):
        (root / label).mkdir()
        for k, c in enumerate(LAYOUTS):
            PILImage.fromarray(_blob(128, c, r)).save(root / label / f"i{k}.png")
    return root


def _run(spec):
    events = []
    terminal = drive(Engine().start_run(spec), on_event=events.append)
    assert isinstance(terminal, RunCompleted), terminal
    return events


def _calls(events):
    return [e for e in events if isinstance(e, Call)]


def test_g2image_conversation_in_pipeline_order(two_groups):
    events = _run(RunSpec.create("g2image", str(two_groups / "new"), SEG,
                                 r=3, n_re=50, allow_external=True))
    assert [c.routine for c in _calls(events)] == [
        "import_and_segment", "srqd", "Gr_intrinsicmean", "Gr_PGA",
        "SPD_intrinsicmean", "SPD_PGA", "sst_approx", "sst_rmse"]
    first = _calls(events)[0]
    assert first.args["seg_type"] == "mask" and first.result["shapes"] == 6
    assert _calls(events)[1].text() == "srqd(n_re=50, stype=periodic) -> curves=6"


def test_mmd_reports_every_grid_cell(two_groups):
    events = _run(RunSpec.create(
        "mmdg2image", str(two_groups), SEG, r_vals=[2, 3], nre_vals=[40, 60],
        shuff=20, test="both", allow_external=True))
    routines = [c.routine for c in _calls(events)]
    assert routines[:2] == ["import_and_segment", "shapemmd"]
    assert routines.count("sst_tPCA") == 2                   # one per n_re
    cells = [c for c in _calls(events) if c.routine == "pmmd"]
    assert len(cells) == 2 * 2 * 2                           # r × n_re × test
    assert {c.args["test"] for c in cells} == {"gr", "spd"}
    for c in cells:
        assert c.result["decision"] in ("reject", "fail to reject")
        assert 0 < c.result["p"] <= 1


def test_untested_cells_say_why(two_groups):
    """Two different reasons leave a cell untested, and the line names the
    right one.  With 12 shapes, r = 20 exceeds the shapes in every column;
    at n_re = 10 it also exceeds d(n_re - d) = 16, which is named first.
    r = 2 is tested in both columns: one large r no longer skips a whole
    column (the owner's launch decision PAR-6, 2026-11-18)."""
    events = _run(RunSpec.create(
        "mmdg2image", str(two_groups), SEG, r_vals=[2, 20], nre_vals=[10, 40],
        shuff=10, test="gr", allow_external=True))
    why = {(c.args["r"], c.args["n_re"]): c.result.get("skipped")
           for c in _calls(events) if c.routine == "pmmd"}
    assert why[(20, 10)] == "r exceeds d(n_re - d)"
    assert why[(20, 40)] == "r exceeds the 12 shapes"
    assert why[(2, 10)] is None and why[(2, 40)] is None          # tested


def test_calls_and_run_started_are_plain_json(two_groups):
    events = _run(RunSpec.create("g2image", str(two_groups / "new"), SEG,
                                 r=3, n_re=50, seed=0, allow_external=True))
    for ev in events:
        json.dumps(to_wire(ev))                  # the WebSocket envelope
    started = events[0]
    assert isinstance(started, RunStarted)
    assert started.spec["workflow"] == "g2image" and started.spec["seed"] == 0


def test_every_routine_named_has_a_help_page():
    """A conversation line's routine name is a help link: it must resolve."""
    from evie.help import corpus
    src = (Path(corpus.__file__).resolve().parents[1] / "engine" / "runner.py"
           ).read_text(encoding="utf-8")
    named = set(re.findall(r'_call\(ctx, Stage\.\w+, "(\w+)"', src))
    named |= set(re.findall(r'_call\(\s*ctx,\s*Stage\.\w+,\s*"(\w+)"', src))
    named.add("pmmd")                            # emitted per cell by _mmd_cells
    assert {"srqd", "shapemmd", "sst_tPCA"} <= named     # the parse works
    missing = [n for n in sorted(named)
               if corpus.get(n) is None or corpus.get(n).kind != "routine"]
    assert not missing, f"conversation names routines with no help page: {missing}"
