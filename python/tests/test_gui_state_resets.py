"""The dashboard clears everything a run leaves behind, in one place.

A reviewer found the dashboard showing one dataset's results under another's
name, and the owner had seen one dataset's contours drawn on another's image.
The cause was structural: five transitions (run
start, clear, dataset switch, workflow switch, session load) each reset a
different, hand-picked part of the frontend's state, and image overlays were
cached under a bare image number that repeats in every dataset.

The fix is structural too, and these tests pin the structure in ``app.js``:

- ``resetRunState()`` is the ONE reset of run state, and every transition calls
  it; nothing else clears the image cache, the results data or the pins;
- leaving shown results (a dataset or workflow switch) goes through
  ``leaveResults()``, the warning the owner decided on;
- every request that fills run state is stamped with ``RUN_EPOCH``, so an
  answer that arrives after a reset is dropped instead of drawn.

The browser behavior itself was checked by driving the dashboard (recorded
2026-11-19); a test that reads the source is what keeps it from regressing.
"""
import re

import pytest

from evie.gui import STATIC_DIR

JS = (STATIC_DIR / "app.js").read_text(encoding="utf-8")


def _body(name: str) -> str:
    """The text of ``function name(...) { ... }``, braces matched."""
    m = re.search(r"\bfunction " + re.escape(name) + r"\s*\(", JS)
    assert m, f"function {name} not found in app.js"
    i = JS.index("{", m.end())
    depth = 0
    for j in range(i, len(JS)):
        if JS[j] == "{":
            depth += 1
        elif JS[j] == "}":
            depth -= 1
            if depth == 0:
                return JS[m.start():j + 1]
    raise AssertionError(f"unbalanced braces in {name}")


def _without(*names: str) -> str:
    """app.js with the named functions cut out."""
    text = JS
    for n in names:
        text = text.replace(_body(n), "")
    return text


def test_the_one_reset_bumps_the_epoch_first():
    body = _body("resetRunState")
    first = body.split("{", 1)[1].strip().splitlines()[0]
    assert first.startswith("RUN_EPOCH++"), first
    for piece in ("LIVEIMG.bndData={}", "LIVEIMG.pngObj={}", "resetLiveData()",
                  "clearLivePins()", "rProbe=null", "RUN_BASELINE=null"):
        assert piece in body, piece


@pytest.mark.parametrize("transition", ["onRunStarted", "clearResults",
                                        "doLoadSession"])
def test_every_transition_resets_through_it(transition):
    assert "resetRunState()" in _body(transition)


def test_nothing_else_clears_run_state_piecemeal():
    rest = _without("resetRunState", "loadImages", "resetLiveData",
                    "clearLivePins")
    hits = re.findall(r"LIVEIMG\.(?:pngObj|bndData|byVal|pending|groups)\s*=(?!=)",
                      rest)
    assert not hits, f"image cache cleared outside resetRunState: {hits}"
    for call in ("resetLiveData()", "clearLivePins()"):
        assert call not in rest, f"{call} outside resetRunState"


def test_leaving_results_goes_through_the_warning():
    # a dataset switch, and a workflow switch (owner decisions UI-2, UI-2c)
    assert "leaveResults(`switch to ${d.name}`, choose)" in JS
    assert re.search(r"LIVEAPI\.beforeModeChange\s*=\s*\(m, go\)\s*=>\s*\n?\s*leaveResults\(",
                     JS)
    # the workflow buttons never call setMode directly
    for btn in ("wfG2", "wfMMD"):
        line = next(ln for ln in JS.splitlines()
                    if f"getElementById('{btn}').addEventListener" in ln)
        assert "requestMode(" in line and "setMode(" not in line, line
    # saved results switch without a question; unsaved ones get the dialog;
    # a running run refuses (UI-2b)
    body = _body("leaveResults")
    assert "if (runActive)" in body and "if (saved)" in body
    assert "lvSave" in body and "lvDiscard" in body and "lvCancel" in body


ROUTES = ("/store/boundaries/", "/store/images", "/store/samples",
          "/store/decisions", "/store/sweep", "/store/clusters",
          "/store/reconstruct", "/store/witness", "/api/store/image/")


@pytest.mark.parametrize("route", ROUTES)
def test_every_request_that_fills_run_state_is_stamped(route):
    lines = JS.splitlines()
    hits = [k for k, ln in enumerate(lines) if route in ln
            and ("apiGet(" in ln or "api(" in ln)]
    assert hits, f"no request for {route}"
    for k in hits:
        context = "\n".join(lines[max(0, k - 15):k + 1])
        assert "RUN_EPOCH" in context, (
            f"app.js line {k + 1}: a request for {route} with no RUN_EPOCH "
            f"stamp; its answer could land after a reset")
