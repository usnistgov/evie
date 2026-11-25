"""The scale sweep's plot is shown when the sweep finishes.

A two-sample run with ``scales`` ends with ``ViewReady('sweep')``. The page
adds the "Scale sweep" plot (``ssweep``) to the plot row and logs where it is,
rather than leaving it to be found under "+ add plot", next to the unrelated
"PGA mode sweep" (``sweep``). Driving the dashboard checks the behavior; this
test keeps the handler from regressing.
"""
import re

from evie.gui import STATIC_DIR

JS = (STATIC_DIR / "app.js").read_text(encoding="utf-8")


def _view_ready_handler() -> str:
    m = re.search(r"case 'ViewReady':(.*?)\bbreak;\s*case ", JS, re.S)
    assert m, "no ViewReady case in app.js"
    return m.group(1).replace(" ", "")


def test_sweep_view_adds_the_scale_sweep_plot():
    body = _view_ready_handler()
    assert "ev.view==='sweep'" in body
    assert "suppList.push('ssweep')" in body
    assert "!suppList.includes('ssweep')" in body       # never twice


def test_the_pga_mode_sweep_is_not_what_gets_added():
    body = _view_ready_handler()
    assert "suppList.push('sweep')" not in body


def _function_body(name: str) -> str:
    m = re.search(r"\bfunction " + re.escape(name) + r"\s*\(", JS)
    assert m, f"function {name} not found in app.js"
    i = JS.index("{", m.end())
    depth = 0
    for j in range(i, len(JS)):
        depth += {"{": 1, "}": -1}.get(JS[j], 0)
        if depth == 0:
            return JS[m.start():j + 1].replace(" ", "")
    raise AssertionError(f"unbalanced braces in {name}")


def test_a_tile_opened_mid_run_waits_instead_of_remembering_none():
    """A Scale sweep tile opened before the sweep finishes must not keep the
    server's "no scale sweep" for the rest of the run: it waits, and draws the
    plot once the sweep exists."""
    m = re.search(r"LIVEAPI\.liveSsweep\s*=\s*\(\)\s*=>\s*\{(.*?)\n  \};", JS, re.S)
    assert m, "liveSsweep not found"
    fetch = m.group(1).replace(" ", "")
    assert "runActive?{waiting:true}" in fetch
    cached = re.search(r"LIVEAPI\.liveSsweepCached\s*=.*?\};", JS, re.S).group(0)
    assert "!c.waiting" in cached.replace(" ", "")


def test_only_the_latest_request_is_kept():
    """The sweep's ViewReady asks again while an older request may still be in
    flight; that older "no sweep yet" must not replace the newer answer."""
    m = re.search(r"LIVEAPI\.liveSsweep\s*=\s*\(\)\s*=>\s*\{(.*?)\n  \};", JS, re.S)
    assert m, "liveSsweep not found"
    fetch = m.group(1).replace(" ", "")
    assert "ask=++ssweepAsk" in fetch
    assert "ask!==ssweepAsk" in fetch
    assert fetch.count("if(stale())return;") == 2     # the data and the refusal


def test_the_sweep_view_and_the_run_end_ask_again():
    assert "refetchSsweep()" in _view_ready_handler()
    assert "LIVEDATA.ssweepData=null" in _function_body("refetchSsweep")
    terminal = _function_body("onTerminal")
    assert "ssweepData.waiting)refetchSsweep()" in terminal
