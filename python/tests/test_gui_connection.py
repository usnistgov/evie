"""The dashboard says when it has lost its server, and recovers calmly.

A reviewer saw "network" errors in the dashboard's pipeline log after stopping
servers with Ctrl-C and starting new sessions while old tabs stayed open.
The page retried every 1.2 s, forever and
silently, and each request it made meanwhile logged the browser's own error
text ("Failed to fetch", "NetworkError when attempting to fetch resource") as
a red error, on a page that otherwise looked healthy.

These tests pin the structure that replaced it, in ``app.js``:

- a request that cannot reach the server says so in plain words;
- retries back off to a cap, one attempt at a time;
- after a drop the page asks whether the server still accepts its key, since
  a refused handshake reaches a browser as code 1006, like a dead server;
- a reconnect applies only the events the page missed, so the view survives;
- Quit's shutdown is never mistaken for a drop.

The browser behavior was checked by driving the dashboard (recorded
2026-11-19); the server's side of the contract is pinned in
test_gui_server.py (``/api/health`` answers a wrong key with 401; a reconnect
replays the run exactly as first sent).
"""
import re

import pytest

from tests.test_gui_state_resets import JS, _body

CONNECT = _body("connect")


def test_retries_back_off_to_a_cap():
    assert "setTimeout(connect, 1200)" not in JS
    assert "Math.min(30000, 1000*Math.pow(2, CONN.tries))" in _body("connRetry")


def test_one_attempt_at_a_time():
    # a handler of a replaced socket stands down BEFORE it acts on anything
    for handler, first_action in (("onopen", "connShow("),
                                  ("onmessage", "JSON.parse"),
                                  ("onclose", "connShow(")):
        part = CONNECT.split(f"sock.{handler} =", 1)[1]
        assert part.index("sock!==ws") < part.index(first_action), handler
    # an attempt in flight is not doubled by a visibility or online event
    assert "ws.readyState===0" in _body("connNow")


def test_a_drop_asks_whether_the_server_still_accepts_this_tab():
    onclose = CONNECT.split("sock.onclose =", 1)[1]
    assert "connProbe()" in onclose
    assert "st==='refused'){ connStale(); return; }" in onclose
    probe = _body("connProbe")
    assert "/api/health" in probe and "r.status===401 ? 'refused'" in probe
    # a stale tab stops retrying: it can never be accepted again
    for fn in ("connect", "connRetry"):
        assert "CONN.state==='stale'" in _body(fn), fn


@pytest.mark.parametrize("fn", ["apiGet", "apiPost", "helpGet"])
def test_requests_never_show_the_browsers_own_words(fn):
    body = _body(fn)
    assert "liveFetch(" in body
    assert not re.search(r"(?<![\w.])fetch\(", body), f"{fn} calls fetch directly"


def test_one_place_turns_a_failed_request_into_plain_words():
    body = _body("liveFetch")
    catch = body.split("catch", 1)[1]
    assert "new Error(connWords())" in catch.split("}", 1)[0]
    assert "r.status===401" in body and "connStale()" in body


def test_a_reconnect_applies_only_what_it_missed():
    onmessage = CONNECT.split("sock.onmessage =", 1)[1].split("sock.onclose =", 1)[0]
    assert "skip=SEEN.n" in onmessage
    assert "if (skip>0){ skip--; return; }" in onmessage
    # counted after dispatch, which may reset the view (a new run)
    assert onmessage.index("dispatch(ev)") < onmessage.index("SEEN.n++")


def test_an_error_applying_an_event_is_reported_not_swallowed():
    onmessage = CONNECT.split("sock.onmessage =", 1)[1].split("sock.onclose =", 1)[0]
    assert "catch (e){ dispatchFailed(ev, e); }" in onmessage
    assert "catch(_){}" not in onmessage
    body = _body("dispatchFailed")
    assert "console.error(" in body and "llog('err'" in body


def test_a_drop_is_a_warning_not_an_error():
    start = JS.index("/* -- the connection to the dashboard server")
    section = JS[start:JS.index("/* -- help:", start)]
    assert "connect();" in section            # the whole section, not a sliver
    assert "llog('err'" not in section


def test_quit_says_goodbye_before_stopping_the_server():
    quit_handler = JS[JS.index("getElementById('mQuit')"):]
    assert (quit_handler.index("LIVEAPI.connGoodbye()")
            < quit_handler.index("fetch('/api/shutdown'"))
    # an old tab cannot stop a newer session, and must not claim it did; nor
    # may a tab that could not reach its server claim to have stopped it
    assert "if (r.status===401) outcome='refused';" in quit_handler
    assert "if (was!=='connected') outcome='unreachable';" in quit_handler
    assert (quit_handler.index("LIVEAPI.connState()")
            < quit_handler.index("LIVEAPI.connGoodbye()"))


def test_the_chip_appears_only_when_not_connected():
    show = _body("connShow")
    assert ": null;" in show and "connChip.hidden=!look" in show
