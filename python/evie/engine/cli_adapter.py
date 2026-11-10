"""Frontend adapters: drive a RunHandle from synchronous code.

``AutoResponder`` answers every InputRequest with its declared default —
the engine equivalent of ``--quick``.  ``ScriptedResponder`` answers from a
predefined sequence (tests).  The full Rich-prompt responder that re-bases
``evie.workflows`` on the engine lands with the CLI-parity commit.
"""

from typing import Any, Callable, List, Optional

from .events import Event, InputRequest
from .executor import RunHandle
from .requests import coerce_response, default_response


class AutoResponder:
    """Answer every request with its default (non-interactive semantics)."""

    def __call__(self, request: InputRequest):
        return default_response(request.kind)


class ScriptedResponder:
    """Answer requests from a queue of (kind, response) pairs, in order."""

    def __init__(self, script: List[tuple]):
        self._script = list(script)
        self.unmatched: List[str] = []

    def __call__(self, request: InputRequest):
        if self._script and self._script[0][0] == request.kind:
            _, resp = self._script.pop(0)
            return coerce_response(request.kind, resp)
        self.unmatched.append(request.kind)
        return default_response(request.kind)


def drive(handle: RunHandle,
          responder: Optional[Callable[[InputRequest], Any]] = None,
          on_event: Optional[Callable[[Event], None]] = None) -> Event:
    """Consume the event stream, answering requests; return the terminal event.

    *responder* maps an InputRequest to a typed response (default: AutoResponder).
    *on_event* observes every event (e.g. Rich rendering in the CLI).
    """
    responder = responder or AutoResponder()
    for ev in handle.events():
        if on_event is not None:
            on_event(ev)
        if isinstance(ev, InputRequest):
            handle.respond(ev.request_id, responder(ev))
    return handle.terminal
