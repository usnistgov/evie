"""Engine execution: thread mode (CLI/tests) and process mode (GUI).

Thread mode runs the runner in a daemon thread of the current process —
no IPC, direct store writes.  Process mode runs it in a spawned child so a
hard cancel can kill native-code stages (the multi_otsu lesson); stage
results stream back to the parent as they complete, so partial state
survives a kill ("views collect as stages finish").
"""

import multiprocessing as mp
import queue
import threading
import uuid
from dataclasses import dataclass
from typing import Any, Dict, Iterator, Optional

from .events import (
    Event, RunStarted, InputRequest, RunCompleted, RunFailed, Cancelled,
    TERMINAL_EVENTS, plain,
)
from .requests import default_response
from .runner import RUNNERS, RunAborted, RunnerContext
from .spec import RunSpec
from .store import ResultStore
from evie.validation import allowing_external_sources


class CancelRequested(Exception):
    """Raised inside the runner by ``check_cancelled``."""


@dataclass
class _SinkMsg:
    """Process mode: stage results shipped parent-ward through the queue."""
    stage_key: str
    data: Dict[str, Any]


# ---------------------------------------------------------------------------
# Shared context machinery
# ---------------------------------------------------------------------------

class _BaseContext(RunnerContext):
    def __init__(self, run_id: str):
        self.run_id = run_id
        self._seq = 0

    def _stamp(self, ev: Event) -> Event:
        ev.stamp(self.run_id, self._seq)
        self._seq += 1
        return ev


class _ThreadContext(_BaseContext):
    def __init__(self, run_id, ev_q: "queue.Queue", store: ResultStore,
                 cancel: threading.Event, responses: Dict[str, Any],
                 response_ready: threading.Condition):
        super().__init__(run_id)
        self._q = ev_q
        self._store = store
        self._cancel = cancel
        self._responses = responses
        self._ready = response_ready

    def emit(self, ev: Event) -> None:
        self._q.put(self._stamp(ev))

    def sink(self, stage_key: str, data: Dict[str, Any]) -> None:
        self._store.sink(stage_key, data)

    def check_cancelled(self) -> None:
        if self._cancel.is_set():
            raise CancelRequested()

    def ask(self, kind: str, payload: Dict[str, Any]):
        from dataclasses import asdict
        request_id = uuid.uuid4().hex[:12]
        self.emit(InputRequest(request_id=request_id, kind=kind,
                               payload=payload,
                               default=asdict(default_response(kind))))
        with self._ready:
            while request_id not in self._responses:
                if self._cancel.is_set():
                    raise CancelRequested()
                self._ready.wait(timeout=0.1)
            return self._responses.pop(request_id)


class _ProcessContext(_BaseContext):
    def __init__(self, run_id, ev_q: "mp.Queue", resp_q: "mp.Queue",
                 cancel: "mp.Event"):
        super().__init__(run_id)
        self._q = ev_q
        self._resp_q = resp_q
        self._cancel = cancel

    def emit(self, ev: Event) -> None:
        self._q.put(self._stamp(ev))

    def sink(self, stage_key: str, data: Dict[str, Any]) -> None:
        self._q.put(_SinkMsg(stage_key, data))

    def check_cancelled(self) -> None:
        if self._cancel.is_set():
            raise CancelRequested()

    def ask(self, kind: str, payload: Dict[str, Any]):
        from dataclasses import asdict
        request_id = uuid.uuid4().hex[:12]
        self.emit(InputRequest(request_id=request_id, kind=kind,
                               payload=payload,
                               default=asdict(default_response(kind))))
        while True:
            if self._cancel.is_set():
                raise CancelRequested()
            try:
                rid, resp = self._resp_q.get(timeout=0.1)
            except queue.Empty:
                continue
            if rid == request_id:
                return resp
            # response for a stale request: drop (single outstanding request
            # per run makes this unreachable in practice)


def _drive(spec: RunSpec, ctx: _BaseContext, preview_results=None,
           preview_per_label=None, ensembles=None) -> None:
    """Run the workflow inside *ctx*, translating outcomes to terminal events."""
    ctx.emit(RunStarted(workflow=spec.workflow, spec_digest=spec.digest(),
                        spec=plain(spec.to_dict())))
    try:
        # The scope does not cross into a thread or a child process, and this
        # function is the first thing either runs: so it is opened here, from
        # the flag the spec carried across.
        with allowing_external_sources(spec.allow_external):
            summary = RUNNERS[spec.workflow](
                spec, ctx, preview_results=preview_results,
                preview_per_label=preview_per_label, ensembles=ensembles)
    except RunAborted:
        ctx.emit(Cancelled(partial=False))
    except CancelRequested:
        ctx.emit(Cancelled(partial=True))
    except Exception as exc:                          # noqa: BLE001
        ctx.emit(RunFailed(error=f"{type(exc).__name__}: {exc}"))
    else:
        ctx.emit(RunCompleted(summary=summary))


def _process_entry(spec: RunSpec, run_id: str, ev_q, resp_q, cancel,
                   preview_results=None, preview_per_label=None,
                   ensembles=None) -> None:
    """Child-process entry point (module-level for Windows spawn)."""
    ctx = _ProcessContext(run_id, ev_q, resp_q, cancel)
    _drive(spec, ctx, preview_results, preview_per_label, ensembles)


# ---------------------------------------------------------------------------
# RunHandle + Engine
# ---------------------------------------------------------------------------

class RunHandle:
    """Handle to one running pipeline: event stream, responses, cancel, store."""

    def __init__(self, spec: RunSpec, execution: str = "thread",
                 preview_results=None, preview_per_label=None,
                 ensembles=None):
        if execution not in ("thread", "process"):
            raise ValueError(f"unknown execution mode {execution!r}")
        self.spec = spec
        self.run_id = uuid.uuid4().hex[:12]
        self.execution = execution
        self.store = ResultStore()
        self._events: "queue.Queue[Event]" = queue.Queue()
        self._terminal: Optional[Event] = None

        if execution == "thread":
            self._cancel = threading.Event()
            self._responses: Dict[str, Any] = {}
            self._ready = threading.Condition()
            ctx = _ThreadContext(self.run_id, self._events, self.store,
                                 self._cancel, self._responses, self._ready)
            self._worker = threading.Thread(
                target=_drive,
                args=(spec, ctx, preview_results, preview_per_label, ensembles),
                daemon=True)
            self._worker.start()
        else:
            mp_ctx = mp.get_context("spawn")
            self._mp_cancel = mp_ctx.Event()
            self._mp_events = mp_ctx.Queue()
            self._mp_resp = mp_ctx.Queue()
            # daemon=False: the worker legitimately spawns pool children
            # (srqd multiprocess, sst_approx ProcessPoolExecutor) and
            # daemonic processes may not have children.  Lifecycle is
            # managed via terminate()/natural exit.  TODO: on a hard cancel,
            # stop the pool's children too.  They exit within seconds of
            # the worker going, but each prints a traceback first.
            self._proc = mp_ctx.Process(
                target=_process_entry,
                args=(spec, self.run_id, self._mp_events, self._mp_resp,
                      self._mp_cancel, preview_results, preview_per_label,
                      ensembles),
                daemon=False)
            self._proc.start()
            self._pump = threading.Thread(target=self._pump_events, daemon=True)
            self._pump.start()

    # -- process-mode event pump ------------------------------------------------

    def _pump_events(self) -> None:
        while True:
            try:
                item = self._mp_events.get(timeout=0.2)
            except queue.Empty:
                if not self._proc.is_alive():
                    # died without a terminal event (hard kill / crash)
                    ev = Cancelled(partial=True)
                    ev.stamp(self.run_id, 10**9)
                    self._events.put(ev)
                    return
                continue
            if isinstance(item, _SinkMsg):
                self.store.sink(item.stage_key, item.data)
                continue
            self._events.put(item)
            if isinstance(item, TERMINAL_EVENTS):
                return

    # -- consumer API -------------------------------------------------------------

    def events(self, timeout: Optional[float] = None) -> Iterator[Event]:
        """Yield events until (and including) the terminal event."""
        while self._terminal is None:
            ev = self._events.get(timeout=timeout)
            if isinstance(ev, TERMINAL_EVENTS):
                self._terminal = ev
            yield ev

    def respond(self, request_id: str, response) -> None:
        """Answer an ``InputRequest`` (dict or typed response)."""
        # kind lookup is by request; coercion validates the payload shape.
        # The runner awaits exactly one outstanding request at a time.
        if self.execution == "thread":
            with self._ready:
                self._responses[request_id] = response
                self._ready.notify_all()
        else:
            self._mp_resp.put((request_id, response))

    def cancel(self, hard: bool = False) -> None:
        if self.execution == "thread":
            # thread mode has no hard cancel — cooperative only
            self._cancel.set()
        elif hard:
            self._proc.terminate()
        else:
            self._mp_cancel.set()

    @property
    def terminal(self) -> Optional[Event]:
        return self._terminal

    def wait(self, timeout: Optional[float] = None) -> Event:
        """Drain events until terminal (auto-answering nothing); return it."""
        for _ in self.events(timeout=timeout):
            pass
        return self._terminal


class Engine:
    """Front door: validate nothing here (RunSpec did), just execute."""

    def start_run(self, spec: RunSpec, execution: str = "thread",
                  preview_results=None, preview_per_label=None,
                  ensembles=None) -> RunHandle:
        return RunHandle(spec, execution=execution,
                         preview_results=preview_results,
                         preview_per_label=preview_per_label,
                         ensembles=ensembles)
