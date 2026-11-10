"""Typed event hierarchy for the EVIE engine.

Events are the only channel between a running pipeline and its frontends
(CLI adapter, dashboard WebSocket).  Every event carries the ``run_id`` it
belongs to, a monotone ``seq`` assigned by the emitter, and a wall-clock
timestamp.  ``to_wire`` flattens an event into a JSON-serializable dict for
the dashboard's WebSocket envelope; in-process consumers (CLI, tests) use
the dataclasses directly.
"""

from dataclasses import dataclass, field, asdict
from enum import Enum
import time
from typing import Any, Dict, Optional


class Stage(str, Enum):
    """Pipeline stages, in execution order (g2image subset for slice 1)."""
    IMPORT_SEGMENT = "import_segment"
    PREVIEW = "preview"
    SRQD = "srqd"
    PGA_GR = "pga_gr"
    PGA_SPD = "pga_spd"
    RECONSTRUCT = "reconstruct"
    # mmdg2image additions (second pass): MMD, SWEEP
    MMD = "mmd"
    SWEEP = "sweep"


@dataclass
class Event:
    """Base event. ``seq``/``ts`` are stamped by the emitter, not callers."""
    run_id: str = ""
    seq: int = -1
    ts: float = 0.0

    def stamp(self, run_id: str, seq: int) -> "Event":
        self.run_id = run_id
        self.seq = seq
        self.ts = time.time()
        return self


@dataclass
class RunStarted(Event):
    workflow: str = ""
    spec_digest: str = ""
    #: The run's specification as plain values, so a frontend that connects
    #: (or reconnects) mid-run can say what is running without asking.
    spec: Dict[str, Any] = field(default_factory=dict)


@dataclass
class StageStarted(Event):
    stage: Stage = Stage.IMPORT_SEGMENT


@dataclass
class Progress(Event):
    stage: Stage = Stage.IMPORT_SEGMENT
    done: int = 0
    total: int = 0
    #: Optional bar description (mmd grid phases re-label per (n_re, r) cell).
    label: str = ""


@dataclass
class Log(Event):
    level: str = "info"          # info | warning | error
    text: str = ""


@dataclass
class StageCompleted(Event):
    stage: Stage = Stage.IMPORT_SEGMENT
    summary: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ViewReady(Event):
    """A named view's backing data became available in the ResultStore.

    View names are the dashboard's stage-gating vocabulary:
    ``boundaries``, ``spectrum``, ``coordinates``, ``distances``,
    ``reconstruction``, ``rmse``.
    """
    view: str = ""


@dataclass
class InputRequest(Event):
    """Engine suspends until a frontend responds (design doc section 5).

    ``kind`` selects the payload/response schema in ``evie.engine.requests``.
    ``default`` is the auto-answer used by non-interactive runs.
    """
    request_id: str = ""
    kind: str = ""
    payload: Dict[str, Any] = field(default_factory=dict)
    default: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RunCompleted(Event):
    summary: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RunFailed(Event):
    stage: Optional[Stage] = None
    error: str = ""


@dataclass
class Cancelled(Event):
    stage: Optional[Stage] = None
    partial: bool = False


@dataclass
class Call(Event):
    """One pipeline routine, named as a user would call it.

    The terminal pane reads these as a conversation --
    ``srqd(n_re=500, stype=periodic) → 565 curves`` -- and each routine name is
    also its help topic.  Emitted beside the call, never instead of any other
    event, so consumers that do not know it (the CLI adapters) are unaffected.
    ``args`` and ``result`` hold plain JSON values only.
    """
    stage: Stage = Stage.IMPORT_SEGMENT
    routine: str = ""                  # Python name (and help topic)
    matlab: str = ""                   # the twin on the MATLAB surface, if any
    args: Dict[str, Any] = field(default_factory=dict)
    result: Dict[str, Any] = field(default_factory=dict)

    def text(self) -> str:
        """``routine(k=v, ...) → k=v · ...`` -- the one written form."""
        def fmt(v):
            if isinstance(v, float):
                return f"{v:.4g}"
            if isinstance(v, (list, tuple)):
                return "[" + ", ".join(fmt(x) for x in v) + "]"
            return str(v)
        call = (f"{self.routine}("
                + ", ".join(f"{k}={fmt(v)}" for k, v in self.args.items()) + ")")
        if not self.result:
            return call
        return call + " → " + " · ".join(f"{k}={fmt(v)}"
                                          for k, v in self.result.items())


def plain(value: Any) -> Any:
    """NumPy scalars/arrays and tuples -> JSON-safe Python values."""
    try:
        import numpy as np
    except ImportError:                                 # pragma: no cover
        np = None
    if np is not None and isinstance(value, np.generic):
        return value.item()
    if np is not None and isinstance(value, np.ndarray):
        return [plain(v) for v in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


#: Terminal events end a run's event stream.
TERMINAL_EVENTS = (RunCompleted, RunFailed, Cancelled)

_WIRE_VERSION = 1


def to_wire(ev: Event) -> Dict[str, Any]:
    """Flatten an event into a JSON-serializable envelope for the WebSocket."""
    body = asdict(ev)
    for key, value in list(body.items()):
        if isinstance(value, Stage):
            body[key] = value.value
    return {"v": _WIRE_VERSION, "type": type(ev).__name__, **body}
