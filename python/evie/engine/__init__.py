"""
evie.engine — headless, event-driven pipeline engine (Phase 1 slice 1).

One engine, two frontends: the Rich CLI and the web dashboard both drive the
same runner through the same events.

Quick start::

    from evie.engine import Engine, RunSpec, drive

    spec = RunSpec.create("g2image", img_dir, {"seg_type": "morph"},
                          r=40, n_re=500)
    handle = Engine().start_run(spec)          # execution="thread"|"process"
    terminal = drive(handle)                   # auto-answers requests
    table = handle.store.sample_table()
"""

from .spec import RunSpec, SubReg
from .events import (
    Stage, Event, RunStarted, StageStarted, Progress, Log, StageCompleted,
    ViewReady, InputRequest, RunCompleted, RunFailed, Cancelled, Call,
    TERMINAL_EVENTS, to_wire,
)
from .requests import (
    PreviewResponse, ConfirmResponse, default_response, coerce_response,
)
from .runner import (
    RunAborted, RunnerContext, run_g2image, run_mmdg2image, RUNNERS,
    PreviewResults, EnsembleResults,
)
from .executor import Engine, RunHandle, CancelRequested
from .store import ResultStore
from .cli_adapter import AutoResponder, ScriptedResponder, drive

__all__ = [
    "Engine", "RunHandle", "RunSpec", "SubReg", "ResultStore",
    "Stage", "Event", "RunStarted", "StageStarted", "Progress", "Log",
    "StageCompleted", "ViewReady", "InputRequest", "RunCompleted",
    "RunFailed", "Cancelled", "Call", "TERMINAL_EVENTS", "to_wire",
    "PreviewResponse", "ConfirmResponse", "default_response",
    "coerce_response", "RunAborted", "RunnerContext", "run_g2image",
    "run_mmdg2image", "RUNNERS", "PreviewResults", "EnsembleResults",
    "CancelRequested", "AutoResponder", "ScriptedResponder",
    "drive",
]
