"""Headless runs: ``python -m evie --headless --config FILE --dir DATA``.

One complete configuration in; results, and a log, out.  Nothing is asked and
nothing is drawn, so a run can be queued on a cluster and left alone.

The configuration is an ``.evierc`` whose ``[run]`` table names the workflow
and the profile holding the segmentation.  The dashboard's config export
writes exactly this, so the usual route is: dial a run in on the dashboard,
export it, carry the file to the machine with the data, run it here.

It is strict on purpose.  A key the run needs and the file does not state is
an error that lists every such key, never a quietly substituted default -- a
batch job that runs with settings nobody chose is worse than one that stops.
Optional segmentation details the file leaves out (``tol_int``, method
parameters) do take built-in defaults, and the log names each one.

The run itself goes through the engine, exactly as the terminal UI and the
dashboard do, so the numbers are theirs.  The ``evie.cli`` reference scripts
are a different thing: readable recipes that call the library directly.

Exit status: 0 saved; 1 the run failed or stopped (the log says why);
2 the configuration is incomplete or invalid; 3 the run asked a question,
which a headless run cannot answer.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

#: Keys ``[run]`` may hold.  Anything else is refused: a misspelt ``grup_a``
#: silently ignored would run a comparison nobody asked for.
RUN_KEYS = {
    "workflow", "profile", "dataset", "img_dir", "output", "log",
    "group_a", "group_b", "scales", "seed", "seg_kw_per_label",
}
PIPELINE_KEYS = ("r", "n_re", "cut")
MMD_KEYS = ("r_vals", "nre_vals", "alpha", "shuff", "test")
#: Stated in every profile, whichever modality (image or EBSD).
REQUIRED_SEG_KEYS = ("scale", "min_arc")

EXIT_OK, EXIT_RUN, EXIT_CONFIG, EXIT_ASKED = 0, 1, 2, 3


class HeadlessConfigError(ValueError):
    """The configuration cannot describe a complete run."""


def _file_name_problem(value: Any) -> Optional[str]:
    """Why *value* is not a plain file name, or None if it is one.

    A configuration is made to travel (dashboard to cluster), so it is as
    often someone else's file as your own.  Were it allowed to choose a
    directory, a shared file could append its log to, or overwrite, any file
    the person running it can write.  It may name the file; where files go is
    the runner's choice -- ``--output`` / ``--log``, or the results directory.
    """
    name = str(value)
    if (not name or name in (".", "..") or Path(name).name != name
            or any(c in name for c in "/\\:")):
        return (f"{name!r} must be a plain file name: a config may not choose "
                f"a directory. Pass --output / --log on the command line to "
                f"write somewhere else.")
    return None


class _InputRequested(RuntimeError):
    pass


def resolve_run(cfg, img_dir: Optional[str] = None
                ) -> Tuple[Dict[str, Any], List[str], List[str]]:
    """Turn a loaded ``EvieConfig`` into a ``RunSpec.from_mapping`` body.

    Returns ``(body, filled, notes)``: *filled* lists the segmentation keys
    taken from built-in defaults, *notes* anything worth logging.  Raises
    ``HeadlessConfigError`` naming every problem at once, so a config is fixed
    in one pass rather than one error per attempt.
    """
    run = dict(cfg.run or {})
    if not run:
        raise HeadlessConfigError(
            "the config has no [run] table, so it does not describe a run. "
            "Export one from the dashboard (save run configuration), or add "
            "[run] with at least: workflow, profile.")

    problems = [f"[run] {k}: unknown key (allowed: {', '.join(sorted(RUN_KEYS))})"
                for k in sorted(set(run) - RUN_KEYS)]

    workflow = run.get("workflow")
    if workflow not in ("g2image", "mmdg2image"):
        problems.append("[run] workflow: must be 'g2image' or 'mmdg2image'"
                        + ("" if workflow is None else f", got {workflow!r}"))

    profile_name = run.get("profile")
    profile = cfg.profiles.get(profile_name) if profile_name else None
    if not profile_name:
        problems.append("[run] profile: missing (the [profile.<name>] holding "
                        "the segmentation settings)")
    elif profile is None:
        have = ", ".join(sorted(cfg.profiles)) or "none"
        problems.append(f"[run] profile: no [profile.{profile_name}] in the "
                        f"file (profiles present: {have})")
    profile = dict(profile or {})

    img_dir = img_dir or run.get("img_dir")
    if not img_dir:
        problems.append("data directory: pass --dir, or set [run] img_dir")

    for key in ("output", "log"):
        if key in run:
            why = _file_name_problem(run[key])
            if why:
                problems.append(f"[run] {key}: {why}")

    seg_kw = {k: v for k, v in profile.items()
              if k not in PIPELINE_KEYS + MMD_KEYS}
    where = f"[profile.{profile_name}]"
    for k in REQUIRED_SEG_KEYS:
        if profile_name and profile and k not in seg_kw:
            problems.append(f"{where} {k}: missing")

    body: Dict[str, Any] = {"workflow": workflow, "img_dir": img_dir,
                            "seg_kw": seg_kw}
    if workflow == "g2image":
        for k in PIPELINE_KEYS:
            if k in profile:
                body[k] = profile[k]
            elif profile_name and profile:
                problems.append(f"{where} {k}: missing")
    elif workflow == "mmdg2image":
        # [mmd] is where the dashboard export writes these; a profile saved
        # from the terminal UI carries them itself, and is more specific.
        mmd = {**dict(cfg.mmd or {}),
               **{k: profile[k] for k in MMD_KEYS if k in profile}}
        for k in MMD_KEYS:
            if k in mmd:
                body[k] = mmd[k]
            else:
                problems.append(f"[mmd] {k}: missing")
        # cut is optional here: configs exported before two-sample runs
        # honored it do not state it, and false is what those runs did.
        body["cut"] = bool(mmd.get("cut", profile.get("cut", False)))
        for k in ("group_a", "group_b", "scales", "seg_kw_per_label"):
            if k in run:
                body[k] = run[k]
    if "seed" in run:
        body["seed"] = run["seed"]

    if problems:
        raise HeadlessConfigError(
            "the config does not describe a complete run:\n  - "
            + "\n  - ".join(problems))

    from evie.workflows import default_seg_kw
    filled = sorted(k for k in default_seg_kw() if k not in seg_kw)
    notes = []
    if (workflow == "mmdg2image" and "cut" not in (cfg.mmd or {})
            and "cut" not in profile):
        notes.append("[mmd] cut not stated; running with cut = false")
    dataset = run.get("dataset")
    if dataset and Path(img_dir).name != dataset:
        notes.append(f"config was exported for dataset {dataset!r}; running "
                     f"on {Path(img_dir).name!r}")
    return body, filled, notes


def _output_paths(spec, run: Dict[str, Any], output: Optional[str],
                  log: Optional[str]) -> Tuple[str, str]:
    from evie.save import default_save_path, results_dir
    wf_name = "g2_image" if spec.workflow == "g2image" else "mmd_g2_image"
    # --output / --log are the runner's own choice and go where they say.  The
    # config may only NAME a file (resolve_run refuses anything else); it is
    # placed in the results directory.  .name is belt and braces.
    if output:
        out = output
    elif run.get("output"):
        out = str(results_dir(create=True) / Path(str(run["output"])).name)
    else:
        out = default_save_path(spec.img_dir, wf_name)
    if not str(out).endswith(".npz"):
        out = f"{out}.npz"
    if log:
        log_path = log
    elif run.get("log"):
        name = Path(str(run["log"])).name
        log_path = str(results_dir(create=True)
                       / (name if name.endswith(".log") else f"{name}.log"))
    else:
        log_path = str(Path(out).with_suffix(".log"))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    return str(out), str(log_path)


_WARNINGS_LOGGER = "py.warnings"


def _make_logger(log_path: Optional[str]) -> logging.Logger:
    import sys
    logger = logging.getLogger("evie.headless")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")
    # Bound to the stream as it is NOW: stdout is redirected into this logger
    # during the run, and a handler writing to sys.stdout would then loop.
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.setFormatter(fmt)
    logger.addHandler(console)
    if log_path:
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setLevel(logging.DEBUG)          # the file also keeps progress
        fh.setFormatter(fmt)
        logger.addHandler(fh)
        # Python warnings (a frame-touching shape, a convergence note) belong
        # in the record too, not only on a console nobody is watching.
        logging.captureWarnings(True)
        wlog = logging.getLogger(_WARNINGS_LOGGER)
        wlog.propagate = False
        wlog.addHandler(fh)
        wlog.addHandler(console)
    return logger


def _close_logger(logger: logging.Logger) -> None:
    wlog = logging.getLogger(_WARNINGS_LOGGER)
    for h in list(logger.handlers):
        if h in wlog.handlers:
            wlog.removeHandler(h)
        h.close()
        logger.removeHandler(h)
    logging.captureWarnings(False)


class _PrintCapture:
    """Stands in for ``sys.stdout`` during the run.

    The pipeline reports as it goes with plain ``print`` -- Karcher-mean
    convergence, segmentation counts, each MMD cell's verdict.  Those lines
    still reach the console, and are also written to the log file, which is
    the only record an unattended run leaves.
    """

    def __init__(self, logger: logging.Logger, passthrough):
        self._log = logger
        self._out = passthrough
        self._buf = ""

    def write(self, s: str) -> int:
        self._out.write(s)
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            if line.strip():
                self._log.debug(line.rstrip())   # file only: console has it
        return len(s)

    def flush(self) -> None:
        self._out.flush()

    def isatty(self) -> bool:
        return False


class _EventLogger:
    """Engine events -> log lines.  Progress goes to the file only, in steps
    of a tenth, so the console stays readable on a long run."""

    def __init__(self, logger: logging.Logger):
        self.log = logger
        self._decile: Dict[tuple, int] = {}

    def __call__(self, ev) -> None:
        from evie.engine import (StageStarted, StageCompleted, Progress, Log,
                                 Call)
        if isinstance(ev, Call):
            # the same conversation the dashboard terminal shows
            self.log.info("  " + ev.text())
        elif isinstance(ev, StageStarted):
            self.log.info(f"stage {ev.stage.value}: started")
        elif isinstance(ev, StageCompleted):
            extra = f" {json.dumps(ev.summary, default=str)}" if ev.summary else ""
            self.log.info(f"stage {ev.stage.value}: done{extra}")
        elif isinstance(ev, Progress) and ev.total:
            key = (ev.stage, ev.label)
            dec = (10 * ev.done) // ev.total
            if dec != self._decile.get(key):
                self._decile[key] = dec
                label = f" {ev.label}" if ev.label else ""
                self.log.debug(f"  {ev.stage.value}{label}: {ev.done}/{ev.total}")
        elif isinstance(ev, Log):
            level = {"warning": logging.WARNING,
                     "error": logging.ERROR}.get(ev.level, logging.INFO)
            self.log.log(level, ev.text)


def _refuse(request):
    raise _InputRequested(request.kind)


def run_headless(config_path: str, img_dir: Optional[str] = None, *,
                 allow_external: bool = False, output: Optional[str] = None,
                 log: Optional[str] = None) -> int:
    """Run the configuration at *config_path*; return the exit status."""
    # No graphics.  __main__ sets MPLBACKEND before anything imports
    # matplotlib; this covers callers that come in another way.
    try:
        import matplotlib
        matplotlib.use("Agg")
    except ImportError:
        pass

    from evie import __version__
    from evie.config import load_config, apply_performance_overrides

    logger = _make_logger(None)
    try:
        if not Path(config_path).is_file():
            logger.error(f"config not found: {config_path}")
            return EXIT_CONFIG
        cfg = load_config(config_path)
        apply_performance_overrides(cfg)

        from evie.engine import RunSpec
        try:
            body, filled, notes = resolve_run(cfg, img_dir)
            spec = RunSpec.from_mapping(body, allow_external=allow_external)
        except (HeadlessConfigError, ValueError, KeyError, TypeError,
                FileNotFoundError) as exc:
            logger.error(f"{config_path}: {exc}")
            return EXIT_CONFIG

        out, log_path = _output_paths(spec, cfg.run, output, log)
        _close_logger(logger)
        logger = _make_logger(log_path)

        logger.info(f"evie {__version__} headless run")
        # The run goes through the dashboard's engine, so the same notice.
        from evie.terminal import AI_NOTICE
        logger.info(f"note    : {AI_NOTICE}")
        logger.info(f"config  : {Path(config_path).resolve()}")
        logger.info(f"data    : {spec.img_dir}")
        logger.info(f"results : {out}")
        logger.info(f"log     : {log_path}")
        for note in notes:
            logger.warning(note)
        # Every value the run uses, so the log alone reproduces it.
        logger.info("run specification:\n" + json.dumps(
            spec.to_dict(), indent=2, sort_keys=True, default=str))
        if filled:
            logger.info("not stated in the config, built-in defaults used for: "
                        + ", ".join(f"{k}={spec.seg_kw.get(k)!r}"
                                    for k in filled))

        import contextlib
        import sys
        from evie.engine import Engine, drive, RunCompleted, RunFailed
        try:
            with contextlib.redirect_stdout(_PrintCapture(logger, sys.stdout)):
                handle = Engine().start_run(spec, execution="thread")
                terminal = drive(handle, responder=_refuse,
                                 on_event=_EventLogger(logger))
        except _InputRequested as exc:
            handle.cancel()
            logger.error(f"the run asked for input ({exc}), which a headless "
                         f"run cannot give; nothing was saved")
            return EXIT_ASKED

        if isinstance(terminal, RunFailed):
            logger.error(f"run failed: {terminal.error}; nothing was saved")
            return EXIT_RUN
        if not isinstance(terminal, RunCompleted):
            logger.error("run stopped before completing (reason logged above); "
                         "nothing was saved")
            return EXIT_RUN

        from evie.save import build_save_dict_from_store, save_results
        data, _ = build_save_dict_from_store(handle.store, spec)
        saved = save_results(data, out)
        if terminal.summary:
            logger.info("summary: " + json.dumps(terminal.summary, default=str))
        logger.info(f"saved {saved}")
        return EXIT_OK
    finally:
        _close_logger(logger)
