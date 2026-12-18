"""
EVIE - Ensemble Visualization and Imaging Environment

Interactive terminal interface for TDA-SST shape analysis pipelines.

All pipeline modules live under this package:
    evie.img_seg, evie.mmd, evie.grassmannian, evie.spd,
    evie.planar_curves, evie.plots, evie.ebsd, evie.tda
"""

__version__ = "1.0.1"

import sys
from pathlib import Path


def _is_editable(dist) -> bool:
    """Was *dist* installed in editable mode (``pip install -e``)?

    pip and uv record how a package was installed in its ``direct_url.json``
    (PEP 610); an editable install says ``"dir_info": {"editable": true}``.
    A package installed from PyPI has no such file.
    """
    import json
    try:
        text = dist.read_text("direct_url.json")
        info = json.loads(text) if text else None
    except (OSError, ValueError):
        return False
    if not isinstance(info, dict):
        return False
    dir_info = info.get("dir_info")
    return isinstance(dir_info, dict) and dir_info.get("editable") is True


def _in_isolated_environment() -> bool:
    """Is this interpreter a virtual environment or a conda environment?"""
    if getattr(sys, "base_prefix", sys.prefix) != sys.prefix:
        return True
    return (Path(sys.prefix) / "conda-meta").is_dir()


def _check_editable_install():
    """Detect if EVIE is installed in editable mode.

    Sets module-level flag ``IS_EDITABLE``.  An editable install outside a
    virtual or conda environment gets a warning, never an error: editable
    installs import from a source folder that anyone able to write to it can
    change, which matters most in a Python shared by the whole system.  Not
    warned in CI and test contexts.
    """
    import importlib.metadata
    import os
    import warnings
    global IS_EDITABLE
    try:
        dist = importlib.metadata.distribution("evie")
    except importlib.metadata.PackageNotFoundError:
        dist = None
    IS_EDITABLE = bool(dist) and _is_editable(dist)
    if not IS_EDITABLE:
        return
    in_ci = os.environ.get("CI")
    in_test = (os.environ.get("PYTEST_CURRENT_TEST")
               or "pytest" in sys.modules)
    if not _in_isolated_environment() and not in_ci and not in_test:
        warnings.warn(
            "evie is installed in editable mode (pip install -e) outside a "
            "virtual or conda environment. It imports from its source "
            "folder, so anyone who can write to that folder can change what "
            "runs. Consider installing it in a virtual environment.",
            UserWarning, stacklevel=2)


_check_editable_install()


def _silence_tk_shutdown_noise() -> None:
    """Suppress 'main thread is not in main loop' from tkinter finalizers.

    Matplotlib's TkAgg backend leaves orphaned ``tkinter.Image`` and
    ``tkinter.Variable`` references in the parent process when figures are
    closed.  When Python's GC later finalizes those objects — between
    plot-menu iterations, after a ``plt.show()`` returns, or during
    multiprocessing — their ``__del__`` calls hit a Tk root with no active
    main loop and raise ``RuntimeError``.  Python prints the offending
    tracebacks under "Exception ignored in:" but the program continues
    normally.  These messages spam the EVIE terminal during multi-step plot
    menus (especially the loaded-display path, where re-segmentation
    creates and tears down figures mid-loop).

    The patch wraps the original ``__del__`` so we still attempt the real
    cleanup when Tk is alive, but swallow the shutdown-time RuntimeError
    silently.  No effect on actual error reporting outside finalizers.
    """
    try:
        import tkinter
    except ImportError:
        return  # tkinter not installed (e.g. headless CI image)

    _orig_image_del = tkinter.Image.__del__
    _orig_var_del = tkinter.Variable.__del__

    def _silent_image_del(self):
        try:
            _orig_image_del(self)
        except RuntimeError:
            pass

    def _silent_var_del(self):
        try:
            _orig_var_del(self)
        except RuntimeError:
            pass

    tkinter.Image.__del__ = _silent_image_del
    tkinter.Variable.__del__ = _silent_var_del


_silence_tk_shutdown_noise()
