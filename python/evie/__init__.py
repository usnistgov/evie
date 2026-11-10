"""
EVIE - Ensemble Visualization and Imaging Environment

Interactive terminal interface for TDA-SST shape analysis pipelines.

All pipeline modules live under this package:
    evie.img_seg, evie.mmd, evie.grassmannian, evie.spd,
    evie.planar_curves, evie.plots, evie.ebsd, evie.tda
"""

__version__ = "1.0.0"

import sys
from pathlib import Path


def _check_editable_install():
    """Detect if EVIE is installed in editable mode.

    Sets module-level flag ``IS_EDITABLE``.  When editable mode is detected
    outside a virtual environment, raises ``RuntimeError`` (editable installs
    resolve imports from a mutable source tree, which is a code-injection
    risk in system-wide site-packages).  Skipped in CI and test contexts.
    """
    import importlib.metadata
    import os
    try:
        dist = importlib.metadata.distribution("evie")
    except importlib.metadata.PackageNotFoundError:
        dist = None
    if dist and dist.locate_file("..") != Path(__file__).parent:
        global IS_EDITABLE
        IS_EDITABLE = True
        # Only enforce when outside a venv and not in CI/test
        in_venv = getattr(sys, "base_prefix", sys.prefix) != sys.prefix
        in_ci = os.environ.get("CI")
        in_test = (os.environ.get("PYTEST_CURRENT_TEST")
                   or "pytest" in sys.modules)
        if not in_venv and not in_ci and not in_test:
            raise RuntimeError(
                "EVIE is installed in editable mode outside a virtual "
                "environment. Editable installs resolve imports from a "
                "mutable source directory, which risks unintended code "
                "modifications. Either activate a virtual environment or "
                "reinstall with `pip install .`."
            )
    else:
        IS_EDITABLE = False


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
