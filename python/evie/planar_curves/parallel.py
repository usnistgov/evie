"""
Parallel computing utilities for shape analysis.

Backend taxonomy for the SRQD pipeline:

- ``'sequential'`` — single process / single thread loop.
- ``'multiprocess'`` — :class:`ProcessPoolExecutor` over per-curve work.  The
  only path that bypasses the GIL for SRQD's scipy spline calls.
- ``'auto'`` — sequential when ``n_jobs == 1`` or when ``n_curves`` is below
  the multiprocess threshold; multiprocess otherwise.

The previous ``'numba'`` and ``'cuda'`` backend strings were removed in
v2.0.x: SRQD's per-curve work is dominated by ``scipy.interpolate.CubicSpline``,
a Python-level object that Numba cannot ``nopython``-compile and that has no
direct CUDA port.  Any future GPU acceleration in this codebase will live
under a separate batched-tPCA / batched-pMMD code path (CuPy on the
``np.linalg.svd((N,n,p))`` calls or ``numba.cuda`` on the pMMD permutation
loop), not as a SRQD backend.  Real Numba acceleration is already used in
:mod:`evie.mmd` for the permutation kernel — that path is independent of
this dispatcher.

Multiprocess-vs-sequential auto-pick: after the v2.0.1 perf bundle the
per-curve cost dropped enough that ``ProcessPoolExecutor`` startup dominates
on small ensembles.  ``select_backend`` therefore takes an optional
``n_curves`` and only switches to multiprocess once ``n_curves >=
_MULTIPROCESS_THRESHOLD_N``.  The break-even point depends on the machine;
set ``srqd_mp_threshold`` under ``[performance]`` in ``.evierc`` to move it.

Author: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
Python port: Claude Code
"""

from typing import Literal, Optional, Tuple


# Default ensemble size at which multiprocess SRQD breaks even with the
# vectorized sequential path.  Measured on a 12-core workstation: par/seq is
# ~0.16x at N=100, ~0.6x at N=500, ~1.0x at N=1000, ~1.5x at N=2000.  The
# crossover moves with core count and process start-up cost, so override it
# per machine with ``srqd_mp_threshold`` under ``[performance]`` in
# ``~/.evierc``.
#
# ``_BUNDLED_DEFAULT_THRESHOLD`` pins the bundled value so tests can verify
# it explicitly (``test_bundled_default_threshold_is_1000``) and so a fresh
# reset target exists when a test fixture wants to scrub a prior mutation
# from earlier tests / lazy autoload of the developer's own ``~/.evierc``.
_BUNDLED_DEFAULT_THRESHOLD: int = 1000
_MULTIPROCESS_THRESHOLD_N: int = _BUNDLED_DEFAULT_THRESHOLD

# Lazy-autoload flag for the ``[performance]`` override.  ``select_backend``
# calls :func:`_ensure_threshold_loaded` on its first dispatch; if EVIE's
# startup has already invoked :func:`evie.config.apply_performance_overrides`
# the flag is already ``True`` and the lazy load is a no-op.  Standalone
# scripts (``evie-mmd-g2image`` and the like) that bypass
# EVIE's app startup hit the lazy path on their first SRQD call so the
# override is honoured uniformly.
_threshold_autoloaded = False


def _ensure_threshold_loaded() -> None:
    """Lazy-apply the ``.evierc [performance]`` override on first SRQD use.

    No-op when the autoload has already run (either via this function or
    via :func:`evie.config.apply_performance_overrides`).  Failures are
    swallowed — a missing or malformed config falls back to the bundled
    default ``_MULTIPROCESS_THRESHOLD_N``.
    """
    global _threshold_autoloaded
    if _threshold_autoloaded:
        return
    _threshold_autoloaded = True
    try:
        from evie.config import load_config, apply_performance_overrides
        cfg = load_config()
        apply_performance_overrides(cfg)
    except Exception:
        pass


def _reset_threshold_autoload() -> None:
    """Reset the autoload flag (tests, calibration script post-write)."""
    global _threshold_autoloaded
    _threshold_autoloaded = False


# Numba availability — used only by ``evie.mmd`` for its permutation kernel.
# Kept as a module-level flag so callers can branch on Numba presence without
# duplicating the try/except.  Note: this does NOT affect SRQD dispatch any
# more, since SRQD has no real Numba path (see module docstring).
HAS_NUMBA = False
NUMBA_VERSION = None
try:
    import numba
    HAS_NUMBA = True
    NUMBA_VERSION = numba.__version__
except ImportError:
    pass


def get_available_backends() -> dict:
    """Return a small dict describing parallel-backend availability.

    Today only ``'numba'`` is reported (used by :mod:`evie.mmd`); the
    ``'multiprocess'`` backend is always available via the stdlib.
    """
    return {
        'numba': HAS_NUMBA,
        'numba_version': NUMBA_VERSION,
        'multiprocess': True,
    }


def select_backend(
    preferred: Literal['auto', 'multiprocess', 'sequential'] = 'auto',
    n_jobs: int = -1,
    verbose: bool = False,
    n_curves: Optional[int] = None,
) -> Tuple[str, int]:
    """Select the parallel backend for SRQD dispatch.

    Parameters
    ----------
    preferred : {'auto', 'multiprocess', 'sequential'}, optional
        Preferred backend.  ``'auto'`` picks sequential for small ensembles
        and multiprocess for large ones — the threshold is configurable via
        ``[performance] srqd_mp_threshold`` in ``.evierc``.  Default ``'auto'``.
    n_jobs : int, optional
        Number of parallel jobs.  ``-1`` means use all CPU cores.  Default ``-1``.
    verbose : bool, optional
        Print the chosen backend.  Default ``False``.
    n_curves : int, optional
        Ensemble size that the caller will dispatch.  When supplied under
        ``preferred='auto'``, multiprocess is only chosen once
        ``n_curves >= _MULTIPROCESS_THRESHOLD_N``.  Default ``None`` keeps the
        legacy "always multiprocess when n_jobs > 1" behaviour for callers
        that don't pass the ensemble size.

    Returns
    -------
    backend : str
        Selected backend name (``'sequential'`` or ``'multiprocess'``).
    n_jobs : int
        Resolved number of jobs.

    Raises
    ------
    ValueError
        If ``preferred`` is not one of ``{'auto', 'multiprocess', 'sequential'}``.
        The ``'numba'`` and ``'cuda'`` strings accepted by older versions are
        gone — see module docstring.
    """
    import multiprocessing

    if n_jobs == -1:
        n_jobs = multiprocessing.cpu_count()
    elif n_jobs <= 0:
        n_jobs = 1

    # Honour any ``.evierc [performance] srqd_mp_threshold`` override before
    # we read the threshold below.  No-op after the first call per process.
    _ensure_threshold_loaded()

    if preferred == 'auto':
        # Sequential when single-job, or when the ensemble is too small to
        # cover ProcessPoolExecutor startup.  Threshold is calibrated against
        # the v2.0.1 vectorized SRQD per-curve cost — see module docstring.
        small_ensemble = (
            n_curves is not None and n_curves < _MULTIPROCESS_THRESHOLD_N
        )
        if n_jobs > 1 and not small_ensemble:
            backend = 'multiprocess'
        else:
            backend = 'sequential'
    elif preferred in ('multiprocess', 'sequential'):
        backend = preferred
    else:
        raise ValueError(
            f"Unknown SRQD backend {preferred!r}.  Accepted values are "
            f"{{'auto', 'multiprocess', 'sequential'}}.  The 'numba' and "
            f"'cuda' strings were removed in v2.0.x — see the parallel.py "
            f"module docstring."
        )

    if verbose:
        print(f"Parallel backend: {backend} (n_jobs={n_jobs})")

    return backend, n_jobs
