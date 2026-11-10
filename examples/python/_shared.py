"""Shared setup for the worked examples.

Every example is **independently runnable, in any order**. That is the whole
point of the suite: a reader lands on the step they care about, runs it, and
sees real numbers. So each example rebuilds whatever upstream state it needs by
calling the helpers here rather than reading a file some earlier script wrote.

**Why recompute instead of caching to disk.** A cache can go stale against the
code, and then an example prints numbers that no longer correspond to what the
library does — a documentation defect that looks like working documentation.
Recomputing is a few seconds on the shipped one-image dataset and cannot lie.

**Why small parameters.** `PARAMS` below is deliberately far cheaper than the
production defaults (`r=150, n_re=1000` in `matlab/G2Image.m`). These examples
exist to be rerun and read, not to produce publication numbers; the notebooks in
`python/notebooks/` are the full-scale reference.
"""

from __future__ import annotations

import io
import os
from contextlib import contextmanager, redirect_stdout
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

# Headless unless someone is clearly running interactively. An example that
# blocks on a window cannot be part of a runner or of CI.
if not os.environ.get("EVIE_EXAMPLES_INTERACTIVE"):
    import matplotlib
    matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402  (must follow the backend choice)

from evie.img_seg import SegParams, import_and_segment  # noqa: E402
from evie.planar_curves import SSTResult, srqd  # noqa: E402
from evie.grassmannian import Gr_PGA, Gr_intrinsicmean  # noqa: E402
from evie.spd import SPD_PGA, SPD_intrinsicmean  # noqa: E402
from evie.utils import setup_paths  # noqa: E402


# --------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ExampleParams:
    n_re: int = 200          # landmarks per curve
    r: int = 20              # retained Grassmannian dimensions
    scale: float = 5.0       # segmentation smoothing
    min_arc: float = 50.0    # shortest boundary kept
    tol_int: float = 1e-8
    #: ⚠ The default is 50. Measured on the shipped solar image, the
    #: morphological radius is what the segmentation time is actually made of:
    #: radius 50 costs ~36 s, radius 20 costs ~6 s, and neither `scale` nor
    #: `min_arc` moves it materially. 20 keeps every example rerunnable while
    #: still producing ~310 curves -- a real ensemble, not a toy.
    morph_radius: int = 20


#: ``--fast`` shrinks these further so the CI gate stays cheap. It changes how
#: long the examples take, never which code path they exercise.
FAST = bool(os.environ.get("EVIE_EXAMPLES_FAST"))
PARAMS = ExampleParams(n_re=80, r=8) if FAST else ExampleParams()

#: ⚠ Shrinking ``n_re`` and ``r`` alone barely helps, because **segmentation is
#: the cost** -- measured, the whole suite went 27 s to 25 s. Cropping is what
#: actually moves it: a 1024² sub-region segments in 1.7 s instead of 6.3 s and
#: still yields ~165 curves, a real ensemble. Applied only in fast mode, so the
#: default run is the honest full-image one.
#:
#: ⚠ **Solar frames only.** These are 2048², and the window is meaningless on a
#: small image -- applied to one it can select nothing at all, segmentation
#: returns zero curves, and the examples fail with an unhelpful "zero-size array
#: to reduction". Scoped by :func:`segmented` to the directories it was measured
#: on, rather than applied to whatever it is handed.
FAST_SUB_REG = ((512, 1536), (512, 1536))


def data_path(*parts: str) -> Path:
    """A path under the repository's ``data/`` directory."""
    return Path(setup_paths()).joinpath(*parts)


SUN_DIR = data_path("sun")                    # one image  -> single-dataset demos
SUN_TEMPORAL_DIR = data_path("sun_temporal")  # two groups -> two-sample demos

#: Directories the ``--fast`` crop is valid for: 2048² solar frames, both.
SOLAR_DIRS = (SUN_DIR, SUN_TEMPORAL_DIR)


def seg_params(**overrides: Any) -> SegParams:
    """`SegParams` at the example settings, with per-example overrides."""
    base = dict(seg_type="morph", scale=PARAMS.scale, min_arc=PARAMS.min_arc,
                tol_int=PARAMS.tol_int, morph_radius=PARAMS.morph_radius)
    base.update(overrides)
    return SegParams(**base)


# --------------------------------------------------------------------------
# Pipeline stages, each building on the one above
# --------------------------------------------------------------------------

@lru_cache(maxsize=4)
def _segment_cached(img_dir: Path, key: tuple):
    return import_and_segment(img_dir, SegParams(**dict(key)))


def segmented(img_dir: Path | None = None, **overrides: Any):
    """Stage 1 — boundaries from images.

    Returns ``(bnd, labels, img_info)`` exactly as ``import_and_segment`` does.

    Memoised **per process**, which is what makes the runner cheap: seventeen
    examples in one process segment once, not seventeen times. Run an example on
    its own and it pays the full ~6 s, which is the price of not keeping a cache
    on disk that could disagree with the code.
    """
    img_dir = img_dir or SUN_DIR
    # The fast-mode crop is a solar-frame measurement and is applied only there.
    if FAST and img_dir in SOLAR_DIRS and "sub_reg" not in overrides:
        overrides = {**overrides, "sub_reg": FAST_SUB_REG}
    params = seg_params(**overrides)
    key = tuple(sorted((f, getattr(params, f)) for f in params.__dataclass_fields__
                       if not isinstance(getattr(params, f), (dict, list))))
    return _segment_cached(img_dir, key)


def srqd_result(bnd=None, *, n_re: int | None = None):
    """Stage 2 — SRQD, the standardisation that makes curves comparable.

    ``ref_shp`` is left at its default, so the reference is the **first curve of
    the ensemble**. That is deterministic but order-dependent: the same shapes
    in a different order land in a different chart. Pass a fixed asymmetric
    template when you need reproducible coordinates across runs.
    """
    if bnd is None:
        bnd, _, _ = segmented()
    return srqd(bnd, n_re or PARAMS.n_re, "periodic")


def sst_from(res, labels=None) -> SSTResult:
    """Wrap an ``SRQDResult`` in the sample-indexed ``SSTResult`` carrier."""
    return SSTResult(Xre=res.Xre, b=res.b, Xstnd=res.Xstnd, P=res.P,
                     evals=res.evals, labels=labels)


def pga(sst: SSTResult, *, r: int | None = None, cut: bool = False):
    """Stages 3-4 — Grassmannian mean + PGA, then SPD PGA.

    Returns ``(X0, gr, P0, spd)``. ``r`` is clamped below ``N`` because PGA
    cannot retain more directions than there are samples to span them.
    """
    r_eff = min(r or PARAMS.r, sst.Xstnd.shape[2] - 1)
    X0 = Gr_intrinsicmean(sst.Xstnd, verbose=False)
    gr = Gr_PGA(X0, sst if cut else sst.Xstnd, r_eff, verbose=False, cut=cut)
    P_use = sst.P if not cut else gr.SST.P
    P0 = SPD_intrinsicmean(P_use)
    spd = SPD_PGA(P0, P_use, 3, verbose=False)
    return X0, gr, P0, spd


#: Segmentation settings for the two-sample demos.
#:
#: ⚠ ``min_arc`` is raised far above the single-image default, and that is the
#: whole point. At the default these frames yield hundreds of five-pixel
#: specks: measured, ``min_arc=5`` gives 1303 curves with a median arc length
#: of 31 px, so every ensemble statistic describes noise. At 200 the same
#: frames give 183 curves with a median of 326 px -- coronal-hole and
#: active-region boundaries, which is what the pipeline is meant to compare.
TEMPORAL_SEG = dict(min_arc=200.0)


def mmd_ensembles(img_dir: Path | None = None, **overrides: Any):
    """The two ensembles a two-sample test compares.

    Returns ``(X1, X2, (label1, label2))``, order preserved within each, which
    is what lets a witness value be traced back to the shape that produced it.

    Defaults to ``data/sun_temporal``: the same SDO/AIA 193 channel on two
    dates, one subdirectory each. The contrast is physical and its answer is
    genuinely open, which is the honest shape of the question this pipeline
    exists to ask.
    """
    kw = dict(TEMPORAL_SEG)
    kw.update(overrides)
    bnd, labels, _ = segmented(img_dir or SUN_TEMPORAL_DIR, **kw)
    labels = np.asarray([str(x) for x in labels])
    names = sorted(set(labels))
    if len(names) != 2:
        raise ValueError(
            f"expected exactly two ensembles, found {names}. A two-sample test "
            "compares two; name the pair explicitly rather than guessing.")
    X1 = [b for b, l in zip(bnd, labels) if l == names[0]]
    X2 = [b for b, l in zip(bnd, labels) if l == names[1]]
    return X1, X2, (names[0], names[1])


def product_distances(T: np.ndarray, S: np.ndarray):
    """Stage 5 — the two radii and their normalised product distance.

    ``dGr = ‖T‖`` is the **rank-r model radius**, by design: choosing ``r`` *is*
    the claim that the retained modes carry the structure. It is not the same
    quantity as ``PGAResult.dist``, which is the full-rank geodesic distance and
    the only correct basis for a cut-locus test.
    """
    dGr = np.sqrt((T ** 2).sum(axis=0))
    dSPD = np.sqrt((S ** 2).sum(axis=0))
    dProd = np.sqrt((dGr / max(dGr.max(), 1e-12)) ** 2
                    + (dSPD / max(dSPD.max(), 1e-12)) ** 2)
    return dGr, dSPD, dProd


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "_output"


def save_figure(fig, name: str) -> Path:
    """Write a figure to ``examples/_output/`` and close it.

    That directory is gitignored and never exported — figures are something you
    regenerate, not something the repository carries.

    Accepts a list of figures as well as one, because several plot helpers
    (``plot_segimg``, ``plot_scale_sweep``) return a list; they are suffixed
    ``_1``, ``_2``, … and the first path is returned.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figs = list(fig) if isinstance(fig, (list, tuple)) else [fig]
    figs = [f for f in figs if f is not None]
    if not figs:
        raise ValueError(f"{name}: nothing to save (matplotlib unavailable?)")

    paths = []
    for i, f in enumerate(figs, 1):
        suffix = "" if len(figs) == 1 else f"_{i}"
        path = OUTPUT_DIR / f"{name}{suffix}.png"
        f.savefig(path, dpi=110, bbox_inches="tight")
        plt.close(f)
        paths.append(path)
    return paths[0]


@contextmanager
def quiet():
    """Silence a library call's own stdout for the length of a block.

    `shapemmd` and friends narrate every grid cell, which is useful when you are
    driving a real analysis and overwhelming inside an example whose whole job
    is to show one idea. Nothing is suppressed that the example does not then
    print itself, in a form the reader can actually scan.
    """
    buf = io.StringIO()
    with redirect_stdout(buf):
        yield buf


def header(number: str, title: str) -> None:
    print(f"\n{'=' * 72}\n{number}  {title}\n{'=' * 72}")


def notice(text: str) -> None:
    """The one thing the reader should take away from this example."""
    print(f"\n--> {text}\n")
