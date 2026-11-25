"""Stage orchestration — the pipeline logic lifted out of ``evie.workflows``.

``run_g2image`` mirrors ``evie.workflows.g2_image.run`` computationally
(same calls, same order, same formulas) with three substitutions:

* Rich progress bars     -> ``Progress`` events via the context
* Rich prompts           -> ``InputRequest`` events + suspended waits
* console prints          -> ``Log`` / ``StageCompleted`` events

The numerical path is unchanged; the CLI re-based on this runner must produce
byte-identical results (the slice-1 regression gate).
"""

import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .events import (
    Stage, StageStarted, Progress, Log, StageCompleted, ViewReady, Call, plain,
)
from .requests import PreviewResponse
from .spec import RunSpec
from .store import seg_scale


class RunAborted(Exception):
    """Raised inside the frontend when a run aborts (preview 'abort')."""


@dataclass
class PreviewResults:
    """Segmentation results produced by a frontend-side preview loop
    (e.g. the CLI's ``preview_seg_loop``), injected so the engine reuses
    accepted boundaries instead of re-segmenting."""
    bnd: List[np.ndarray]
    labels: Any
    info: List[Any]
    indices: List[int] = field(default_factory=list)
    n_total: int = 0


@dataclass
class EnsembleResults:
    """Pre-split ensembles injected by a frontend (e.g. after the CLI's
    single-group recovery flows).  The engine skips import & split."""
    X1: List[np.ndarray]
    X2: List[np.ndarray]
    lbl: List[str]
    bnd: List[np.ndarray] = field(default_factory=list)
    labels: Any = None
    img_info: List[Any] = field(default_factory=list)


class RunnerContext:
    """What a runner may do: emit events, ask for input, sink results,
    and check for cooperative cancellation.  Implemented by the executor."""

    def emit(self, event) -> None:                        # pragma: no cover
        raise NotImplementedError

    def ask(self, kind: str, payload: Dict[str, Any]):    # pragma: no cover
        raise NotImplementedError

    def sink(self, stage_key: str, data: Dict[str, Any]) -> None:  # pragma: no cover
        raise NotImplementedError

    def check_cancelled(self) -> None:                    # pragma: no cover
        raise NotImplementedError


# ---------------------------------------------------------------------------
# The conversation: one Call event per pipeline routine (see events.Call)
# ---------------------------------------------------------------------------

def _call(ctx: RunnerContext, stage: Stage, routine: str, matlab: str = "",
          args: Optional[Dict[str, Any]] = None,
          result: Optional[Dict[str, Any]] = None) -> None:
    """Name a routine the run is calling, with the arguments that matter and
    what it produced.  Beside the numbers, never instead of them."""
    ctx.emit(Call(stage=stage, routine=routine, matlab=matlab,
                  args=plain(args or {}), result=plain(result or {})))


def _seg_args(seg_kw: Dict[str, Any], img_info=None) -> Dict[str, Any]:
    """The segmentation settings worth naming, per modality: an orientation
    map has no seg_type, and repeating every inert field would bury the few
    that decided the result."""
    ebsd = any(getattr(i, "method_used", "") == "ebsd" for i in (img_info or []))
    keys = (("misorientation_threshold", "min_pixels", "scale", "min_arc")
            if ebsd else ("seg_type", "scale", "min_arc"))
    out = {k: seg_kw[k] for k in keys if seg_kw.get(k) is not None}
    if seg_kw.get("keep_border"):
        out["keep_border"] = True
    if seg_kw.get("sub_reg") is not None:
        out["sub_reg"] = seg_kw["sub_reg"]
    return out


_TEST_NAMES = {"gr": ("gr",), "spd": ("spd",), "both": ("gr", "spd")}


def _skip_reason(r: int, n_re: int, r_vals, d: int, n_shapes: int) -> str:
    """Why shapemmd left a grid cell untested -- two different reasons.

    Each is the cell's own: since 2026-11-18 shapemmd tests every cell whose r
    is at most both d(n_re - d) and the number of shapes, so one large r no
    longer skips a whole column.
    """
    if r > d * (n_re - d):
        return "r exceeds d(n_re - d)"
    if r > n_shapes:
        return f"r exceeds the {n_shapes} shapes"
    return "not tested"


def _mmd_cells(ctx: RunnerContext, stage: Stage, r_vals, nre_vals, test: str,
               MMD, rslt, tThresh, d: int, n_shapes: int,
               extra: Optional[Dict[str, Any]] = None) -> None:
    """One pmmd line per grid cell: the decision and the numbers behind it."""
    MMD, rslt, tThresh = (np.atleast_3d(np.asarray(a)) for a in (MMD, rslt, tThresh))
    for j, n_re in enumerate(nre_vals):
        for i, r in enumerate(r_vals):
            for k, name in enumerate(_TEST_NAMES.get(test, (test,))):
                args = {**(extra or {}), "r": r, "n_re": n_re, "test": name}
                if np.isnan(rslt[i, j, k]):
                    result = {"skipped": _skip_reason(r, n_re, r_vals, d, n_shapes)}
                else:
                    result = {"MMD": float(MMD[i, j, k]),
                              "p": float(tThresh[i, j, k]),
                              "decision": ("fail to reject" if rslt[i, j, k] == 1
                                           else "reject")}
                _call(ctx, stage, "pmmd", "pMMD", args, result)


def _import_images(ctx: RunnerContext, img_dir: str, seg_kw: Dict[str, Any],
                   preview_results: Optional[PreviewResults],
                   bar_label: str = "Importing and segmenting images...",
                   indices=None):
    """Shared import-&-segment body: preview reuse rules + Progress events.

    ``indices`` restricts the import to those positions in the directory's
    discovery order (used for per-ensemble segmentation of a saved set, where
    a label selects images by position rather than by subdirectory).  Preview
    reuse is skipped when it is given — a preview covers the whole directory,
    not a label's slice.

    Returns ``(bnd, labels, img_info, n_total)``.
    """
    from evie.img_seg import SegParams, import_and_segment
    from evie.workflows import discover_and_validate_images

    img_params = SegParams(**seg_kw)
    img_files = discover_and_validate_images(img_dir)
    if not img_files:
        raise FileNotFoundError(f"No image files found in {img_dir}")
    n_total = len(img_files)

    prev = preview_results

    def _progress(total, label):
        state = {"done": 0}
        def cb(n):
            # Cancellation is cooperative, so it can only take effect where we
            # look.  Checking on every progress tick (not just at stage
            # boundaries) is what makes cancel responsive during a long import
            # instead of appearing to do nothing.
            ctx.check_cancelled()
            state["done"] += n
            ctx.emit(Progress(stage=Stage.IMPORT_SEGMENT, done=state["done"],
                              total=total, label=label))
        return cb

    if indices is not None:
        idxs = list(indices)
        bnd, labels, img_info = import_and_segment(
            img_dir, img_params, indices=idxs,
            progress_callback=_progress(len(idxs), bar_label),
        )
        return bnd, labels, img_info, n_total
    if prev is not None and len(prev.indices) >= n_total:
        bnd, labels, img_info = prev.bnd, prev.labels, prev.info
    elif prev is not None and prev.indices:
        rem_bnd, rem_labels, rem_info = import_and_segment(
            img_dir, img_params, exclude_indices=list(prev.indices),
            progress_callback=_progress(n_total - len(prev.indices),
                                        "Segmenting remaining images..."),
        )
        from evie.workflows import merge_preview_with_remainder
        bnd, labels, img_info = merge_preview_with_remainder(
            prev.bnd, prev.labels, prev.info, list(prev.indices),
            rem_bnd, rem_labels, rem_info, n_total)
    else:
        bnd, labels, img_info = import_and_segment(
            img_dir, img_params,
            progress_callback=_progress(n_total, bar_label),
        )
    return bnd, labels, img_info, n_total


def run_g2image(spec: RunSpec, ctx: RunnerContext,
                preview_results: Optional[PreviewResults] = None,
                preview_per_label: Optional[Dict[str, PreviewResults]] = None,
                ensembles: Optional[EnsembleResults] = None,
                ) -> Dict[str, Any]:
    """Execute the G2Image pipeline; returns the run summary dict."""
    from evie.img_seg import SegParams, import_and_segment
    from evie.planar_curves import srqd, SSTResult, sst_approx, sst_rmse, chiral_reference
    from evie.grassmannian import Gr_intrinsicmean, Gr_PGA
    from evie.spd import SPD_intrinsicmean, SPD_PGA

    if spec.seed is not None:
        np.random.seed(spec.seed)

    seg_kw = dict(spec.seg_kw)
    r, n_re, CUT, stype = spec.r, spec.n_re, spec.cut, spec.stype

    # Reference shape: chiral_reference, exactly as the CLI workflow builds it.
    # Never a circle: its symmetries leave both the seam and the direction of
    # traversal to rounding.
    ref_shp = chiral_reference(n_re)

    # ---- Stage 0 (optional): preview conversation --------------------------
    prev_bnd = prev_labels = prev_info = None
    prev_idx: list = []
    if preview_results is not None:
        prev_bnd = preview_results.bnd
        prev_labels = preview_results.labels
        prev_info = preview_results.info
        prev_idx = list(preview_results.indices)
    elif spec.preview:
        ctx.emit(StageStarted(stage=Stage.PREVIEW))
        while True:
            ctx.check_cancelled()
            img_params = SegParams(**seg_kw)
            k = spec.preview_count
            prev_bnd, prev_labels, prev_info = import_and_segment(
                spec.img_dir, img_params, indices=list(range(k)),
            )
            prev_idx = list(range(len(prev_info)))
            resp: PreviewResponse = ctx.ask("preview_decision", {
                "images": [{"name": i.name, "label": i.label,
                            "n_shapes": len(i.boundaries),
                            "method_used": i.method_used}
                           for i in prev_info],
                "seg_kw": dict(seg_kw),
            })
            if resp.action == "accept":
                break
            if resp.action == "abort":
                raise RunAborted("preview aborted by frontend")
            # retry: replace + re-validate seg params, loop
            new_spec = spec.with_seg_kw(resp.new_seg_kw or seg_kw)
            seg_kw = dict(new_spec.seg_kw)
            prev_bnd = prev_labels = prev_info = None
            prev_idx = []
        ctx.emit(StageCompleted(stage=Stage.PREVIEW,
                                summary={"accepted": True,
                                         "previewed": len(prev_idx)}))

    img_params = SegParams(**seg_kw)

    # ---- Stage 1: import & segment -----------------------------------------
    ctx.check_cancelled()
    ctx.emit(StageStarted(stage=Stage.IMPORT_SEGMENT))
    prev = (PreviewResults(bnd=prev_bnd, labels=prev_labels, info=prev_info,
                           indices=prev_idx)
            if prev_info is not None else None)
    bnd, labels, img_info, n_total = _import_images(
        ctx, spec.img_dir, seg_kw, prev)

    border_touch = border_frac = None
    if img_params.keep_border:
        from evie.workflows import compute_border_tags
        border_touch, border_frac = compute_border_tags(img_info, img_params)

    N = len(bnd)
    if N == 0:
        raise ValueError("No shapes extracted. Check directory and parameters.")

    ctx.sink("import_segment", {"img_info": img_info, "labels": labels,
                                "n_re": n_re, "border_touch": border_touch,
                                "border_frac": border_frac})
    _call(ctx, Stage.IMPORT_SEGMENT, "import_and_segment", "import_and_segment",
          {"img_dir": Path(spec.img_dir).name, **_seg_args(seg_kw, img_info)},
          {"images": len(img_info), "shapes": N})
    ctx.emit(StageCompleted(stage=Stage.IMPORT_SEGMENT,
                            summary={"n_images": len(img_info), "n_shapes": N}))
    ctx.emit(ViewReady(view="boundaries"))

    # ---- Stage 2: SRQD -------------------------------------------------------
    ctx.check_cancelled()
    ctx.emit(StageStarted(stage=Stage.SRQD))

    srqd_done = {"n": 0}
    def _srqd_cb(n):
        srqd_done["n"] += n
        ctx.emit(Progress(stage=Stage.SRQD, done=srqd_done["n"], total=N))

    srqd_result = srqd(
        bnd, n_re, stype, ref_shp, n_jobs=-1, verbose=False,
        progress_callback=_srqd_cb,
    )

    if r > N:
        r = max(1, int(0.9 * N))
        ctx.emit(Log(level="warning",
                     text=f"r reduced to {r} (exceeds sample count)"))

    SST = SSTResult(
        Xre=srqd_result.Xre, b=srqd_result.b, Xstnd=srqd_result.Xstnd,
        P=srqd_result.P, evals=srqd_result.evals, labels=labels,
        touches_border=border_touch, frame_frac=border_frac,
    )
    ctx.sink("srqd", {"SST": SST, "r": r})
    _call(ctx, Stage.SRQD, "srqd", "SRQD", {"n_re": n_re, "stype": stype},
          {"curves": N})
    ctx.emit(StageCompleted(stage=Stage.SRQD, summary={"n_re": n_re, "N": N}))
    ctx.emit(ViewReady(view="standardized"))

    # ---- Stage 3: Grassmannian PGA -------------------------------------------
    ctx.check_cancelled()
    ctx.emit(StageStarted(stage=Stage.PGA_GR))
    X0, karcher_hist = Gr_intrinsicmean(
        SST.Xstnd, verbose=spec.karcher_verbose, return_history=True)
    hist = np.ravel(np.asarray(karcher_hist, dtype=float)) if karcher_hist is not None else []
    _call(ctx, Stage.PGA_GR, "Gr_intrinsicmean", "Gr_intrinsicmean", {},
          {"iterations": len(hist), **({"|V|": float(hist[-1])} if len(hist) else {})})
    N_before = N
    if CUT:
        gr_pga = Gr_PGA(X0, SST, r, verbose=False, cut=True)
        U_r, T = gr_pga.U_r, gr_pga.gr_coords
        SST, X0 = gr_pga.SST, gr_pga.X0
        r = U_r.shape[1]
        N = SST.N
        # pruning is reported via StageCompleted summary + store "pruned"
        # (no Log event: CLI output parity — the old workflow printed nothing)
        ctx.sink("cut", {"SST": SST, "pruned": True, "r": r})
    else:
        gr_pga = Gr_PGA(X0, SST.Xstnd, r, verbose=False)
        U_r, T = gr_pga.U_r, gr_pga.gr_coords

    Sigma = gr_pga.Sigma
    SST.gr_coords = T[:r, :]
    _call(ctx, Stage.PGA_GR, "Gr_PGA", "Gr_PGA", {"r": r, "cut": bool(CUT)},
          {"shapes": N, **({"removed": N_before - N} if CUT else {})})
    # karcher_hist is the pre-cut Karcher iteration's convergence trace; when
    # CUT pruned shapes the stored mean X0 is the post-prune mean, but the
    # trace still faithfully documents that the mean computation converged.
    ctx.sink("pga_gr", {"X0": X0, "U_r": U_r, "Sigma": Sigma,
                        "karcher_hist": karcher_hist})
    ctx.emit(StageCompleted(stage=Stage.PGA_GR, summary={"r": r, "N": N}))
    ctx.emit(ViewReady(view="spectrum"))
    ctx.emit(ViewReady(view="karcher"))
    ctx.emit(ViewReady(view="mode_sweep"))

    # ---- Stage 4: SPD PGA ------------------------------------------------------
    ctx.check_cancelled()
    ctx.emit(StageStarted(stage=Stage.PGA_SPD))
    P0 = SPD_intrinsicmean(SST.P, verbose=False)
    _call(ctx, Stage.PGA_SPD, "SPD_intrinsicmean", "SPD_intrinsicmean")
    spd_pga = SPD_PGA(P0, SST.P, 3, verbose=False)
    SST.spd_coords = spd_pga.spd_coords
    _call(ctx, Stage.PGA_SPD, "SPD_PGA", "SPD_PGA", {"components": 3},
          {"shapes": int(SST.spd_coords.shape[1])})
    ctx.sink("pga_spd", {"P0": P0})
    ctx.emit(StageCompleted(stage=Stage.PGA_SPD, summary={"components": 3}))
    ctx.emit(ViewReady(view="coordinates"))

    # ---- Stage 5: reconstruction & distances -----------------------------------
    ctx.check_cancelled()
    ctx.emit(StageStarted(stage=Stage.RECONSTRUCT))
    SST = sst_approx(SST, X0, U_r, n_jobs=-1)
    _call(ctx, Stage.RECONSTRUCT, "sst_approx", "sst_approx", {"r": r})
    rmse_result = sst_rmse(SST, X0, U_r, T)
    _call(ctx, Stage.RECONSTRUCT, "sst_rmse", "sst_rmse", {},
          {"mean_rmse": float(np.mean(rmse_result.err)),
           "max_rmse": float(np.max(rmse_result.err))})

    dGr = np.sqrt(np.sum(T[:r, :] ** 2, axis=0))
    dSPD = np.sqrt(np.sum(SST.spd_coords ** 2, axis=0))
    dGr_max = max(np.max(dGr), 1e-12)
    dSPD_max = max(np.max(dSPD), 1e-12)
    dProd = np.sqrt((dGr / dGr_max) ** 2 + (dSPD / dSPD_max) ** 2)
    SST.dGr, SST.dSPD, SST.dProd = dGr, dSPD, dProd

    ctx.sink("reconstruct", {"SST": SST, "rmse_result": rmse_result})
    ctx.emit(StageCompleted(stage=Stage.RECONSTRUCT,
                            summary={"mean_rmse": float(np.mean(rmse_result.err)),
                                     "max_rmse": float(np.max(rmse_result.err))}))
    ctx.emit(ViewReady(view="distances"))
    ctx.emit(ViewReady(view="reconstruction"))
    ctx.emit(ViewReady(view="rmse"))

    return {
        "n_shapes": int(N), "r": int(r), "n_re": int(n_re),
        "mean_dProd": float(np.mean(dProd)),
        "mean_rmse": float(np.mean(rmse_result.err)),
    }


def _select_groups(ctx, spec, unique_labels):
    """Decide which two groups the two-sample test compares.

    Explicit ``spec.group_a``/``group_b`` win.  Otherwise two groups are used
    only when exactly two exist; more than that is an error rather than a
    silent choice.

    Inferring the pair from ``unique_labels[:2]`` would quietly discard any
    further groups and — because loose top-level images are labeled ``'root'``
    when subdirectories exist — turn a single-subfolder directory into a
    two-sample test of subfolder-vs-root.  Both would answer a question nobody
    asked, with confidence, so neither is inferred.
    """
    if spec.group_a is not None and spec.group_b is not None:
        missing = [g for g in (spec.group_a, spec.group_b)
                   if g not in unique_labels]
        if missing:
            ctx.emit(Log(level="error", text=(
                f"Requested ensemble(s) {missing} produced no shapes. "
                f"Groups with shapes: {list(unique_labels)}.")))
            raise RunAborted("requested group produced no shapes")
        return [spec.group_a, spec.group_b]

    if len(unique_labels) > 2:
        ctx.emit(Log(level="error", text=(
            f"{len(unique_labels)} groups found ({list(unique_labels)}), but a "
            "two-sample test compares exactly two. Choose the two ensembles "
            "explicitly rather than letting the first two win.")))
        raise RunAborted("ambiguous ensemble selection; explicit choice required")

    from evie.img_seg import ROOT_LABEL
    if ROOT_LABEL in unique_labels:
        # Exactly two groups, one of which is the loose top-level images: a
        # single subfolder next to stray files.  This looks like a designed
        # two-sample split and is almost never meant as one, so it is the one
        # two-group case that still requires an explicit choice.
        other = [g for g in unique_labels if g != ROOT_LABEL]
        ctx.emit(Log(level="error", text=(
            f"Found one subfolder ({other[0]!r}) plus loose images in the "
            f"dataset root. Comparing {other[0]!r} against the loose files is "
            "rarely intended, so it will not be assumed. Select both ensembles "
            "explicitly if that is the comparison you want, or move the loose "
            "images into their own subfolder.")))
        raise RunAborted("subfolder-vs-root requires an explicit choice")

    return list(unique_labels[:2])


def combine_ensembles(SST1, SST2, labels_arr, lbl):
    """Interleave two per-ensemble SSTs back into ORIGINAL boundary order.

    ``labels_arr`` is the per-boundary label array in discovery order; samples
    with ``lbl[0]`` come from ``SST1`` (in order), ``lbl[1]`` from ``SST2``.
    Returns ``(combined_SST, r_eff)``; the combined SST carries
    dGr/dSPD/dProd.  Returns ``None`` when the inputs don't line up (e.g. a
    single-group abort).  Extracted from the mmd runner so session load can
    rebuild the unified per-sample view from a saved file with the exact same
    math.  The witness is interleaved the same way by ``ResultStore.witness``,
    which recomputes it at whichever tested cell the dashboard asks for.
    """
    if SST1 is None or SST2 is None or labels_arr is None:
        return None
    idx1 = [i for i in range(len(labels_arr)) if labels_arr[i] == lbl[0]]
    idx2 = [i for i in range(len(labels_arr)) if labels_arr[i] == lbl[1]]
    if len(idx1) != SST1.N or len(idx2) != SST2.N:
        return None
    from evie.planar_curves import SSTResult

    n_tot = SST1.N + SST2.N

    def _by_shape(a1, a2):
        """Place two per-ensemble arrays into combined sample order.

        Row-indexed ``(N, d)`` and column-indexed ``(r, N)`` fields are told
        apart by consulting BOTH ensembles.  Testing only ``a1.shape[0] ==
        SST1.N`` is ambiguous whenever ``r`` happens to equal the first
        ensemble's sample count — a 4-shape ensemble analyzed at r=4 made
        ``gr_coords`` square, so a ``(r, N)`` array was treated as ``(N, d)`` and the
        assignment blew up with a shape mismatch.  Rare, but it depends only on
        the numbers a user picks, so it was reachable from the UI.

        For a genuinely square-and-equal case both readings remain possible;
        the row-indexed reading is kept, matching the previous behavior.
        """
        a1, a2 = np.asarray(a1), np.asarray(a2)
        if a1.ndim == 3:                       # (n_re, d, N)
            out = np.zeros(a1.shape[:2] + (n_tot,), dtype=a1.dtype)
            out[:, :, idx1] = a1
            out[:, :, idx2] = a2
            return out
        row_like = (a1.shape[0] == SST1.N and a2.shape[0] == SST2.N
                    and a1.shape[1:] == a2.shape[1:])
        if row_like:                           # (N, d) row-indexed
            out = np.zeros((n_tot,) + a1.shape[1:], dtype=a1.dtype)
            out[idx1] = a1
            out[idx2] = a2
        else:                                  # (r, N) column-indexed
            out = np.zeros((a1.shape[0], n_tot), dtype=a1.dtype)
            out[:, idx1] = a1
            out[:, idx2] = a2
        return out

    comb = SSTResult(
        Xre=_by_shape(SST1.Xre, SST2.Xre),
        b=_by_shape(SST1.b, SST2.b),
        Xstnd=_by_shape(SST1.Xstnd, SST2.Xstnd),
        P=_by_shape(SST1.P, SST2.P),
        evals=_by_shape(SST1.evals, SST2.evals),
        labels=np.asarray(labels_arr),
        gr_coords=_by_shape(SST1.gr_coords, SST2.gr_coords),
        spd_coords=_by_shape(SST1.spd_coords, SST2.spd_coords),
    )
    r_eff = comb.gr_coords.shape[0]
    dGr = np.sqrt(np.sum(comb.gr_coords ** 2, axis=0))
    dSPD = np.sqrt(np.sum(comb.spd_coords ** 2, axis=0))
    dProd = np.sqrt((dGr / max(np.max(dGr), 1e-12)) ** 2
                    + (dSPD / max(np.max(dSPD), 1e-12)) ** 2)
    comb.dGr, comb.dSPD, comb.dProd = dGr, dSPD, dProd
    return comb, int(r_eff)


def run_mmdg2image(spec: RunSpec, ctx: RunnerContext,
                   preview_results: Optional[PreviewResults] = None,
                   preview_per_label: Optional[Dict[str, PreviewResults]] = None,
                   ensembles: Optional[EnsembleResults] = None,
                   ) -> Dict[str, Any]:
    """Execute the mmdG2Image two-sample pipeline; returns the summary dict.

    Interactive recovery flows (second directory, sub-region partition) are
    frontend concerns: on a single-group split this runner sinks its partial
    results (``single_group=True``) and aborts; the frontend may re-run with
    an :class:`EnsembleResults` injection, which skips import & split.
    """
    from evie.mmd.shapemmd import (
        shapemmd, MMDParams, srqd_phase_total, mmd_phase_total,
    )
    from evie.planar_curves import chiral_reference

    if spec.seed is not None:
        np.random.seed(spec.seed)

    params = MMDParams(sig=-1, shuff=spec.shuff, alpha=spec.alpha,
                       stnd=False, test=spec.test)
    r_vals, nre_vals = list(spec.r_vals), list(spec.nre_vals)

    # ---- Stage 1: import, segment, split into two ensembles ----------------
    ctx.check_cancelled()
    ctx.emit(StageStarted(stage=Stage.IMPORT_SEGMENT))

    if ensembles is not None:
        X1, X2, lbl = ensembles.X1, ensembles.X2, list(ensembles.lbl)
        bnd, labels, img_info = ensembles.bnd, ensembles.labels, ensembles.img_info
        N = len(bnd) if bnd else len(X1) + len(X2)
        ctx.sink("import_segment", {"img_info": img_info, "labels": labels,
                                    "bnd": bnd})
        ctx.emit(StageCompleted(
            stage=Stage.IMPORT_SEGMENT,
            summary={"n_images": len(img_info or []), "n_shapes": N,
                     "lbl": lbl, "n1": len(X1), "n2": len(X2),
                     "injected": True}))
    else:
        if spec.seg_kw_per_label:
            # Distinct methods per subdirectory (v2.1.0): each subdir is
            # segmented as a flat directory, labels overridden to the subdir
            # name so the split below works (mirrors _segment_per_label).
            all_bnd, all_labels, all_info = [], [], []
            # A saved custom-ensemble set has no subdirectory per label — its
            # images live in other directories entirely — so labels are
            # selected by POSITION there instead of by a path join.  This is
            # what makes "per-ensemble segmentation, as usual" true for a
            # hand-built set rather than only for subfolder datasets.
            from evie.ensembles import is_ensemble_dir
            ens_idx = None
            if is_ensemble_dir(spec.img_dir):
                from evie.ensembles import label_indices
                ens_idx = label_indices(spec.img_dir)
            for sub_lbl, sk in spec.seg_kw_per_label.items():
                ctx.check_cancelled()
                prev = (preview_per_label or {}).get(sub_lbl)
                if ens_idx is not None:
                    sub_bnd, _, sub_inf, _ = _import_images(
                        ctx, spec.img_dir, sk, None,
                        bar_label=f"Segmenting '{sub_lbl}'...",
                        indices=ens_idx.get(sub_lbl, []))
                else:
                    sub_path = str(Path(spec.img_dir) / sub_lbl)
                    sub_bnd, _, sub_inf, _ = _import_images(
                        ctx, sub_path, sk, prev,
                        bar_label=f"Segmenting '{sub_lbl}'...")
                for info in sub_inf:
                    info.label = sub_lbl
                _call(ctx, Stage.IMPORT_SEGMENT, "import_and_segment",
                      "import_and_segment",
                      {"img_dir": f"{Path(spec.img_dir).name}/{sub_lbl}",
                       **_seg_args(sk, sub_inf)},
                      {"images": len(sub_inf), "shapes": len(sub_bnd)})
                all_bnd.extend(sub_bnd)
                all_labels.extend([sub_lbl] * len(sub_bnd))
                all_info.extend(sub_inf)
            bnd = all_bnd
            labels = np.array(all_labels, dtype=str)
            img_info = all_info
        else:
            bnd, labels, img_info, _ = _import_images(
                ctx, spec.img_dir, dict(spec.seg_kw), preview_results)

        N = len(bnd)
        if N == 0:
            raise ValueError(
                "No shapes extracted. Check directory and parameters.")

        unique_labels = list(dict.fromkeys(labels))
        if len(unique_labels) < 2:
            # Frontend decides how to recover; partial results stay useful.
            ctx.sink("import_segment", {
                "img_info": img_info, "labels": labels, "bnd": bnd,
                "single_group": True, "found_label": str(unique_labels[0]),
            })
            ctx.emit(ViewReady(view="boundaries"))
            # RunAborted's message is dropped by the executor (Cancelled carries
            # no reason), so say it here or the frontend shows a bare
            # "cancelled" with nothing actionable in it.
            ctx.emit(Log(
                level="error",
                text=(f"A two-sample test needs two ensembles, but only one "
                      f"group ('{unique_labels[0]}') was found. Point at a "
                      "directory whose subfolders are the two ensembles, or "
                      "use the EVIE terminal UI to recover by adding a second "
                      "directory / partitioning into sub-regions."),
            ))
            raise RunAborted("single group; frontend recovery required")

        lbl = _select_groups(ctx, spec, unique_labels)

        # Drop shapes outside the chosen pair BEFORE anything downstream sees
        # them.  Sample index is a first-class object here: bnd/labels/img_info
        # and the combined SST must describe the same samples, or hover, pins
        # and the image panels all point at different shapes.  When the pair
        # covers every group this is a no-op, which is what keeps the
        # parity test bit-identical.
        if len(lbl) < len(unique_labels):
            keep = [i for i in range(N) if labels[i] in lbl]
            bnd = [bnd[i] for i in keep]
            labels = np.asarray([labels[i] for i in keep], dtype=str)
            img_info = [inf for inf in img_info
                        if getattr(inf, "label", None) in lbl]
            N = len(bnd)
            if N == 0:
                raise ValueError(
                    f"No shapes remain after selecting ensembles {lbl}.")

        X1 = [bnd[i] for i in range(N) if labels[i] == lbl[0]]
        X2 = [bnd[i] for i in range(N) if labels[i] == lbl[1]]
        if not spec.seg_kw_per_label:        # per-label runs named each import
            _call(ctx, Stage.IMPORT_SEGMENT, "import_and_segment",
                  "import_and_segment",
                  {"img_dir": Path(spec.img_dir).name,
                   **_seg_args(dict(spec.seg_kw), img_info)},
                  {"images": len(img_info), lbl[0]: len(X1), lbl[1]: len(X2)})

        border = {}
        img_params_border = None
        if spec.seg_kw_per_label is None and dict(spec.seg_kw).get("keep_border"):
            from evie.img_seg import SegParams
            from evie.workflows import compute_border_tags
            img_params_border = SegParams(**spec.seg_kw)
            bt, bf = compute_border_tags(img_info, img_params_border)
            border = {"border_touch": bt, "border_frac": bf}

        ctx.sink("import_segment", {"img_info": img_info, "labels": labels,
                                    "bnd": bnd, **border})
        ctx.emit(StageCompleted(
            stage=Stage.IMPORT_SEGMENT,
            summary={"n_images": len(img_info), "n_shapes": N, "lbl": lbl,
                     "n1": len(X1), "n2": len(X2), "injected": False}))

    ctx.emit(ViewReady(view="boundaries"))

    if len(X1) == 0 or len(X2) == 0:
        raise ValueError("One or both ensembles are empty.")
    ctx.sink("ensembles", {"X1": X1, "X2": X2, "lbl": lbl})
    ctx.emit(ViewReady(view="ensembles"))

    # ---- Stage 2: MMD grid ---------------------------------------------------
    ctx.check_cancelled()
    ctx.emit(StageStarted(stage=Stage.MMD))

    from contextlib import contextmanager

    _call(ctx, Stage.MMD, "shapemmd", "shapemmd",
          {"r_vals": r_vals, "nre_vals": nre_vals, "alpha": spec.alpha,
           "shuff": spec.shuff, "test": spec.test,
           **({"cut": True} if spec.cut else {})})

    @contextmanager
    def _srqd_phase(n_re_local, n1, n2):
        ctx.check_cancelled()
        # both ensembles into one chart, once per grid column
        _call(ctx, Stage.MMD, "sst_tPCA", "sst_tPCA",
              {"n_re": n_re_local, "curves": f"{n1}+{n2}"})
        total = srqd_phase_total(n1, n2)
        label = f"SRQD (n_re={n_re_local}, {n1}+{n2} curves)..."
        state = {"done": 0}

        def advance(n):
            ctx.check_cancelled()      # responsive cancel mid-SRQD
            state["done"] += n
            ctx.emit(Progress(stage=Stage.SRQD, done=state["done"],
                              total=total, label=label))

        def step(step_label):
            ctx.emit(Log(level="step", text=step_label or ""))

        yield (advance, step)

    @contextmanager
    def _mmd_phase(n_re_local, n_r_local):
        ctx.check_cancelled()
        n_tests = 2 if params.test == "both" else 1
        total = mmd_phase_total(n_r_local, params)
        label = (f"pMMD (n_re={n_re_local}, {n_r_local}x{n_tests} cells, "
                 f"{params.shuff} permutations)...")
        state = {"done": 0}

        def advance(n):
            ctx.check_cancelled()      # responsive cancel mid-bootstrap
            state["done"] += n
            ctx.emit(Progress(stage=Stage.MMD, done=state["done"],
                              total=total, label=label))

        yield advance

    # Closed curves are registered against chiral_reference at every n_re of
    # the grid, as run_g2image registers them.  The archetype is closed, so
    # open curves keep srqd's first-curve default.
    ref_shape = chiral_reference if spec.stype == "periodic" else None
    MMD, rslt, tThresh, SST1, SST2, X0, U_r, wit1, wit2 = shapemmd(
        r_vals, nre_vals, X1, X2, params, stype=spec.stype,
        srqd_phase_factory=_srqd_phase,
        mmd_phase_factory=_mmd_phase,
        ref_shape=ref_shape,
        cut=spec.cut,
    )

    # Cut-locus removal runs on the POOLED ensembles inside every grid column,
    # so the returned SST1/SST2 (the last feasible n_re) can be smaller than
    # X1/X2.  `kept` maps their rows back to the boundaries passed in.
    kept1 = getattr(SST1, "kept", None)
    kept2 = getattr(SST2, "kept", None)
    pruned = kept1 is not None or kept2 is not None
    n_removed = 0
    if pruned:
        n_removed = int((len(X1) - SST1.N) + (len(X2) - SST2.N))
        ctx.emit(Log(level="info", text=(
            f"cut: {n_removed} shape(s) beyond the convexity radius pi/4 "
            f"removed from the pooled ensembles ({len(X1) - SST1.N} from "
            f"{lbl[0]!r}, {len(X2) - SST2.N} from {lbl[1]!r}) at "
            f"n_re={SST1.n_re}, the grid column shown per shape")))

    rslt_3d = np.atleast_3d(np.asarray(rslt))
    n_reject = int(np.nansum(rslt_3d == 0))
    n_tests_total = int(np.sum(~np.isnan(rslt_3d)))
    _mmd_cells(ctx, Stage.MMD, r_vals, nre_vals, params.test,
               MMD, rslt, tThresh, d=int(np.asarray(X1[0]).shape[1]),
               n_shapes=len(X1) + len(X2))

    # wit1/wit2 belong to witness_cell(r_vals, nre_vals, rslt); sig/stnd let
    # the store recompute the witness at another tested r of SST1's n_re.
    ctx.sink("mmd", {"MMD": MMD, "rslt": rslt, "tThresh": tThresh,
                     "SST1": SST1, "SST2": SST2, "X0": X0, "U_r": U_r,
                     "wit1": wit1, "wit2": wit2,
                     "r_vals": r_vals, "nre_vals": nre_vals,
                     "test": params.test, "sig": params.sig,
                     "stnd": params.stnd, "lbl": list(lbl),
                     "seg_scale": seg_scale(spec.seg_kw,
                                            spec.seg_kw_per_label)})
    mmd_summary = {"n_reject": n_reject, "n_tests": n_tests_total}
    if spec.cut:
        mmd_summary["n_removed"] = n_removed
    ctx.emit(StageCompleted(stage=Stage.MMD, summary=mmd_summary))
    ctx.emit(ViewReady(view="decisions"))
    ctx.emit(ViewReady(view="witness"))

    # Unified per-sample view for the dashboard: a combined SST rebuilt in
    # ORIGINAL boundary order so the identity bridge holds (global sample
    # index == boundary key).  SST1/SST2 are the last-grid-cell results and
    # share X0/U_r, exactly as the workflow's witness overlays consume them.
    labels_arr = None
    if labels is not None:
        try:
            labels_arr = np.asarray(labels)
        except Exception:
            labels_arr = None
    if labels_arr is not None and bnd and len(labels_arr) == len(bnd):
        if pruned:
            # Keep only the survivors' labels, in boundary order, so the
            # combined view lines up with SST1/SST2.  The one-to-one map from
            # sample index to boundary no longer holds, exactly as for a
            # single-ensemble cut, and the store is told so.
            survive = np.ones(len(labels_arr), dtype=bool)
            for tag, kept in ((lbl[0], kept1), (lbl[1], kept2)):
                if kept is not None:
                    survive[np.flatnonzero(labels_arr == tag)] = kept
            labels_arr = labels_arr[survive]
            ctx.sink("cut", {"pruned": True, "n_removed": n_removed})
        combined = combine_ensembles(SST1, SST2, labels_arr, lbl)
        if combined is not None:
            comb, r_eff = combined
            ctx.sink("mmd_samples", {"SST": comb, "r": r_eff})
            ctx.emit(ViewReady(view="distances"))

    # ---- Stage 3 (optional): scale sweep ------------------------------------
    # Mirrors the workflow's _run_scale_sweep byte-for-byte: per scale, the
    # shared sweep_ensembles helper re-segments (respecting per-label seg),
    # then the same shapemmd call runs the grid.  Runs AFTER the main results
    # so a canceled sweep leaves them intact.
    summary = {
        "n_shapes": int(len(X1) + len(X2)),
        "n1": len(X1), "n2": len(X2), "lbl": list(lbl),
        "n_reject": n_reject, "n_tests": n_tests_total,
    }
    if spec.cut:
        summary["n_removed"] = n_removed
    if spec.scales:
        ctx.check_cancelled()
        ctx.emit(StageStarted(stage=Stage.SWEEP))
        from evie.workflows.mmd_g2_image import (
            build_sweep_cache, sweep_ensembles,
        )

        scale_vals = [float(s) for s in spec.scales]
        n_scales, n_r, n_nre = len(scale_vals), len(r_vals), len(nre_vals)
        num_tests = 2 if params.test == "both" else 1
        MMD_all = np.full((n_scales, n_r, n_nre, num_tests), np.nan)
        rslt_all = np.full_like(MMD_all, np.nan)
        tThresh_all = np.full_like(MMD_all, np.nan)
        Nshp = np.zeros((n_scales, 2), dtype=int)

        # masks are scale-independent — segment ONCE, replay the mask→curve
        # tail per scale (bit-identical to re-segmenting; see sweep_ensembles).
        # That segmentation takes as long as the import, so it is counted per
        # image, as the import is, and a cancel is honoured on every image.
        from evie.workflows import discover_and_validate_images
        if spec.seg_kw_per_label is not None:
            n_imgs = sum(
                len(discover_and_validate_images(str(Path(spec.img_dir) / sub)))
                for sub in spec.seg_kw_per_label)
        else:
            n_imgs = len(discover_and_validate_images(spec.img_dir))
        seg_label = ("Scale sweep — segmenting the images once "
                     "(the scale only changes how outlines are traced)")
        seg_done = {"n": 0}

        def _sweep_seg_progress(n):
            ctx.check_cancelled()
            seg_done["n"] += n
            ctx.emit(Progress(stage=Stage.SWEEP, done=seg_done["n"],
                              total=n_imgs, label=seg_label))

        ctx.emit(Progress(stage=Stage.SWEEP, done=0, total=n_imgs,
                          label=seg_label))
        sweep_cache = build_sweep_cache(
            spec.img_dir, dict(spec.seg_kw),
            seg_kw_per_label=spec.seg_kw_per_label,
            progress_callback=_sweep_seg_progress)

        for i_s, scale in enumerate(scale_vals):
            ctx.check_cancelled()
            ctx.emit(Progress(stage=Stage.SWEEP, done=i_s, total=n_scales,
                              label=f"Scale sweep — scale {scale:g} "
                                    f"({i_s + 1}/{n_scales})"))
            X1_s, X2_s = sweep_ensembles(
                spec.img_dir, dict(spec.seg_kw), scale, lbl,
                seg_kw_per_label=spec.seg_kw_per_label, cache=sweep_cache)
            Nshp[i_s] = [len(X1_s), len(X2_s)]
            _call(ctx, Stage.SWEEP, "sweep_ensembles", "boundaries_from_masks",
                  {"scale": scale}, {lbl[0]: len(X1_s), lbl[1]: len(X2_s)})
            if len(X1_s) == 0 or len(X2_s) == 0:
                continue
            M, rs, tt, *_ = shapemmd(
                r_vals, nre_vals, X1_s, X2_s, params, stype="periodic",
                ref_shape=chiral_reference, cut=spec.cut)
            MMD_all[i_s] = M
            rslt_all[i_s] = rs
            tThresh_all[i_s] = tt
            rs3 = np.atleast_3d(np.asarray(rs))
            _call(ctx, Stage.SWEEP, "shapemmd", "shapemmd", {"scale": scale},
                  {"rejected": f"{int(np.nansum(rs3 == 0))} of "
                               f"{int(np.sum(~np.isnan(rs3)))}"})

        ctx.emit(Progress(stage=Stage.SWEEP, done=n_scales, total=n_scales,
                          label="Scale sweep"))
        ctx.sink("mmd_sweep", {"scale_vals": np.array(scale_vals),
                               "MMD_all": MMD_all, "rslt_all": rslt_all,
                               "tThresh_all": tThresh_all, "Nshp": Nshp})
        ctx.emit(StageCompleted(
            stage=Stage.SWEEP,
            summary={"n_scales": n_scales,
                     "n_reject": int(np.nansum(rslt_all == 0)),
                     "n_tests": int(np.sum(~np.isnan(rslt_all)))}))
        ctx.emit(ViewReady(view="sweep"))
        summary["n_scales"] = n_scales

    return summary


RUNNERS = {"g2image": run_g2image, "mmdg2image": run_mmdg2image}
