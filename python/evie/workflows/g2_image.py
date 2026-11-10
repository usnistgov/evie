"""Interactive G2Image workflow -- shape analysis pipeline."""

import numpy as np
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn

from evie.prompts import prompt_data_directory, prompt_seg_params, prompt_pipeline_params
from evie.validation import (
    scoped_external_sources, validate_input_dir, validate_seg_params,
    validate_pipeline_params,
)
from evie.session import SessionRecord, save_session


@scoped_external_sources
def run(console: Console, *, replay=None, quick=False,
        img_dir_override=None, allow_external: bool = False,
        config=None, save_profile_name: str = None) -> bool:
    """Run the G2Image pipeline interactively.

    Parameters
    ----------
    replay : SessionRecord, optional
        If provided, skip prompts and reuse stored params.
    quick : bool
        If True, skip prompts and use defaults (r=40, n_re=500, morph).
    img_dir_override : str, optional
        Override the image directory (used with --quick --dir).
    config : EvieConfig, optional
        Loaded ``.evierc`` configuration. When provided, parameter prompts
        are pre-filled from the matching directory profile (or ``[defaults]``)
        before the user is asked to confirm / override.
    save_profile_name : str, optional
        If set, the seg + pipeline parameters actually used by this run are
        written back to the config file under this profile name once the run
        completes.

    Returns True if results were saved, False otherwise.
    """
    console.print("\n[accent.bold]--- Analyze Shapes (G2Image) ---[/]\n")

    prev_bnd = prev_labels = prev_info = None
    prev_idx: list = []
    n_total = 0

    if replay is not None and replay.seg_kw and replay.pipeline_kw:
        # The directory comes from the session history FILE, not from this
        # launch, so it is checked like one typed in now.  (The spec below
        # skips the check on the strength of "validated above"; for a replay
        # nothing above had validated it.)
        img_dir = validate_input_dir(replay.img_dir,
                                     allow_external=allow_external)
        seg_kw = replay.seg_kw
        r = replay.pipeline_kw["r"]
        n_re = replay.pipeline_kw["n_re"]
        CUT = replay.pipeline_kw["cut"]
        from evie.session import format_replay_table
        console.print(f"  [muted]Replaying session:[/]\n")
        console.print(format_replay_table(replay))
        console.print()
    elif quick:
        from evie.workflows import setup_data_path, default_seg_kw, apply_battery_defaults
        DATA_PATH = setup_data_path()

        if img_dir_override:
            img_dir = validate_input_dir(img_dir_override, allow_external=allow_external)
        else:
            img_dir = validate_input_dir(prompt_data_directory(console, DATA_PATH),
                                    allow_external=allow_external)

        # Quick-start seeds from config when present, otherwise built-in defaults
        cfg_defaults = _resolve_config_defaults(config, img_dir)
        seg_kw = _seed_seg_kw_from_defaults(default_seg_kw(), cfg_defaults)
        seg_kw = validate_seg_params(seg_kw)
        r = int(cfg_defaults.get("r", 40))
        n_re = int(cfg_defaults.get("n_re", 500))
        cut = bool(cfg_defaults.get("cut", False))
        r, n_re, CUT = validate_pipeline_params(r, n_re, cut)
        apply_battery_defaults(img_dir, seg_kw)

        console.print(f"  [muted]Quick-start: {img_dir}[/]")
        console.print(f"  [muted]  seg={seg_kw.get('seg_type')}, "
                      f"scale={seg_kw.get('scale')}, r={r}, n_re={n_re}, "
                      f"cut={CUT}[/]\n")
    else:
        from evie.workflows import setup_data_path, apply_battery_defaults
        DATA_PATH = setup_data_path()

        img_dir = validate_input_dir(prompt_data_directory(console, DATA_PATH),
                                allow_external=allow_external)

        cfg_defaults = _resolve_config_defaults(config, img_dir)
        seg_kw = validate_seg_params(
            prompt_seg_params(console, img_dir, defaults=cfg_defaults)
        )
        apply_battery_defaults(img_dir, seg_kw)
        if seg_kw.get("sub_reg") and "battery" in img_dir.lower():
            console.print(f"  [muted]Auto-detected battery data; sub_reg set to "
                          f"{seg_kw['sub_reg']}[/]")

        # Preview segmentation on a few images before committing
        from evie.preview import preview_seg_loop
        seg_kw, prev_bnd, prev_labels, prev_info, prev_idx, n_total = \
            preview_seg_loop(console, img_dir, seg_kw)

        r, n_re, CUT = prompt_pipeline_params(console, defaults=cfg_defaults)
        r, n_re, CUT = validate_pipeline_params(r, n_re, CUT)

    # -- Run the pipeline on the engine (one engine, two frontends) --
    from evie.img_seg import SegParams
    from evie.engine import Engine, RunSpec, PreviewResults, drive, RunFailed

    img_params = SegParams(**seg_kw)

    # Close any leftover matplotlib/tkinter windows before parallel compute.
    # ``plt.close("all")`` closes figures but leaves stale Image/Variable
    # refs in the parent that point at a destroyed Tk root.  Without an
    # explicit gc, those finalizers fire later — typically interleaved with
    # the multiprocessing progress bar — printing
    # ``Exception ignored in: <function Image.__del__>`` from a worker
    # context where Tk is gone.  Forcing collection here drains them at a
    # quiet point in the output instead.
    try:
        import gc
        import matplotlib.pyplot as plt
        plt.close("all")
        gc.collect()
    except ImportError:
        pass

    # -- Build the validated run spec (same validators, same params) --
    spec = RunSpec.create(
        "g2image", img_dir, seg_kw, r=r, n_re=n_re, cut=CUT,
        karcher_verbose=True,        # convergence history stays visible
        # This launch's setting, never a bare True: the spec carries it into
        # the run, where a saved set's sources are opened.  (It was True "to
        # skip a check already made", which would now let any run reach
        # outside the data root.)
        allow_external=allow_external,
    )

    # Preview results from the interactive loop are injected so the engine
    # reuses accepted boundaries instead of re-segmenting (same reuse rules
    # as before: all previewed -> reuse outright; some -> segment remainder).
    preview_results = None
    _have_preview = (not replay and not quick and prev_bnd is not None)
    if _have_preview:
        preview_results = PreviewResults(
            bnd=prev_bnd, labels=prev_labels, info=prev_info,
            indices=list(prev_idx), n_total=n_total,
        )

    # -- Drive the engine, rendering events through Rich --
    from evie.workflows import collect_frame_warnings
    handle = Engine().start_run(spec, preview_results=preview_results)
    adapter = _RichEventAdapter(
        console, handle, seg_kw=seg_kw, n_re=n_re,
        reuse_all=(_have_preview and len(prev_idx) >= n_total),
        partial=(_have_preview and 0 < len(prev_idx) < n_total),
    )
    try:
        with collect_frame_warnings(console):
            terminal = drive(handle, on_event=adapter)
    finally:
        adapter.close()

    if isinstance(terminal, RunFailed):
        msg = terminal.error.split(": ", 1)[-1]
        console.print(f"[error]{msg}[/]")
        return False

    # -- Pull results from the sample-indexed store --
    store = handle.store
    SST = store.get("SST")
    X0, U_r, Sigma, P0 = (store.get("X0"), store.get("U_r"),
                          store.get("Sigma"), store.get("P0"))
    rmse_result = store.get("rmse_result")
    img_info = store.get("img_info")
    r = store.get("r")               # may have been clamped / cut-pruned
    N = SST.N
    dGr, dSPD, dProd = SST.dGr, SST.dSPD, SST.dProd
    dGr_max = max(np.max(dGr), 1e-12)
    dSPD_max = max(np.max(dSPD), 1e-12)

    # -- Summary table --
    console.print()
    tbl = Table(title="G2Image Summary", show_header=True,
                header_style="table.header")
    tbl.add_column("Metric", style="table.label")
    tbl.add_column("Value", justify="right")
    tbl.add_row("Shapes analyzed", str(N))
    tbl.add_row("Landmarks (n_re)", str(n_re))
    tbl.add_row("PGA dimension (r)", str(r))
    tbl.add_row("Mean Gr distance", f"{np.mean(dGr):.6f}")
    tbl.add_row("Mean SPD distance", f"{np.mean(dSPD):.6f}")
    tbl.add_row("Mean product distance", f"{np.mean(dProd):.6f}")
    tbl.add_row("Mean recon. RMSE", f"{np.mean(rmse_result.err):.6f}")
    tbl.add_row("Max recon. RMSE", f"{np.max(rmse_result.err):.6f}")
    console.print(tbl)

    # -- Step 7: Plots (interactive menu) --
    plot_options = _build_g2_plot_options(
        img_info=img_info, img_params=img_params,
        SST=SST, N=N,
        dGr=dGr, dSPD=dSPD, dProd=dProd,
        dGr_max=dGr_max, dSPD_max=dSPD_max,
        rmse_result=rmse_result, console=console,
    )
    from evie.workflows import offer_plot_menu, render_plots_with_spinner
    selected = offer_plot_menu(console, plot_options)
    render_plots_with_spinner(console, plot_options, selected)

    # -- Save results --
    from evie.save import build_save_dict_g2, prompt_save

    results = build_save_dict_g2(
        SST=SST, X0=X0, U_r=U_r, Sigma=Sigma, P0=P0,
        r=r, n_re=n_re, CUT=CUT, seg_kw=seg_kw, img_dir=img_dir,
        rmse_result=rmse_result, img_info=img_info,
    )
    saved = prompt_save(console, results, img_dir, "g2_image")

    # -- Save session --
    dir_name = Path(img_dir).name
    record = SessionRecord(
        timestamp=datetime.now().isoformat(timespec="seconds"),
        workflow="g2_image",
        img_dir=img_dir,
        n_shapes=N,
        r=r,
        n_re=n_re,
        summary=f"{N} shapes ({dir_name})",
        seg_kw=seg_kw,
        pipeline_kw={"r": r, "n_re": n_re, "cut": CUT},
    )
    save_session(record)
    console.print(f"\n [success]Session saved.[/]\n")

    # -- Save profile (--save-profile) --
    if save_profile_name:
        try:
            from evie.config import save_profile
            profile_params = dict(seg_kw)
            profile_params.update({"r": r, "n_re": n_re, "cut": CUT})
            path = save_profile(save_profile_name, profile_params)
            console.print(
                f" [success]Profile '{save_profile_name}' saved to {path}[/]\n"
            )
        except Exception as exc:
            console.print(
                f" [warning]Failed to save profile '{save_profile_name}': "
                f"{exc}[/]\n"
            )

    return saved


# ---------------------------------------------------------------------------
# Engine event -> Rich rendering adapter
# ---------------------------------------------------------------------------

class _RichEventAdapter:
    """Render engine events with the same bars/prints the inline pipeline had.

    Stage transitions open/close Rich Progress contexts; the segmentation
    summary, border summary, and per-stage prints fire on StageCompleted so
    console output order matches the pre-engine workflow line for line.
    """

    _SPINNERS = {
        "pga_gr": "Running Grassmannian PGA...",
        "pga_spd": "Running SPD PGA...",
        "reconstruct": "Computing approximations and distances...",
    }

    def __init__(self, console, handle, *, seg_kw, n_re,
                 reuse_all: bool, partial: bool):
        self.console = console
        self.handle = handle
        self.seg_kw = seg_kw
        self.n_re = n_re
        self.reuse_all = reuse_all
        self.partial = partial
        self._prog = None
        self._task = None
        self._done = 0
        self._pending_desc = None

    # -- progress plumbing --

    def _spinner(self, desc):
        self._close_prog()
        prog = Progress(SpinnerColumn(), TextColumn("{task.description}"),
                        console=self.console)
        prog.start()
        prog.add_task(desc, total=None)
        self._prog = prog

    def _bar_lazy(self, desc):
        """Bar opens on the first Progress event (which carries the total)."""
        self._close_prog()
        self._pending_desc = desc
        self._done = 0

    def _advance(self, ev):
        if self._prog is None and self._pending_desc is not None:
            from evie.workflows import make_progress_bar
            self._prog = make_progress_bar(self.console)
            self._prog.start()
            self._task = self._prog.add_task(self._pending_desc,
                                             total=ev.total)
            self._pending_desc = None
        if self._prog is not None and self._task is not None:
            self._prog.advance(self._task, ev.done - self._done)
            self._done = ev.done

    def _close_prog(self):
        if self._prog is not None:
            self._prog.stop()
        self._prog = None
        self._task = None
        self._pending_desc = None

    def close(self):
        self._close_prog()

    # -- event dispatch --

    def __call__(self, ev):
        from evie.engine import StageStarted, Progress as ProgressEv, Log, \
            StageCompleted, Stage

        if isinstance(ev, StageStarted):
            if ev.stage == Stage.IMPORT_SEGMENT:
                if self.reuse_all:
                    self._spinner("Reusing preview segmentation...")
                elif self.partial:
                    self._bar_lazy("Segmenting remaining images...")
                else:
                    self._bar_lazy("Importing and segmenting images...")
            elif ev.stage == Stage.SRQD:
                self._bar_lazy(f"Computing SRQD (n_re={self.n_re})...")
            elif ev.stage.value in self._SPINNERS:
                self._spinner(self._SPINNERS[ev.stage.value])

        elif isinstance(ev, ProgressEv):
            self._advance(ev)

        elif isinstance(ev, Log):
            style = {"warning": "warning", "error": "error"}.get(ev.level, "muted")
            self._close_prog()
            self.console.print(f"  [{style}]{ev.text}[/]")

        elif isinstance(ev, StageCompleted):
            self._close_prog()
            store = self.handle.store
            if ev.stage == Stage.IMPORT_SEGMENT:
                from evie.workflows import print_segmentation_summary
                print_segmentation_summary(
                    self.console, store.get("img_info"),
                    self.seg_kw.get("seg_type", ""))
                touch = store.get("border_touch")
                if touch is not None:
                    from evie.workflows import print_border_summary
                    print_border_summary(self.console, touch,
                                         store.get("border_frac"))
                n = ev.summary.get("n_shapes", 0)
                self.console.print(f"  Extracted [heading]{n}[/] shapes\n")
            elif ev.stage == Stage.PGA_GR:
                self.console.print(
                    f"  Grassmannian PGA: r={ev.summary['r']}, "
                    f"N={ev.summary['N']}")
            elif ev.stage == Stage.PGA_SPD:
                self.console.print("  SPD PGA: 3 components")


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

def _resolve_config_defaults(config, img_dir: str) -> dict:
    """Resolve EvieConfig defaults for *img_dir*; return empty dict when none."""
    if config is None:
        return {}
    try:
        from evie.config import resolve_defaults
        return resolve_defaults(img_dir, config)
    except Exception:
        return {}


def _seed_seg_kw_from_defaults(base: dict, cfg_defaults: dict) -> dict:
    """Overlay recognized seg-related fields from *cfg_defaults* onto *base*.

    Only seg-kw keys are copied; pipeline keys (``r``, ``n_re``, ``cut``) are
    ignored here so they don't leak into ``SegParams``.
    """
    _PIPELINE_KEYS = {"r", "n_re", "cut"}
    merged = dict(base)
    for key, value in cfg_defaults.items():
        if key in _PIPELINE_KEYS:
            continue
        merged[key] = value
    return merged


# ---------------------------------------------------------------------------
# Plot menu (post-summary visualization picker)
# ---------------------------------------------------------------------------

def _build_g2_plot_options(
    *, img_info, img_params, SST, N,
    dGr, dSPD, dProd, dGr_max, dSPD_max,
    rmse_result, console=None,
):
    """Return ``[(title, render_fn), ...]`` for plots available from this run.

    Each entry is a closure capturing only the data it needs, so the menu can
    dispatch them out of order without re-running the pipeline.

    The per-cluster overlay option is *always* listed when ``dGr``/``dSPD``
    are present (parity with the loaded menu); the clustering itself runs
    inside the closure so the linkage cost is paid only when the user picks
    it, and the closure no-ops when the linkage collapses to a single
    cluster.  This matches ``_build_loaded_g2_plot_options``.

    *console* is required for interactive options (currently the segimg
    closure, which prompts for index selection — mirror of the load path).
    """
    options: list = []

    if img_info:
        # User-driven segimg (mirror of load path).  Shows the available
        # images table, asks which to plot, then renders only the selected
        # subset.  Marked ``interactive=True`` so the menu loop skips the
        # outer Progress wrap (otherwise the prompt would be overdrawn);
        # the closure runs its own inner Progress around the slow plot
        # construction.  Shared helper ``prompt_segimg_indices`` keeps
        # this UX bit-identical to the load path — see
        # feedback_evie_live_load_parity.md.
        def _render_segimg(_console=console):
            from evie.plots import plot_segimg
            from evie.workflows import prompt_segimg_indices
            from rich.progress import Progress, SpinnerColumn, TextColumn
            ui = _console

            file_label_pairs = [(info.name, info.label) for info in img_info]
            methods = [info.method_used for info in img_info]
            shape_counts = [len(info.boundaries) for info in img_info]
            indices = prompt_segimg_indices(
                ui, file_label_pairs, methods, shape_counts,
            )
            if indices == []:
                return
            selected = (img_info if indices is None
                        else [img_info[i] for i in indices])

            sub_reg = getattr(img_params, "sub_reg", None)
            with Progress(
                SpinnerColumn(), TextColumn("{task.description}"),
                console=ui, refresh_per_second=30,
            ) as prog:
                prog.add_task(
                    f"Rendering {len(selected)} segmented overlay "
                    f"figure(s)...",
                    total=None,
                )
                plot_segimg(selected, max_plot="all", cmap="gray",
                            sub_reg=sub_reg)
        options.append(
            ("Segmented image overlays (asks which images to plot)",
             _render_segimg, True)
        )

    if SST is not None and getattr(SST, "evals", None) is not None:
        def _render_eigs():
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.loglog(SST.evals[:, 0], SST.evals[:, 1], "o", markersize=5)
            emin, emax = np.min(SST.evals[:, 0]), np.max(SST.evals[:, 0])
            ax.loglog([emin, emax], [emin, emax], "k-", linewidth=2)
            ax.set_xlabel(r"$\lambda_1$")
            ax.set_ylabel(r"$\lambda_2$")
            ax.set_title("Shape Eigenvalues")
            ax.grid(True, which="both", linestyle="--", alpha=0.5)
        options.append(("Shape eigenvalues (loglog)", _render_eigs))

    if dProd is not None:
        def _render_dprod_hist():
            import matplotlib.pyplot as plt
            n_bins = min(100, max(N // 2, 5))
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.hist(dProd, bins=n_bins, alpha=0.7)
            ax.set_xlabel(r"$d_{Gr \times S^2_{++}}$")
            ax.set_ylabel("Count")
            ax.set_title("Product Manifold Distance Distribution")
        options.append(("Product distance histogram", _render_dprod_hist))

    if dGr is not None and dSPD is not None and dProd is not None:
        def _render_scatter():
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(10, 8))
            sc = ax.scatter(dGr / dGr_max, dSPD / dSPD_max, c=dProd,
                            s=50, alpha=0.7, cmap="viridis")
            plt.colorbar(sc, label="Product distance")
            ax.set_xlabel(r"$d_{Gr}$")
            ax.set_ylabel(r"$d_{SPD}$")
            ax.set_aspect("equal")
            ax.grid(True, alpha=0.3)
            ax.set_title("Grassmannian vs SPD Distances")
        options.append(("Distance scatter (Gr vs SPD)", _render_scatter))

    # Border-touching shapes highlight (mirrors _build_loaded_g2_plot_options;
    # only offered when keep_border populated the SST tags).
    _tb = getattr(SST, "touches_border", None)
    _Xb = getattr(SST, "Xapprx", None)
    if _Xb is None:
        _Xb = getattr(SST, "Xre", None)
    if _tb is not None and np.size(_tb) and _Xb is not None and _Xb.ndim == 3:
        def _render_border(_X=_Xb, _t=np.asarray(_tb)):
            import matplotlib.pyplot as plt
            from matplotlib.lines import Line2D
            n = _X.shape[2]
            fig, ax = plt.subplots(figsize=(8, 8))
            for i in range(n):
                on = bool(_t[i]) if i < _t.size else False
                ax.plot(_X[:, 0, i], _X[:, 1, i],
                        color=("#c1432a" if on else "#b0b0b0"),
                        lw=(1.5 if on else 0.6),
                        alpha=(0.9 if on else 0.4),
                        zorder=(3 if on else 1))
            ax.set_aspect("equal")
            ax.invert_yaxis()
            k = int(np.count_nonzero(_t))
            ax.set_title(f"Border-touching shapes highlighted ({k} of {n})")
            ax.legend(handles=[
                Line2D([0], [0], color="#c1432a", lw=2, label="touches frame"),
                Line2D([0], [0], color="#b0b0b0", lw=1, label="interior"),
            ], loc="best")
        options.append(("Border-touching shapes (highlight)", _render_border))

    if SST is not None:
        def _render_overlay():
            from evie.plots import plot_sst
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(12, 8))
            plot_sst(SST, "prod", ax)
            ax.invert_yaxis()
            ax.set_title(r"$d_{Gr \times P}(([X_0], P_0), \cdot)$")
        options.append(
            (f"SST plots — all shapes ({N} shapes)", _render_overlay)
        )

        if dGr is not None and dSPD is not None:
            def _render_clusters():
                from scipy.cluster.hierarchy import linkage, fcluster
                from evie.plots import plot_sst
                import matplotlib.pyplot as plt

                data2cluster = np.column_stack([dGr, dSPD])
                Z = linkage(data2cluster, method="average")
                L = fcluster(Z, t=2, criterion="maxclust")
                n_clusters = int(np.max(L))
                if n_clusters < 2:
                    return  # degenerate; nothing to draw

                n_show = min(n_clusters, 4)
                fig_cl, axes_cl = plt.subplots(
                    1, n_show, figsize=(5 * n_show, 5)
                )
                if n_show == 1:
                    axes_cl = [axes_cl]
                for ci in range(n_show):
                    mask = L == (ci + 1)
                    SST_ci = SST.subset(mask)
                    plot_sst(SST_ci, "prod", axes_cl[ci], colorbar=False)
                    axes_cl[ci].invert_yaxis()
                    axes_cl[ci].set_title(
                        f"Cluster {ci + 1} ({int(np.sum(mask))} shapes)"
                    )
                if n_clusters > 4:
                    fig_cl.suptitle(
                        f"Showing 4 of {n_clusters} clusters",
                        fontsize=11, style="italic",
                    )
                fig_cl.tight_layout()
            options.append(
                ("Per-cluster shape overlays (re-clusters on demand)",
                 _render_clusters)
            )

    if rmse_result is not None and getattr(rmse_result, "err_dim", None) is not None:
        def _render_err_conv():
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(10, 6))
            dims = np.arange(1, rmse_result.err_dim.shape[0] + 1)
            ax.loglog(dims, np.mean(rmse_result.err_dim, axis=1), "k-",
                      label="Mean")
            ax.loglog(dims, np.max(rmse_result.err_dim, axis=1), "k--",
                      label="Max")
            ax.set_xlabel("r")
            ax.set_ylabel("RMSE")
            ax.set_title("Reconstruction Error vs Dimensionality")
            ax.legend()
            ax.grid(True, which="both", linestyle="--", alpha=0.5)
        options.append(("Reconstruction error convergence", _render_err_conv))

    return options
