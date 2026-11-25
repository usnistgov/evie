"""Interactive mmdG2Image workflow -- MMD two-sample hypothesis testing."""

import numpy as np
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn

from evie.prompts import (
    prompt_data_directory,
    prompt_menu,
    prompt_seg_params,
    prompt_subreg_pair,
    prompt_mmd_params,
)
from evie.validation import (
    scoped_external_sources, validate_input_dir, validate_seg_params,
)
from evie.session import SessionRecord, save_session


@scoped_external_sources
def run(console: Console, *, replay=None, quick: bool = False,
        img_dir_override: str = None, allow_external: bool = False,
        config=None, save_profile_name: str = None) -> bool:
    """Run the MMD hypothesis test pipeline interactively.

    Parameters
    ----------
    replay : SessionRecord, optional
        If provided, skip prompts and reuse stored params.
    quick : bool
        If True, skip prompts and use defaults (r=[10,50,100], n_re=[250,500,750]).
    img_dir_override : str, optional
        Override the image directory (used with --quick_compare --dir).
    allow_external : bool
        If True, allow directories outside the data root.
    config : EvieConfig, optional
        Loaded ``.evierc`` configuration. When provided, parameter prompts are
        pre-filled from the matching directory profile / ``[defaults]`` /
        ``[mmd]`` sections.
    save_profile_name : str, optional
        If set, the seg + MMD parameters used by this run are written back to
        the config file under this profile name once the run completes.

    Returns True if results were saved, False otherwise.
    """
    console.print("\n[accent.bold]--- Compare Ensembles (mmdG2Image) ---[/]\n")

    seg_kw_per_label = None  # set when user opts into distinct methods per subdir
    prev_bnd = prev_labels = prev_info = None
    prev_idx: list = []
    n_total = 0
    prev_per_label = {}
    DATA_PATH = None

    if replay is not None and replay.pipeline_kw and (
        replay.seg_kw or replay.seg_kw_per_label
    ):
        # From the session history FILE, so checked like a directory typed in
        # now; see the same line in workflows/g2_image.py.
        img_dir = validate_input_dir(replay.img_dir,
                                     allow_external=allow_external)
        seg_kw = replay.seg_kw
        seg_kw_per_label = replay.seg_kw_per_label
        mmd_kw = replay.pipeline_kw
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
            img_dir = validate_input_dir(prompt_data_directory(console, DATA_PATH,
                                            label="Image directory (must have 2+ subfolders)"),
                                    allow_external=allow_external)

        cfg_defaults = _resolve_config_defaults(config, img_dir)
        cfg_mmd = _resolve_mmd_config(config)
        seg_kw = _seed_seg_kw_from_defaults(default_seg_kw(), cfg_defaults)
        seg_kw = validate_seg_params(seg_kw)
        apply_battery_defaults(img_dir, seg_kw)

        mmd_kw = {
            "r_vals": list(cfg_mmd.get("r_vals", [10, 50, 100])),
            "nre_vals": list(cfg_mmd.get("nre_vals", [250, 500, 750])),
            "alpha": float(cfg_mmd.get("alpha", 0.05)),
            "shuff": int(cfg_mmd.get("shuff", 200)),
            "test": cfg_mmd.get("test", "both"),
            "cut": bool(cfg_mmd.get("cut", False)),
        }

        console.print(f"  [muted]Quick-compare: {img_dir}[/]")
        console.print(f"  [muted]  seg={seg_kw.get('seg_type')}, "
                      f"scale={seg_kw.get('scale')}, r_vals={mmd_kw['r_vals']}, "
                      f"nre_vals={mmd_kw['nre_vals']}[/]\n")
    else:
        from evie.workflows import setup_data_path, apply_battery_defaults
        from evie.img_seg.image_io import _discover_subdir_labels
        from rich.prompt import Confirm
        DATA_PATH = setup_data_path()

        img_dir = validate_input_dir(prompt_data_directory(console, DATA_PATH,
                                        label="Image directory (must have 2+ subfolders)"),
                                allow_external=allow_external)

        cfg_defaults = _resolve_config_defaults(config, img_dir)
        cfg_mmd = _resolve_mmd_config(config)

        # Offer per-subdirectory segmentation methods when 2+ subdirs exist.
        # Default = N preserves single-method UX for users who don't need this.
        subdir_labels = _discover_subdir_labels(img_dir)
        offer_per_label = (
            len(subdir_labels) >= 2
            and Confirm.ask(
                "  Different segmentation per subdirectory?",
                default=False, console=console,
            )
        )

        from evie.preview import preview_seg_loop
        prev_per_label = {}  # label -> (prev_bnd, prev_labels, prev_info, prev_idx, n_total)

        if offer_per_label:
            seg_kw_per_label = {}
            for sub_lbl in subdir_labels:
                sub_path = str(Path(img_dir) / sub_lbl)
                console.print(f"\n[heading]Segmentation for subdirectory '{sub_lbl}':[/]")
                sk = validate_seg_params(
                    prompt_seg_params(console, sub_path, defaults=cfg_defaults)
                )
                apply_battery_defaults(sub_path, sk)
                sk, p_bnd, p_lab, p_inf, p_idx, n_tot = \
                    preview_seg_loop(console, sub_path, sk)
                seg_kw_per_label[sub_lbl] = sk
                prev_per_label[sub_lbl] = (p_bnd, p_lab, p_inf, p_idx, n_tot)
            # Pick a representative seg_kw for downstream legacy reads (sub_reg
            # for plot axes, scale string in plot titles).  The actual
            # segmentation uses seg_kw_per_label per subdir.
            seg_kw = dict(seg_kw_per_label[subdir_labels[0]])
        else:
            seg_kw = validate_seg_params(
                prompt_seg_params(console, img_dir, defaults=cfg_defaults)
            )
            apply_battery_defaults(img_dir, seg_kw)
            seg_kw, prev_bnd, prev_labels, prev_info, prev_idx, n_total = \
                preview_seg_loop(console, img_dir, seg_kw)

        mmd_kw = prompt_mmd_params(console, defaults=cfg_mmd)

    r_vals = mmd_kw["r_vals"]
    nre_vals = mmd_kw["nre_vals"]

    # -- Run the pipeline on the engine (one engine, two frontends) --
    from evie.img_seg import SegParams
    from evie.mmd.shapemmd import MMDParams
    from evie.engine import (
        Engine, RunSpec, PreviewResults, EnsembleResults, drive,
        RunFailed, Cancelled,
    )

    img_params = SegParams(**seg_kw)

    params = MMDParams(
        sig=-1,
        shuff=mmd_kw["shuff"],
        alpha=mmd_kw["alpha"],
        stnd=False,
        test=mmd_kw["test"],
    )

    spec = RunSpec.create(
        "mmdg2image", img_dir, seg_kw,
        r_vals=r_vals, nre_vals=nre_vals,
        alpha=mmd_kw["alpha"], shuff=mmd_kw["shuff"], test=mmd_kw["test"],
        cut=bool(mmd_kw.get("cut", False)),
        seg_kw_per_label=seg_kw_per_label,
        # This launch's setting, never a bare True; see workflows/g2_image.py.
        allow_external=allow_external,
    )

    # Requested methods for the segmentation summary table (per-label dict
    # when in distinct-method mode so per-image fallbacks are tagged).
    if seg_kw_per_label is not None:
        requested = {l: sk.get("seg_type", "")
                     for l, sk in seg_kw_per_label.items()}
    else:
        requested = seg_kw.get("seg_type", "")

    # Interactive preview results are injected so the engine reuses accepted
    # boundaries (same rules as before, incl. the per-subdir variant).
    preview_results = None
    preview_per_label = None
    if not replay and not quick:
        if seg_kw_per_label is not None and prev_per_label:
            preview_per_label = {
                l: PreviewResults(bnd=p[0], labels=p[1], info=p[2],
                                  indices=list(p[3] or []), n_total=p[4])
                for l, p in prev_per_label.items() if p[0] is not None
            }
        elif prev_bnd is not None:
            preview_results = PreviewResults(
                bnd=prev_bnd, labels=prev_labels, info=prev_info,
                indices=list(prev_idx), n_total=n_total,
            )

    # Close any leftover matplotlib/tkinter windows before parallel compute.
    # See ``g2_image.run`` for the full rationale.
    try:
        import gc
        import matplotlib.pyplot as plt
        plt.close("all")
        gc.collect()
    except ImportError:
        pass

    from evie.workflows import collect_frame_warnings

    def _run_engine(ens=None):
        handle = Engine().start_run(
            spec,
            preview_results=preview_results if ens is None else None,
            preview_per_label=preview_per_label if ens is None else None,
            ensembles=ens,
        )
        adapter = _MMDRichAdapter(console, handle, requested=requested)
        try:
            with collect_frame_warnings(console):
                terminal = drive(handle, on_event=adapter)
        finally:
            adapter.close()
        return handle, terminal

    handle, terminal = _run_engine()
    store = handle.store

    # Track second-dir recovery info for session replay
    seg_kw2 = None
    img_dir2 = None

    # -- Single-group recovery (interactive; then re-run with ensembles) --
    if isinstance(terminal, Cancelled) and store.get("single_group"):
        from evie.workflows import print_segmentation_summary
        print_segmentation_summary(console, store.get("img_info"), requested)
        console.print(
            f"  [warning]Only one group found ({store.get('found_label')}). "
            f"Two ensembles are needed for a two-sample test.[/]\n"
        )

        recovery = prompt_menu(console, [
            "[1] Add a second dataset directory",
            "[2] Partition images by sub-region",
            "[q] Return to main menu",
        ])

        if recovery == "q":
            return False

        bnd = store.get("bnd")
        labels = store.get("labels")
        img_info = store.get("img_info")
        X1 = X2 = lbl = None
        if DATA_PATH is None:
            from evie.workflows import setup_data_path
            DATA_PATH = setup_data_path()
        if recovery == "1":
            X1, X2, lbl, img_dir2, seg_kw2 = _recover_second_directory(
                console, DATA_PATH, bnd, labels, img_params, img_info, seg_kw,
                allow_external=allow_external,
            )
        elif recovery == "2":
            X1, X2, lbl = _recover_subreg_partition(
                console, img_dir, seg_kw, img_params,
            )

        if X1 is None or len(X1) == 0 or len(X2) == 0:
            console.print("[error]One or both ensembles are empty after recovery.[/]")
            return False

        handle, terminal = _run_engine(EnsembleResults(
            X1=X1, X2=X2, lbl=list(lbl), bnd=bnd, labels=labels,
            img_info=img_info,
        ))
        store = handle.store

    if isinstance(terminal, RunFailed):
        msg = terminal.error.split(": ", 1)[-1]
        console.print(f"[error]{msg}[/]")
        return False
    if isinstance(terminal, Cancelled):
        return False

    # -- Pull results from the store --
    MMD, rslt, tThresh = store.get("MMD"), store.get("rslt"), store.get("tThresh")
    SST1, SST2 = store.get("SST1"), store.get("SST2")
    X0, U_r = store.get("X0"), store.get("U_r")
    wit1, wit2 = store.get("wit1"), store.get("wit2")
    X1, X2, lbl = store.get("X1"), store.get("X2"), store.get("lbl")
    img_info = store.get("img_info")
    N = len(store.get("bnd") or []) or (len(X1) + len(X2))

    # -- Decision tables --
    console.print()

    # rslt shape: (n_r, n_nre, n_tests) — ensure 3-d
    rslt_3d = np.atleast_3d(np.asarray(rslt))

    from evie.workflows import DECISION_TABLE_TITLES
    test_titles = DECISION_TABLE_TITLES.get(
        params.test, ["Undulations (Grassmannian)", "Generalized Scales (SPD)"])

    def _decision_table(title, rslt_slice):
        """Build a Rich Table mapping each (r, n_re) cell to reject/fail/n/a."""
        tbl = Table(title=title, show_header=True, header_style="table.header")
        tbl.add_column("r \\ n_re", style="table.label")
        for nre in nre_vals:
            tbl.add_column(str(nre), justify="center")
        for i, rv in enumerate(r_vals):
            row = [str(rv)]
            for j in range(len(nre_vals)):
                val = rslt_slice[i, j]
                if np.isnan(val):
                    row.append("[muted]n/a[/]")
                elif int(val) == 0:          # pMMD: 0 = reject
                    row.append("[success]Reject H0[/]")
                else:
                    row.append("[muted]Fail to reject[/]")
            tbl.add_row(*row)
        return tbl

    for k, title in enumerate(test_titles):
        if k < rslt_3d.shape[2]:
            console.print(_decision_table(title, rslt_3d[:, :, k]))

    # -- Summary table --
    summary = Table(title="MMD Summary", show_header=True,
                    header_style="table.header")
    summary.add_column("Metric", style="table.label")
    summary.add_column("Value", justify="right")
    summary.add_row("Ensemble 1", f"{lbl[0]} ({len(X1)} shapes)")
    summary.add_row("Ensemble 2", f"{lbl[1]} ({len(X2)} shapes)")
    summary.add_row("Grid size", f"{len(r_vals)} x {len(nre_vals)}")
    for k, title in enumerate(test_titles):
        if k < rslt_3d.shape[2]:
            sl = rslt_3d[:, :, k]
            n_rej = int(np.nansum(sl == 0))
            n_tot = int(np.sum(~np.isnan(sl)))
            summary.add_row(f"Rejections ({title})", f"{n_rej} / {n_tot}")
    summary.add_row("Significance", str(params.alpha))
    summary.add_row("Permutations", str(params.shuff))
    console.print(summary)

    # -- Plots (interactive menu) --
    plot_options = _build_mmd_plot_options(
        img_info=img_info, img_params=img_params,
        SST1=SST1, SST2=SST2, X0=X0, U_r=U_r,
        wit1=wit1, wit2=wit2, X1=X1, X2=X2, lbl=lbl,
        r_vals=r_vals, nre_vals=nre_vals,
        MMD=MMD, rslt=rslt, params=params, seg_kw=seg_kw,
        console=console,
    )
    from evie.workflows import offer_plot_menu, render_plots_with_spinner
    selected = offer_plot_menu(console, plot_options)
    render_plots_with_spinner(console, plot_options, selected)

    # -- Scale sweep (optional, offered when grid is large enough) --
    scale_sweep_results = None
    if len(r_vals) >= 2 and len(nre_vals) >= 2:
        from rich.prompt import Confirm as _Confirm
        if _Confirm.ask(
            "  Run scale sweep parameter study?",
            default=False, console=console,
        ):
            scale_sweep_results = _run_scale_sweep(
                console, img_dir, seg_kw, img_params, params,
                r_vals, nre_vals, lbl, img_dir2, seg_kw2,
                seg_kw_per_label=seg_kw_per_label,
                cut=bool(mmd_kw.get("cut", False)),
            )

    # -- Save results --
    from evie.save import build_save_dict_mmd, prompt_save

    results = build_save_dict_mmd(
        SST1=SST1, SST2=SST2, X0=X0, U_r=U_r,
        MMD=MMD, rslt=rslt, tThresh=tThresh,
        r_vals=r_vals, nre_vals=nre_vals,
        params=params, seg_kw=seg_kw, img_dir=img_dir,
        lbl=lbl, seg_kw_per_label=seg_kw_per_label,
        img_info=img_info,
    )
    if scale_sweep_results is not None:
        results.update(scale_sweep_results)
    saved = prompt_save(console, results, img_dir, "mmd_g2_image")

    # -- Save session --
    dir_name = Path(img_dir).name
    n_reject = int(np.nansum(rslt_3d == 0))
    n_total = int(np.sum(~np.isnan(rslt_3d)))
    record = SessionRecord(
        timestamp=datetime.now().isoformat(timespec="seconds"),
        workflow="mmd_g2_image",
        img_dir=img_dir,
        n_shapes=N,
        r=max(r_vals),
        n_re=max(nre_vals),
        summary=(
            f"{len(X1)}+{len(X2)} shapes, "
            f"{n_reject}/{n_total} rejections ({dir_name})"
        ),
        seg_kw=seg_kw,
        pipeline_kw=mmd_kw,
        seg_kw2=seg_kw2,
        img_dir2=img_dir2,
        seg_kw_per_label=seg_kw_per_label,
    )
    save_session(record)
    console.print(f"\n [success]Session saved.[/]\n")

    # -- Save profile (--save-profile) --
    if save_profile_name:
        try:
            from evie.config import save_profile
            profile_params = dict(seg_kw)
            profile_params.update(mmd_kw)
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
# Engine event -> Rich rendering adapter (mmd flavor)
# ---------------------------------------------------------------------------

from evie.workflows.g2_image import _RichEventAdapter


class _MMDRichAdapter(_RichEventAdapter):
    """mmd rendering: label-driven bars for the (n_re, r) grid phases, a
    secondary Karcher/tPCA step task, and the ensemble split prints."""

    def __init__(self, console, handle, *, requested):
        super().__init__(console, handle, seg_kw={}, n_re=0,
                         reuse_all=False, partial=False)
        self.requested = requested
        self._label = None
        self._step_task = None

    def _close_prog(self):
        super()._close_prog()
        self._label = None
        self._step_task = None

    def __call__(self, ev):
        from evie.engine import (
            StageStarted, Progress as ProgressEv, Log, StageCompleted, Stage,
        )

        if isinstance(ev, ProgressEv):
            if ev.label and ev.label != self._label:
                self._close_prog()
                from evie.workflows import make_progress_bar
                self._prog = make_progress_bar(self.console)
                self._prog.start()
                self._task = self._prog.add_task(ev.label, total=ev.total)
                self._label = ev.label
                self._done = 0
            self._advance(ev)
            return

        if isinstance(ev, Log) and ev.level == "step":
            # Karcher / tPCA sub-phase label inside the SRQD bar
            if self._prog is not None:
                if ev.text and self._step_task is None:
                    self._step_task = self._prog.add_task(
                        ev.text, total=None, visible=True)
                elif self._step_task is not None:
                    self._prog.update(self._step_task,
                                      description=ev.text or "",
                                      visible=bool(ev.text))
            return

        if isinstance(ev, StageStarted):
            if ev.stage == Stage.MMD:
                self._close_prog()
                self.console.print()
            return

        if isinstance(ev, StageCompleted):
            self._close_prog()
            store = self.handle.store
            if ev.stage == Stage.IMPORT_SEGMENT:
                if not ev.summary.get("injected"):
                    from evie.workflows import print_segmentation_summary
                    print_segmentation_summary(
                        self.console, store.get("img_info"), self.requested)
                    bt = store.get("border_touch")
                    if bt is not None:
                        from evie.workflows import print_border_summary
                        labels_arr = np.asarray(store.get("labels"))
                        bf = store.get("border_frac")
                        for li in ev.summary["lbl"]:
                            m = labels_arr == li
                            print_border_summary(self.console, bt[m], bf[m],
                                                 label=li)
                l0, l1 = ev.summary["lbl"][0], ev.summary["lbl"][1]
                self.console.print(
                    f"  Ensemble 1 ({l0}): "
                    f"[heading]{ev.summary['n1']}[/] shapes")
                self.console.print(
                    f"  Ensemble 2 ({l1}): "
                    f"[heading]{ev.summary['n2']}[/] shapes")
            return

        if isinstance(ev, Log):
            super().__call__(ev)


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

def _resolve_config_defaults(config, img_dir: str) -> dict:
    if config is None:
        return {}
    try:
        from evie.config import resolve_defaults
        return resolve_defaults(img_dir, config)
    except Exception:
        return {}


def _resolve_mmd_config(config) -> dict:
    if config is None:
        return {}
    try:
        from evie.config import resolve_mmd_defaults
        return resolve_mmd_defaults(config)
    except Exception:
        return {}


_MMD_KEYS = {"r_vals", "nre_vals", "alpha", "shuff", "test"}


def _seed_seg_kw_from_defaults(base: dict, cfg_defaults: dict) -> dict:
    """Overlay seg-related fields from *cfg_defaults* onto *base*.

    Pipeline keys (``r``, ``n_re``, ``cut``) and MMD keys are ignored here so
    they don't contaminate ``SegParams``.
    """
    _SKIP_KEYS = {"r", "n_re", "cut"} | _MMD_KEYS
    merged = dict(base)
    for key, value in cfg_defaults.items():
        if key in _SKIP_KEYS:
            continue
        merged[key] = value
    return merged


# ---------------------------------------------------------------------------
# Plot menu (post-summary visualization picker)
# ---------------------------------------------------------------------------

def _build_mmd_plot_options(
    *, img_info, img_params, SST1, SST2, X0, U_r, wit1, wit2,
    X1, X2, lbl, r_vals, nre_vals, MMD, rslt, params, seg_kw,
    console=None,
):
    """Return ``[(title, render_fn), ...]`` for plots available from this run.

    Each ``render_fn`` is a closure capturing only the data it needs, so the
    menu can dispatch them out of order without re-running the pipeline.
    Options whose required data is missing are omitted.

    *console* is required for interactive options (currently the segimg
    closure, which prompts for index selection — mirror of the load path).
    """
    from evie.planar_curves import sst_approx

    options: list = []

    if img_info:
        # Mirror of load segimg: user picks which images to plot via
        # enumerated table; closure plots only the selected subset (no
        # arbitrary 6-cap).  See feedback_evie_live_load_parity.md for
        # the rule + shared helper.
        def _render_segimg(_console=console):
            from evie.plots import plot_segimg
            from evie.workflows import prompt_segimg_indices
            from rich.progress import Progress, SpinnerColumn, TextColumn

            file_label_pairs = [(info.name, info.label) for info in img_info]
            methods = [info.method_used for info in img_info]
            shape_counts = [len(info.boundaries) for info in img_info]
            indices = prompt_segimg_indices(
                _console, file_label_pairs, methods, shape_counts,
            )
            if indices == []:
                return
            selected = (img_info if indices is None
                        else [img_info[i] for i in indices])

            sub_reg = getattr(img_params, "sub_reg", None)
            with Progress(
                SpinnerColumn(), TextColumn("{task.description}"),
                console=_console, refresh_per_second=30,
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

    if SST1 is not None and SST2 is not None:
        def _render_scatter():
            import matplotlib.pyplot as plt
            dGr_max = max(np.max(SST1.dGr), np.max(SST2.dGr), 1e-12)
            dSPD_max = max(np.max(SST1.dSPD), np.max(SST2.dSPD), 1e-12)
            fig, ax = plt.subplots(figsize=(10, 8))
            ax.scatter(SST1.dGr / dGr_max, SST1.dSPD / dSPD_max,
                       c=SST1.dProd, s=50, alpha=0.5, edgecolors="k",
                       label=lbl[0])
            ax.scatter(SST2.dGr / dGr_max, SST2.dSPD / dSPD_max,
                       c=SST2.dProd, s=75, alpha=0.7, marker="o",
                       edgecolors="none", label=lbl[1])
            ax.set_xlabel(r"$d_{Gr}$")
            ax.set_ylabel(r"$d_{SPD}$")
            ax.legend()
            ax.set_aspect("equal")
            ax.grid(True)
            ax.set_title("Grassmannian vs SPD Distances")
        options.append(("Distance scatter (Gr vs SPD)", _render_scatter))

        def _render_hist():
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.hist(SST1.dProd, bins=20, alpha=0.5, label=lbl[0], color="blue")
            ax.hist(SST2.dProd, bins=20, alpha=0.5, label=lbl[1], color="red")
            ax.set_xlabel("Product Distance")
            ax.set_ylabel("Count")
            ax.legend()
            ax.set_title("Product Manifold Distance Distribution")
        options.append(("Product distance histogram", _render_hist))

        if X0 is not None and U_r is not None:
            # sst_approx is cheap; cache it on first overlay request.
            cache: dict = {}

            def _approx():
                if "SST1_a" not in cache:
                    cache["SST1_a"] = sst_approx(SST1, X0, U_r[:, :max(r_vals)])
                    cache["SST2_a"] = sst_approx(SST2, X0, U_r[:, :max(r_vals)])
                return cache["SST1_a"], cache["SST2_a"]

            def _render_overlay1():
                from evie.plots import plot_sst
                import matplotlib.pyplot as plt
                SST1_a, _ = _approx()
                fig, ax = plt.subplots(figsize=(12, 8))
                plot_sst(SST1_a, "prod", ax)
                ax.invert_yaxis()
                ax.set_title(f"{lbl[0]} shapes")
            options.append(
                (f"SST plots — {lbl[0]} ({len(X1)} shapes)",
                 _render_overlay1)
            )

            def _render_overlay2():
                from evie.plots import plot_sst
                import matplotlib.pyplot as plt
                _, SST2_a = _approx()
                fig, ax = plt.subplots(figsize=(12, 8))
                plot_sst(SST2_a, "prod", ax)
                ax.invert_yaxis()
                ax.set_title(f"{lbl[1]} shapes")
            options.append(
                (f"SST plots — {lbl[1]} ({len(X2)} shapes)",
                 _render_overlay2)
            )

            if wit1 is not None and wit2 is not None:
                # the cell shapemmd's wit1/wit2 belong to, named in the titles
                from evie.engine.store import seg_scale
                from evie.mmd import witness_cell
                wcell = witness_cell(r_vals, nre_vals, rslt)
                cell = (None if wcell is None else
                        {"r": wcell[0], "n_re": wcell[1],
                         "scale": seg_scale(seg_kw)})

                def _render_wit_shapes():
                    from evie.plots import plot_witness_shapes
                    SST1_a, SST2_a = _approx()
                    plot_witness_shapes(SST1_a, SST2_a, wit1, wit2,
                                        test=params.test, lbl=lbl, cell=cell)
                options.append(
                    ("Witness function shapes (4-panel grid)",
                     _render_wit_shapes)
                )

                def _render_wit_hist():
                    from evie.plots import plot_witness_hist
                    plot_witness_hist(wit1, wit2, test=params.test, lbl=lbl,
                                      cell=cell)
                options.append(("Witness function histogram", _render_wit_hist))

    if len(r_vals) >= 2 and len(nre_vals) >= 2:
        def _render_decision():
            from evie.plots import plot_decision
            from evie.workflows import RESPONSE_LABELS
            resp_labels = RESPONSE_LABELS.get(
                params.test, ["Grassmannian", "SPD"])
            plot_decision(
                np.array(r_vals), np.array(nre_vals),
                np.atleast_3d(np.asarray(MMD)),
                np.atleast_3d(np.asarray(rslt)),
                version=f'scale={seg_kw.get("scale", "?")}',
                response_labels=resp_labels,
            )
        options.append(("Decision landscape (3-panel)", _render_decision))

    return options


# ---------------------------------------------------------------------------
# Per-subdirectory segmentation (item 2)

def _segment_per_label(console, img_dir, seg_kw_per_label, prev_per_label=None):
    """Segment each subdirectory with its own seg_kw and concatenate.

    Used when the user opts into distinct methods per subdirectory.  Each
    subdir is segmented as a flat directory (its own label), then the
    results are concatenated in the order of ``seg_kw_per_label``.

    Parameters
    ----------
    console : rich.console.Console
    img_dir : str
        Parent directory containing the subdirectories.
    seg_kw_per_label : dict
        Mapping ``{subdir_label: seg_kw}``.
    prev_per_label : dict, optional
        Mapping ``{subdir_label: (prev_bnd, prev_labels, prev_info,
        prev_idx, n_total)}`` from preview reuse; pass ``None`` to skip.

    Returns
    -------
    bnd, labels, img_info
        Concatenated segmentation results.
    """
    import numpy as np
    from evie.img_seg import SegParams

    all_bnd = []
    all_labels = []
    all_info = []

    for sub_lbl, sk in seg_kw_per_label.items():
        sub_path = str(Path(img_dir) / sub_lbl)
        sub_params = SegParams(**sk)

        prev = prev_per_label.get(sub_lbl) if prev_per_label else None
        if prev is not None:
            p_bnd, p_lab, p_inf, p_idx, n_tot = prev
        else:
            p_bnd = p_lab = p_inf = None
            p_idx = None
            n_tot = 0

        sub_bnd, sub_lab, sub_inf = _segment_with_preview(
            console, sub_path, sub_params,
            p_bnd, p_lab, p_inf, p_idx, n_tot,
            fallback_msg=f"Segmenting '{sub_lbl}'...",
        )
        # The flat-directory path inside _discover_file_label_pairs labels
        # everything with the directory's own name; override to the subdir
        # label so downstream split-by-label works.
        sub_lab = np.array([sub_lbl] * len(sub_bnd), dtype=str)
        for info in sub_inf:
            info.label = sub_lbl

        all_bnd.extend(sub_bnd)
        all_labels.extend(sub_lab.tolist())
        all_info.extend(sub_inf)

    return all_bnd, np.array(all_labels, dtype=str), all_info


# ---------------------------------------------------------------------------
# Recovery helpers (single-group fallback)
def _segment_with_preview(console, img_dir, img_params,
                          prev_bnd, prev_labels, prev_info,
                          prev_idx, n_total,
                          fallback_msg="Importing and segmenting images..."):
    """Segment images, reusing preview boundaries when available.

    Returns ``(bnd, labels, img_info)`` or ``None`` on failure.
    """
    from evie.img_seg import import_and_segment
    from evie.workflows import make_progress_bar, collect_frame_warnings

    if prev_bnd is not None and len(prev_idx) >= n_total:
        # No segmentation work — keep the spinner-only Progress.
        with Progress(SpinnerColumn(), TextColumn("{task.description}"),
                      console=console) as prog:
            prog.add_task("Reusing preview segmentation...", total=None)
            return prev_bnd, prev_labels, prev_info
    elif prev_bnd is not None and prev_idx:
        n_remaining = n_total - len(prev_idx)
        with collect_frame_warnings(console), make_progress_bar(console) as prog:
            task = prog.add_task("Segmenting remaining images...",
                                 total=n_remaining)
            rem_bnd, rem_labels, rem_info = import_and_segment(
                img_dir, img_params, exclude_indices=prev_idx,
                progress_callback=lambda n: prog.advance(task, n),
            )
        from evie.workflows import merge_preview_with_remainder
        return merge_preview_with_remainder(
            prev_bnd, prev_labels, prev_info, prev_idx,
            rem_bnd, rem_labels, rem_info, n_total)
    else:
        # Discover up-front so the bar has a real total.  If discovery
        # fails (e.g. tests pass a fake path with import_and_segment
        # mocked), fall back to an indeterminate spinner.
        from evie.workflows import discover_and_validate_images
        try:
            img_files = discover_and_validate_images(img_dir)
            n_files = len(img_files) if img_files else None
        except (FileNotFoundError, NotADirectoryError, OSError):
            n_files = None
        with collect_frame_warnings(console), make_progress_bar(console) as prog:
            task = prog.add_task(fallback_msg, total=n_files)
            return import_and_segment(
                img_dir, img_params,
                progress_callback=lambda n: prog.advance(task, n),
            )


# ---------------------------------------------------------------------------

def _recover_second_directory(console, DATA_PATH, bnd1, labels1, img_params,
                              img_info, seg_kw, allow_external: bool = False):
    """Add a second dataset directory as the second ensemble.

    Returns ``(X1, X2, lbl, img_dir2, seg_kw2)`` or
    ``(None, None, None, None, None)`` on failure.  ``seg_kw2`` is the
    segmentation dict used for the second directory (may differ from the first).
    """
    from pathlib import Path
    from dataclasses import asdict
    from rich.prompt import Confirm

    from evie.img_seg import SegParams
    from evie.preview import preview_seg_loop

    X1 = list(bnd1)

    # The same check the first directory went through: it had none before, so
    # the second ensemble could come from anywhere the first could not.
    try:
        img_dir2 = validate_input_dir(
            prompt_data_directory(console, DATA_PATH,
                                  label="Second ensemble directory"),
            allow_external=allow_external)
    except ValueError as exc:
        console.print(f"  [error]{exc}[/]")
        return None, None, None, None, None

    # Offer different segmentation parameters for the second directory
    seg_kw2 = asdict(img_params)
    if Confirm.ask("  Use different segmentation parameters for this directory?",
                   default=False, console=console):
        seg_kw2 = prompt_seg_params(console, img_dir2)
    seg_kw2, prev_bnd2, prev_labels2, prev_info2, prev_idx2, n_total2 = \
        preview_seg_loop(console, img_dir2, seg_kw2)

    img_params2 = SegParams(**seg_kw2)

    bnd2, labels2, img_info2 = _segment_with_preview(
        console, img_dir2, img_params2,
        prev_bnd2, prev_labels2, prev_info2, prev_idx2, n_total2,
        fallback_msg="Importing second ensemble...")

    if not bnd2:
        return None, None, None, None, None

    X2 = list(bnd2)

    # Extend img_info so downstream plotting sees both sets
    if img_info is not None and img_info2 is not None:
        img_info.extend(img_info2)

    lbl = [labels1[0], Path(img_dir2).name]
    return X1, X2, lbl, str(img_dir2), seg_kw2


def _recover_subreg_partition(console, img_dir, seg_kw, img_params):
    """Split images into two groups using two rectangular crop regions.

    Returns ``(X1, X2, lbl)`` or ``(None, None, None)`` on failure.
    """
    from evie.img_seg import SegParams, import_and_segment

    sub_reg_a, sub_reg_b = prompt_subreg_pair(console, img_dir)

    # Segment each region independently
    results = []
    for label, sub_reg in [("Region A", sub_reg_a), ("Region B", sub_reg_b)]:
        kw = {**seg_kw, "sub_reg": sub_reg}
        with Progress(SpinnerColumn(), TextColumn("{task.description}"),
                      console=console) as prog:
            prog.add_task(f"Segmenting {label}...", total=None)
            bnd, _, _ = import_and_segment(img_dir, SegParams(**kw))
        results.append(bnd)

    if not results[0] or not results[1]:
        return None, None, None

    return list(results[0]), list(results[1]), ["Region A", "Region B"]


def build_sweep_cache(img_dir, seg_kw, seg_kw_per_label=None,
                      img_dir2=None, seg_kw2=None, progress_callback=None):
    """Segment every image ONCE for a scale sweep, caching the binary masks.

    ``scale`` enters segmentation only at the final mask→boundary extraction
    (Gaussian-smoothed 0.5 level set, MATLAB ``maskLevelSet``); the masks
    themselves are scale-independent.  ``sweep_ensembles(..., cache=...)``
    therefore replays just the extraction tail per scale — bit-identical to
    a full re-segmentation, without redoing I/O, thresholding, or
    morphology at every scale.  Masks are stored bit-packed (~8x smaller
    than bool) for the production large-N case.

    ``progress_callback(n)``, when given, is passed to every
    ``import_and_segment`` call, so a caller can count images as they are
    segmented (and stop on a cancel), as the main import does.
    """
    from evie.img_seg import SegParams, import_and_segment

    cache = {}
    if seg_kw_per_label is not None:
        for sub_lbl, sk in seg_kw_per_label.items():
            out = []
            import_and_segment(str(Path(img_dir) / sub_lbl),
                               SegParams(**sk), mask_out=out,
                               progress_callback=progress_callback)
            cache[sub_lbl] = out
    else:
        out = []
        import_and_segment(img_dir, SegParams(**seg_kw), mask_out=out,
                           progress_callback=progress_callback)
        cache["__main__"] = out
        if img_dir2 is not None:
            out2 = []
            import_and_segment(img_dir2, SegParams(**(seg_kw2 or seg_kw)),
                               mask_out=out2, progress_callback=progress_callback)
            cache["__dir2__"] = out2
    return cache


def _cache_boundaries(entries_list, scale):
    """Boundaries + labels at *scale* from one directory's mask cache,
    in the same flat discovery order import_and_segment produces."""
    from evie.img_seg.segmentation import boundaries_from_masks

    bnd, labels = [], []
    for label, entries, eff_params in entries_list:
        b = boundaries_from_masks(entries, eff_params, scale)
        bnd.extend(b)
        labels.extend([label] * len(b))
    return bnd, labels


def sweep_ensembles(img_dir, seg_kw, scale, lbl, seg_kw_per_label=None,
                    img_dir2=None, seg_kw2=None, cache=None):
    """Segment the two ensembles at one swept smoothing scale.

    The per-scale core of the scale sweep, shared by the interactive
    workflow (``_run_scale_sweep``) and the engine runner's sweep stage so
    both languages stay bit-identical (the ``combine_ensembles`` extraction
    pattern).  Sweeps are over common (method-agnostic) parameters only:
    each seg dict keeps its method and method-specific fields, only
    ``scale`` is replaced.

    With *cache* (from :func:`build_sweep_cache`) the scale-independent
    work is skipped: boundaries are re-extracted from the cached masks at
    the new scale — bit-identical to the re-segmenting path below (the
    fast-vs-slow parity test in ``test_engine_mmd.py`` pins this).
    """
    if cache is not None:
        if seg_kw_per_label is not None:
            X1_s, X2_s = [], []
            for idx, sub_lbl in enumerate(seg_kw_per_label):
                sub_bnd, _ = _cache_boundaries(cache[sub_lbl], scale)
                if idx == 0:
                    X1_s = sub_bnd
                elif idx == 1:
                    X2_s = sub_bnd
            return X1_s, X2_s
        bnd_s, labels_s = _cache_boundaries(cache["__main__"], scale)
        if img_dir2 is not None:
            bnd2, _ = _cache_boundaries(cache["__dir2__"], scale)
            return list(bnd_s), list(bnd2)
        X1_s = [bnd_s[i] for i in range(len(bnd_s)) if labels_s[i] == lbl[0]]
        X2_s = [bnd_s[i] for i in range(len(bnd_s)) if labels_s[i] == lbl[1]]
        return X1_s, X2_s

    from evie.img_seg import SegParams, import_and_segment

    if seg_kw_per_label is not None:
        # Per-subdir mode: re-segment each subdir with its own method
        # and the swept scale.
        X1_s, X2_s = [], []
        for idx, (sub_lbl, sk) in enumerate(seg_kw_per_label.items()):
            sweep_sk = {**sk, "scale": float(scale)}
            sub_path = str(Path(img_dir) / sub_lbl)
            sub_bnd, _, _ = import_and_segment(sub_path, SegParams(**sweep_sk))
            if idx == 0:
                X1_s = list(sub_bnd)
            elif idx == 1:
                X2_s = list(sub_bnd)
        return X1_s, X2_s

    # Single-method path: re-segment at this scale
    sweep_kw = {**seg_kw, "scale": float(scale)}
    bnd_s, labels_s, _ = import_and_segment(img_dir, SegParams(**sweep_kw))

    # Second-directory recovery case
    if img_dir2 is not None:
        kw2 = {**(seg_kw2 or seg_kw), "scale": float(scale)}
        bnd2, _, _ = import_and_segment(img_dir2, SegParams(**kw2))
        return list(bnd_s), list(bnd2)

    X1_s = [bnd_s[i] for i in range(len(bnd_s)) if labels_s[i] == lbl[0]]
    X2_s = [bnd_s[i] for i in range(len(bnd_s)) if labels_s[i] == lbl[1]]
    return X1_s, X2_s


def _run_scale_sweep(console, img_dir, seg_kw, img_params, params,
                     r_vals, nre_vals, lbl, img_dir2=None, seg_kw2=None,
                     seg_kw_per_label=None, cut=False):
    """Run MMD tests across multiple Gaussian smoothing scales.

    Returns a dict of scale sweep arrays suitable for merging into the
    save dict, or None on failure.

    When *seg_kw_per_label* is provided, each scale is applied to each
    subdir's params via ``{**sk, "scale": float(scale)}`` and the subdirs
    are segmented separately (parity with the live segmentation step).
    Sweeps are over common (method-agnostic) parameters only.
    """
    import numpy as np
    from evie.prompts import prompt_scale_sweep_params
    from evie.mmd.shapemmd import shapemmd
    from evie.planar_curves import chiral_reference
    from evie.workflows import collect_frame_warnings

    scale_vals = prompt_scale_sweep_params(console)
    if not scale_vals or len(scale_vals) < 2:
        console.print("  [warning]Need at least 2 scales for a sweep.[/]")
        return None

    n_scales = len(scale_vals)
    n_r = len(r_vals)
    n_nre = len(nre_vals)
    num_tests = 2 if params.test == "both" else 1

    # Preallocate
    MMD_all = np.full((n_scales, n_r, n_nre, num_tests), np.nan)
    rslt_all = np.full_like(MMD_all, np.nan)
    tThresh_all = np.full_like(MMD_all, np.nan)
    Nshp = np.zeros((n_scales, 2), dtype=int)

    console.print(f"\n [heading]Scale sweep: {n_scales} scales "
                  f"x {n_r} r x {n_nre} n_re[/]\n")

    with collect_frame_warnings(console), \
         Progress(SpinnerColumn(), TextColumn("{task.description}"),
                  console=console) as prog:
        task = prog.add_task("Scale sweep...", total=n_scales)

        # masks are scale-independent (scale only smooths the mask at
        # boundary extraction) — segment ONCE, replay the tail per scale
        prog.update(task, description="Segmenting the images once (the scale "
                                      "only changes how outlines are traced)...")
        cache = build_sweep_cache(img_dir, seg_kw,
                                  seg_kw_per_label=seg_kw_per_label,
                                  img_dir2=img_dir2, seg_kw2=seg_kw2)

        for i_s, scale in enumerate(scale_vals):
            prog.update(task,
                        description=f"Scale {scale:.1f} ({i_s+1}/{n_scales})")

            X1_s, X2_s = sweep_ensembles(
                img_dir, seg_kw, scale, lbl,
                seg_kw_per_label=seg_kw_per_label,
                img_dir2=img_dir2, seg_kw2=seg_kw2, cache=cache)

            Nshp[i_s] = [len(X1_s), len(X2_s)]

            if len(X1_s) == 0 or len(X2_s) == 0:
                prog.advance(task)
                continue

            M, r, t, *_ = shapemmd(
                r_vals, nre_vals, X1_s, X2_s, params, stype="periodic",
                ref_shape=chiral_reference, cut=cut,
            )
            MMD_all[i_s] = M
            rslt_all[i_s] = r
            tThresh_all[i_s] = t

            prog.advance(task)

    # Summary table
    from evie.workflows import RESPONSE_LABELS
    resp_labels = RESPONSE_LABELS.get(params.test, ["Grassmannian", "SPD"])

    from rich.table import Table
    tbl = Table(title="Scale Sweep Summary", show_header=True,
                header_style="table.header")
    tbl.add_column("Scale", style="table.label")
    tbl.add_column("Shapes", justify="center")
    for rl in resp_labels[:num_tests]:
        tbl.add_column(f"{rl} Rejections", justify="center")
    for i_s, scale in enumerate(scale_vals):
        n1, n2 = Nshp[i_s]
        row = [f"{scale:.1f}", f"{n1}+{n2}"]
        for t_idx in range(num_tests):
            sl = rslt_all[i_s, :, :, t_idx]
            n_rej = int(np.nansum(sl == 0))
            n_tot = int(np.sum(~np.isnan(sl)))
            row.append(f"{n_rej}/{n_tot}")
        tbl.add_row(*row)
    console.print(tbl)

    # Visualize
    try:
        import matplotlib.pyplot as plt
        from evie.plots import plot_scale_sweep

        for t_idx in range(num_tests):
            figs = plot_scale_sweep(
                np.array(scale_vals), np.array(r_vals), np.array(nre_vals),
                MMD_all[:, :, :, t_idx], rslt_all[:, :, :, t_idx],
                test_type=resp_labels[t_idx].split()[0].lower(),
                Nshp=Nshp,
            )
            if figs:
                figs[0].suptitle(
                    f"{resp_labels[t_idx]} Contour Overview", fontsize=14)
                figs[-1].suptitle(
                    f"{resp_labels[t_idx]} MMD Scale Sweep", fontsize=14)

        console.print("\n [muted]Close plot windows to continue...[/]")
        plt.show()
    except ImportError:
        console.print("  [warning]matplotlib not available; skipping plots.[/]")

    # Offer per-scale decision landscape selection
    from evie.load import prompt_scale_landscape
    prompt_scale_landscape(
        console,
        np.array(scale_vals), np.array(r_vals), np.array(nre_vals),
        MMD_all, rslt_all, resp_labels,
    )

    return {
        "scale_vals": np.array(scale_vals),
        "MMD_all": MMD_all,
        "rslt_all": rslt_all,
        "tThresh_all": tThresh_all,
        "Nshp": Nshp,
    }
