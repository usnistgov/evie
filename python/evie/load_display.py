"""Display functions for loaded EVIE results (.npz files).

Split from load.py — these functions render summaries and plots for each
workflow type (G2Image, mmdG2Image, mmdG2Image scale sweep).
"""

from typing import Dict, List, Optional

import numpy as np

from rich.console import Console
from rich.prompt import Prompt
from rich.table import Table

from evie.load import (
    _METHOD_SPECIFIC_KEYS,
    _get_scalar, _get_array,
    _reconstruct_seg_kw, _reconstruct_seg_kw_per_label,
)


# ---------------------------------------------------------------------------
# Display: G2Image
# ---------------------------------------------------------------------------

def display_g2(console: Console, data: dict) -> None:
    """Display G2Image results from loaded .npz data."""
    console.print("\n[accent.bold]--- Loaded G2Image Results ---[/]\n")

    # -- Parameters --
    r = _get_scalar(data, "r", "?")
    n_re = _get_scalar(data, "n_re", "?")
    cut = _get_scalar(data, "cut", "?")
    img_dir = _get_scalar(data, "img_dir", "?")
    seg_type = _get_scalar(data, "seg_type", "?")
    scale = _get_scalar(data, "scale", "?")

    dGr = _get_array(data, "dGr")
    dSPD = _get_array(data, "dSPD")
    dProd = _get_array(data, "dProd")
    err = _get_array(data, "err")

    # Infer shape count (dProd is most authoritative; fall back to Xapprx)
    N = "?"
    if dProd is not None:
        N = len(dProd)
    else:
        Xapprx = _get_array(data, "Xapprx")
        if Xapprx is not None and Xapprx.ndim == 3:
            N = Xapprx.shape[2]

    # -- Summary table --
    tbl = Table(
        title="G2Image Summary (loaded)",
        show_header=True,
        header_style="table.header",
    )
    tbl.add_column("Metric", style="table.label")
    tbl.add_column("Value", justify="right")
    tbl.add_row("Source directory", str(img_dir))
    tbl.add_row("Segmentation", f"{seg_type}, scale={scale}")
    tbl.add_row("Shapes analyzed", str(N))
    tbl.add_row("Landmarks (n_re)", str(n_re))
    tbl.add_row("PGA dimension (r)", str(r))
    tbl.add_row("Cut locus removal", str(cut))
    tb = _get_array(data, "touches_border")
    if tb is not None and tb.size:
        ff = _get_array(data, "frame_frac")
        k = int(np.count_nonzero(tb))
        maxf = float(np.max(ff)) if (ff is not None and ff.size) else 0.0
        tbl.add_row("Border-touching shapes", f"{k} of {tb.size} (max {maxf:.0%})")
    if dGr is not None:
        tbl.add_row("Mean Gr distance", f"{np.mean(dGr):.6f}")
    if dSPD is not None:
        tbl.add_row("Mean SPD distance", f"{np.mean(dSPD):.6f}")
    if dProd is not None:
        tbl.add_row("Mean product distance", f"{np.mean(dProd):.6f}")
    if err is not None:
        tbl.add_row("Mean recon. RMSE", f"{np.mean(err):.6f}")
        tbl.add_row("Max recon. RMSE", f"{np.max(err):.6f}")
    console.print(tbl)

    # -- Segmentation parameters subtable (mirrors display_mmd) --
    _print_seg_param_subtable(console, data)

    # -- Plots (interactive menu) --
    plot_options = _build_loaded_g2_plot_options(data, console=console)
    if not plot_options:
        console.print("\n  [muted]No plottable data found in this file.[/]")
        return
    from evie.workflows import offer_plot_menu, render_plots_with_spinner
    selected = offer_plot_menu(console, plot_options)
    render_plots_with_spinner(console, plot_options, selected)


# ---------------------------------------------------------------------------
# Display: mmdG2Image
# ---------------------------------------------------------------------------

def _print_seg_param_subtable(console: Console, data: dict) -> None:
    """Render a 'Segmentation Parameters' table plus per-row method blocks.

    The table covers common params (Subdir, Method, Scale, Min arc,
    Sub-region).  Beneath the table, each row is expanded into a
    HEADER + SUBHEADER + indented parameter listing — for ``musketeer``
    the top-level block lists mode and selected methods, then one
    sub-block per selected sub-method (with per-index overrides applied).
    """
    per_label = _reconstruct_seg_kw_per_label(data)
    if per_label:
        rows = [(lbl, sk) for lbl, sk in per_label.items()]
    else:
        rows = [("(all)", _reconstruct_seg_kw(data))]

    tbl = Table(
        title="Segmentation Parameters",
        show_header=True,
        header_style="table.header",
    )
    tbl.add_column("Subdir", style="table.label")
    tbl.add_column("Method")
    tbl.add_column("Scale", justify="right")
    tbl.add_column("Min arc", justify="right")
    tbl.add_column("Sub-region")
    tbl.add_column("Keep border")

    for sub_lbl, sk in rows:
        method = sk.get("seg_type", "?")
        scale = sk.get("scale", "?")
        min_arc = sk.get("min_arc", "?")
        sub_reg = sk.get("sub_reg")
        sub_reg_str = "—" if not sub_reg else str(sub_reg)
        keep_border = sk.get("keep_border", False)
        tbl.add_row(
            str(sub_lbl), str(method), str(scale), str(min_arc), sub_reg_str,
            str(keep_border),
        )

    console.print(tbl)

    for sub_lbl, sk in rows:
        _print_method_block(console, sub_lbl, sk)


def _print_method_block(console: Console, sub_lbl: str, sk: Dict) -> None:
    """Render one HEADER + SUBHEADER(s) + parameter listing block.

    For ``sub_lbl == "(all)"`` (single-method runs) the header omits the
    "Subdirectory ..." prefix.
    """
    method = sk.get("seg_type", "?")

    if sub_lbl == "(all)":
        console.print(f"\n  [heading]Method {method}:[/]")
    else:
        console.print(
            f"\n  [heading]Subdirectory {sub_lbl}, Method {method}:[/]"
        )

    if method == "musketeer":
        _print_musketeer_block(console, sk)
    else:
        _print_method_params(console, method, sk)


def _segparam_default(key: str):
    """Return the ``SegParams`` dataclass default for *key*, or ``None``."""
    try:
        from evie.img_seg import SegParams
        return getattr(SegParams(), key, None)
    except Exception:
        return None


def _print_method_params(
    console: Console, method: str, sk: Dict,
    overrides: Optional[Dict] = None,
) -> None:
    """Print SUBHEADER + indented ``key = value`` lines for *method*.

    Resolution order per key:

    1. ``overrides[key]`` — explicit per-index override (musketeer only)
    2. ``sk[key]`` — value carried on the parent dict (single-method runs)
    3. ``SegParams`` dataclass default — annotated ``(default)`` so the user
       can tell which values were explicit vs framework-supplied.

    The third case is critical for musketeer: ``prompt_seg_params`` only
    stores values in ``musketeer_overrides[idx]`` when they *differ* from the
    dataclass default, so a default-accepting sub-method has neither an
    override entry nor a parent-dict entry.  Without the fallback the block
    would render as "(no method-specific parameters)" even though the run
    used real values.
    """
    console.print(f"  [accent.bold]Parameters for: {method}[/]")
    keys = _METHOD_SPECIFIC_KEYS.get(method, ())
    overrides = overrides or {}
    any_printed = False
    for k in keys:
        if k in overrides:
            v, suffix = overrides[k], ""
        elif k in sk:
            v, suffix = sk[k], ""
        else:
            v = _segparam_default(k)
            if v is None:
                continue
            suffix = "  [muted](default)[/]"
        any_printed = True
        console.print(f"    {k} = {v}{suffix}")
    if not any_printed:
        console.print("    [muted](no method-specific parameters)[/]")


def _print_musketeer_block(console: Console, sk: Dict) -> None:
    """Top-level musketeer block, then one sub-block per selected method.

    Top-level lists ``mode`` and ``selected methods``.  Each sub-block
    resolves ``musketeer_overrides[idx]`` over the parent dict so the
    rendered values reflect what the run actually used.
    """
    methods = sk.get("musketeer_methods", ()) or ()
    mode = sk.get("musketeer_mode", "union")
    overrides = sk.get("musketeer_overrides", {}) or {}

    console.print("  [accent.bold]Parameters for: musketeer[/]")
    console.print(f"    mode = {mode}")
    if methods:
        console.print(
            f"    selected methods = {', '.join(str(m) for m in methods)}"
        )
    else:
        console.print("    selected methods = [muted](none recorded)[/]")

    for idx, sub_method in enumerate(methods):
        sub_overrides = (
            overrides.get(idx, {}) if isinstance(overrides, dict) else {}
        )
        _print_method_params(console, sub_method, sk, overrides=sub_overrides)


def display_mmd(console: Console, data: dict) -> None:
    """Display mmdG2Image results from loaded .npz data."""
    from evie.workflows import DECISION_TABLE_TITLES
    console.print("\n[accent.bold]--- Loaded mmdG2Image Results ---[/]\n")

    # -- Parameters --
    img_dir = _get_scalar(data, "img_dir", "?")
    seg_type = _get_scalar(data, "seg_type", "?")
    scale = _get_scalar(data, "scale", "?")
    alpha = _get_scalar(data, "alpha", "?")
    shuff = _get_scalar(data, "shuff", "?")
    test = _get_scalar(data, "test", "?")

    r_vals = _get_array(data, "r_vals")
    nre_vals = _get_array(data, "nre_vals")
    rslt = _get_array(data, "rslt")
    MMD = _get_array(data, "MMD")

    # Ensemble labels
    lbl0 = _get_scalar(data, "lbl0", "Ensemble 1")
    lbl1 = _get_scalar(data, "lbl1", "Ensemble 2")

    # Ensemble sizes (infer from prefixed SST arrays)
    n1 = "?"
    n2 = "?"
    sst1_dProd = _get_array(data, "sst1_dProd")
    sst2_dProd = _get_array(data, "sst2_dProd")
    if sst1_dProd is not None:
        n1 = len(sst1_dProd)
    if sst2_dProd is not None:
        n2 = len(sst2_dProd)

    # -- Decision tables --
    if rslt is not None and r_vals is not None and nre_vals is not None:
        rslt_3d = np.atleast_3d(np.asarray(rslt))

        test_titles = DECISION_TABLE_TITLES.get(
            str(test), ["Undulations (Grassmannian)", "Generalized Scales (SPD)"]
        )

        for k, title in enumerate(test_titles):
            if k >= rslt_3d.shape[2]:
                break
            tbl = Table(
                title=title,
                show_header=True,
                header_style="table.header",
            )
            tbl.add_column("r \\ n_re", style="table.label")
            for nre in nre_vals:
                tbl.add_column(str(int(nre)), justify="center")
            for i, rv in enumerate(r_vals):
                row = [str(int(rv))]
                for j in range(len(nre_vals)):
                    val = rslt_3d[i, j, k]
                    if np.isnan(val):
                        row.append("[muted]n/a[/]")
                    elif int(val) == 0:
                        row.append("[success]Reject H0[/]")
                    else:
                        row.append("[muted]Fail to reject[/]")
                tbl.add_row(*row)
            console.print(tbl)

    # -- Summary table --
    summary = Table(
        title="MMD Summary (loaded)",
        show_header=True,
        header_style="table.header",
    )
    summary.add_column("Metric", style="table.label")
    summary.add_column("Value", justify="right")
    summary.add_row("Source directory", str(img_dir))

    # Segmentation row(s): per-subdir if the run used distinct methods,
    # otherwise the single representative line.
    seg_kw_per_label = _reconstruct_seg_kw_per_label(data)
    if seg_kw_per_label:
        for sub_lbl, sk in seg_kw_per_label.items():
            sk_method = sk.get("seg_type", "?")
            sk_scale = sk.get("scale", "?")
            summary.add_row(
                f"Segmentation ({sub_lbl})",
                f"{sk_method}, scale={sk_scale}",
            )
    else:
        summary.add_row("Segmentation", f"{seg_type}, scale={scale}")

    summary.add_row("Ensemble 1", f"{lbl0} ({n1} shapes)")
    summary.add_row("Ensemble 2", f"{lbl1} ({n2} shapes)")
    if r_vals is not None and nre_vals is not None:
        summary.add_row("Grid size", f"{len(r_vals)} x {len(nre_vals)}")
    if rslt is not None:
        rslt_3d = np.atleast_3d(np.asarray(rslt))
        test_titles_for_summary = DECISION_TABLE_TITLES.get(
            str(test), ["Undulations (Grassmannian)", "Generalized Scales (SPD)"]
        ) if test != "?" else ["All tests"]
        for k, title in enumerate(test_titles_for_summary):
            if k >= rslt_3d.shape[2]:
                break
            sl = rslt_3d[:, :, k]
            n_rej = int(np.nansum(sl == 0))
            n_tot = int(np.sum(~np.isnan(sl)))
            summary.add_row(f"Rejections ({title})", f"{n_rej} / {n_tot}")
    summary.add_row("Significance", str(alpha))
    summary.add_row("Permutations", str(shuff))
    console.print(summary)

    # -- Segmentation parameters subtable --
    _print_seg_param_subtable(console, data)

    # -- Plots (interactive menu) --
    plot_options = _build_loaded_mmd_plot_options(
        data, lbl0=lbl0, lbl1=lbl1, scale=scale, test=test,
        r_vals=r_vals, nre_vals=nre_vals, MMD=MMD, rslt=rslt,
        sst1_dProd=sst1_dProd, sst2_dProd=sst2_dProd,
        console=console,
    )
    if not plot_options:
        console.print("\n  [muted]No plottable data found in this file.[/]")
        return
    from evie.workflows import offer_plot_menu, render_plots_with_spinner
    selected = offer_plot_menu(console, plot_options)
    render_plots_with_spinner(console, plot_options, selected)


# ---------------------------------------------------------------------------
# Plot-option builders for loaded results
# ---------------------------------------------------------------------------

def _build_loaded_mmd_plot_options(
    data: dict, *, lbl0, lbl1, scale, test,
    r_vals, nre_vals, MMD, rslt,
    sst1_dProd, sst2_dProd,
    console: Optional[Console] = None,
):
    """Return ``[(title, render_fn), ...]`` for plots derivable from a loaded
    mmdG2Image ``.npz``.

    Mirrors ``_build_mmd_plot_options`` at full live-menu parity: every
    option present in the live menu is offered here too whenever the saved
    arrays support it.  Closures reconstruct the data they need lazily so
    the loader pays nothing for plots the user skips.

    *Segmented image overlays* re-segment the saved ``img_dir`` using the
    saved ``seg_kw[_per_label]``.  *Witness shape/histogram* plots recompute
    the witness from the saved coordinates at a tested ``r`` of the saved
    ``n_re`` (no ``wit1``/``wit2`` is saved) and draw it on the
    lazily-rebuilt ``SSTResult`` for each ensemble.
    """
    options: list = []

    # Segmented image overlays — re-segments via _reseg_and_plot_segimg,
    # which prompts for which images to plot (enumerated table).  Marked
    # ``interactive=True`` so the menu render loop skips the outer Rich
    # Progress wrap; without that, the outer spinner overdraws the prompt
    # line and the call appears to hang while waiting on stdin.
    img_dir = _get_scalar(data, "img_dir")
    if img_dir is not None and console is not None:
        from evie.load import _reseg_and_plot_segimg

        def _render_segimg(_console=console, _data=data):
            _reseg_and_plot_segimg(_console, _data)
        options.append(
            ("Segmented image overlays (select images)",
             _render_segimg, True)
        )

    sst1_dGr = _get_array(data, "sst1_dGr")
    sst1_dSPD = _get_array(data, "sst1_dSPD")
    sst2_dGr = _get_array(data, "sst2_dGr")
    sst2_dSPD = _get_array(data, "sst2_dSPD")

    if all(x is not None for x in
           [sst1_dGr, sst1_dSPD, sst2_dGr, sst2_dSPD,
            sst1_dProd, sst2_dProd]):
        def _render_scatter():
            import matplotlib.pyplot as plt
            dGr_max = max(np.max(sst1_dGr), np.max(sst2_dGr), 1e-12)
            dSPD_max = max(np.max(sst1_dSPD), np.max(sst2_dSPD), 1e-12)
            fig, ax = plt.subplots(figsize=(10, 8))
            ax.scatter(sst1_dGr / dGr_max, sst1_dSPD / dSPD_max,
                       c=sst1_dProd, s=50, alpha=0.5, edgecolors="k",
                       label=str(lbl0))
            ax.scatter(sst2_dGr / dGr_max, sst2_dSPD / dSPD_max,
                       c=sst2_dProd, s=75, alpha=0.7, marker="o",
                       edgecolors="none", label=str(lbl1))
            ax.set_xlabel(r"$d_{Gr}$")
            ax.set_ylabel(r"$d_{SPD}$")
            ax.legend()
            ax.set_aspect("equal")
            ax.grid(True)
            ax.set_title("Grassmannian vs SPD Distances")
        options.append(("Distance scatter (Gr vs SPD)", _render_scatter))

    if sst1_dProd is not None and sst2_dProd is not None:
        def _render_hist():
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.hist(sst1_dProd, bins=20, alpha=0.5, label=str(lbl0),
                    color="blue")
            ax.hist(sst2_dProd, bins=20, alpha=0.5, label=str(lbl1),
                    color="red")
            ax.set_xlabel("Product Distance")
            ax.set_ylabel("Count")
            ax.legend()
            ax.set_title("Product Manifold Distance Distribution")
        options.append(("Product distance histogram", _render_hist))

    for prefix, label in [("sst1", lbl0), ("sst2", lbl1)]:
        Xapprx_ens = _get_array(data, f"{prefix}_Xapprx")
        P_ens = _get_array(data, f"{prefix}_P")
        b_ens = _get_array(data, f"{prefix}_b")
        dProd_ens = _get_array(data, f"{prefix}_dProd")
        if not all(x is not None for x in
                   [Xapprx_ens, P_ens, b_ens, dProd_ens]):
            continue
        N_ens = Xapprx_ens.shape[2]

        def _render_overlay(prefix=prefix, label=label,
                            Xapprx_ens=Xapprx_ens, P_ens=P_ens,
                            b_ens=b_ens, dProd_ens=dProd_ens):
            from evie.plots import plot_sst
            from evie.planar_curves import SSTResult
            import matplotlib.pyplot as plt
            Xre_ens = _get_array(data, f"{prefix}_Xre")
            Xstnd_ens = _get_array(data, f"{prefix}_Xstnd")
            evals_ens = _get_array(data, f"{prefix}_evals")
            sst_ens = SSTResult(
                Xre=Xre_ens if Xre_ens is not None else Xapprx_ens,
                b=b_ens,
                Xstnd=Xstnd_ens if Xstnd_ens is not None else Xapprx_ens,
                P=P_ens,
                evals=(evals_ens if evals_ens is not None
                       else np.ones((Xapprx_ens.shape[2], 2))),
                Xapprx=Xapprx_ens,
                dProd=dProd_ens,
            )
            fig, ax = plt.subplots(figsize=(12, 8))
            plot_sst(sst_ens, "prod", ax)
            ax.invert_yaxis()
            ax.set_title(f"{label} shapes")
        options.append(
            (f"SST plots — {label} ({N_ens} shapes)", _render_overlay)
        )

    # Witness shapes (4-panel) and witness histogram — recomputed on
    # demand from saved Grassmannian/SPD coordinates plus the saved
    # ``sig``/``stnd`` settings (no ``wit1``/``wit2`` in the .npz; see
    # ``project_sst_compression_principle.md``).  Both options share a
    # cache so picking both only prompts for ``r`` once.  Marked
    # ``interactive=True`` because the prompt would otherwise be masked
    # by the outer Rich Progress live display.
    sst1_T = _get_array(data, "sst1_gr_coords")
    sst2_T = _get_array(data, "sst2_gr_coords")
    sst1_S = _get_array(data, "sst1_spd_coords")
    sst2_S = _get_array(data, "sst2_spd_coords")
    sst1_Xapprx = _get_array(data, "sst1_Xapprx")
    sst2_Xapprx = _get_array(data, "sst2_Xapprx")
    sst1_P = _get_array(data, "sst1_P")
    sst2_P = _get_array(data, "sst2_P")
    sst1_b = _get_array(data, "sst1_b")
    sst2_b = _get_array(data, "sst2_b")
    overlays_ready = all(x is not None for x in [
        sst1_Xapprx, sst2_Xapprx, sst1_P, sst2_P, sst1_b, sst2_b,
    ])
    test_str = str(test) if test is not None else "both"
    needs_T = test_str in ("gr", "both")
    needs_S = test_str in ("spd", "both")
    coords_ready = (
        (not needs_T or (sst1_T is not None and sst2_T is not None))
        and (not needs_S or (sst1_S is not None and sst2_S is not None))
    )
    if coords_ready and overlays_ready:
        # Saved replay parameters (see SST-as-compression contract).
        sig_saved = _get_scalar(data, "sig", -1.0)
        stnd_saved = bool(_get_scalar(data, "stnd", False))

        # Cache shared between the two witness closures so picking
        # both options only prompts for r once.  Holds:
        #   r            — chosen Grassmannian dimension
        #   wit1, wit2   — recomputed witness arrays, shape (N, n_tests)
        wit_cache: dict = {}

        # The cells a witness can be shown at: the r tested at the saved n_re
        # (one SST per .npz).  The default is the largest, the cell a live
        # run shows; r values the test skipped there are not offered, since
        # their witness would name a test that never ran.
        n_re_saved = (int(sst1_Xapprx.shape[0])
                      if sst1_Xapprx is not None else None)
        r_choices: List[int] = []
        if (r_vals is not None and nre_vals is not None and rslt is not None
                and n_re_saved is not None):
            from evie.mmd import r_tested_at
            try:
                r_choices = r_tested_at(r_vals, nre_vals, rslt, n_re_saved)
            except ValueError:
                r_choices = []
        from evie.engine.store import seg_scale
        cell_scale = seg_scale(_reconstruct_seg_kw(data),
                               _reconstruct_seg_kw_per_label(data))

        def _default_r() -> int:
            """The largest r tested at the saved n_re.

            Older saves without the grid fall back to max(r_vals), then to
            the saved rank."""
            if r_choices:
                return max(r_choices)
            if r_vals is not None and len(r_vals) > 0:
                return int(np.max(np.asarray(r_vals)))
            return int(sst1_T.shape[0])

        # Witness work is split into two functions on purpose:
        #
        #   _prompt_for_r        prompts the user for the regularization
        #                        dimension (visible because no Progress
        #                        is open during stdin read)
        #
        #   _compute_witness_now does the actual numerical work
        #                        (``compute_witness`` per test type)
        #
        # The render closures call ``_prompt_for_r`` first, then open a
        # SINGLE outer ``Progress`` that wraps both ``_compute_witness_now``
        # and the matplotlib figure construction.  This is critical: the
        # plot construction (filled polygons for ~2k shapes per ensemble
        # × n_tests) often takes several seconds — much longer than the
        # ~100ms compute — and if the spinner closed after only the
        # compute it would leave a stationary final frame painted on
        # screen during the slow plot phase, looking like a hang.

        def _prompt_for_r(_console=console) -> None:
            if "r" in wit_cache:
                return
            r_max = int(sst1_T.shape[0]) if sst1_T is not None else None
            r_default = _default_r()
            if r_max is not None:
                r_default = min(r_default, r_max)

            if r_choices and _console is not None:
                _console.print(
                    f"\n  [muted]Witness function recomputation.  Saved n_re "
                    f"= {n_re_saved} (fixed in this .npz).  Tested r values "
                    f"at this n_re: {r_choices}.  Default r = {r_default} "
                    f"(the largest tested).[/]"
                )
                from rich.prompt import Prompt
                raw = Prompt.ask(
                    "  Pick r for witness viz (Enter for default)",
                    choices=[str(x) for x in r_choices],
                    default=str(r_default), console=_console,
                )
                wit_cache["r"] = int(raw)
                return
            if r_vals is not None and len(r_vals) > 0 and _console is not None:
                # older save without the test grid: any r up to the rank
                _console.print(
                    f"\n  [muted]Witness function recomputation.  Saved n_re "
                    f"= {n_re_saved} (fixed in this .npz).  Available "
                    f"r values: {list(int(x) for x in r_vals)}.  Default "
                    f"r = {r_default}.[/]"
                )
                from rich.prompt import Prompt
                raw = Prompt.ask(
                    "  Pick r for witness viz (Enter for default)",
                    default=str(r_default), console=_console,
                )
                try:
                    r_choice = int(raw)
                except ValueError:
                    _console.print(
                        f"  [warning]Invalid r '{raw}'; using default "
                        f"{r_default}.[/]"
                    )
                    r_choice = r_default
                if r_max is not None and r_choice > r_max:
                    _console.print(
                        f"  [warning]r={r_choice} > saved r_max={r_max}; "
                        f"clamping to {r_max}.[/]"
                    )
                    r_choice = r_max
                if r_choice < 1:
                    r_choice = 1
            else:
                r_choice = r_default
            wit_cache["r"] = r_choice

        def _compute_witness_now() -> None:
            """Populate wit_cache['wit1'/'wit2'] from saved coordinates."""
            if "wit1" in wit_cache:
                return  # already computed (e.g. second witness option picked)
            # cell_witness keeps pmmd's per-channel seeds, so the recomputed
            # SPD witness matches the live one past 1000 pooled shapes too
            from evie.mmd import cell_witness
            wit_cache["wit1"], wit_cache["wit2"] = cell_witness(
                sst1_T, sst1_S, sst2_T, sst2_S, wit_cache["r"],
                test=test_str, sig=float(sig_saved), stnd=stnd_saved)

        def _cell() -> Dict:
            return {"r": wit_cache["r"], "n_re": n_re_saved,
                    "scale": cell_scale}

        def _summary_msg(view: str) -> str:
            r_c = wit_cache["r"]
            n_re_saved = (int(sst1_Xapprx.shape[0])
                          if sst1_Xapprx is not None else "?")
            N1 = sst1_T.shape[1] if sst1_T is not None else "?"
            N2 = sst2_T.shape[1] if sst2_T is not None else "?"
            return (
                f"Witness {view} (r={r_c}, n_re={n_re_saved}, "
                f"tests={test_str}, N1={N1}, N2={N2}) — computing + "
                f"rendering..."
            )

        def _build_loaded_sst(prefix, Xapprx_ens, P_ens, b_ens):
            from evie.planar_curves import SSTResult
            Xre_ens = _get_array(data, f"{prefix}_Xre")
            Xstnd_ens = _get_array(data, f"{prefix}_Xstnd")
            evals_ens = _get_array(data, f"{prefix}_evals")
            dProd_ens = _get_array(data, f"{prefix}_dProd")
            return SSTResult(
                Xre=Xre_ens if Xre_ens is not None else Xapprx_ens,
                b=b_ens,
                Xstnd=Xstnd_ens if Xstnd_ens is not None else Xapprx_ens,
                P=P_ens,
                evals=(evals_ens if evals_ens is not None
                       else np.ones((Xapprx_ens.shape[2], 2))),
                Xapprx=Xapprx_ens,
                dProd=dProd_ens,
            )

        def _render_wit_shapes(_console=console):
            from evie.plots import plot_witness_shapes
            from rich.progress import Progress, SpinnerColumn, TextColumn

            # 1) Prompt OUTSIDE Progress so the Prompt.ask line is visible.
            _prompt_for_r(_console)

            # 2) Open ONE Progress that wraps both compute (~100 ms) AND
            # plot construction (matplotlib filled polygons for ~2k shapes
            # × n_tests — typically 2–10 s).  Wrapping only the compute
            # would close the spinner before the slow plot phase, leaving
            # a stationary final frame on screen during plot work and
            # making it look like a hang.
            with Progress(
                SpinnerColumn(), TextColumn("{task.description}"),
                console=_console, refresh_per_second=30,
            ) as prog:
                prog.add_task(_summary_msg("shapes (4-panel)"), total=None)
                _compute_witness_now()
                prog.refresh()
                sst1_loaded = _build_loaded_sst(
                    "sst1", sst1_Xapprx, sst1_P, sst1_b)
                sst2_loaded = _build_loaded_sst(
                    "sst2", sst2_Xapprx, sst2_P, sst2_b)
                prog.refresh()
                plot_witness_shapes(
                    sst1_loaded, sst2_loaded,
                    wit_cache["wit1"], wit_cache["wit2"],
                    test=test_str, lbl=(str(lbl0), str(lbl1)),
                    cell=_cell(),
                )
        options.append(
            ("Witness function shapes (4-panel grid)",
             _render_wit_shapes, True)
        )

        def _render_wit_hist(_console=console):
            from evie.plots import plot_witness_hist
            from rich.progress import Progress, SpinnerColumn, TextColumn

            _prompt_for_r(_console)
            with Progress(
                SpinnerColumn(), TextColumn("{task.description}"),
                console=_console, refresh_per_second=30,
            ) as prog:
                prog.add_task(_summary_msg("histogram"), total=None)
                _compute_witness_now()
                prog.refresh()
                plot_witness_hist(
                    wit_cache["wit1"], wit_cache["wit2"], test=test_str,
                    lbl=(str(lbl0), str(lbl1)), cell=_cell(),
                )
        options.append(
            ("Witness function histogram", _render_wit_hist, True)
        )

    if (r_vals is not None and nre_vals is not None
            and rslt is not None and MMD is not None
            and len(r_vals) >= 2 and len(nre_vals) >= 2):
        def _render_decision():
            from evie.plots import plot_decision
            from evie.workflows import RESPONSE_LABELS
            resp_labels = RESPONSE_LABELS.get(
                str(test), ["Grassmannian", "SPD"])
            plot_decision(
                r_vals, nre_vals,
                np.atleast_3d(np.asarray(MMD)),
                np.atleast_3d(np.asarray(rslt)),
                version=f'scale={scale}',
                response_labels=resp_labels,
            )
        options.append(("Decision landscape (3-panel)", _render_decision))

    return options


def _build_loaded_g2_plot_options(
    data: dict, *, console: Optional[Console] = None,
):
    """Return ``[(title, render_fn), ...]`` for plots derivable from a loaded
    G2Image ``.npz``.

    Clustering for the per-cluster overlay option is deferred into the
    closure — at production scale (50k+) the ``scipy.cluster.hierarchy``
    linkage is O(N^2 log N) and we don't want to pay for it just to populate
    the menu.  The closure prints a muted warning and skips drawing if the
    clustering collapses to a single cluster.

    Segmented image overlays re-segment the saved ``img_dir`` using the
    saved ``seg_kw`` on demand (mirrors the live menu's option), so this
    builder needs *console* to thread prompts/warnings through.
    """
    options: list = []

    # Segmented image overlays — same flow as the MMD loader: asks which
    # images to plot, then re-segments + overlays.  ``interactive=True``
    # disables the outer Progress wrap so the prompt is visible.
    img_dir = _get_scalar(data, "img_dir")
    if img_dir is not None and console is not None:
        from evie.load import _reseg_and_plot_segimg

        def _render_segimg(_console=console, _data=data):
            _reseg_and_plot_segimg(_console, _data)
        options.append(
            ("Segmented image overlays (select images)",
             _render_segimg, True)
        )

    evals = _get_array(data, "evals")
    dGr = _get_array(data, "dGr")
    dSPD = _get_array(data, "dSPD")
    dProd = _get_array(data, "dProd")
    err_dim = _get_array(data, "err_dim")
    Xapprx = _get_array(data, "Xapprx")
    P = _get_array(data, "P")
    b = _get_array(data, "b")
    Xre = _get_array(data, "Xre")
    Xstnd = _get_array(data, "Xstnd")

    if evals is not None and evals.ndim == 2 and evals.shape[1] >= 2:
        def _render_eigs():
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.loglog(evals[:, 0], evals[:, 1], "o", markersize=5)
            emin, emax = np.min(evals[:, 0]), np.max(evals[:, 0])
            ax.loglog([emin, emax], [emin, emax], "k-", linewidth=2)
            ax.set_xlabel(r"$\lambda_1$")
            ax.set_ylabel(r"$\lambda_2$")
            ax.set_title("Shape Eigenvalues")
            ax.grid(True, which="both", linestyle="--", alpha=0.5)
        options.append(("Shape eigenvalues (loglog)", _render_eigs))

    if dProd is not None:
        def _render_dprod_hist():
            import matplotlib.pyplot as plt
            n_bins = min(100, max(len(dProd) // 2, 5))
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.hist(dProd, bins=n_bins, alpha=0.7)
            ax.set_xlabel(r"$d_{Gr \times S^2_{++}}$")
            ax.set_ylabel("Count")
            ax.set_title("Product Manifold Distance Distribution")
        options.append(("Product distance histogram", _render_dprod_hist))

    if dGr is not None and dSPD is not None and dProd is not None:
        def _render_scatter():
            import matplotlib.pyplot as plt
            dGr_max = max(np.max(dGr), 1e-12)
            dSPD_max = max(np.max(dSPD), 1e-12)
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

    # Border-touching shapes highlight (keep_border runs only)
    tb = _get_array(data, "touches_border")
    border_shapes = Xapprx if Xapprx is not None else Xre
    if (tb is not None and tb.size and border_shapes is not None
            and border_shapes.ndim == 3):
        def _render_border(_X=border_shapes, _tb=tb):
            import matplotlib.pyplot as plt
            from matplotlib.lines import Line2D
            n = _X.shape[2]
            fig, ax = plt.subplots(figsize=(8, 8))
            for i in range(n):
                on = bool(_tb[i]) if i < _tb.size else False
                ax.plot(_X[:, 0, i], _X[:, 1, i],
                        color=("#c1432a" if on else "#b0b0b0"),
                        lw=(1.5 if on else 0.6),
                        alpha=(0.9 if on else 0.4),
                        zorder=(3 if on else 1))
            ax.set_aspect("equal")
            ax.invert_yaxis()
            k = int(np.count_nonzero(_tb))
            ax.set_title(f"Border-touching shapes highlighted ({k} of {n})")
            ax.legend(handles=[
                Line2D([0], [0], color="#c1432a", lw=2, label="touches frame"),
                Line2D([0], [0], color="#b0b0b0", lw=1, label="interior"),
            ], loc="best")
        options.append(("Border-touching shapes (highlight)", _render_border))

    overlay_ready = (Xapprx is not None and P is not None
                     and b is not None and dProd is not None)

    if overlay_ready:
        N = Xapprx.shape[2]

        def _build_full_sst():
            from evie.planar_curves import SSTResult
            return SSTResult(
                Xre=Xre if Xre is not None else Xapprx,
                b=b,
                Xstnd=Xstnd if Xstnd is not None else Xapprx,
                P=P,
                evals=evals if evals is not None else np.ones((N, 2)),
                Xapprx=Xapprx,
                dProd=dProd,
                dGr=dGr,
                dSPD=dSPD,
                labels=_get_array(data, "labels"),
            )

        def _render_overlay():
            from evie.plots import plot_sst
            import matplotlib.pyplot as plt
            sst_loaded = _build_full_sst()
            fig, ax = plt.subplots(figsize=(12, 8))
            plot_sst(sst_loaded, "prod", ax)
            ax.invert_yaxis()
            ax.set_title(r"$d_{Gr \times P}(([X_0], P_0), \cdot)$")
        options.append(
            (f"SST plots — all shapes ({N} shapes)", _render_overlay)
        )

        if dGr is not None and dSPD is not None:
            def _render_clusters(_data=data):
                from scipy.cluster.hierarchy import linkage, fcluster
                from evie.plots import plot_sst
                from evie.planar_curves import SSTResult
                import matplotlib.pyplot as plt

                data2cluster = np.column_stack([dGr, dSPD])
                Z = linkage(data2cluster, method="average")
                L = fcluster(Z, t=2, criterion="maxclust")
                n_clusters = int(np.max(L))
                if n_clusters < 2:
                    return  # degenerate; nothing to draw

                evals_cl = evals if evals is not None else np.ones((N, 2))
                Xre_cl = Xre if Xre is not None else Xapprx
                Xstnd_cl = Xstnd if Xstnd is not None else Xapprx

                n_show = min(n_clusters, 4)
                fig_cl, axes_cl = plt.subplots(
                    1, n_show, figsize=(5 * n_show, 5)
                )
                if n_show == 1:
                    axes_cl = [axes_cl]
                for ci in range(n_show):
                    mask = L == (ci + 1)
                    sst_ci = SSTResult(
                        Xre=Xre_cl[:, :, mask],
                        b=b[mask, :],
                        Xstnd=Xstnd_cl[:, :, mask],
                        P=P[:, :, mask],
                        evals=evals_cl[mask],
                        Xapprx=Xapprx[:, :, mask],
                        dProd=dProd[mask],
                        dGr=dGr[mask] if dGr is not None else None,
                        dSPD=dSPD[mask] if dSPD is not None else None,
                    )
                    plot_sst(sst_ci, "prod", axes_cl[ci], colorbar=False)
                    axes_cl[ci].invert_yaxis()
                    axes_cl[ci].set_title(
                        f"Cluster {ci + 1} ({int(np.sum(mask))} shapes)"
                    )
                fig_cl.tight_layout()
            options.append(
                ("Per-cluster shape overlays (re-clusters on demand)",
                 _render_clusters)
            )

    if err_dim is not None and err_dim.ndim == 2:
        def _render_err_conv():
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(10, 6))
            dims = np.arange(1, err_dim.shape[0] + 1)
            ax.loglog(dims, np.mean(err_dim, axis=1), "k-", label="Mean")
            ax.loglog(dims, np.max(err_dim, axis=1), "k--", label="Max")
            ax.set_xlabel("r")
            ax.set_ylabel("RMSE")
            ax.set_title("Reconstruction Error vs Dimensionality")
            ax.legend()
            ax.grid(True, which="both", linestyle="--", alpha=0.5)
        options.append(("Reconstruction error convergence", _render_err_conv))

    return options


# ---------------------------------------------------------------------------
# Display: mmdG2Image scale sweep
# ---------------------------------------------------------------------------

def display_mmd_sweep(console: Console, data: dict) -> None:
    """Display mmdG2Image scale sweep results from loaded .npz data."""
    from evie.workflows import RESPONSE_LABELS
    console.print("\n[accent.bold]--- Loaded MMD Scale Sweep Results ---[/]\n")

    scale_vals = _get_array(data, "scale_vals")
    r_vals = _get_array(data, "r_vals")
    nre_vals = _get_array(data, "nre_vals")
    alpha = _get_scalar(data, "alpha", "?")
    shuff = _get_scalar(data, "shuff", "?")
    MMD_all = _get_array(data, "MMD_all")
    rslt_all = _get_array(data, "rslt_all")
    Nshp = _get_array(data, "Nshp")

    if any(x is None for x in [scale_vals, r_vals, nre_vals, MMD_all, rslt_all]):
        console.print("  [error]Missing required arrays in scale sweep file.[/]")
        return

    n_scales = len(scale_vals)
    n_tests = MMD_all.shape[-1] if MMD_all.ndim == 4 else 1

    # Determine test labels
    test = _get_scalar(data, "test", None)
    test_labels = RESPONSE_LABELS.get(
        test, [f"Test {i}" for i in range(n_tests)])

    # -- Summary table --
    summary = Table(
        title="Scale Sweep Summary",
        show_header=True,
        header_style="table.header",
    )
    summary.add_column("Metric", style="table.label")
    summary.add_column("Value", justify="right")
    summary.add_row("Scales", f"{scale_vals[0]:.0f} to {scale_vals[-1]:.0f} ({n_scales} values)")
    summary.add_row("r grid", f"{r_vals[0]} to {r_vals[-1]} ({len(r_vals)} values)")
    summary.add_row("n_re grid", ", ".join(str(int(v)) for v in nre_vals))
    summary.add_row("Tests per scale", str(len(r_vals) * len(nre_vals)))
    summary.add_row("Total tests", str(n_scales * len(r_vals) * len(nre_vals)))
    summary.add_row("Significance", str(alpha))
    summary.add_row("Permutations", str(shuff))
    console.print(summary)

    # -- Per-scale rejection table --
    for t_idx, t_label in enumerate(test_labels):
        if t_idx >= n_tests:
            break

        tbl = Table(
            title=f"\n{t_label} — Rejections per Scale",
            show_header=True,
            header_style="table.header",
        )
        tbl.add_column("Scale", style="table.label", justify="right")
        tbl.add_column("Shapes", justify="right")
        tbl.add_column("Rejections", justify="right")
        tbl.add_column("Rate", justify="right")

        for i_s in range(n_scales):
            scale = scale_vals[i_s]
            if MMD_all.ndim == 4:
                sl = rslt_all[i_s, :, :, t_idx]
            else:
                sl = rslt_all[i_s, :, :]
            n_rej = int(np.nansum(sl == 0))
            n_tot = int(np.sum(~np.isnan(sl)))

            if Nshp is not None and i_s < len(Nshp):
                n1, n2 = int(Nshp[i_s, 0]), int(Nshp[i_s, 1])
                shapes_str = f"{n1}+{n2}"
            else:
                shapes_str = "?"

            if n_tot == 0:
                tbl.add_row(f"{scale:.1f}", shapes_str, "SKIPPED", "—")
            else:
                rate = n_rej / n_tot
                if rate > 0.5:
                    rate_str = f"[success]{rate:.0%}[/]"
                elif rate > 0:
                    rate_str = f"[warning]{rate:.0%}[/]"
                else:
                    rate_str = f"[muted]{rate:.0%}[/]"
                tbl.add_row(f"{scale:.1f}", shapes_str, f"{n_rej}/{n_tot}", rate_str)

        console.print(tbl)

    # -- Plot --
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        console.print("  [warning]matplotlib not available; skipping plots.[/]")
        return

    from evie.plots import plot_scale_sweep

    for t_idx, t_label in enumerate(test_labels):
        if t_idx >= n_tests:
            break
        if MMD_all.ndim == 4:
            MMD_slice = MMD_all[:, :, :, t_idx]
            rslt_slice = rslt_all[:, :, :, t_idx]
        else:
            MMD_slice = MMD_all
            rslt_slice = rslt_all

        figs = plot_scale_sweep(
            scale_vals, r_vals, nre_vals,
            MMD_slice, rslt_slice,
            test_type=t_label.split()[0].lower(),
            Nshp=Nshp,
        )
        if figs:
            figs[0].suptitle(f'{t_label} Contour Overview', fontsize=14)
            figs[-1].suptitle(f'{t_label} MMD Scale Sweep', fontsize=14)

    console.print("\n [muted]Close plot windows to continue...[/]")
    plt.show()

    # Offer per-scale decision landscape selection (requires grid >= 2x2)
    if len(r_vals) >= 2 and len(nre_vals) >= 2:
        prompt_scale_landscape(
            console, scale_vals, r_vals, nre_vals,
            MMD_all, rslt_all, test_labels,
        )


def prompt_scale_landscape(
    console: Console,
    scale_vals: np.ndarray,
    r_vals: np.ndarray,
    nre_vals: np.ndarray,
    MMD_all: np.ndarray,
    rslt_all: np.ndarray,
    test_labels: List[str],
) -> None:
    """Prompt user to select scales for decision landscape visualization.

    Displays a numbered list of available scales and accepts:
    - Comma-separated indices: ``1,3,5``
    - Range notation: ``1:1:10`` (start:step:stop) or ``1:10`` (start:stop)
    - ``q`` to skip

    Warns if the selection would produce more than 10 figures.

    Parameters
    ----------
    console : Console
        Rich console for prompting.
    scale_vals, r_vals, nre_vals : ndarray
        Parameter grids from the scale sweep.
    MMD_all, rslt_all : ndarray
        4-D arrays ``(n_scales, n_r, n_nre, n_tests)`` or 3-D
        ``(n_scales, n_r, n_nre)``.
    test_labels : list of str
        Label per test slice (e.g. ``['Grassmannian']``).
    """
    from rich.prompt import Confirm

    n_scales = len(scale_vals)
    n_tests = MMD_all.shape[-1] if MMD_all.ndim == 4 else 1

    console.print("\n [heading]Decision landscape per scale[/]")
    console.print("  [muted]Select scale(s) to view, or q to skip.[/]")
    for i, s in enumerate(scale_vals):
        console.print(f"    [{i+1}] scale = {s:.1f}")
    console.print(
        "  [muted]Enter indices (comma-separated) or range "
        "(start:step:stop). Example: 1,3,5 or 1:2:10[/]"
    )

    raw = Prompt.ask("  Scale selection", default="q", console=console)
    if raw.strip().lower() == "q":
        return

    # Parse selection → 0-based indices
    indices = _parse_index_selection(raw, n_scales)
    if not indices:
        console.print("  [warning]No valid scales selected.[/]")
        return

    n_figs = len(indices) * min(n_tests, len(test_labels))
    if n_figs > 10:
        if not Confirm.ask(
            f"  This will generate {n_figs} figures. Continue?",
            default=False, console=console,
        ):
            return

    try:
        import matplotlib.pyplot as plt
        from evie.plots import plot_decision
    except ImportError:
        console.print("  [warning]matplotlib not available.[/]")
        return

    _RESP_LABELS = {
        "Grassmannian": "gr", "SPD": "spd",
    }

    for i_s in indices:
        scale = scale_vals[i_s]
        for t_idx, t_label in enumerate(test_labels):
            if t_idx >= n_tests:
                break
            if MMD_all.ndim == 4:
                MMD_s = MMD_all[i_s, :, :, t_idx]
                rslt_s = rslt_all[i_s, :, :, t_idx]
            else:
                MMD_s = MMD_all[i_s, :, :]
                rslt_s = rslt_all[i_s, :, :]
            if np.all(np.isnan(MMD_s)):
                console.print(
                    f"  [warning]Scale {scale:.1f}: no data (skipped).[/]")
                continue
            plot_decision(
                r_vals, nre_vals,
                np.atleast_3d(MMD_s),
                np.atleast_3d(rslt_s),
                version=f'{t_label} (scale={scale:.1f})',
                response_labels=[t_label],
            )

    console.print("\n [muted]Close plot windows to continue...[/]")
    plt.show()


def _parse_index_selection(raw: str, n: int) -> List[int]:
    """Parse a user selection string into 0-based indices.

    Accepts:
    - Comma-separated 1-based indices: ``1,3,5``
    - Range notation (1-based): ``1:10`` or ``1:2:10`` (start:step:stop)

    Returns sorted, deduplicated list of valid 0-based indices.
    """
    raw = raw.strip()
    indices = set()

    if ":" in raw:
        parts = raw.split(":")
        try:
            if len(parts) == 2:
                start, stop = int(parts[0]), int(parts[1])
                step = 1
            elif len(parts) == 3:
                start, step, stop = int(parts[0]), int(parts[1]), int(parts[2])
            else:
                return []
            for i in range(start, stop + 1, step):
                if 1 <= i <= n:
                    indices.add(i - 1)
        except ValueError:
            return []
    else:
        for token in raw.split(","):
            token = token.strip()
            if not token:
                continue
            try:
                i = int(token)
                if 1 <= i <= n:
                    indices.add(i - 1)
            except ValueError:
                continue

    return sorted(indices)
