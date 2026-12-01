"""Shared helpers for EVIE workflow modules."""

from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Union

from evie.validation import (validate_curve_file, validate_ebsd_file,
                             validate_image_file)

try:
    from evie.img_seg.image_io import (_ALL_EXTS, _CURVE_EXTS, _EBSD_EXTS,
                                       _IMG_EXTS, _is_input_file)
except ImportError:
    _IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif"}
    _EBSD_EXTS = {".ctf", ".ang"}
    _CURVE_EXTS = {".csv", ".npz", ".mat", ".shp", ".geojson", ".gpkg"}
    _ALL_EXTS = _IMG_EXTS | _EBSD_EXTS | _CURVE_EXTS

    def _is_input_file(path) -> bool:
        return Path(path).suffix.lower() in _ALL_EXTS


def _validate_input_file(path: Path) -> None:
    """Validate one input by modality.

    An orientation map is not an image: it has no image header to verify, no
    pixel count to bound, and is legitimately far larger than the image size
    cap.  Routing both through ``validate_image_file`` would have rejected every
    real EBSD scan — on extension first, and on the 20 MiB limit second.
    Curve files likewise: routed to the image check, every curve dataset was
    refused here ("Unsupported image extension: .csv"), so curve input could
    not run through the TUI, the engine or the dashboard (found 2026-11-18).
    """
    suffix = path.suffix.lower()
    if suffix in _EBSD_EXTS:
        validate_ebsd_file(path)
    elif suffix in _CURVE_EXTS:
        validate_curve_file(path)
    else:
        validate_image_file(path)


def discover_and_validate_images(img_dir: str, max_validate: int = 5) -> List[Path]:
    """Find input files in *img_dir* and validate a sample, to fail early.

    The sample is a courtesy, not the control: every file is validated again
    where it is read (``load_image``, ``load_tiff_volume`` and the EBSD and
    curve arms of ``import_and_segment``), so a bad file late in a dataset is
    refused there.

    Checks top-level files first; if none, recurses into subdirectories.
    Returns the list of input paths found, or an empty list.
    """
    root = Path(img_dir)
    # A saved custom-ensemble set holds a manifest instead of images, and its
    # sources live elsewhere; ask the manifest rather than globbing, or the set
    # looks like an empty directory.
    from evie.ensembles import is_ensemble_dir
    if is_ensemble_dir(root):
        from evie.ensembles import resolve as _resolve_ensembles
        img_files = [p for p, _ in _resolve_ensembles(root)]
        for sample in img_files[:max_validate]:
            _validate_input_file(sample)
        return img_files

    # The same test import_and_segment's discovery applies: a .npz counts only
    # if it says it is a curve ensemble, so saved results beside the data are
    # not taken for inputs (and the counts here and there agree).
    top_files = [p for p in root.iterdir()
                 if p.is_file() and _is_input_file(p)]
    if top_files:
        img_files = top_files
    else:
        img_files = [p for p in root.rglob("*")
                     if p.is_file() and _is_input_file(p)]

    for sample in img_files[:max_validate]:
        _validate_input_file(sample)

    return img_files


def setup_data_path() -> str:
    """Import and call ``utils.setup_paths()`` once."""
    from evie.utils import setup_paths
    return setup_paths()


# scale and min_arc come from SegParams so the engine, the TUI and the library
# cannot disagree about them; they had drifted to three different pairs.
from evie.img_seg.segmentation import SegParams as _SegParams

_DEFAULT_SEG_KW = {
    "seg_type": "morph",
    "scale": _SegParams.scale,
    "min_arc": _SegParams.min_arc,
    "tol_int": 1e-8,
    "check_criteria": True,
    "sub_reg": None,
    "keep_border": False,
    "frame_frac_warn": 0.15,
}


def default_seg_kw() -> dict:
    """Return a copy of the default segmentation params."""
    return dict(_DEFAULT_SEG_KW)


def compute_border_tags(img_info, params):
    """Per-boundary ``(touches_border, frame_frac)`` arrays for an ensemble.

    Aligned with the concatenated ``img_info`` boundary order, which equals
    the global ``bnd`` order across every segmentation path (direct, preview
    reuse, and merge — see ``merge_preview_with_remainder``).  Tags are
    computed against the *cropped* frame extent (the coordinate system the
    boundaries live in), derived from each source image and the optional
    ``sub_reg`` crop, so they are correct even when cropping is active.
    """
    import numpy as np
    from evie.img_seg.segmentation import _frame_metrics

    sub_reg = getattr(params, "sub_reg", None)
    touches, fracs = [], []
    for info in img_info:
        if sub_reg is not None:
            (r0, r1), (c0, c1) = sub_reg
            shape = (r1 - r0, c1 - c0)
        else:
            shape = info.img.shape[:2]
        for b in info.boundaries:
            t, f = _frame_metrics(b, shape)
            touches.append(t)
            fracs.append(f)
    return np.asarray(touches, dtype=bool), np.asarray(fracs, dtype=float)


def print_border_summary(console, touches, fracs, *, label=None):
    """Print a one-line border-clipped summary (used when keep_border is on).

    ``label`` optionally scopes the line to one ensemble (MMD per-ensemble use).
    """
    import numpy as np
    n = int(np.size(touches))
    k = int(np.count_nonzero(touches)) if n else 0
    scope = f" [{label}]" if label else ""
    if k == 0:
        console.print(f"  [muted]Border shapes{scope}: none of {n} touch the frame.[/]")
        return
    maxf = float(np.max(fracs)) if n else 0.0
    console.print(
        f"  [warning]Border shapes{scope}: {k} of {n}[/] touch the image frame "
        f"(max frame fraction {maxf:.0%}; synthetic edge geometry)."
    )


# Label constants shared across mmd_g2_image workflow and load/display code.
DECISION_TABLE_TITLES = {
    "gr":   ["Undulations (Grassmannian)"],
    "spd":  ["Generalized Scales (SPD)"],
    "both": ["Undulations (Grassmannian)", "Generalized Scales (SPD)"],
}

RESPONSE_LABELS = {
    "gr":   ["Grassmannian"],
    "spd":  ["SPD"],
    "both": ["Grassmannian", "SPD"],
}


#: The crop for data/battery_images (1024 x 943 SEM frames): rows 150-849 and
#: columns 0-999, 0-based and end-exclusive.  The one definition every Python
#: path uses; the MATLAB scripts write the same crop as [1 151; 1000 850]
#: (1-based, inclusive, [x1 y1; x2 y2]), and test_seg_defaults.py checks the
#: two agree.
BATTERY_SUB_REG = ((150, 850), (0, 1000))


def apply_battery_defaults(img_dir: str, seg_kw: dict) -> None:
    """Auto-set sub_reg for battery data directories (in-place)."""
    if "battery" in img_dir.lower() and seg_kw.get("sub_reg") is None:
        seg_kw["sub_reg"] = BATTERY_SUB_REG


def merge_preview_with_remainder(
    prev_bnd, prev_labels, prev_info, prev_indices,
    rem_bnd, rem_labels, rem_info, n_total,
):
    """Interleave preview and remainder results in original file order.

    Each ``import_and_segment`` call produces one ``ImageInfo`` per source
    file plus the corresponding boundaries and labels.  This helper
    re-interleaves preview results (at *prev_indices*) with the remainder
    (all other indices) so the merged output is identical to what a single
    full ``import_and_segment`` call would produce.

    Parameters
    ----------
    prev_bnd, prev_labels, prev_info
        Outputs from ``import_and_segment(..., indices=prev_indices)``.
    prev_indices : list of int
        File-discovery indices that produced the preview.
    rem_bnd, rem_labels, rem_info
        Outputs from ``import_and_segment(..., exclude_indices=prev_indices)``.
    n_total : int
        Total number of image files in the directory.

    Returns
    -------
    bnd, labels, img_info
        Merged results in original discovery order.
    """
    import numpy as np

    prev_set = set(prev_indices)
    # Build ordered list of (source_index, img_info) with boundary spans
    # Each ImageInfo maps to a contiguous span of boundaries.
    prev_bnd_offset = 0
    rem_bnd_offset = 0

    merged_bnd = []
    merged_labels = []
    merged_info = []

    prev_info_idx = 0  # next preview ImageInfo to consume
    rem_info_idx = 0   # next remainder ImageInfo to consume

    for file_idx in range(n_total):
        if file_idx in prev_set:
            if prev_info_idx < len(prev_info):
                info = prev_info[prev_info_idx]
                n_bnd = len(info.boundaries)
                merged_bnd.extend(prev_bnd[prev_bnd_offset:prev_bnd_offset + n_bnd])
                merged_labels.extend(prev_labels[prev_bnd_offset:prev_bnd_offset + n_bnd])
                merged_info.append(info)
                prev_bnd_offset += n_bnd
                prev_info_idx += 1
        else:
            if rem_info_idx < len(rem_info):
                info = rem_info[rem_info_idx]
                n_bnd = len(info.boundaries)
                merged_bnd.extend(rem_bnd[rem_bnd_offset:rem_bnd_offset + n_bnd])
                merged_labels.extend(rem_labels[rem_bnd_offset:rem_bnd_offset + n_bnd])
                merged_info.append(info)
                rem_bnd_offset += n_bnd
                rem_info_idx += 1

    labels_arr = np.array(merged_labels, dtype=str)
    return merged_bnd, labels_arr, merged_info


def print_segmentation_summary(
    console,
    img_info,
    requested_method: Union[str, Dict[str, str]],
) -> None:
    """Print a Rich table summarizing what segmentation actually ran.

    Aggregates the per-image ``ImageInfo`` records by ``(method_used,
    label)``, counts images and total boundaries per group, and tags
    rows where the actually-applied method differs from the user-
    requested one (i.e. a per-image fallback fired).

    Always-on: even single-method single-subdir runs print a one-row
    table.  Consistent UX is easier to reason about than conditional
    output, and the table is small.

    Parameters
    ----------
    console : rich.console.Console
        Rich console instance for output.
    img_info : list of ImageInfo
        Per-image metadata returned by ``import_and_segment``.  Must
        carry the ``method_used`` field (added in v2.1.0).
    requested_method : str or dict
        The user-requested method.  Pass a string for the single-method
        case; pass a ``{label: method}`` dict for per-subdirectory
        methods (item 2).  Used only to detect fallbacks.
    """
    from rich.table import Table

    if not img_info:
        console.print("\n  [muted]Segmentation summary: no images segmented.[/]\n")
        return

    # Aggregate by (method_used, label) — preserve insertion order so the
    # table reads in directory-discovery order.
    groups: "OrderedDict[tuple[str, str], dict]" = OrderedDict()
    for info in img_info:
        key = (info.method_used or "(unknown)", info.label)
        if key not in groups:
            groups[key] = {"images": 0, "shapes": 0}
        groups[key]["images"] += 1
        groups[key]["shapes"] += len(info.boundaries)

    def _requested_for(label: str) -> str:
        if isinstance(requested_method, dict):
            return requested_method.get(label, "")
        return requested_method or ""

    table = Table(title="Segmentation summary", title_style="accent.bold",
                  header_style="heading", show_lines=False)
    table.add_column("Method", style="accent")
    table.add_column("Subdirectory")
    table.add_column("# Images", justify="right")
    table.add_column("# Shapes", justify="right")

    total_images = 0
    total_shapes = 0
    for (method, label), counts in groups.items():
        requested = _requested_for(label)
        is_fallback = bool(requested) and method != requested
        label_display = f"{label} (fallback)" if is_fallback else label
        table.add_row(
            method,
            label_display,
            str(counts["images"]),
            str(counts["shapes"]),
        )
        total_images += counts["images"]
        total_shapes += counts["shapes"]

    table.add_section()
    table.add_row("Total", "", str(total_images), str(total_shapes),
                  style="heading")

    console.print()
    console.print(table)
    console.print()


# ---------------------------------------------------------------------------
# Long-running step progress bar
# ---------------------------------------------------------------------------

def make_progress_bar(console, *, transient: bool = False):
    """Return a Rich Progress with bar + M/N + ETA columns.

    Used by segmentation, SRQD, and MMD calls so the user sees a determinate
    bar with counts and time remaining instead of an opaque spinner.  The
    spinner column is kept on the left so the bar still animates if a task
    has ``total=None``.
    """
    from rich.progress import (
        Progress, SpinnerColumn, TextColumn, BarColumn,
        MofNCompleteColumn, TimeElapsedColumn, TimeRemainingColumn,
    )
    return Progress(
        SpinnerColumn(),
        TextColumn("{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TextColumn("-"),
        TimeElapsedColumn(),
        TextColumn("ETA"),
        TimeRemainingColumn(),
        console=console,
        transient=transient,
    )


@contextmanager
def collect_frame_warnings(console):
    """Intercept ``FrameFractionWarning`` during segmentation and render once.

    ``keep_border`` segmentation emits a ``FrameFractionWarning`` per image whose
    kept shapes hug the frame.  Left to Python's default handler these dump as
    raw ``...segmentation.py:NNN: UserWarning: ...`` lines, one per image — noisy
    and ugly in the TUI.  This context manager captures *only* that warning type
    (every other warning passes straight through to the previous handler in real
    time) and, on exit, prints a single aggregated Rich notice.

    Usage::

        with collect_frame_warnings(console):
            bnd, labels, info = import_and_segment(...)
    """
    import warnings
    from evie.img_seg import FrameFractionWarning

    collected = []
    prev_showwarning = warnings.showwarning
    prev_filters = warnings.filters[:]

    def _show(message, category, filename, lineno, file=None, line=None):
        is_frame = isinstance(message, FrameFractionWarning) or (
            isinstance(category, type) and issubclass(category, FrameFractionWarning)
        )
        if is_frame:
            collected.append(message)
        else:
            prev_showwarning(message, category, filename, lineno, file, line)

    warnings.showwarning = _show
    # Ensure every emission reaches our handler (don't let the registry dedupe
    # away per-image events — we want an accurate aggregate count).
    warnings.simplefilter("always", FrameFractionWarning)
    try:
        yield
    finally:
        warnings.showwarning = prev_showwarning
        warnings.filters[:] = prev_filters
        if collected:
            n_events = len(collected)
            total = sum(getattr(m, "n_shapes", 1) for m in collected)
            thresh = next(
                (getattr(m, "threshold", None) for m in collected
                 if getattr(m, "threshold", None) is not None),
                None,
            )
            thr_txt = f"{thresh:.0%}" if thresh is not None else "the warn threshold"
            img_txt = "image" if n_events == 1 else "images"
            shp_txt = "shape" if total == 1 else "shapes"
            console.print(
                f"  [warning]Warning, keep_border:[/] {total} kept {shp_txt} across "
                f"{n_events} {img_txt} have more than {thr_txt} of their boundary "
                f"on the image frame "
                f"[muted](synthetic edge, not true silhouette geometry)[/]"
            )


# ---------------------------------------------------------------------------
# Shared segmented-image-overlay helper (live ↔ load parity)
#
# Both the live workflows (g2_image, mmd_g2_image) and the load path
# (evie.load._reseg_and_plot_segimg) need the same UX for "which images
# do you want overlays for?" — an enumerated table plus index-selection
# prompt.  This helper centralizes that UX so the two paths can't drift.
# See feedback_evie_live_load_parity.md for the rule.
# ---------------------------------------------------------------------------

def prompt_segimg_indices(console, file_label_pairs, methods, shape_counts):
    """Show 'Available images' table + comma-separated index prompt.

    Parameters
    ----------
    console : rich.console.Console
    file_label_pairs : list of (str-or-Path, str)
        ``(file-name-or-path, label)`` per image in discovery order.
    methods : list of str
        Segmentation method actually applied to each image.  May be the
        empty string when not tracked.
    shape_counts : list of int or None
        Per-image boundary count (live: from ``info.boundaries``; load:
        from saved ``img_shape_counts`` if available).  ``None`` renders
        as ``—``.

    Returns
    -------
    None
        User picked "all" / hit Enter — caller should plot every entry.
    list of int
        0-based indices the user selected.
    list (empty)
        User gave an invalid selection — caller should abort silently
        (a warning has already been printed).
    """
    from rich.prompt import Prompt
    from evie.load import _print_index_table, _parse_index_input

    _print_index_table(console, file_label_pairs, methods, shape_counts)
    idx_raw = Prompt.ask(
        "  Which images? [all] or comma-separated indices (e.g. 1,3,5)",
        default="all", console=console,
    )
    indices = _parse_index_input(idx_raw, len(file_label_pairs))
    if indices is not None and not indices:
        console.print(
            "  [warning]No valid indices in range; nothing to do.[/]"
        )
        return []
    return indices


# ---------------------------------------------------------------------------
# Plot menu (post-results visualization picker)
# ---------------------------------------------------------------------------

def _option_is_interactive(opt) -> bool:
    """True when a plot-option tuple opts out of the outer Progress wrap.

    Plot options are ``(title, render_fn)`` or ``(title, render_fn,
    interactive)``.  When *interactive* is True the closure manages its
    own UI (typically because it calls ``Prompt.ask`` or runs its own
    spinner) and ``render_plots_with_spinner`` runs it without the
    outer Rich Progress live display — otherwise the spinner would
    overdraw the prompt line and the closure would appear to hang
    while waiting on stdin.
    """
    return False if len(opt) < 3 else bool(opt[2])


def offer_plot_menu(console, plot_options, default: str = "all"):
    """Show a numbered visualization menu and return selected indices.

    Parameters
    ----------
    console : rich.console.Console
    plot_options : list of tuples
        Either ``(title, render_fn)`` or ``(title, render_fn,
        interactive)``.  See :func:`_option_is_interactive` for the
        meaning of the *interactive* flag.  Empty list returns ``None``
        immediately.
    default : str
        Default response when the user hits Enter (``'all'`` or ``'q'``).

    Returns
    -------
    list of int or None
        Sorted, deduplicated 0-based indices into *plot_options*; ``None`` if
        the user opted to skip all plots.

    Notes
    -----
    Accepts comma-separated 1-based indices (``1,3,5``), the literal
    ``all``/``q``, or empty input (treated per *default*).  Out-of-range
    tokens are silently dropped; a fully-invalid selection prints a warning
    and returns ``None``.
    """
    from rich.prompt import Prompt
    from evie.load import _parse_index_input

    if not plot_options:
        return None

    console.print("\n [heading]Visualizations[/]")
    console.print(
        "  [muted]Select plots to generate.  Enter / 'all' = all, "
        "'q' = skip.[/]"
    )
    for i, opt in enumerate(plot_options, 1):
        console.print(f"    [{i}] {opt[0]}")

    raw = Prompt.ask(
        "  Enter indices (e.g. 1,3,5)",
        default=default, console=console,
    )
    s = raw.strip().lower()
    if s == "q":
        return None
    if s in ("", "all"):
        return list(range(len(plot_options)))

    indices = _parse_index_input(raw, len(plot_options))
    if indices is None:
        return list(range(len(plot_options)))
    if not indices:
        console.print("  [warning]No valid indices in range; skipping plots.[/]")
        return None
    return indices


def render_plots_with_spinner(console, plot_options, indices) -> bool:
    """Render selected plots one-by-one with a Rich spinner per plot.

    A single ``plt.show()`` is issued at the end so all selected figures
    appear together.  Returns ``True`` if at least one plot rendered.
    """
    if not indices:
        return False
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        console.print("  [warning]matplotlib not available; skipping plots.[/]")
        return False

    from rich.progress import Progress, SpinnerColumn, TextColumn

    rendered = 0
    for idx in indices:
        opt = plot_options[idx]
        title, render_fn = opt[0], opt[1]
        if _option_is_interactive(opt):
            # Closure owns its own UI — prompts first, then prints its own
            # spinner with a *summary of the requested computation* (the
            # EVIE convention: spinner text describes what is being
            # computed, not just a generic "Generating ..." banner).  We
            # do not print anything here — the closure's prompts/spinner
            # are the user-facing feedback.
            try:
                render_fn()
                rendered += 1
            except Exception as exc:
                console.print(f"  [warning]'{title}' failed: {exc}[/]")
        else:
            # ``refresh_per_second=30`` so the glyph animates visibly even
            # on closures that complete in under 100 ms (Rich's 10 fps
            # default leaves the spinner painting only one or two frames
            # for fast plots, making it appear frozen).
            with Progress(
                SpinnerColumn(), TextColumn("{task.description}"),
                console=console, refresh_per_second=30,
            ) as prog:
                prog.add_task(f"Generating: {title}...", total=None)
                try:
                    render_fn()
                    rendered += 1
                except Exception as exc:
                    console.print(f"  [warning]'{title}' failed: {exc}[/]")

    if rendered:
        console.print("\n [muted]Close plot windows to continue...[/]")
        plt.show()
        # Drain Tk finalizers right after teardown so any leftover
        # tkinter Image/Variable refs run their __del__ at a quiet point
        # rather than during the next interactive prompt.  Combined with
        # the silencer in evie/__init__.py this makes the loaded path
        # quiet across the segimg → other-plots transition.
        import gc
        gc.collect()
    return rendered > 0
