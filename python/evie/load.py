"""Load and display previously saved EVIE results from .npz files."""

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from rich.console import Console
from rich.prompt import Prompt
from rich.table import Table


# ---------------------------------------------------------------------------
# Discovery & inference
# ---------------------------------------------------------------------------

def _results_dir() -> Path:
    """Default results directory — delegates to :func:`evie.save.results_dir`.

    The location is resolved in exactly one place.  Reading, writing and
    session history must agree on where results live, and the only way to
    guarantee that is a single implementation rather than a shared convention.
    """
    from .save import results_dir
    return results_dir()


def discover_results(search_dir: Optional[str] = None) -> List[Dict[str, Any]]:
    """Find EVIE result files and return metadata for each.

    Parameters
    ----------
    search_dir : str, optional
        Directory to scan.  Defaults to ``<repo_root>/results/``.

    Returns
    -------
    list of dict
        Each dict has keys: ``path``, ``filename``, ``workflow``, ``dataset``,
        ``timestamp``, ``size_mb``.  Sorted newest-first.
    """
    root = Path(search_dir) if search_dir else _results_dir()
    if not root.is_dir():
        return []

    results = []
    for p in root.glob("*.npz"):
        if not p.is_file():
            continue

        info: Dict[str, Any] = {
            "path": str(p),
            "filename": p.name,
            "size_mb": p.stat().st_size / (1024 * 1024),
        }

        # Parse filename: evie_<workflow>_<dataset>_<YYYYMMDD_HHMMSS>.npz
        # or legacy:      evie_<workflow>_<YYYYMMDD_HHMMSS>.npz
        # or external:    <arbitrary_name>.npz (workflow inferred from contents)
        stem = p.stem  # without .npz
        ts_match = re.search(r"(\d{8}_\d{6})$", stem)
        if ts_match:
            info["timestamp"] = ts_match.group(1)
            prefix = stem[: ts_match.start()].rstrip("_")
        else:
            info["timestamp"] = ""
            prefix = stem

        # Infer workflow and dataset from prefix
        if prefix.startswith("evie_mmd_g2_image_"):
            info["workflow"] = "mmd_g2_image"
            info["dataset"] = prefix[len("evie_mmd_g2_image_"):]
        elif prefix.startswith("evie_g2_image_"):
            info["workflow"] = "g2_image"
            info["dataset"] = prefix[len("evie_g2_image_"):]
        elif prefix.startswith("evie_mmd_g2_image"):
            info["workflow"] = "mmd_g2_image"
            info["dataset"] = ""
        elif prefix.startswith("evie_g2_image"):
            info["workflow"] = "g2_image"
            info["dataset"] = ""
        else:
            # Non-EVIE .npz — infer the workflow from its keys.  Listing a
            # folder must never execute anything, so this reads key names and
            # the plain-text "workflow" entry only, and never unpickles.
            try:
                with np.load(str(p), allow_pickle=False) as npz:
                    keys = {k: None for k in npz.files}
                    if "workflow" in keys:
                        try:
                            keys["workflow"] = npz["workflow"]
                        except ValueError:          # stored as Python objects
                            del keys["workflow"]
                info["workflow"] = infer_workflow(keys)
            except Exception:
                info["workflow"] = "unknown"
            info["dataset"] = prefix

        results.append(info)

    # Sort newest first
    results.sort(key=lambda r: r["timestamp"], reverse=True)
    return results


def infer_workflow(data: dict) -> str:
    """Determine workflow type from loaded .npz keys.

    Checks for an explicit ``workflow`` field first, then falls back to
    key-pattern inference (``MMD_all`` → scale sweep, ``sst1_*`` → MMD).
    """
    if "workflow" in data:
        wf = str(data["workflow"])
        if wf in ("g2_image", "mmd_g2_image", "mmd_scale_sweep"):
            return wf

    # Key-pattern inference
    if "MMD_all" in data and "rslt_all" in data and "scale_vals" in data:
        return "mmd_scale_sweep"
    sst1_keys = [k for k in data.keys() if k.startswith("sst1_")]
    if sst1_keys:
        return "mmd_g2_image"
    return "g2_image"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_results(path: str) -> dict:
    """Load an ``.npz`` file and return its contents as a plain dict.

    Never unpickles: a pickled array runs whatever code the file carries, and
    results files are exactly what people pass around.  evie writes only plain
    arrays (``save.save_results``), so its own files always load.

    Raises ``FileNotFoundError`` if *path* does not exist, and ``ValueError``
    naming the problem if the file stores Python objects.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Results file not found: {path}")

    with np.load(str(p), allow_pickle=False) as npz:
        out = {}
        for key in npz.files:
            try:
                out[key] = npz[key]
            except ValueError:
                raise ValueError(
                    f"{p.name}: entry {key!r} is stored as Python objects. evie "
                    f"does not read those, because unpickling runs any code a "
                    f"file contains. Files saved by evie before this check "
                    f"used that form; re-run the analysis to regenerate them."
                ) from None
    return out


def _get_scalar(data: dict, key: str, default=None):
    """Extract a scalar (or string) from a loaded .npz entry."""
    if key not in data:
        return default
    val = data[key]
    if isinstance(val, np.ndarray):
        if val.ndim == 0:
            item = val.item()
            # numpy bytes → str
            if isinstance(item, bytes):
                return item.decode("utf-8")
            return item
        if val.size == 1:
            item = val.flat[0]
            if isinstance(item, bytes):
                return item.decode("utf-8")
            return item
    return val


def _get_array(data: dict, key: str) -> Optional[np.ndarray]:
    """Return an array from loaded data, or None if missing."""
    val = data.get(key)
    if val is None:
        return None
    return np.asarray(val)


# Method-specific parameter keys, grouped by seg_type, in the order users
# expect to see them in the loaded display / index-selection table.
_METHOD_SPECIFIC_KEYS = {
    "morph":       ("morph_radius", "erosion_radius"),
    "adapt":       ("adapt_block",),
    "edge":        ("canny_sigma",),
    "chan_vese":   ("cv_mu", "cv_iterations"),
    "felzenszwalb": ("fz_scale", "fz_min_size"),
    "slic":        ("slic_n_segments", "slic_compactness", "slic_rag_thresh"),
    "multi_otsu":  ("multi_otsu_classes",),
    "musketeer":   ("musketeer_methods", "musketeer_mode"),
    "mask":        (),
    "watershed":   (),
}


def _reconstruct_seg_kw_per_label(data: dict) -> Optional[Dict]:
    """Reconstruct per-subdirectory segmentation params from saved data.

    Returns the ``{label: seg_kw}`` dict if the file was saved from a
    per-subdirectory-methods run (mmd workflow opt-in), otherwise None.
    """
    if "seg_kw_per_label_json" not in data:
        return None
    raw = _get_scalar(data, "seg_kw_per_label_json", "")
    if not raw:
        return None
    try:
        per_label = json.loads(raw)
        if not isinstance(per_label, dict) or not per_label:
            return None
    except (json.JSONDecodeError, TypeError):
        return None

    # Restore tuples / int keys that may have lossily round-tripped through JSON
    for sk in per_label.values():
        if "musketeer_overrides" in sk:
            sk["musketeer_overrides"] = {
                int(k): v for k, v in sk["musketeer_overrides"].items()
            }
        if "musketeer_methods" in sk:
            sk["musketeer_methods"] = tuple(sk["musketeer_methods"])
    return per_label


def _reconstruct_seg_kw(data: dict) -> dict:
    """Reconstruct segmentation params from saved data.

    Prefers ``seg_kw_json`` (full dict); falls back to scalar fields.
    """
    if "seg_kw_json" in data:
        raw = _get_scalar(data, "seg_kw_json", "{}")
        try:
            seg_kw = json.loads(raw)
            # Convert musketeer_overrides string keys back to int
            if "musketeer_overrides" in seg_kw:
                seg_kw["musketeer_overrides"] = {
                    int(k): v for k, v in seg_kw["musketeer_overrides"].items()
                }
            # Convert musketeer_methods list back to tuple
            if "musketeer_methods" in seg_kw:
                seg_kw["musketeer_methods"] = tuple(seg_kw["musketeer_methods"])
            return seg_kw
        except (json.JSONDecodeError, TypeError):
            pass

    # Legacy fallback — scalar fields only.  5.0 / 20.0 are the defaults these
    # legacy files were WRITTEN under, not today's (SegParams moved to 2.0 /
    # 5.0).  Keep them: following SegParams would misreport old runs.
    seg_kw = {
        "seg_type": _get_scalar(data, "seg_type", "morph"),
        "scale": float(_get_scalar(data, "scale", 5.0)),
        "min_arc": float(_get_scalar(data, "min_arc", 20.0)),
    }
    if "sub_reg" in data:
        sr = data["sub_reg"]
        if isinstance(sr, np.ndarray):
            seg_kw["sub_reg"] = tuple(tuple(int(x) for x in row) for row in sr)
    return seg_kw


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

def prompt_load(console: Console, search_dir: Optional[str] = None) -> Optional[str]:
    """Show discovered result files and let user pick one.

    Returns the selected file path, or None if cancelled.
    """
    results = discover_results(search_dir)

    if not results:
        console.print("  [muted]No saved results found in results/[/]\n")

    if results:
        tbl = Table(
            title="Saved Results",
            show_header=True,
            header_style="table.header",
            expand=False,
        )
        tbl.add_column("#", style="table.label", width=3)
        tbl.add_column("Workflow")
        tbl.add_column("Dataset")
        tbl.add_column("Date")
        tbl.add_column("Size", justify="right")

        for i, r in enumerate(results, 1):
            wf = "G2Image" if r["workflow"] == "g2_image" else "mmdG2Image"
            ts = r["timestamp"]
            if len(ts) >= 8:
                date_str = f"{ts[:4]}-{ts[4:6]}-{ts[6:8]}"
                if len(ts) >= 15:
                    date_str += f" {ts[9:11]}:{ts[11:13]}:{ts[13:15]}"
            else:
                date_str = ts or "unknown"
            tbl.add_row(
                str(i),
                wf,
                r.get("dataset", ""),
                date_str,
                f"{r['size_mb']:.1f} MB",
            )

        console.print(tbl)
        console.print()

    # Build options
    options = []
    for i, r in enumerate(results, 1):
        wf = "G2Image" if r["workflow"] == "g2_image" else "mmdG2Image"
        options.append(f"[{i}] {wf} — {r.get('dataset', '?')}")
    options.append("[o] Other (enter path)")
    options.append("[q] Cancel")

    from evie.prompts import prompt_menu
    choice = prompt_menu(console, options, title="Select results to load")

    if choice == "q":
        return None
    if choice == "o":
        path = Prompt.ask("  Path to .npz file", console=console)
        if path and Path(path).is_file():
            return path
        console.print("  [error]File not found.[/]")
        return None
    try:
        idx = int(choice) - 1
        if 0 <= idx < len(results):
            return results[idx]["path"]
    except (ValueError, IndexError):
        pass

    console.print("  [error]Invalid selection.[/]")
    return None


# ---------------------------------------------------------------------------
# Re-segmentation
# ---------------------------------------------------------------------------

def _resolve_method_per_index(
    file_label_pairs: List, seg_kw: Dict,
    seg_kw_per_label: Optional[Dict],
) -> List[str]:
    """Return the segmentation method to apply at each global index.

    For per-subdir runs, looks up the method in *seg_kw_per_label* by the
    file's label.  Otherwise returns the single seg_kw method for every
    index.
    """
    methods = []
    for _path, label in file_label_pairs:
        if seg_kw_per_label and label in seg_kw_per_label:
            methods.append(seg_kw_per_label[label].get("seg_type", "?"))
        else:
            methods.append(seg_kw.get("seg_type", "?"))
    return methods


def _print_index_table(
    console: Console, file_label_pairs: List, methods: List[str],
    img_shape_counts: Optional["np.ndarray"],
) -> None:
    """Render a Rich table of available images for index selection."""
    tbl = Table(
        title="Available images",
        show_header=True,
        header_style="table.header",
    )
    tbl.add_column("#", justify="right", style="table.label")
    tbl.add_column("File")
    tbl.add_column("Subdir")
    tbl.add_column("Method")
    tbl.add_column("Prev shapes", justify="right")
    for i, ((fpath, label), method) in enumerate(zip(file_label_pairs, methods), 1):
        # Abbreviate long filenames (keep stem)
        name = Path(fpath).stem
        if len(name) > 40:
            name = name[:18] + "…" + name[-18:]
        prev = ("—" if img_shape_counts is None or i - 1 >= len(img_shape_counts)
                else str(int(img_shape_counts[i - 1])))
        tbl.add_row(str(i), name, label, method, prev)
    console.print(tbl)


def _parse_index_input(idx_raw: str, n_total: int) -> Optional[List[int]]:
    """Parse a comma-separated index input into 0-based indices.

    Returns None for "all" / empty.  Returns an empty list on parse error
    or fully-out-of-range input.
    """
    s = idx_raw.strip().lower()
    if s in ("", "all"):
        return None
    try:
        out = []
        for tok in idx_raw.split(","):
            tok = tok.strip()
            if not tok:
                continue
            v = int(tok) - 1
            if 0 <= v < n_total:
                out.append(v)
        return out
    except ValueError:
        return []


def _why_not_opened_by_default(img_dir) -> Optional[str]:
    """Why the directory a results file names needs the user's agreement
    before it is opened, or None when it needs none.

    It needs none inside the data root, unless it is a saved ensemble set
    whose manifest names sources outside it.  Decided without opening
    anything outside the data root.
    """
    from evie.validation import inside_data_root, validate_ensemble_sources

    img_dir = str(img_dir)
    if not inside_data_root(img_dir):
        return "it is outside the data root"
    try:
        validate_ensemble_sources(img_dir)
    except ValueError as exc:
        return str(exc)
    return None


def _may_open_saved_dir(console: Console, img_dir) -> bool:
    """May the image directory a results file names be opened?

    The path comes from the file, and a results file is as often a colleague's
    as your own.  Inside the data root it is opened without asking, as any
    dataset there would be.  Anywhere else, the path is shown and the user
    decides -- before anything touches it, because on Windows merely asking
    whether a network path exists connects to the server it names.  A saved
    ensemble set inside the data root whose manifest names sources outside it
    is treated the same way.
    """
    from rich.prompt import Confirm

    img_dir = str(img_dir)
    why = _why_not_opened_by_default(img_dir)
    if why is None:
        return True
    console.print(
        "  [warning]This results file names an image directory that would "
        f"not be opened by default:[/]\n    {img_dir}\n  [muted]({why})[/]")
    return Confirm.ask("  Open it anyway?", default=False, console=console)


def offer_reseg(console: Console, data: dict) -> None:
    """Offer to re-segment and display image overlays using saved params.

    Uses the segmentation parameters stored in the .npz file — does NOT
    prompt for new parameters.  Honours per-subdirectory methods when the
    save was produced from a per-subdir run.

    Standalone helper retained for tests and backward compatibility.  The
    interactive ``run_load`` flow no longer calls it; segmented-image
    overlays are offered as a plot-menu option in the loaded display
    (parity with the live workflow).
    """
    from rich.prompt import Confirm

    img_dir = _get_scalar(data, "img_dir")
    if img_dir is None:
        console.print("  [muted]No image directory recorded in this file.[/]")
        return

    if not _may_open_saved_dir(console, img_dir):
        return
    if not Path(img_dir).is_dir():
        console.print(
            f"  [warning]Image directory no longer exists: {img_dir}[/]"
        )
        return

    if not Confirm.ask(
        "  View segmented image overlays? (requires re-segmenting)",
        default=False,
        console=console,
    ):
        return

    _reseg_and_plot_segimg(console, data, dir_confirmed=True)
    # Standalone helper owns its plt.show — the loaded plot menu drives
    # show via render_plots_with_spinner instead and does not call this.
    try:
        import gc
        import matplotlib.pyplot as plt
        console.print("\n [muted]Close plot windows to continue...[/]")
        plt.show()
        gc.collect()
    except ImportError:
        pass


def _reseg_and_plot_segimg(console: Console, data: dict,
                           dir_confirmed: bool = False) -> None:
    """Re-segment the saved image directory and render boundary overlays.

    Body of ``offer_reseg`` extracted so the loaded plot menus can offer
    "Segmented image overlays" as a closure that runs only when picked
    (no separate Confirm).  Returns silently when the directory is
    missing or invalid; the menu render loop catches and reports
    exceptions, so this function does not need to swallow them.

    The directory is the one the FILE names, so it goes through
    :func:`_may_open_saved_dir` first, unless the caller already asked
    (``dir_confirmed``).
    """
    img_dir = _get_scalar(data, "img_dir")
    if img_dir is None:
        console.print("  [muted]No image directory recorded in this file.[/]")
        return
    outside = _why_not_opened_by_default(img_dir) is not None
    if not dir_confirmed and not _may_open_saved_dir(console, img_dir):
        return
    if not Path(img_dir).is_dir():
        console.print(
            f"  [warning]Image directory no longer exists: {img_dir}[/]"
        )
        return

    # The user agreed to this path above (or it needed no agreement).  Only
    # on that agreement may a saved set's sources outside the data root be
    # followed; otherwise they stay refused, as everywhere else.
    from evie.validation import allowing_external_sources
    with allowing_external_sources(outside):
        _reseg_and_plot(console, data, img_dir)


def _reseg_and_plot(console: Console, data: dict, img_dir) -> None:
    """The work of :func:`_reseg_and_plot_segimg`, once the directory may be
    opened."""
    # Reconstruct SegParams (single-method) and per-label dict (if present)
    seg_kw = _reconstruct_seg_kw(data)
    seg_kw_per_label = _reconstruct_seg_kw_per_label(data)
    seg_type = seg_kw.get("seg_type", "morph")

    if seg_type == "musketeer" and not seg_kw.get("musketeer_methods"):
        console.print(
            "  [warning]Musketeer parameters not fully saved in this file. "
            "Cannot re-segment.[/]"
        )
        return

    # Discover the same files the original run used
    from evie.img_seg.image_io import _discover_file_label_pairs
    try:
        file_label_pairs = _discover_file_label_pairs(img_dir)
    except FileNotFoundError:
        console.print(f"  [warning]Image directory not found: {img_dir}[/]")
        return
    if not file_label_pairs:
        console.print("  [warning]No images found in saved directory.[/]")
        return

    methods = _resolve_method_per_index(file_label_pairs, seg_kw, seg_kw_per_label)
    img_shape_counts = _get_array(data, "img_shape_counts")

    # Shared table+prompt UX (live ↔ load parity — see
    # feedback_evie_live_load_parity.md).
    from evie.workflows import prompt_segimg_indices
    indices = prompt_segimg_indices(
        console, file_label_pairs, methods, img_shape_counts,
    )
    if indices == []:
        return

    # Re-segment, with an inner Progress spinner so the user sees feedback
    # during the (cheap) segmentation work.  This function is called from
    # the loaded plot-menu render loop with the outer Progress wrap
    # disabled (the menu option is marked ``interactive=True``); without
    # that, the outer spinner would overdraw the Prompt.ask above and the
    # function would appear to hang while silently waiting on stdin.
    # Plot output is queued via plot_segimg without a plt.show() — the
    # caller (menu loop or offer_reseg) drives the show.
    try:
        from evie.img_seg import SegParams, import_and_segment
        from evie.plots import plot_segimg
        from rich.progress import Progress, SpinnerColumn, TextColumn

        # Spinner summary names what is being segmented (count + methods)
        # rather than a generic "Re-segmenting..." banner — EVIE convention
        # is to display a *summary of the requested computation*
        # alongside the spinning glyph.
        n_to_seg = (len(file_label_pairs) if indices is None
                    else len(indices))
        if seg_kw_per_label:
            method_summary = ", ".join(
                f"{lbl}:{sk.get('seg_type', '?')}"
                for lbl, sk in seg_kw_per_label.items()
            )
        else:
            method_summary = seg_kw.get("seg_type", "?")
        seg_msg = (
            f"Segmenting {n_to_seg} image(s) with {method_summary}..."
        )

        # Single Progress wrapping segmentation AND plot construction.
        # plot_segimg creates up to 6 Tk figures with image rasters +
        # boundary overlays; on Windows this takes 1–3 seconds.  Closing
        # the spinner before that phase would leave a stationary final
        # frame painted while the plot work runs, making the call appear
        # to hang.
        with Progress(
            SpinnerColumn(), TextColumn("{task.description}"), console=console,
            refresh_per_second=30,
        ) as prog:
            prog.add_task(seg_msg, total=None)
            if seg_kw_per_label:
                # Per-subdir mode: group indices by label, segment each
                # subdir as a flat directory with its own params and only
                # the requested local indices.
                merged_info = []
                target_global = (
                    list(range(len(file_label_pairs)))
                    if indices is None else indices
                )
                from collections import OrderedDict
                per_label_globals: "OrderedDict[str, list]" = OrderedDict()
                for g in target_global:
                    lbl = file_label_pairs[g][1]
                    per_label_globals.setdefault(lbl, []).append(g)

                for lbl, global_idxs in per_label_globals.items():
                    sk = seg_kw_per_label.get(lbl)
                    if sk is None:
                        continue
                    # Map global → local-within-subdir.
                    label_globals_all = [
                        i for i, (_, l) in enumerate(file_label_pairs) if l == lbl
                    ]
                    local_indices = [label_globals_all.index(g) for g in global_idxs]
                    sub_path = str(Path(img_dir) / lbl)
                    sub_params = SegParams(**sk)
                    _, _, sub_info = import_and_segment(
                        sub_path, sub_params, indices=local_indices,
                    )
                    for info in sub_info:
                        info.label = lbl
                    merged_info.extend(sub_info)
                img_info = merged_info
            else:
                img_params = SegParams(**seg_kw)
                _, _, img_info = import_and_segment(
                    img_dir, img_params, indices=indices,
                )

            if not img_info:
                console.print("  [error]No images segmented.[/]")
                return

            # Update spinner text for the plot phase so the user sees the
            # transition from "Segmenting..." to "Rendering...".
            prog.update(
                prog.task_ids[0],
                description=(
                    f"Rendering {len(img_info)} segmented overlay "
                    f"figure(s)..."
                ),
            )
            prog.refresh()

            # No arbitrary cap — user index selection drives the count.
            # ``plot_segimg`` issues its own warning when ``max_plot='all'``
            # and the count exceeds 20, so a footgun-level selection is
            # surfaced; no need to enforce a hard limit here.
            plot_segimg(
                img_info,
                max_plot="all",
                cmap="gray",
                sub_reg=seg_kw.get("sub_reg"),
            )
    except ImportError as e:
        console.print(f"  [warning]Cannot re-segment: {e}[/]")


# ---------------------------------------------------------------------------
# Top-level load workflow
# ---------------------------------------------------------------------------

def run_load(console: Console, load_path: Optional[str] = None) -> None:
    """Run the full load workflow: pick file → display → optional re-seg."""
    if load_path is None:
        load_path = prompt_load(console)
    if load_path is None:
        return

    console.print(f"  [muted]Loading {Path(load_path).name}...[/]")
    try:
        data = load_results(load_path)
    except FileNotFoundError:
        console.print(f"  [error]File not found: {load_path}[/]")
        return
    except Exception as e:
        console.print(f"  [error]Failed to load: {e}[/]")
        return

    workflow = infer_workflow(data)
    console.print(f"  [muted]Detected workflow: {workflow}[/]\n")

    # Lazy import: load_display imports private helpers from this module, so
    # we can't import it at module top.  PEP 562 ``__getattr__`` covers
    # external ``evie.load.display_*`` access but NOT bare-name lookups
    # inside this function.
    from evie.load_display import display_g2, display_mmd, display_mmd_sweep

    if workflow == "mmd_scale_sweep":
        display_mmd_sweep(console, data)
    elif workflow == "mmd_g2_image":
        display_mmd(console, data)
    else:
        display_g2(console, data)

    # Re-segmentation is offered as a plot-menu option in the loaded
    # display (parity with the live workflow), so no separate post-display
    # prompt is needed for g2_image / mmd_g2_image.  Scale sweeps do not
    # have a re-segmentation menu, so they get nothing here either.


# ---------------------------------------------------------------------------
# Backward-compatible re-exports (display functions moved to load_display.py)
#
# load_display imports several private helpers from this module
# (``_get_scalar``, ``_reconstruct_seg_kw``, ``_METHOD_SPECIFIC_KEYS``, ...)
# so an eager ``from evie.load_display import ...`` here creates a circular
# import the moment any caller imports load_display first.  PEP 562
# ``__getattr__`` defers the re-exports to first attribute access, which
# keeps both import directions working.
# ---------------------------------------------------------------------------
_REEXPORTS = {
    "display_g2", "display_mmd", "display_mmd_sweep",
    "prompt_scale_landscape", "_parse_index_selection",
}


def __getattr__(name):
    if name in _REEXPORTS:
        import evie.load_display as _ld
        return getattr(_ld, name)
    raise AttributeError(f"module 'evie.load' has no attribute {name!r}")
