"""Reusable prompt helpers for EVIE workflows."""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from rich.console import Console
from rich.prompt import Prompt, IntPrompt, FloatPrompt, Confirm
from rich.table import Table


# ---------------------------------------------------------------------------
# Shared formatting helpers
# ---------------------------------------------------------------------------


def _format_param_line(num: int, label: str, value: object) -> str:
    """Format a numbered parameter line with dot-padding."""
    if label == "Crop sub-region" or label == "sub_reg":
        val_str = "none" if value is None else (
            f"rows [{value[0][0]} {value[0][1]}]  cols [{value[1][0]} {value[1][1]}]"
            if isinstance(value, (tuple, list)) and len(value) == 2
            else str(value)
        )
    else:
        val_str = str(value)
    dots = "." * max(1, 28 - len(label))
    return f"    \\[{num}]  {label} {dots} {val_str}"


def _seg_default(key: str) -> object:
    """Built-in segmentation default for *key*, read from ``SegParams``.

    Imported lazily: this module loads before the pipeline, and a literal
    fallback here is how the TUI had drifted from the library.
    """
    from evie.workflows import default_seg_kw
    return default_seg_kw()[key]


def _edit_param_items(
    console: Console,
    items: List[Tuple[str, str, object]],
    current: dict,
    img_dir: Optional[str] = None,
) -> None:
    """Show numbered items, prompt for selections, update *current* in place."""
    for i, (label, key, value) in enumerate(items, 1):
        console.print(_format_param_line(i, label, current.get(key, value)))

    raw = Prompt.ask(
        "\n    Enter numbers to adjust or Enter to accept",
        default="", console=console,
    )
    if not raw.strip():
        return
    try:
        nums = [int(x.strip()) for x in raw.split(",") if x.strip()]
    except ValueError:
        return
    for num in nums:
        if 1 <= num <= len(items):
            label, key, value = items[num - 1]
            current[key] = _prompt_value(console, label, key,
                                         current.get(key, value), img_dir)


# ---------------------------------------------------------------------------
# Per-method parameter registry
# ---------------------------------------------------------------------------
# Each entry: (display_label, SegParams field name, default value)

_METHOD_PARAMS: Dict[str, List[Tuple[str, str, object]]] = {
    "morph":        [("Top-hat radius",       "morph_radius",       50),
                     ("Erosion radius",        "erosion_radius",      2)],
    "watershed":    [],
    "adapt":        [("Block size (odd)",      "adapt_block",        35)],
    "edge":         [("Canny sigma",           "canny_sigma",       1.0)],
    "mask":         [],
    "chan_vese":     [("Smoothness (mu)",       "cv_mu",             0.25),
                     ("Max iterations",        "cv_iterations",      200)],
    "felzenszwalb": [("Scale (coarseness)",    "fz_scale",          100.0),
                     ("Min component size",    "fz_min_size",        50)],
    "slic":         [("N superpixels",         "slic_n_segments",   200),
                     ("Compactness",           "slic_compactness",  0.1),
                     ("RAG merge threshold",   "slic_rag_thresh",   0.08)],
    "multi_otsu":   [("Intensity classes",     "multi_otsu_classes",  3)],
    "musketeer":    [("Fusion mode",           "musketeer_mode",    "union")],
}

_METHOD_DESCRIPTIONS = {
    "morph":        "Top-hat + erosion + Otsu",
    "watershed":    "Watershed on complement image",
    "adapt":        "Adaptive local thresholding",
    "edge":         "Canny edge detection",
    "mask":         "Binary mask pass-through",
    "chan_vese":     "Chan-Vese active contour",
    "felzenszwalb": "Graph-based segmentation",
    "slic":         "SLIC superpixels + RAG merge",
    "multi_otsu":   "Multi-class Otsu thresholding",
    "musketeer":    "Multi-method fusion (all 4 one, one 4 all)",
}

_METHOD_ORDER = [
    "morph", "watershed", "adapt", "edge", "mask",
    "chan_vese", "felzenszwalb", "slic", "multi_otsu",
    "musketeer",
]

# Methods eligible for musketeer fusion (mask requires binary input)
_MUSKETEER_ELIGIBLE = [
    m for m in _METHOD_ORDER if m not in ("mask", "musketeer")
]


def _parse_range(s: str) -> Tuple[int, int]:
    """Parse ``'[0 1024]'``, ``'0 1024'``, or ``'0,1024'`` into ``(0, 1024)``.

    Raises :class:`ValueError` when input cannot be parsed into two integers.
    """
    s = s.strip().strip("[]")
    parts = [int(x) for x in s.replace(",", " ").split()]
    if len(parts) != 2:
        raise ValueError("Expected two integers")
    return (parts[0], parts[1])


def _check_sweep_count(count) -> None:
    """Refuse a sweep that would expand to more than ``MAX_SWEEP_VALUES``.

    Called with the count BEFORE any value is built, so a range such as
    ``1:1:1e9`` is refused instead of filling memory.
    """
    from evie.validation import MAX_SWEEP_VALUES

    if count > MAX_SWEEP_VALUES:
        raise ValueError(f"a sweep may have at most {MAX_SWEEP_VALUES} values; "
                         f"this one has {int(count)}")


def _parse_sweep_values(raw: str, *, as_int: bool = False) -> list:
    """Parse a sweep specification into a list of values.

    Accepts either comma-separated values (``"50,100,150"``) or numpy-style
    ``start:step:stop`` range notation (``"50:50:200"`` -> ``[50, 100, 150, 200]``;
    ``"5:20"`` -> unit step). This is the same convention the scale sweep uses;
    sharing it keeps the ``r``/``n_re``/scale prompts consistent.

    Parameters
    ----------
    raw : str
        The user-entered specification.
    as_int : bool
        When True, values are rounded to the nearest integer (for ``r`` and
        ``n_re``); otherwise returned as floats (for scales).
    """
    import numpy as np

    raw = raw.strip()
    if ':' in raw and ',' not in raw:
        parts = [float(x.strip()) for x in raw.split(':')]
        if not all(np.isfinite(parts)):
            raise ValueError("range values must be finite numbers")
        if len(parts) == 3:
            start, step, stop = parts
            if step == 0:
                raise ValueError("the step of a start:step:stop range cannot be 0")
            # inclusive stop: nudge by half a step to include the endpoint
            end = stop + step / 2
            _check_sweep_count(np.ceil((end - start) / step))
            vals = list(np.arange(start, end, step))
        elif len(parts) == 2:
            end = parts[1] + 0.5
            _check_sweep_count(np.ceil(end - parts[0]))
            vals = list(np.arange(parts[0], end))
        else:
            vals = [parts[0]]
    else:
        tokens = raw.split(',')
        _check_sweep_count(len(tokens))
        vals = [float(x.strip()) for x in tokens]

    if as_int:
        return [int(round(v)) for v in vals]
    return [float(v) for v in vals]


def prompt_menu(console: Console, options: List[str],
                title: str = "What would you like to do?") -> str:
    """Display a numbered menu and return the selected key.

    Parameters
    ----------
    options : list of str
        Display strings, each prefixed with a bracketed key like ``[1] Analyze``.

    Returns
    -------
    key : str
        The character inside the first brackets (e.g. ``"1"`` or ``"q"``).
    """
    console.print(f" > {title}")
    for opt in options:
        # Escape brackets so rich doesn't interpret [q] as a style tag
        escaped = opt.replace("[", "\\[")
        console.print(f"   {escaped}")

    valid = [opt[opt.index("[") + 1 : opt.index("]")] for opt in options]

    choice = Prompt.ask("  Select", choices=valid, show_choices=False, console=console)
    return choice


def prompt_directory(console: Console, label: str = "Image directory",
                     default: Optional[str] = None) -> str:
    """Prompt for a valid directory path."""
    while True:
        path = Prompt.ask(f"  {label}", default=default, console=console)
        path = os.path.expanduser(path.strip().strip('"').strip("'"))
        if os.path.isdir(path):
            return path
        console.print(f"  [error]Directory not found:[/] {path}")


def _scan_data_dirs(data_path: str) -> List[Tuple[str, int, List[str]]]:
    """Scan top-level subdirectories of *data_path* for image files.

    Returns a list of ``(full_path, n_images, subfolder_names)`` tuples,
    sorted alphabetically by directory name.  A directory qualifies if it
    or any of its immediate subdirectories contain at least one image file.
    Hidden directories and ``__pycache__`` are skipped.
    """
    from evie.img_seg.image_io import _IMG_EXTS

    root = Path(data_path)
    if not root.is_dir():
        return []

    results = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue
        name = entry.name
        if name.startswith(".") or name == "__pycache__":
            continue

        n_images = 0
        subfolder_names: List[str] = []

        # Count images directly in this directory
        for f in entry.iterdir():
            if f.is_file() and f.suffix.lower() in _IMG_EXTS:
                n_images += 1

        # Count images in immediate subdirectories
        for sub in sorted(entry.iterdir()):
            if not sub.is_dir() or sub.name.startswith(".") or sub.name == "__pycache__":
                continue
            sub_count = sum(
                1 for f in sub.iterdir()
                if f.is_file() and f.suffix.lower() in _IMG_EXTS
            )
            if sub_count > 0:
                subfolder_names.append(sub.name)
                n_images += sub_count

        if n_images > 0:
            results.append((str(entry), n_images, subfolder_names))

    return results


def prompt_data_directory(console: Console, data_path: str,
                          label: str = "Image directory") -> str:
    """Show discovered datasets in *data_path* and let the user pick one.

    Falls back to :func:`prompt_directory` when the user selects "Other".
    """
    datasets = _scan_data_dirs(data_path)

    if not datasets:
        console.print(f"  [warning]No image datasets found in {data_path}[/]")
        return prompt_directory(console, label)

    console.print(f"\n [heading]Available datasets in data/:[/]")
    for i, (path, n_img, subs) in enumerate(datasets, 1):
        dir_name = Path(path).name + "/"
        if subs:
            sub_str = ", ".join(subs)
            desc = f"({n_img} images in {len(subs)} subfolders: {sub_str})"
        else:
            desc = f"({n_img} image{'s' if n_img != 1 else ''})"
        console.print(f"   \\[{i}] {dir_name:<25s} {desc}")

    other_idx = len(datasets) + 1
    console.print(f"   \\[{other_idx}] Other (enter path manually)")

    valid = [str(k) for k in range(1, other_idx + 1)]
    choice = Prompt.ask(f"  Select", choices=valid, default="1",
                        show_choices=False, console=console)
    idx = int(choice)

    if idx == other_idx:
        return prompt_directory(console, label)

    return datasets[idx - 1][0]


def _get_image_extents(img_dir: str) -> Optional[Tuple[int, int, int, int]]:
    """Sample up to 20 images and return ``(min_h, max_h, min_w, max_w)``, or None."""
    try:
        from evie.img_seg import load_image
        from evie.img_seg.image_io import _IMG_EXTS

        files = [f for f in Path(img_dir).rglob("*")
                 if f.is_file() and f.suffix.lower() in _IMG_EXTS]
        if not files:
            return None

        shapes = [load_image(str(f)).shape for f in files[:20]]
        heights = [s[0] for s in shapes]
        widths = [s[1] for s in shapes]
        return min(heights), max(heights), min(widths), max(widths)
    except Exception:
        return None


def _prompt_method(console: Console) -> str:
    """Display method selection table and return the chosen method name."""
    console.print("\n [heading]Segmentation methods[/]")

    table = Table(show_header=True, box=None, padding=(0, 2))
    table.add_column("#", style="bold", width=3)
    table.add_column("Method", min_width=14)
    table.add_column("Description", style="dim")

    for i, method in enumerate(_METHOD_ORDER, 1):
        table.add_row(str(i), method, _METHOD_DESCRIPTIONS[method])

    console.print(table)

    # Accept number (1-10) or method name
    raw = Prompt.ask("  Select", default="1", console=console)
    raw = raw.strip()

    # Try as number first
    try:
        idx = int(raw)
        if 1 <= idx <= len(_METHOD_ORDER):
            return _METHOD_ORDER[idx - 1]
    except ValueError:
        pass

    # Try as method name
    if raw in _METHOD_ORDER:
        return raw

    # Fallback to default
    console.print(f"  [warning]Unknown selection '{raw}', using morph[/]")
    return "morph"


def _build_param_items(method: str, current: dict) -> List[Tuple[str, str, object]]:
    """Build the ordered list of (label, key, value) for the parameter display.

    Returns method-specific params first, then common params.
    A ``None`` tuple ``("---", None, None)`` separates the two groups.
    """
    items: List[Tuple[str, str, object]] = []

    # Method-specific params
    for label, key, default in _METHOD_PARAMS.get(method, []):
        items.append((label, key, current.get(key, default)))

    # Separator between method and common params (always present)
    items.append(("---", None, None))

    # Common params
    items.append(("Gaussian smoothing", "scale", current.get("scale", _seg_default("scale"))))
    items.append(("Minimum arc length", "min_arc", current.get("min_arc", _seg_default("min_arc"))))
    items.append(("Crop sub-region", "sub_reg", current.get("sub_reg", None)))
    items.append(("Keep border shapes", "keep_border", current.get("keep_border", False)))
    items.append(("Frame-fraction warn", "frame_frac_warn", current.get("frame_frac_warn", 0.15)))

    return items


def _display_param_table(console: Console, method: str,
                         items: List[Tuple[str, str, object]]) -> None:
    """Print the numbered parameter list."""
    console.print(f"\n [heading]Parameters for: {method}[/]\n")

    num = 0
    in_common = False
    for label, key, value in items:
        if key is None:  # separator
            if num > 0:
                console.print()
            console.print("  [dim]Common parameters[/]")
            in_common = True
            continue

        num += 1
        if num == 1 and not in_common:
            console.print("  [dim]Method parameters[/]")

        console.print(_format_param_line(num, label, value))


def _prompt_value(console: Console, label: str, key: str,
                  current: object, img_dir: Optional[str] = None) -> object:
    """Prompt for a single parameter value."""
    if key == "sub_reg":
        return _prompt_crop(console, img_dir)

    # Determine type from current/default value.  bool first — it is an int
    # subclass, so it must be checked before the int branch.
    if isinstance(current, bool):
        return Confirm.ask(f"    {label}", default=current, console=console)
    if isinstance(current, float):
        return FloatPrompt.ask(f"    {label}", default=current, console=console)
    elif isinstance(current, int):
        return IntPrompt.ask(f"    {label}", default=current, console=console)
    else:
        raw = Prompt.ask(f"    {label}", default=str(current), console=console)
        return raw


def _prompt_crop(console: Console, img_dir: Optional[str] = None) -> Optional[tuple]:
    """Prompt for crop sub-region using bracket notation."""
    extents = _get_image_extents(img_dir) if img_dir else None
    if extents is not None:
        min_h, max_h, min_w, max_w = extents
        console.print(f"    [muted]Image extents: rows 0..{max_h}, cols 0..{max_w}[/]")
        if min_h != max_h or min_w != max_w:
            console.print(f"    [muted]  (ranges: height {min_h}-{max_h}, width {min_w}-{max_w})[/]")
        def_rows = f"{0} {max_h}"
        def_cols = f"{0} {max_w}"
    else:
        def_rows = "0 1000"
        def_cols = "0 1000"

    console.print("    [muted]Enter 'none' to disable crop[/]")

    raw_rows = Prompt.ask(f"    Row range [y_start y_end]", default=def_rows,
                          console=console)
    if raw_rows.strip().lower() == "none":
        return None

    try:
        y1, y2 = _parse_range(raw_rows)
    except ValueError:
        console.print("    [error]Invalid range, crop disabled[/]")
        return None

    raw_cols = Prompt.ask(f"    Col range [x_start x_end]", default=def_cols,
                          console=console)
    try:
        x1, x2 = _parse_range(raw_cols)
    except ValueError:
        console.print("    [error]Invalid range, crop disabled[/]")
        return None

    return ((y1, y2), (x1, x2))


def _prompt_musketeer_methods(console: Console) -> Tuple[str, ...]:
    """Prompt user to select 2+ methods for musketeer fusion.

    Duplicates are allowed — e.g. ``1,1,1`` selects three instances of
    ``morph``, each of which can be configured with different parameters.
    """
    console.print("\n [heading]Select methods for musketeer fusion[/]")
    console.print(
        "  [muted]Pick at least 2 (comma-separated numbers, "
        "repeats allowed for different params)[/]\n"
    )

    table = Table(show_header=True, box=None, padding=(0, 2))
    table.add_column("#", style="bold", width=3)
    table.add_column("Method", min_width=14)
    table.add_column("Description", style="dim")

    for i, method in enumerate(_MUSKETEER_ELIGIBLE, 1):
        table.add_row(str(i), method, _METHOD_DESCRIPTIONS[method])

    console.print(table)

    while True:
        raw = Prompt.ask("  Select methods (e.g. 1,3,7 or 1,1,1)", console=console)
        try:
            nums = [int(x.strip()) for x in raw.split(",") if x.strip()]
        except ValueError:
            console.print("  [error]Enter comma-separated numbers[/]")
            continue

        methods = []
        bad = False
        for n in nums:
            if n < 1 or n > len(_MUSKETEER_ELIGIBLE):
                console.print(f"  [error]Invalid number: {n}[/]")
                bad = True
                break
            methods.append(_MUSKETEER_ELIGIBLE[n - 1])
        if bad:
            continue

        if len(methods) < 2:
            console.print("  [error]Select at least 2 methods[/]")
            continue

        # Label duplicates for clarity
        display = _label_methods(methods)
        console.print(f"  Selected: {', '.join(display)}")
        return tuple(methods)


def _label_methods(methods):
    """Return display labels, numbering duplicates (e.g. morph#1, morph#2)."""
    from collections import Counter
    counts = Counter(methods)
    seen: Dict[str, int] = {}
    labels = []
    for m in methods:
        if counts[m] > 1:
            seen[m] = seen.get(m, 0) + 1
            labels.append(f"{m}#{seen[m]}")
        else:
            labels.append(m)
    return labels


def _prompt_musketeer_mode(console: Console) -> str:
    """Prompt user to select musketeer fusion mode."""
    console.print("\n [heading]Fusion mode[/]")
    console.print("   \\[1] union — collect all boundaries (maximizes coverage)")
    console.print("   \\[2] vote  — keep pixels where majority agree (higher confidence)")

    choice = Prompt.ask("  Select", choices=["1", "2"], default="1",
                        show_choices=False, console=console)
    return "union" if choice == "1" else "vote"


def prompt_seg_params(console: Console, img_dir: Optional[str] = None,
                      *, defaults: Optional[dict] = None) -> dict:
    """Prompt for segmentation parameters. Returns a dict suitable for SegParams().

    Displays a method selection table, then shows all parameters in a numbered
    list. Users pick numbers to adjust individual values, then press Enter to
    accept.

    Parameters
    ----------
    defaults : dict, optional
        Pre-filled values (e.g. from a loaded ``.evierc`` profile). Keys seed
        ``seg_type`` selection and any method / common parameter values before
        prompting. The user can still override any field interactively.
    """
    defaults = dict(defaults or {})

    # Step 1: Method selection (defaults can pre-select)
    default_seg_type = defaults.get("seg_type")
    if default_seg_type in _METHOD_ORDER:
        console.print(
            f"\n  [muted]Default seg_type from config: {default_seg_type}[/]"
        )
        if Confirm.ask(f"  Use '{default_seg_type}' method?",
                       default=True, console=console):
            seg_type = default_seg_type
        else:
            seg_type = _prompt_method(console)
    else:
        seg_type = _prompt_method(console)

    # --- Musketeer: special prompting flow ---
    if seg_type == "musketeer":
        # Seed from defaults when available
        cfg_methods = defaults.get("musketeer_methods")
        if cfg_methods and all(m in _MUSKETEER_ELIGIBLE for m in cfg_methods):
            console.print(
                f"  [muted]Default musketeer_methods from config: "
                f"{list(cfg_methods)}[/]"
            )
            if Confirm.ask("  Keep these methods?", default=True, console=console):
                methods = tuple(cfg_methods)
            else:
                methods = _prompt_musketeer_methods(console)
        else:
            methods = _prompt_musketeer_methods(console)

        cfg_mode = defaults.get("musketeer_mode")
        if cfg_mode in ("union", "vote"):
            console.print(
                f"  [muted]Default musketeer_mode from config: {cfg_mode}[/]"
            )
            if Confirm.ask("  Keep this mode?", default=True, console=console):
                mode = cfg_mode
            else:
                mode = _prompt_musketeer_mode(console)
        else:
            mode = _prompt_musketeer_mode(console)

        # Prompt per-method overrides (keyed by position index)
        cfg_overrides: Dict[int, Dict[str, object]] = dict(
            defaults.get("musketeer_overrides", {})
        )
        overrides: Dict[int, Dict[str, object]] = {}
        display_labels = _label_methods(list(methods))
        for idx, method in enumerate(methods):
            method_params = _METHOD_PARAMS.get(method, [])
            if not method_params:
                continue
            console.print(
                f"\n  [heading]Parameters for: {display_labels[idx]}[/]"
            )
            method_current = {key: default for _, key, default in method_params}
            # Seed with config overrides for this position (if any)
            method_current.update(cfg_overrides.get(idx, {}))
            _edit_param_items(console, method_params, method_current, img_dir)

            # Only store overrides that differ from defaults
            changed = {key: method_current[key]
                       for _, key, default in method_params
                       if method_current[key] != default}
            if changed:
                overrides[idx] = changed

        # Common params (seed from config defaults when present)
        console.print("\n  [heading]Common parameters[/]")
        common: dict = {
            "scale": defaults.get("scale", _seg_default("scale")),
            "min_arc": defaults.get("min_arc", _seg_default("min_arc")),
            "sub_reg": defaults.get("sub_reg", None),
            "keep_border": defaults.get("keep_border", False),
            "frame_frac_warn": defaults.get("frame_frac_warn", 0.15),
        }
        common_items = [
            ("Gaussian smoothing", "scale", common["scale"]),
            ("Minimum arc length", "min_arc", common["min_arc"]),
            ("Crop sub-region", "sub_reg", common["sub_reg"]),
            ("Keep border shapes", "keep_border", common["keep_border"]),
            ("Frame-fraction warn", "frame_frac_warn", common["frame_frac_warn"]),
        ]
        _edit_param_items(console, common_items, common, img_dir)

        result = dict(
            seg_type="musketeer",
            musketeer_methods=list(methods),
            musketeer_mode=mode,
            scale=common["scale"],
            min_arc=common["min_arc"],
            tol_int=1e-8,
            check_criteria=True,
            sub_reg=common["sub_reg"],
            keep_border=common["keep_border"],
            frame_frac_warn=common["frame_frac_warn"],
        )
        if overrides:
            result["musketeer_overrides"] = overrides
        return result

    # Step 2: Build current parameter values, seeded by config defaults
    current: dict = {
        "scale": defaults.get("scale", _seg_default("scale")),
        "min_arc": defaults.get("min_arc", _seg_default("min_arc")),
        "sub_reg": defaults.get("sub_reg", None),
        "keep_border": defaults.get("keep_border", False),
        "frame_frac_warn": defaults.get("frame_frac_warn", 0.15),
    }
    # Seed method-specific defaults — config override wins over built-in
    for _label, key, default in _METHOD_PARAMS.get(seg_type, []):
        current[key] = defaults.get(key, default)

    # Step 3: Edit loop
    while True:
        items = _build_param_items(seg_type, current)
        _display_param_table(console, seg_type, items)

        # Build index → (label, key, value) mapping (skip separators)
        indexed = [(label, key, value)
                   for label, key, value in items if key is not None]

        raw = Prompt.ask(
            "\n  Enter numbers to adjust (e.g. 1,3) or Enter to accept",
            default="", console=console,
        )

        if not raw.strip():
            break

        # Parse selected numbers
        try:
            nums = [int(x.strip()) for x in raw.split(",") if x.strip()]
        except ValueError:
            console.print("  [error]Enter comma-separated numbers[/]")
            continue

        for num in nums:
            if num < 1 or num > len(indexed):
                console.print(f"  [error]Invalid number: {num}[/]")
                continue

            label, key, value = indexed[num - 1]
            new_val = _prompt_value(console, label, key, value, img_dir)
            current[key] = new_val

    # Step 4: Build return dict
    result = dict(
        seg_type=seg_type,
        scale=current.pop("scale"),
        min_arc=current.pop("min_arc"),
        tol_int=1e-8,
        check_criteria=True,
        sub_reg=current.pop("sub_reg"),
    )
    # Add any method-specific overrides
    for key in list(current.keys()):
        result[key] = current[key]

    return result


def prompt_pipeline_params(console: Console,
                           *, defaults: Optional[dict] = None
                           ) -> Tuple[int, int, bool]:
    """Prompt for PGA pipeline parameters: (r, n_re, cut).

    Parameters
    ----------
    defaults : dict, optional
        Pre-filled values from a loaded ``.evierc`` profile. Recognized keys:
        ``r``, ``n_re``, ``cut``. Anything missing falls back to built-ins.
    """
    defaults = defaults or {}
    console.print("\n [heading]Pipeline parameters[/]")
    r = IntPrompt.ask(
        "  Reduced dimension (r)",
        default=int(defaults.get("r", 40)), console=console,
    )
    n_re = IntPrompt.ask(
        "  Landmarks (n_re)",
        default=int(defaults.get("n_re", 500)), console=console,
    )
    cut = Confirm.ask(
        "  Enable cut-locus removal?",
        default=bool(defaults.get("cut", False)), console=console,
    )
    return r, n_re, cut


def prompt_subreg_pair(
    console: Console,
    img_dir: Optional[str] = None,
) -> Tuple[Tuple[Tuple[int, int], Tuple[int, int]], Tuple[Tuple[int, int], Tuple[int, int]]]:
    """Prompt for two rectangular sub-regions to partition an image.

    Returns ``(sub_reg_a, sub_reg_b)`` where each sub-reg is
    ``((y1, y2), (x1, x2))``.
    """
    extents = _get_image_extents(img_dir) if img_dir else None
    if extents is not None:
        min_h, max_h, min_w, max_w = extents
        console.print(f"    [muted]Image extents: rows 0..{max_h}, cols 0..{max_w}[/]")
        if min_h != max_h or min_w != max_w:
            console.print(
                f"    [muted]  (ranges across images: height {min_h}-{max_h}, "
                f"width {min_w}-{max_w})[/]"
            )
        half_w = max_w // 2
        def_a = ((0, max_h), (0, half_w))
        def_b = ((0, max_h), (half_w, max_w))
    else:
        half_w = 500
        def_a = ((0, 1000), (0, half_w))
        def_b = ((0, 1000), (half_w, 1000))

    console.print("\n  [heading]Region A[/] (defaults to left half)")
    raw_rows = Prompt.ask("    Row range [y_start y_end]",
                          default=f"{def_a[0][0]} {def_a[0][1]}",
                          console=console)
    ay1, ay2 = _parse_range(raw_rows)
    raw_cols = Prompt.ask("    Col range [x_start x_end]",
                          default=f"{def_a[1][0]} {def_a[1][1]}",
                          console=console)
    ax1, ax2 = _parse_range(raw_cols)

    console.print("\n  [heading]Region B[/] (defaults to right half)")
    raw_rows = Prompt.ask("    Row range [y_start y_end]",
                          default=f"{def_b[0][0]} {def_b[0][1]}",
                          console=console)
    by1, by2 = _parse_range(raw_rows)
    raw_cols = Prompt.ask("    Col range [x_start x_end]",
                          default=f"{def_b[1][0]} {def_b[1][1]}",
                          console=console)
    bx1, bx2 = _parse_range(raw_cols)

    return ((ay1, ay2), (ax1, ax2)), ((by1, by2), (bx1, bx2))


def prompt_mmd_params(console: Console,
                      *, defaults: Optional[dict] = None) -> dict:
    """Prompt for MMD test parameters. Returns a dict for MMDParams().

    Parameters
    ----------
    defaults : dict, optional
        Pre-filled values from a loaded ``.evierc`` ``[mmd]`` section.
        Recognized keys: ``r_vals``, ``nre_vals``, ``alpha``, ``shuff``,
        ``test``. Anything missing falls back to built-ins.
    """
    defaults = defaults or {}
    console.print("\n [heading]MMD parameters[/]")

    def _fmt_list(vals, fallback):
        if not vals:
            return fallback
        return ",".join(str(int(v)) for v in vals)

    console.print("  [muted]Enter comma-separated values or start:step:stop range[/]")
    r_input = Prompt.ask(
        "  r values (comma-separated or start:step:stop)",
        default=_fmt_list(defaults.get("r_vals"), "50"),
        console=console,
    )
    r_vals = _parse_sweep_values(r_input, as_int=True)

    nre_input = Prompt.ask(
        "  n_re values (comma-separated or start:step:stop)",
        default=_fmt_list(defaults.get("nre_vals"), "500"),
        console=console,
    )
    nre_vals = _parse_sweep_values(nre_input, as_int=True)

    alpha = FloatPrompt.ask(
        "  Significance level (alpha)",
        default=float(defaults.get("alpha", 0.01)), console=console,
    )
    shuff = IntPrompt.ask(
        "  Bootstrap permutations",
        default=int(defaults.get("shuff", 1000)), console=console,
    )
    test_default = defaults.get("test", "both")
    if test_default not in ("gr", "spd", "both"):
        test_default = "both"
    test = Prompt.ask(
        "  Test type", choices=["gr", "spd", "both"],
        default=test_default, console=console,
    )
    # Removal runs on the POOLED ensembles, so either can lose shapes.
    cut = Confirm.ask(
        "  Enable cut-locus removal?",
        default=bool(defaults.get("cut", False)), console=console,
    )

    return dict(
        r_vals=r_vals,
        nre_vals=nre_vals,
        alpha=alpha,
        shuff=shuff,
        test=test,
        cut=cut,
    )


def prompt_scale_sweep_params(console: Console) -> list:
    """Prompt for Gaussian smoothing scale values for a parameter study.

    Accepts comma-separated values or start:step:stop range notation.
    Returns a list of float.
    """
    console.print("\n [heading]Scale sweep parameters[/]")
    console.print("  [muted]Enter comma-separated values or start:step:stop range[/]")
    scale_input = Prompt.ask(
        "  Scale values",
        default="0,1,3,5,7,10,15",
        console=console,
    )
    scales = _parse_sweep_values(scale_input)

    console.print(f"  [muted]Scales: {[round(s, 2) for s in scales]}[/]")
    return scales
