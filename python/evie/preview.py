"""Preview segmentation on a few representative images before full-batch run."""

from pathlib import Path
from typing import List

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.prompt import Confirm


def _discover_image_files(img_dir: str) -> List[Path]:
    """Find all supported image files in *img_dir* (including subdirectories).

    Delegates to :func:`Img_Seg.image_io._discover_file_label_pairs` so that
    file ordering is guaranteed identical to ``import_and_segment``.
    """
    from evie.img_seg.image_io import _discover_file_label_pairs

    pairs = _discover_file_label_pairs(img_dir)
    return [p for p, _label in pairs]


def _pick_preview_indices(n_files: int, n_preview: int = 3) -> List[int]:
    """Return up to *n_preview* evenly-spaced indices into a list of length *n_files*."""
    if n_files == 0:
        return []
    if n_files <= n_preview:
        return list(range(n_files))
    # first, middle(s), last
    return [round(i * (n_files - 1) / (n_preview - 1)) for i in range(n_preview)]


def _run_preview(img_dir: str, seg_kw: dict, indices: List[int]):
    """Segment a subset of images via ``import_and_segment``.

    Returns ``(boundaries, labels, img_info)`` — the same triple as
    ``import_and_segment`` — but only for the files at *indices*.
    """
    from evie.img_seg import SegParams, import_and_segment

    params = SegParams(**seg_kw)
    return import_and_segment(img_dir, params, indices=indices)


def _run_musketeer_preview(paths, seg_kw):
    """Run each sub-method individually AND the full fusion on each image.

    Returns ``(per_method, fused)`` where *per_method* is a list (one entry
    per method slot, indexed to match ``musketeer_methods``) of lists of
    ``(img, boundaries, dx, dy, name)`` tuples, and *fused* is a list of the
    same tuples from the full musketeer run.
    """
    from evie.img_seg import SegParams, load_image
    from evie.img_seg.segmentation import grey_seg, resolve_method_for_image

    methods = seg_kw.get("musketeer_methods", [])
    per_method = [[] for _ in methods]
    fused = []

    for p in paths:
        img = load_image(str(p))

        # Run each sub-method individually for the per-column display
        overrides = seg_kw.get("musketeer_overrides", {})
        for idx, method in enumerate(methods):
            sub_kw = dict(seg_kw)
            sub_kw["seg_type"] = method
            # Remove musketeer-specific keys
            sub_kw.pop("musketeer_methods", None)
            sub_kw.pop("musketeer_mode", None)
            sub_kw.pop("musketeer_overrides", None)
            # Apply per-method overrides by index
            sub_kw.update(overrides.get(idx, {}))
            sub_params = SegParams(**sub_kw)
            eff_params, _ = resolve_method_for_image(img, sub_params)
            boundaries, dx, dy = grey_seg(img, eff_params)
            per_method[idx].append((img, boundaries, dx, dy, p.name))

        # Run full musketeer fusion (the inner _segment guard handles
        # binary-image fallback for any multi_otsu sub-method).
        full_params = SegParams(**seg_kw)
        boundaries, dx, dy = grey_seg(img, full_params)
        fused.append((img, boundaries, dx, dy, p.name))

    return per_method, fused


def _show_musketeer_preview(per_method, fused, seg_kw) -> None:
    """Display musketeer preview: 2 rows x (N+1) columns."""
    import matplotlib.pyplot as plt
    from evie.theme import ACCENT_BRIGHT
    from evie.prompts import _label_methods

    methods = seg_kw.get("musketeer_methods", [])
    display_labels = _label_methods(list(methods))
    n_methods = len(per_method)
    n_images = len(fused)
    n_cols = n_methods + 1  # +1 for fused column
    mode = seg_kw.get("musketeer_mode", "union")

    sub_reg = seg_kw.get("sub_reg")
    fig, axes = plt.subplots(n_images, n_cols,
                             figsize=(4 * n_cols, 4 * n_images),
                             squeeze=False)

    # Distinct colors per method slot from tab10
    colors = [plt.cm.tab10(i) for i in range(n_methods)]

    for row in range(n_images):
        # Per-method columns
        for col in range(n_methods):
            img, boundaries, dx, dy, name = per_method[col][row]
            ax = axes[row, col]
            ax.imshow(img, cmap="gray", aspect="equal")
            for b in boundaries:
                ax.plot(b[:, 0] - dx, b[:, 1] - dy,
                        color=colors[col], linewidth=1.5)
            if sub_reg is not None:
                ax.set_ylim(sub_reg[0][1], sub_reg[0][0])
                ax.set_xlim(sub_reg[1][0], sub_reg[1][1])
            ax.set_title(f"{display_labels[col]} ({len(boundaries)})",
                         fontsize=9)
            ax.axis("off")

        # Fused column
        img, boundaries, dx, dy, name = fused[row]
        ax = axes[row, n_cols - 1]
        ax.imshow(img, cmap="gray", aspect="equal")
        for b in boundaries:
            ax.plot(b[:, 0] - dx, b[:, 1] - dy,
                    color=ACCENT_BRIGHT, linewidth=2.0)
        if sub_reg is not None:
            ax.set_ylim(sub_reg[0][1], sub_reg[0][0])
            ax.set_xlim(sub_reg[1][0], sub_reg[1][1])
        ax.set_title(f"FUSED ({mode}) ({len(boundaries)})", fontsize=9,
                     fontweight="bold")
        ax.axis("off")

    fig.suptitle("Musketeer Preview \u2014 All for One", fontweight="bold")

    param_text = _build_param_summary(seg_kw)
    fig.text(0.5, 0.01, param_text, ha="center", fontsize=8, color="gray")

    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.canvas.draw_idle()
    fig.canvas.flush_events()
    plt.show(block=False)
    plt.pause(0.5)


def _build_param_summary(seg_kw: dict) -> str:
    """Build a one-line parameter summary string for the preview figure."""
    from evie.prompts import _METHOD_PARAMS

    parts = [
        f"method={seg_kw.get('seg_type', '?')}",
        f"scale={seg_kw.get('scale', '?')}",
        f"min_arc={seg_kw.get('min_arc', '?')}",
    ]

    # Add method-specific params that differ from defaults or are present
    method = seg_kw.get("seg_type", "")
    for label, key, default in _METHOD_PARAMS.get(method, []):
        if key in seg_kw:
            parts.append(f"{key}={seg_kw[key]}")

    if seg_kw.get("sub_reg") is not None:
        sr = seg_kw["sub_reg"]
        parts.append(f"crop=[{sr[0][0]}:{sr[0][1]}, {sr[1][0]}:{sr[1][1]}]")

    # Musketeer-specific summary
    if seg_kw.get("seg_type") == "musketeer":
        methods = seg_kw.get("musketeer_methods", [])
        if methods:
            parts.append(f"methods={'+'.join(methods)}")
        mode = seg_kw.get("musketeer_mode", "union")
        parts.append(f"mode={mode}")

    return "  |  ".join(parts)


def _show_preview(img_info_list, seg_kw) -> None:
    """Display preview images in a matplotlib figure window.

    *img_info_list* is a list of :class:`evie.img_seg.ImageInfo` objects as
    returned by ``import_and_segment``.
    """
    import matplotlib.pyplot as plt
    from evie.theme import ACCENT_BRIGHT

    sub_reg = seg_kw.get("sub_reg") if isinstance(seg_kw, dict) else seg_kw
    n = len(img_info_list)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5), squeeze=False)

    for i, info in enumerate(img_info_list):
        img, boundaries, dx, dy, name = (
            info.img, info.boundaries, info.dx, info.dy, info.name)
        ax = axes[0, i]
        ax.imshow(img, cmap="gray", aspect="equal")
        for b in boundaries:
            ax.plot(b[:, 0] - dx, b[:, 1] - dy, color=ACCENT_BRIGHT, linewidth=2.0)
        if sub_reg is not None:
            ax.set_ylim(sub_reg[0][1], sub_reg[0][0])
            ax.set_xlim(sub_reg[1][0], sub_reg[1][1])
        ax.set_title(f"{name}  ({len(boundaries)} boundaries)")
        ax.axis("off")

    fig.suptitle("Segmentation Preview", fontweight="bold")

    # Parameter annotation at the bottom
    if isinstance(seg_kw, dict):
        param_text = _build_param_summary(seg_kw)
        fig.text(0.5, 0.01, param_text, ha="center", fontsize=8, color="gray")

    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.canvas.draw_idle()
    fig.canvas.flush_events()
    plt.show(block=False)
    plt.pause(0.5)  # ensure window renders before prompt


def preview_seg_loop(
    console: Console,
    img_dir: str,
    seg_kw: dict,
    n_preview: int = 3,
) -> tuple:
    """Preview segmentation on a few images, letting the user retry with new params.

    Returns the accepted preview results so workflows can reuse them
    instead of re-segmenting files that were already processed.

    Parameters
    ----------
    console : rich.console.Console
    img_dir : str
        Path to the image directory.
    seg_kw : dict
        Segmentation keyword dict (from ``prompt_seg_params``).
    n_preview : int
        Number of representative images to preview (default 3).

    Returns
    -------
    seg_kw : dict
        The accepted segmentation parameters (possibly updated after retries).
    prev_bnd : list of ndarray
        Boundaries from the preview images.
    prev_labels : ndarray of str
        Labels for each preview boundary.
    prev_info : list of ImageInfo
        Per-image metadata for the previewed images.
    prev_indices : list of int
        File-discovery indices of the previewed images.
    n_total : int
        Total number of image files in the directory.
    """
    from evie.prompts import prompt_seg_params
    from evie.workflows import collect_frame_warnings

    is_musketeer = seg_kw.get("seg_type") == "musketeer"
    effective_n_preview = 2 if is_musketeer else n_preview

    all_files = _discover_image_files(img_dir)
    n_total = len(all_files)
    if not all_files:
        console.print("  [warning]No images found for preview; skipping.[/]")
        return seg_kw, None, None, None, [], 0

    indices = _pick_preview_indices(n_total, effective_n_preview)
    preview_paths = [all_files[i] for i in indices]

    # Track last accepted preview results
    prev_bnd, prev_labels, prev_info = None, None, None

    iteration = 0
    while True:
        iteration += 1
        if iteration == 1:
            console.print(
                f"\n [heading]Segmentation preview[/]  "
                f"({len(indices)} of {n_total} images)"
            )
        else:
            console.print(
                f"\n [heading]Segmentation preview[/]  (retry {iteration - 1})"
            )

        try:
            with collect_frame_warnings(console), \
                 Progress(SpinnerColumn(), TextColumn("{task.description}"),
                          console=console, transient=True) as prog:
                prog.add_task("Segmenting preview images...", total=None)
                if is_musketeer:
                    per_method, fused = _run_musketeer_preview(
                        preview_paths, seg_kw
                    )
                else:
                    prev_bnd, prev_labels, prev_info = _run_preview(
                        img_dir, seg_kw, indices
                    )

            if is_musketeer:
                total_bnd = sum(len(r[1]) for r in fused)
            else:
                total_bnd = len(prev_bnd)
            console.print(f"  Found [heading]{total_bnd}[/] boundaries across {len(indices)} images")

            with Progress(SpinnerColumn(), TextColumn("{task.description}"),
                          console=console, transient=True) as prog:
                prog.add_task("Rendering preview...", total=None)
                if is_musketeer:
                    _show_musketeer_preview(per_method, fused, seg_kw)
                else:
                    _show_preview(prev_info, seg_kw)

            console.print("  [muted]Preview window opened — review, then answer below.[/]")

            accept = Confirm.ask(
                "\n  Accept segmentation parameters?", default=True, console=console
            )

            import matplotlib.pyplot as plt
            plt.close("all")

            if accept:
                if is_musketeer:
                    # Musketeer preview uses per-method sub-previews for
                    # display only; run import_and_segment for the fused
                    # results so they are reusable downstream.
                    prev_bnd, prev_labels, prev_info = _run_preview(
                        img_dir, seg_kw, indices
                    )
                return (seg_kw, prev_bnd, prev_labels, prev_info,
                        indices, n_total)
            else:
                seg_kw = prompt_seg_params(console, img_dir)
                is_musketeer = seg_kw.get("seg_type") == "musketeer"

        except Exception as exc:
            console.print(f"  [error]Segmentation failed:[/] {exc}")
            seg_kw = prompt_seg_params(console, img_dir)
            is_musketeer = seg_kw.get("seg_type") == "musketeer"
