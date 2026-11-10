"""mmdG2Image step 6 — sweeping the smoothing scale, cheaply.

`scale` controls how much the boundary is smoothed before curves are extracted.
It is a genuine analysis choice, and a verdict that survives only at one scale
is not much of a verdict -- so the workflow sweeps it.

The naive way costs a full re-segmentation per scale. The pipeline avoids that
because of where `scale` actually enters: it is applied at the **final mask ->
boundary extraction**, and the binary mask before it is scale-independent. So
you segment once, keep the masks, and replay only the cheap tail.

`boundaries_from_masks` is **bit-identical** to re-segmenting, not an
approximation, and this example checks that rather than asserting it. That claim
is also gated on the MATLAB side by `check_sweep_mask_parity.m`.

Run:  python examples/python/mmdg2image/06_scale_sweep.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import _shared as sh  # noqa: E402
from evie.img_seg import grey_seg, load_image  # noqa: E402
from evie.img_seg.segmentation import boundaries_from_masks  # noqa: E402


def main() -> None:
    sh.header("mmdg2image/06", "Scale sweep via mask replay")

    # A full 2048^2 frame, because the point of this step is a cost that
    # actually hurts. On a small image segmentation finishes in a blink and the
    # saving would be invisible.
    img_path = next(p for p in sorted(sh.SUN_DIR.iterdir())
                    if p.suffix.lower() in {".jpg", ".png", ".tif", ".tiff"})
    img = load_image(img_path)

    # Cropped to a sub-region: a full-frame sweep takes ~26 s, and this example
    # is run as part of a suite. Cropping changes the numbers, never the claim
    # being checked -- the replay is bit-identical either way.
    crop = dict(sub_reg=sh.FAST_SUB_REG)
    print(f"  image: {img_path.name}  {img.shape}, cropped to "
          f"{sh.FAST_SUB_REG}\n")

    scales = [0.0, 2.0, 5.0, 8.0]

    # ---- the expensive way ------------------------------------------------
    print("full re-segmentation at each scale:")
    full, t_full = {}, 0.0
    for s in scales:
        t = time.time()
        curves, _, _ = grey_seg(img, sh.seg_params(scale=s, **crop))
        dt = time.time() - t
        t_full += dt
        full[s] = curves
        print(f"  scale {s:4.1f}  ->  {len(curves):4d} curves   {dt:5.2f}s")

    # ---- the cheap way ----------------------------------------------------
    # Segment ONCE, capturing the scale-independent mask via mask_out.
    print("\nreplay from one cached mask:")
    masks: list = []
    t = time.time()
    grey_seg(img, sh.seg_params(scale=scales[0], **crop), mask_out=masks)
    t_seg = time.time() - t
    print(f"  segment once (mask captured)       {t_seg:5.2f}s")

    # boundaries_from_masks returns the boundary LIST directly, not a tuple.
    replay, t_replay = {}, 0.0
    for s in scales:
        t = time.time()
        curves = boundaries_from_masks(masks, sh.seg_params(scale=s, **crop), s)
        dt = time.time() - t
        t_replay += dt
        replay[s] = curves
        print(f"  scale {s:4.1f}  ->  {len(curves):4d} curves   {dt:5.2f}s")

    # ---- the claim, checked ----------------------------------------------
    print("\nis the replay bit-identical to re-segmenting?")
    all_ok = True
    for s in scales:
        a, b = full[s], replay[s]
        same_n = len(a) == len(b)
        same_pts = same_n and all(
            x.shape == y.shape and np.array_equal(x, y) for x, y in zip(a, b))
        all_ok &= same_pts
        print(f"  scale {s:4.1f}  counts {len(a):4d} vs {len(b):4d}   "
              f"points identical: {same_pts}")

    print(f"\n  all scales bit-identical: {all_ok}")
    print(f"  full re-segmentation {t_full:5.2f}s   "
          f"replay {t_seg + t_replay:5.2f}s"
          f"   ({t_full / max(t_seg + t_replay, 1e-9):.1f}x)")
    print("\n  The saving grows with the number of scales, because the one-off")
    print("  segmentation is amortised over the whole sweep.")

    # ---- figure -----------------------------------------------------------
    # Draw the CROPPED image, not the full frame: grey_seg applies sub_reg
    # before tracing, so the boundaries it returns are in crop coordinates.
    # Overlaying them on the 2048^2 original piles every curve into the
    # top-left quadrant -- a figure that looks plausible and is wrong.
    (r0, r1), (c0, c1) = sh.FAST_SUB_REG
    img_crop = img[r0:r1, c0:c1]

    fig, axes = plt.subplots(1, len(scales), figsize=(4.0 * len(scales), 4.2))
    for ax, s in zip(np.atleast_1d(axes), scales):
        ax.imshow(img_crop, cmap="gray")
        for c in replay[s]:
            ax.plot(c[:, 0], c[:, 1], lw=1.0, color="#6ea262")
        ax.set_title(f"scale {s:.1f}  ({len(replay[s])} curves)")
        ax.set_axis_off()
    fig.suptitle("Smoothing scale changes the boundaries -- so sweep it, "
                 "and sweep it cheaply")
    path = sh.save_figure(fig, "mmd_06_scale_sweep")

    sh.notice("scale enters at the last step, so a sweep can replay the tail "
              f"instead of re-segmenting. Figure: {path.name}")


if __name__ == "__main__":
    main()
