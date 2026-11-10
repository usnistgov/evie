"""G2Image step 1 — turn an image into an ensemble of closed curves.

Everything downstream operates on curves, never on pixels. This is the only step
that looks at an image, and it is where most of the judgement lives: a
segmentation choice you cannot defend makes every distance after it
undefendable too.

One solar image yields a few hundred closed boundaries, so a *single file* is
already a statistical ensemble. That is worth internalising early -- the sample
size in this pipeline is the number of shapes, not the number of images.

Run:  python examples/python/g2image/01_import_and_segment.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import _shared as sh  # noqa: E402
from evie.img_seg import grey_seg, load_image  # noqa: E402
from evie.plots import plot_segimg  # noqa: E402


def main() -> None:
    sh.header("g2image/01", "Import and segment")

    bnd, labels, img_info = sh.segmented()
    info = img_info[0]

    print(f"directory     : {sh.SUN_DIR}")
    print(f"images        : {len(img_info)}")
    print(f"image shape   : {info.img.shape}")
    print(f"method used   : {info.method_used}")
    print(f"ensemble label: {str(labels[0])!r}  "
          f"(unique: {sorted({str(x) for x in labels})})")
    print(f"boundaries    : {len(bnd)}")

    sizes = np.array([len(b) for b in bnd])
    print(f"\npoints per curve: min={sizes.min()}  median={int(np.median(sizes))}"
          f"  max={sizes.max()}")
    print(f"one curve is an array of shape {bnd[0].shape} -- (x, y) columns")

    # ---- the segmentation method is a choice, so show several -------------
    # Ten methods are available: morph, watershed, adapt, edge, mask, chan_vese,
    # felzenszwalb, slic, multi_otsu, musketeer. The pipeline does not care
    # which produced the curves -- but the curves differ, and so does everything
    # computed from them.
    #
    # Note `grey_seg` returns a (boundaries, dx, dy) TUPLE. dx/dy are the crop
    # offsets that put the curves back in the original image's frame.
    print("\ncomparing segmentation methods on the same image:")
    img = load_image(next(p for p in sorted(sh.SUN_DIR.iterdir())
                          if p.suffix.lower() in {".jpg", ".png", ".tif", ".tiff"}))

    # Four full-frame segmentations is the slowest thing in the suite, so fast
    # mode crops here too. `sh.segmented` scopes the crop by directory; a direct
    # `grey_seg` call has no directory, so it is passed explicitly.
    extra = {"sub_reg": sh.FAST_SUB_REG} if sh.FAST else {}

    results = {}
    for m in ["morph", "adapt", "multi_otsu", "edge"]:
        try:
            curves, dx, dy = grey_seg(img, sh.seg_params(seg_type=m, **extra))
            results[m] = curves
            print(f"  {m:12s} -> {len(curves):4d} curves   (offset dx={dx}, dy={dy})")
        except Exception as exc:                      # noqa: BLE001
            print(f"  {m:12s} -> unavailable ({type(exc).__name__}: {exc})")

    # `morph` reproduces the 310 above exactly, because `import_and_segment` is
    # `grey_seg` plus file discovery and labelling -- no extra curve-making.
    # `edge` returns nothing on this image, which is a real answer worth seeing:
    # a method can be simply unsuited to a dataset, and the pipeline will not
    # warn you. Compare methods before trusting any distance computed downstream.

    # ---- figures ----------------------------------------------------------
    fig = plot_segimg(img_info, max_plot=1)
    sh.save_figure(fig, "g2image_01_segmentation")

    fig, axes = plt.subplots(1, len(results), figsize=(4.2 * len(results), 4.4))
    axes = np.atleast_1d(axes)
    for ax, (name, curves) in zip(axes, results.items()):
        ax.imshow(img, cmap="gray")
        for c in curves:
            # Boundaries are (x, y): both surfaces swap out of the tracer's
            # (row, col) before returning. Plotting c[:,1] against c[:,0]
            # transposes the overlay, which on a near-round object like the
            # solar disk looks entirely plausible.
            ax.plot(c[:, 0], c[:, 1], lw=0.6, color="#6ea262")
        title = f"{name}  ({len(curves)} curves)"
        if not curves:
            title += "\nno curves on this image"
        ax.set_title(title)
        ax.set_axis_off()
    fig.suptitle("The same image under four segmentation methods "
                 "-- the choice changes the ensemble")
    path = sh.save_figure(fig, "g2image_01_methods")

    sh.notice(f"{len(bnd)} curves from ONE image -- the ensemble is the shapes, "
              f"not the files. Figures: {path.parent}")


if __name__ == "__main__":
    main()
