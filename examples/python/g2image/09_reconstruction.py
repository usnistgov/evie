"""G2Image step 9 — rebuild the shapes, and measure what was lost.

Keeping `r` modes is a compression claim: that `r` numbers per shape carry the
structure. `sst_approx` cashes that claim by rebuilding physical curves from the
normal coordinates, and `sst_rmse` measures the residual.

This is the step that keeps the analysis honest. A distance computed at `r = 20`
is meaningless if `r = 20` cannot reproduce the shapes it is describing, and the
only way to know is to reconstruct and look -- both at the aggregate error and at
the **worst** shape, because a good mean error hides a badly-modeled minority.

Run:  python examples/python/g2image/09_reconstruction.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import _shared as sh  # noqa: E402
from evie.planar_curves import sst_approx, sst_rmse  # noqa: E402


def main() -> None:
    sh.header("g2image/09", "Reconstruction and error analysis")

    bnd, labels, _ = sh.segmented()
    sst = sh.sst_from(sh.srqd_result(bnd), labels)
    X0, gr, P0, spd = sh.pga(sst)
    sst.gr_coords, sst.spd_coords = gr.gr_coords, spd.spd_coords
    r = gr.gr_coords.shape[0]

    sst = sst_approx(sst, X0, gr.U_r)
    rmse = sst_rmse(sst, X0, gr.U_r, gr.gr_coords)

    print(f"reconstructed {sst.Xapprx.shape[2]} shapes at r = {r}\n")
    print(f"RMSE over the ensemble:")
    print(f"  mean   {rmse.err.mean():10.4f}")
    print(f"  median {np.median(rmse.err):10.4f}")
    print(f"  max    {rmse.err.max():10.4f}   (shape {int(np.argmax(rmse.err))})")
    print(f"  min    {rmse.err.min():10.4f}")

    print(f"\n  The mean is not the number that matters. The worst shape is "
          f"{rmse.err.max() / max(rmse.err.mean(), 1e-12):.1f}x the mean,")
    print(f"  and {(rmse.err > 2 * rmse.err.mean()).sum()} shapes exceed twice "
          f"the mean. Those are the ones to look at.")

    # ---- error vs retained dimension --------------------------------------
    per_dim = rmse.err_dim.mean(axis=1)
    print(f"\nmean RMSE as dimensions are added:")
    for k in sorted({1, 2, r // 4 or 1, r // 2 or 1, r}):
        if 1 <= k <= r:
            print(f"  r = {k:3d}   {per_dim[k - 1]:10.4f}")
    print("  Diminishing returns are the point: this curve is how you choose r,")
    print("  rather than picking a number and hoping.")

    # ---- figure -----------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    axes[0].hist(rmse.err, bins=40, color="#3987e5", alpha=0.85)
    axes[0].axvline(rmse.err.mean(), color="#d55181", lw=1.5, label="mean")
    axes[0].set_xlabel("RMSE")
    axes[0].set_ylabel("shapes")
    axes[0].set_title("Reconstruction error across the ensemble")
    axes[0].legend(fontsize=8)

    axes[1].loglog(range(1, r + 1), per_dim, "o-", ms=4, color="#199e70")
    axes[1].set_xlabel("dimensions retained")
    axes[1].set_ylabel("mean RMSE")
    axes[1].set_title("Error falls as r grows")
    axes[1].grid(True, which="both", alpha=0.3)

    # The worst-reconstructed shape, with the residual drawn as arrows.
    ax = axes[2]
    ax.plot(rmse.Xphys[:, 0], rmse.Xphys[:, 1], color="#444", lw=1.6,
            label="original")
    ax.plot(rmse.Xhat[:, 0], rmse.Xhat[:, 1], color="#e66767", lw=1.4,
            ls="--", label=f"rank-{r} reconstruction")
    step = max(1, rmse.Xphys.shape[0] // 40)
    ax.quiver(rmse.Xphys[::step, 0], rmse.Xphys[::step, 1],
              rmse.Diff[::step, 0], rmse.Diff[::step, 1],
              angles="xy", scale_units="xy", scale=1,
              color="#c98500", width=0.004)
    ax.set_aspect("equal")
    ax.set_title(f"Worst shape (index {rmse.i_err})\narrows show where the "
                 f"model misses")
    ax.legend(fontsize=8)
    path = sh.save_figure(fig, "g2image_09_reconstruction")

    sh.notice("Reconstruction is what makes a choice of r defensible rather "
              f"than arbitrary. Figure: {path.name}")


if __name__ == "__main__":
    main()
