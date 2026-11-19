"""G2Image step 8 — the other factor: SPD scaling.

SRQD split each shape into undulation (`Xstnd`) and scaling (`P`). Steps 4-7
analyzed the undulation on a Grassmannian. `P` needs its own treatment, because
symmetric positive-definite matrices also form a curved space -- averaging them
entrywise can even leave the cone -- so it gets its own mean, its own log/exp
pair, and its own PGA.

Three conventions worth seeing:

* **The coordinates are normal coordinates.** `SPD_PGA` whitens each log map
  by the mean, P0^(-1/2), and vectorizes it with `spd_svec` (off-diagonals
  times sqrt 2), so the length of a shape's coordinate vector is its geodesic
  distance from the mean, `dist_SPD(P0, P)`.  That radius is `dSPD`.
* **Three coordinates, whatever the Grassmannian `r`.** A 2x2 SPD matrix has
  3 degrees of freedom, so the tangent space is 3-dimensional and `SPD_PGA` is
  called with `r = 3`.
* **The SPD factor is deliberately full-rank.** There is no nuisance direction
  in a 3-dimensional tangent space to drop, so unlike the Grassmannian side
  there is no model-order choice to make here.

Run:  python examples/python/g2image/08_spd_pga.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import _shared as sh  # noqa: E402
from evie.spd import (  # noqa: E402
    SPD_PGA, SPD_exp, SPD_intrinsicmean, SPD_log, dist_SPD,
)

SPD_DIM = 3   # d(d+1)/2 for d = 2


def main() -> None:
    sh.header("g2image/08", "SPD PGA -- the scaling factor")

    bnd, labels, _ = sh.segmented()
    res = sh.srqd_result(bnd)
    P = res.P
    N = P.shape[2]

    P0 = SPD_intrinsicmean(P)
    spd = SPD_PGA(P0, P, SPD_DIM, verbose=False)

    print(f"{N} SPD matrices, each {P.shape[0]}x{P.shape[1]}\n")
    print(f"  intrinsic mean P0:\n{np.array2string(P0, prefix='    ')}")
    print(f"\n  spd_coords  {str(spd.spd_coords.shape):12s}  "
          f"{SPD_DIM} coordinates per shape")
    print(f"  d(d+1)/2 = {SPD_DIM} for d = 2 -- the SPD tangent space is")
    print(f"  3-dimensional, so r = 3 here regardless of the Grassmannian r.")

    # ---- log/exp round trip, the SPD analog of example 05 ---------------
    # SPD_exp takes (t, P, S) -- the same walk-a-fraction-along form as Gr_exp,
    # so t = 1 lands on the original point.
    i = N // 2
    V = SPD_log(P0, P[:, :, i])
    back = SPD_exp(1.0, P0, V)
    err = np.abs(back - P[:, :, i]).max()
    print(f"\nlog/exp round trip on shape {i}: error {err:.3e}")

    # ---- normal coordinates: the radius is the distance --------------------
    radius = np.linalg.norm(spd.spd_coords, axis=0)
    gap = np.abs(radius - dist_SPD(P0, P)).max()
    print(f"\nnormal coordinates: |spd_coords| against dist_SPD(P0, P), "
          f"max gap {gap:.3e}")
    print("  The length of a shape's SPD coordinates IS its geodesic distance")
    print("  from the mean. That is what makes them normal coordinates, and it")
    print("  is why dSPD = |spd_coords| is a distance and not just a norm.")

    # ---- why the intrinsic mean, not the entrywise one --------------------
    naive = P.mean(axis=2)
    print(f"\nentrywise mean vs intrinsic mean:")
    print(f"  entrywise  det = {np.linalg.det(naive):10.4f}")
    print(f"  intrinsic  det = {np.linalg.det(P0):10.4f}")
    print(f"  Frobenius gap  = {np.linalg.norm(naive - P0):10.4f}")
    print("  Both are positive-definite here, but they are different matrices,")
    print("  and only the intrinsic one is a mean in the geometry P lives in.")

    # ---- figure -----------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    axes[0].scatter(spd.spd_coords[0], spd.spd_coords[1], s=10, alpha=0.5, color="#199e70")
    axes[0].set_xlabel("SPD coordinate 1")
    axes[0].set_ylabel("SPD coordinate 2")
    axes[0].set_title("Shapes in SPD normal coordinates")
    axes[0].grid(alpha=0.3)

    ev = res.evals
    axes[1].scatter(ev[:, 0], ev[:, 1], s=10, alpha=0.5, color="#3987e5")
    lim = [ev.min() * 0.9, ev.max() * 1.1]
    axes[1].plot(lim, lim, "k--", lw=1)
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("eigenvalue 1")
    axes[1].set_ylabel("eigenvalue 2")
    axes[1].set_title("Eigenvalues of P\n(dashed = isotropic)")

    # Each P as an ellipse: the unit circle under that scaling.
    theta = np.linspace(0, 2 * np.pi, 100)
    circle = np.column_stack([np.cos(theta), np.sin(theta)])
    for k in np.linspace(0, N - 1, 40).astype(int):
        e = circle @ P[:, :, k]
        axes[2].plot(e[:, 0], e[:, 1], color="#c98500", lw=0.7, alpha=0.5)
    e0 = circle @ P0
    axes[2].plot(e0[:, 0], e0[:, 1], color="#d55181", lw=2.5, label="mean P0")
    axes[2].set_aspect("equal")
    axes[2].set_title("What P does: the unit circle, scaled")
    axes[2].legend(fontsize=8)
    path = sh.save_figure(fig, "g2image_08_spd")

    sh.notice("SPD is the size-and-elongation factor, analyzed in its own "
              f"geometry. Figure: {path.name}")


if __name__ == "__main__":
    main()
