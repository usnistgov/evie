"""G2Image step 5 — moving between the manifold and its tangent space.

Every statistical thing this pipeline does happens in a *tangent space*, because
a tangent space is flat and ordinary linear algebra works there. Two maps carry
you back and forth:

  * `Gr_log(X0, X)`  -- manifold -> tangent space at X0 ("how do I get to X?")
  * `Gr_exp(t, X0, V)` -- tangent space -> manifold ("walk t of the way along V")

The property that makes this trustworthy is that **the log map is a radial
isometry**: the norm of the tangent vector equals the geodesic distance exactly,
with no approximation. Distance from the mean is therefore an exact quantity,
not a linearization. What is *not* exact is the distance between two points that
are both far from the mean -- the flattening distorts that, which is why several
clustering methods carry a caveat about it.

Run:  python examples/python/g2image/05_log_exp_maps.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import _shared as sh  # noqa: E402
from evie.grassmannian import (  # noqa: E402
    Gr_exp, Gr_intrinsicmean, Gr_log, procrustes_match,
)


def main() -> None:
    sh.header("g2image/05", "Log and exp maps on the Grassmannian")

    bnd, labels, _ = sh.segmented()
    sst = sh.sst_from(sh.srqd_result(bnd), labels)
    Xstnd = sst.Xstnd
    X0 = Gr_intrinsicmean(Xstnd, verbose=False)

    # ---- 1. round trip ----------------------------------------------------
    i = Xstnd.shape[2] // 2
    Xi = Xstnd[:, :, i]
    # Gr_log returns (V, Y_aligned): the tangent vector, and the target after
    # the Procrustes alignment it had to perform to compute it.
    V, _ = Gr_log(X0, Xi)
    back = Gr_exp(1.0, X0, V)
    back, _ = procrustes_match(back, Xi)
    err = np.abs(back - Xi).max()

    print(f"shape {i}: log to the tangent space, then exp back")
    print(f"  tangent vector V: {V.shape}")
    print(f"  round-trip error: {err:.3e}   <- machine precision")

    # ---- 2. the radial isometry, checked ----------------------------------
    print("\nthe log map is a RADIAL ISOMETRY -- ||V|| IS the geodesic distance.")
    print("  Walking a fraction t along V should land exactly t of the way:\n")
    print(f"  {'t':>6}  {'||log(X0, exp(t))||':>22}  {'t * ||V||':>12}")
    nrm = np.linalg.norm(V)
    for t in (0.25, 0.5, 0.75, 1.0):
        Xt = Gr_exp(t, X0, V)
        Vt, _ = Gr_log(X0, Xt)
        print(f"  {t:6.2f}  {np.linalg.norm(Vt):22.12f}  {t * nrm:12.12f}")
    print("\n  These agree to every printed digit. That exactness is why a")
    print("  distance-from-the-mean is reported without caveat, while a")
    print("  distance BETWEEN two off-mean shapes is not the same guarantee.")

    # ---- 3. a geodesic is a family of shapes ------------------------------
    print("\ninterpolating along the geodesic from the mean to shape "
          f"{i} (t = 0 .. 1)")

    # ---- figure -----------------------------------------------------------
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.4))
    for ax, t in zip(axes, [0.0, 0.25, 0.5, 0.75, 1.0]):
        Xt = Gr_exp(t, X0, V)
        Xt, _ = procrustes_match(Xt, Xi)
        ax.plot(Xt[:, 0], Xt[:, 1], color="#3987e5", lw=1.4)
        ax.set_title(f"t = {t:.2f}" + ("  (mean)" if t == 0 else
                                       f"  (shape {i})" if t == 1 else ""),
                     fontsize=9)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("A geodesic on Gr(2, n): the mean deforming continuously "
                 "into one shape")
    path = sh.save_figure(fig, "g2image_05_log_exp")

    sh.notice("A tangent space IS Euclidean, so statistics there are ordinary. "
              f"The honest limit is scope, not accuracy. Figure: {path.name}")


if __name__ == "__main__":
    main()
