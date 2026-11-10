"""G2Image step 3 — SRQD, the separable shape tensor decomposition.

SRQD factors every curve into parts that answer different questions:

    Xre  =  Xstnd . P . R^T  +  b

  * `b`      translation      -- where the shape is
  * `R`      rotation         -- how it is oriented
  * `P`      2x2 SPD matrix   -- its size and anisotropic scaling
  * `Xstnd`  standardised     -- its *undulation*, with location, scale and
                                rotation all divided out

Note the rotation is a separate factor, not folded into `P`. `P` is symmetric
positive-definite and carries only stretch; `R` carries only orientation. That
is why `sst_approx` has to run a Procrustes match when it rebuilds a physical
shape -- `Xstnd . P` alone is correct only up to a rotation.

That separation is the whole point of the method. Two shapes can differ because
one is bigger (`P`) or because one is wigglier (`Xstnd`), and those are not the
same finding. Downstream, `Xstnd` lives on a Grassmannian and `P` on the SPD
cone, and they are analysed as two factors of one product manifold.

Run:  python examples/python/g2image/03_srqd.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import _shared as sh  # noqa: E402


def main() -> None:
    sh.header("g2image/03", "SRQD -- separating undulation from scaling")

    bnd, labels, _ = sh.segmented()
    res = sh.srqd_result(bnd)
    N = res.Xstnd.shape[2]

    print(f"input  : {len(bnd)} curves of varying length")
    print(f"n_re   : {sh.PARAMS.n_re} landmarks each\n")
    print(f"  Xre    {str(res.Xre.shape):18s}  reparameterised, still physical")
    print(f"  Xstnd  {str(res.Xstnd.shape):18s}  standardised (the Grassmannian part)")
    print(f"  P      {str(res.P.shape):18s}  2x2 SPD scaling per shape")
    print(f"  R      {str(res.R.shape):18s}  rotation per shape")
    print(f"  b      {str(res.b.shape):18s}  translation per shape")
    print(f"  evals  {str(res.evals.shape):18s}  eigenvalues of P per shape")

    # ---- the decomposition actually reconstructs the input ----------------
    # Checked over the WHOLE ensemble, not one lucky shape.
    errs = np.array([
        np.abs(res.Xstnd[:, :, i] @ res.P[:, :, i] @ res.R[:, :, i].T
               + res.b[i] - res.Xre[:, :, i]).max()
        for i in range(N)
    ])
    print(f"\nXre = Xstnd . P . R^T + b   worst error over all {N} shapes: "
          f"{errs.max():.2e}")
    print("  The factorisation is exact -- it loses nothing, it only sorts.")

    # Rotation is a genuine factor, not decoration. Dropping R^T has to be
    # judged over the ensemble: shape 0 is the Procrustes REFERENCE, so its R
    # is the identity and it alone would suggest R does not matter.
    no_rot = np.array([
        np.abs(res.Xstnd[:, :, i] @ res.P[:, :, i] + res.b[i]
               - res.Xre[:, :, i]).max()
        for i in range(N)
    ])
    angles = np.degrees(np.arctan2(res.R[1, 0, :], res.R[0, 0, :]))
    print(f"\ndrop the R^T and the error becomes image-scale:")
    print(f"  median {np.median(no_rot):.1f}   worst {no_rot.max():.1f} pixels")
    print(f"  shape 0 is the reference, so R = I there and its error stays "
          f"{no_rot[0]:.1e}")
    print(f"  rotation angles span {angles.min():.0f} to {angles.max():.0f} "
          f"degrees across the ensemble")

    # ---- what P says ------------------------------------------------------
    ratio = res.evals[:, 0] / np.maximum(res.evals[:, 1], 1e-15)
    ratio = np.where(ratio < 1, 1 / ratio, ratio)     # major/minor, >= 1
    print(f"\nanisotropy (major/minor eigenvalue of P):")
    print(f"  min {ratio.min():.2f}   median {np.median(ratio):.2f}"
          f"   max {ratio.max():.2f}")
    print(f"  {(ratio > 2).sum()} of {N} shapes are more than 2:1 elongated")
    print("  A perfectly isotropic shape sits at 1.0; P is where that lives,")
    print("  which is exactly why it is NOT mixed into the undulation factor.")

    # ---- figures ----------------------------------------------------------
    fig, axes = plt.subplots(2, 5, figsize=(15, 6.4))
    idx = np.linspace(0, N - 1, 5).astype(int)
    for j, i in enumerate(idx):
        axes[0, j].plot(res.Xre[:, 0, i], res.Xre[:, 1, i], color="#888", lw=1)
        axes[0, j].set_title(f"shape {i} -- physical", fontsize=9)
        axes[1, j].plot(res.Xstnd[:, 0, i], res.Xstnd[:, 1, i],
                        color="#6ea262", lw=1)
        axes[1, j].set_title("standardised", fontsize=9)
        for ax in (axes[0, j], axes[1, j]):
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("Top: as segmented.  Bottom: after SRQD -- location, scale and "
                 "rotation removed, undulation kept")
    sh.save_figure(fig, "g2image_03_srqd_shapes")

    fig, ax = plt.subplots(figsize=(6.4, 5))
    ax.loglog(res.evals[:, 0], res.evals[:, 1], "o", ms=4, alpha=0.5,
              color="#3987e5")
    lim = [res.evals.min() * 0.8, res.evals.max() * 1.2]
    ax.plot(lim, lim, "k--", lw=1, label="isotropic (equal eigenvalues)")
    ax.set_xlabel("first eigenvalue of P")
    ax.set_ylabel("second eigenvalue of P")
    ax.set_title("Anisotropy of the SPD factor\ndistance from the dashed line "
                 "is elongation")
    ax.legend()
    path = sh.save_figure(fig, "g2image_03_eigenvalues")

    sh.notice("Xstnd carries undulation, P carries scaling. Keeping them apart "
              f"is what lets a result say WHICH one differs. Figure: {path.name}")


if __name__ == "__main__":
    main()
