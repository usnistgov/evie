"""G2Image step 4 — the intrinsic (Karcher) mean shape.

The standardized shapes are points on a Grassmannian, which is curved. You
cannot average them by adding coordinates and dividing: the arithmetic mean of
points on a sphere is not on the sphere. The Karcher mean is the point that
minimizes the sum of squared *geodesic* distances, found by iterating

    move to the tangent space at the current guess -> average there -> step back

and it is the anchor for everything after it. Every distance the pipeline
reports is measured from this point, so if it has not converged, nothing
downstream means anything.

The convergence history is printed rather than hidden, because watching
`||V||_F` fall by orders of magnitude per iteration is the evidence that it
converged -- not the absence of an error message.

Run:  python examples/python/g2image/04_grassmannian_mean.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import _shared as sh  # noqa: E402
from evie.grassmannian import Gr_intrinsicmean  # noqa: E402


def main() -> None:
    sh.header("g2image/04", "Grassmannian intrinsic (Karcher) mean")

    bnd, labels, _ = sh.segmented()
    sst = sh.sst_from(sh.srqd_result(bnd), labels)
    Xstnd = sst.Xstnd
    n_re, d, N = Xstnd.shape

    print(f"ensemble: {N} shapes, each a {n_re}x{d} point on Gr({d}, {n_re})\n")

    X0, history = Gr_intrinsicmean(Xstnd, verbose=False, return_history=True)

    print("Karcher iteration -- the norm of the mean tangent vector:")
    for i, v in enumerate(history, 1):
        drop = f"  ({history[i - 2] / v:>8.1f}x)" if i > 1 and v > 0 else ""
        print(f"  iter {i:2d}   ||V||_F = {v:.6e}{drop}")
    print(f"\nconverged in {len(history)} iterations to {history[-1]:.2e}")
    print("  Each step shrinks the residual by orders of magnitude. That is what")
    print("  convergence looks like; a flat history would mean it had stalled.")

    print(f"\nmean shape X0: {X0.shape}")

    # The arithmetic mean is NOT the intrinsic mean, and the gap is the point.
    euclid = Xstnd.mean(axis=2)
    euclid_q, _ = np.linalg.qr(euclid)      # nearest point with orthonormal cols
    gap = np.linalg.norm(euclid_q - X0)
    print(f"\ndistance from the naive coordinate-wise mean: {gap:.4f}")
    print("  Averaging coordinates does not respect the manifold. On a curved")
    print("  space the honest mean is the one defined by geodesic distance.")

    # ---- figure -----------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    idx = np.linspace(0, N - 1, min(60, N)).astype(int)
    for i in idx:
        axes[0].plot(Xstnd[:, 0, i], Xstnd[:, 1, i], color="#bbb", lw=0.5,
                     alpha=0.6)
    axes[0].plot(X0[:, 0], X0[:, 1], color="#d55181", lw=2.5,
                 label="intrinsic mean")
    axes[0].set_aspect("equal")
    axes[0].set_title(f"{len(idx)} standardized shapes and their Karcher mean")
    axes[0].legend()

    axes[1].semilogy(range(1, len(history) + 1), history, "o-", color="#3987e5")
    axes[1].set_xlabel("iteration")
    axes[1].set_ylabel(r"$\|V\|_F$")
    axes[1].set_title("Convergence of the Karcher iteration")
    axes[1].grid(True, which="both", alpha=0.3)
    path = sh.save_figure(fig, "g2image_04_karcher_mean")

    sh.notice("Every distance the pipeline reports is measured from this point. "
              f"Figure: {path.name}")


if __name__ == "__main__":
    main()
