"""G2Image step 7 — what the principal modes actually look like.

A PGA mode is a direction in the tangent space at the mean. Walking along it
deforms the mean shape, and *watching* that deformation is the only way to say
what a mode means. "Mode 1 carries 40% of the variance" is a number; "mode 1
elongates the shape along one axis" is a finding.

Each mode is a column of `U_r`, unflattened to `(n_re, 2)` and pushed back onto
the manifold with `Gr_exp` at a range of amplitudes.

⚠ **`reshape(..., order='F')` is required.** `U_r` is column-major to match
MATLAB. Reshape it in C order and you get a scrambled curve that still plots
without error -- a wrong picture with no exception, which is the worst kind of
bug to ship in documentation.

Parity note: MATLAB has `matlab/Plots/plot_PGA_modes.m` for this. Python has no
twin, so this example builds it explicitly.

Run:  python examples/python/g2image/07_pga_modes.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import _shared as sh  # noqa: E402
from evie.grassmannian import Gr_PGA, Gr_exp, Gr_intrinsicmean  # noqa: E402


def main() -> None:
    sh.header("g2image/07", "Visualizing the principal geodesic modes")

    bnd, labels, _ = sh.segmented()
    sst = sh.sst_from(sh.srqd_result(bnd), labels)
    n_re = sst.Xstnd.shape[0]
    r = min(sh.PARAMS.r, sst.Xstnd.shape[2] - 1)

    X0 = Gr_intrinsicmean(sst.Xstnd, verbose=False)
    gr = Gr_PGA(X0, sst.Xstnd, r, verbose=False)
    sig = np.asarray(gr.Sigma).ravel()
    share = sig ** 2 / np.sum(sig ** 2)

    n_modes = min(4, r)
    amps = np.linspace(-1.0, 1.0, 5)
    print(f"showing the first {n_modes} of {r} modes, "
          f"amplitude {amps[0]:+.1f} to {amps[-1]:+.1f}\n")

    # Scale amplitudes by each mode's own singular value, so the walk covers a
    # comparable share of the variation that mode actually explains.
    fig, axes = plt.subplots(n_modes, 1, figsize=(9, 2.6 * n_modes),
                            squeeze=False)
    for m in range(n_modes):
        print(f"  mode {m + 1}: singular value {sig[m]:.4f}, "
              f"{share[m] * 100:5.1f}% of variance")
        # order='F' is load-bearing -- see the module docstring.
        direction = gr.U_r[:, m].reshape((n_re, 2), order="F")
        ax = axes[m, 0]
        for a, colour in zip(amps, plt.cm.coolwarm(np.linspace(0, 1, len(amps)))):
            Xa = Gr_exp(a * sig[m], X0, direction)
            ax.plot(Xa[:, 0], Xa[:, 1], color=colour, lw=1.2)
        ax.plot(X0[:, 0], X0[:, 1], "k--", lw=1.0, label="mean")
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"mode {m + 1} -- {share[m] * 100:.1f}% of variance",
                     fontsize=10)
        if m == 0:
            ax.legend(fontsize=8, loc="upper right")

    fig.suptitle("Walking along each principal geodesic direction\n"
                 "blue = negative amplitude, red = positive, dashed = the mean")
    path = sh.save_figure(fig, "g2image_07_pga_modes")

    print(f"\n  first {n_modes} modes together: "
          f"{share[:n_modes].sum() * 100:.1f}% of the variance")

    sh.notice("A mode is only interpretable once you watch it deform the mean. "
              f"Figure: {path.name}")


if __name__ == "__main__":
    main()
