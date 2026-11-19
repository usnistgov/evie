"""G2Image step 6 — Principal Geodesic Analysis, and the cut locus.

PGA is PCA done in the tangent space at the intrinsic mean: log-map every shape,
find the directions carrying the most variance, keep `r` of them. Each shape
then has `r` normal coordinates `T[:, i]` instead of `n_re x 2` landmarks
(`T` is the field `gr_coords` of the PGA result and of the SST).

Two things here are easy to get wrong, and both are load-bearing.

**1. `||T||` is a MODEL radius, not a distance.** `T = U_r' . Delta` keeps only
the `r` retained directions, so its norm under-reports how far a shape really
is. That is by design: choosing `r` *is* the claim that the retained modes carry
the structure, and `SST.dGr = ||SST.gr_coords||` should move when you change
`r`.

**2. The cut-locus test must use the FULL-rank distance.** Beyond a geodesic
distance of pi/4 -- the convexity radius of the Grassmannian -- the Karcher mean
is no longer guaranteed unique, so shapes past it can be removed. If that test
used `||T||` it would under-prune at low `r`, and the guarantee would quietly
depend on an analysis knob. `PGAResult.dist` is the full-rank distance and is
what the test uses.

This example shows the gap between the two numbers directly.

Run:  python examples/python/g2image/06_grassmannian_pga.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import _shared as sh  # noqa: E402
from evie.grassmannian import Gr_PGA, Gr_intrinsicmean  # noqa: E402

CUT_RADIUS = np.pi / 4


def main() -> None:
    sh.header("g2image/06", "Grassmannian PGA and the cut locus")

    bnd, labels, _ = sh.segmented()
    sst = sh.sst_from(sh.srqd_result(bnd), labels)
    N = sst.Xstnd.shape[2]
    r = min(sh.PARAMS.r, N - 1)

    X0 = Gr_intrinsicmean(sst.Xstnd, verbose=False)
    gr = Gr_PGA(X0, sst.Xstnd, r, verbose=False)

    print(f"{N} shapes -> PGA with r = {r}\n")
    print(f"  U_r    {str(gr.U_r.shape):16s}  orthonormal tangent basis")
    print(f"  Sigma  {str(np.shape(gr.Sigma)):16s}  singular values (variance)")
    print(f"  T = gr_coords  {str(gr.gr_coords.shape):16s}  "
          f"normal coordinates per shape")
    print(f"  dist   {str(np.shape(gr.dist)):16s}  FULL-rank geodesic distance")

    sig = np.asarray(gr.Sigma).ravel()
    frac = np.cumsum(sig ** 2) / np.sum(sig ** 2)
    k90 = int(np.searchsorted(frac, 0.90)) + 1
    print(f"\n{k90} of {r} modes carry 90% of the variance")

    # ---- the projected norm is NOT the distance ---------------------------
    proj = np.linalg.norm(gr.gr_coords, axis=0)
    full = np.asarray(gr.dist)
    print("\n||T|| (model radius) vs ||Delta|| (true geodesic distance):")
    print(f"  {'quantity':<22}{'min':>9}{'median':>11}{'max':>11}")
    print(f"  {'||T||  rank-' + str(r):<22}{proj.min():9.4f}"
          f"{np.median(proj):11.4f}{proj.max():11.4f}")
    print(f"  {'||Delta||  full rank':<22}{full.min():9.4f}"
          f"{np.median(full):11.4f}{full.max():11.4f}")
    print(f"\n  ||T|| <= ||Delta|| always: {bool(np.all(proj <= full + 1e-9))}")
    print(f"  worst under-report: {np.max(full - proj):.4f}")

    beyond_true = int((full > CUT_RADIUS).sum())
    beyond_proj = int((proj > CUT_RADIUS).sum())
    print(f"\nshapes past the pi/4 convexity radius ({CUT_RADIUS:.4f}):")
    print(f"  by the true distance : {beyond_true}")
    print(f"  by ||T|| at r = {r:<3d}  : {beyond_proj}"
          f"   <- this is why the cut test must not use ||T||")

    # ---- cut in action ----------------------------------------------------
    if beyond_true:
        gr_cut = Gr_PGA(X0, sst, r, verbose=False, cut=True)
        kept = int(np.sum(gr_cut.kept))
        print(f"\ncut=True removed {N - kept} shape(s); {kept} remain")
        print("  `kept` is a mask over the ORIGINAL samples -- without it you")
        print("  cannot map the new columns of T back to the shapes they came")
        print("  from, and a silent misalignment is the worst kind.")
    else:
        print(f"\nNo shape exceeds pi/4 in this ensemble, so cut=True would "
              f"remove nothing.\n  Reporting that is the useful outcome: the "
              f"model is valid everywhere here.")

    # ---- figure -----------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    axes[0].semilogy(range(1, len(sig) + 1), sig, "o-", ms=4, color="#3987e5")
    axes[0].set_xlabel("mode")
    axes[0].set_ylabel("singular value")
    axes[0].set_title("PGA spectrum")
    axes[0].grid(alpha=0.3)

    axes[1].plot(frac, "o-", ms=4, color="#199e70")
    axes[1].axhline(0.9, ls="--", c="k", lw=1)
    axes[1].set_xlabel("modes retained")
    axes[1].set_ylabel("cumulative variance")
    axes[1].set_title(f"90% reached at {k90} modes")
    axes[1].grid(alpha=0.3)

    axes[2].scatter(full, proj, s=10, alpha=0.5, color="#c98500")
    lim = [0, max(full.max(), proj.max()) * 1.05]
    axes[2].plot(lim, lim, "k--", lw=1, label="equal")
    axes[2].axvline(CUT_RADIUS, color="#e66767", lw=1.2,
                    label=r"$\pi/4$ convexity radius")
    axes[2].set_xlabel(r"$\|\Delta\|$  full-rank distance")
    axes[2].set_ylabel(fr"$\|T\|$  rank-{r} model radius")
    axes[2].set_title("The gap is the modes PGA discarded")
    axes[2].legend(fontsize=8)
    path = sh.save_figure(fig, "g2image_06_pga")

    sh.notice("||T|| answers 'how far in the model I chose'; ||Delta|| answers "
              f"'is the model valid here'. Figure: {path.name}")


if __name__ == "__main__":
    main()
