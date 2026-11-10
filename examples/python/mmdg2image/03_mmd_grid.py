"""mmdG2Image step 3 — the two-sample test, over a grid.

MMD asks whether two sets of shapes are draws from the same distribution. It
embeds each sample in a reproducing-kernel Hilbert space, takes the distance
between the two mean embeddings, and calibrates it by **permutation**: reshuffle
the labels many times, recompute, and see where the observed statistic falls in
that null.

The reason `shapemmd` sweeps a grid rather than answering once is that the
answer can depend on the analysis choices -- the retained rank `r` and the
landmark count `n_re`. A test run at a single `(r, n_re)` cannot tell you whether
its verdict is robust or an artefact of the two numbers you happened to pick.

⚠ **This is what notebook 06 does not show.** It runs a 1x1 grid, which is
precisely the case that cannot produce a decision landscape (example 05).

Convention, and it is easy to invert by accident:
    rslt = 1  ->  FAIL TO REJECT the null (the ensembles look alike)
    rslt = 0  ->  REJECT (they differ)

Run:  python examples/python/mmdg2image/03_mmd_grid.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import _shared as sh  # noqa: E402
from evie.mmd import MMDParams, shapemmd  # noqa: E402

CHANNELS = ("Grassmannian (undulation)", "SPD (scaling)")


def main() -> None:
    sh.header("mmdg2image/03", "MMD over an (r, n_re) grid")

    X1, X2, (n1, n2) = sh.mmd_ensembles()
    print(f"  {n1}: {len(X1)}    {n2}: {len(X2)}\n")

    r_vals = [4, 8, 16] if not sh.FAST else [4, 8]
    nre_vals = [100, 200] if not sh.FAST else [80, 120]
    params = MMDParams(sig=-1, shuff=200, alpha=0.05, stnd=False, test="both")

    print(f"grid: r = {r_vals}, n_re = {nre_vals}")
    print(f"alpha = {params.alpha}, {params.shuff} permutations, "
          f"bandwidth by median heuristic (sig = -1)\n")

    # shapemmd narrates every cell; the table below is the readable version.
    with sh.quiet():
        MMD, rslt, tThresh, SST1, SST2, X0, U_r, wit1, wit2 = shapemmd(
            r_vals, nre_vals, X1, X2, params, "periodic")

    print(f"  MMD    {str(MMD.shape):16s}  (r, n_re, channel)")
    print(f"  rslt   {str(rslt.shape):16s}  1 = fail to reject, 0 = reject")
    print(f"  wit1   {str(np.shape(wit1)):16s}  per-shape witness, ensemble 1")
    print(f"  wit2   {str(np.shape(wit2)):16s}  per-shape witness, ensemble 2")

    for c, channel in enumerate(CHANNELS):
        print(f"\n{channel}")
        print(f"  {'':>6}" + "".join(f"{'n_re=' + str(n):>16}" for n in nre_vals))
        for i, r in enumerate(r_vals):
            cells = []
            for j in range(len(nre_vals)):
                stat, dec = MMD[i, j, c], rslt[i, j, c]
                if np.isnan(stat):
                    cells.append(f"{'infeasible':>16}")
                else:
                    verdict = "FTR" if dec == 1 else "reject"
                    cells.append(f"{stat:9.4f} {verdict:>6}")
            print(f"  r={r:<4d}" + "".join(cells))

    finite = ~np.isnan(rslt)
    n_rej = int((rslt[finite] == 0).sum())
    print(f"\n{n_rej} of {int(finite.sum())} feasible cells reject the null.")
    if n_rej == int(finite.sum()):
        print("  Unanimous across every (r, n_re) tried, which is what a robust")
        print("  finding looks like -- the verdict is not an artefact of the grid.")
    elif n_rej == 0:
        print("  No cell rejects. Note this is NOT evidence the ensembles are the")
        print("  same; failing to reject is not accepting.")
    else:
        print("  The grid DISAGREES with itself, and that is the useful outcome:")
        print("  the verdict depends on analysis choices, so report the landscape")
        print("  (example 05) rather than one cell.")

    # ---- figure -----------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for c, (ax, channel) in enumerate(zip(axes, CHANNELS)):
        im = ax.imshow(MMD[:, :, c], cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(nre_vals)), [str(n) for n in nre_vals])
        ax.set_yticks(range(len(r_vals)), [str(r) for r in r_vals])
        ax.set_xlabel("n_re")
        ax.set_ylabel("r")
        ax.set_title(channel)
        for i in range(len(r_vals)):
            for j in range(len(nre_vals)):
                if not np.isnan(rslt[i, j, c]):
                    ax.text(j, i, "o" if rslt[i, j, c] == 1 else "X",
                            ha="center", va="center", color="w", fontsize=13)
        fig.colorbar(im, ax=ax, label="MMD statistic")
    fig.suptitle("MMD across the grid.  o = fail to reject,  X = reject")
    path = sh.save_figure(fig, "mmd_03_grid")

    sh.notice("One cell is an opinion; a grid is a finding. "
              f"Figure: {path.name}")


if __name__ == "__main__":
    main()
