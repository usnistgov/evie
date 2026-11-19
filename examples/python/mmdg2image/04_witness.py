"""mmdG2Image step 4 — the witness function: WHICH shapes drive the verdict.

A p-value says the two ensembles differ. It does not say *how*, and it certainly
does not point at a shape. The witness function does: it is the RKHS function
that maximally separates the two mean embeddings, evaluated at each sample. Its
sign says which ensemble a shape looks like; its magnitude says how strongly.

This is the step that turns a hypothesis test into something a domain expert can
argue with. "The distributions differ, p = 0.005" invites trust. "These eleven
shapes are what makes them differ, here they are" invites a scientist to look at
them and say whether the difference is real or an artifact of segmentation.

⚠ **No shipped example of this existed.** Notebook 06 unpacks `wit1`/`wit2` from
`shapemmd` and then never uses them.

Run:  python examples/python/mmdg2image/04_witness.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import _shared as sh  # noqa: E402
from evie.mmd import MMDParams, shapemmd  # noqa: E402
from evie.planar_curves import sst_approx  # noqa: E402
from evie.plots import plot_witness_hist, plot_witness_shapes  # noqa: E402


def main() -> None:
    sh.header("mmdg2image/04", "Witness functions -- which shapes drive it")

    X1, X2, (n1, n2) = sh.mmd_ensembles()
    r = 8 if not sh.FAST else 4
    n_re = sh.PARAMS.n_re
    params = MMDParams(sig=-1, shuff=200, alpha=0.05, stnd=False, test="both")

    with sh.quiet():
        MMD, rslt, tThresh, SST1, SST2, X0, U_r, wit1, wit2 = shapemmd(
            [r], [n_re], X1, X2, params, "periodic")

    wit1, wit2 = np.asarray(wit1), np.asarray(wit2)
    print(f"  {n1}: {len(X1)} shapes   {n2}: {len(X2)} shapes")
    print(f"  witness arrays: wit1 {wit1.shape}, wit2 {wit2.shape}"
          f"   (one column per channel)\n")

    for c, channel in enumerate(("Grassmannian", "SPD")):
        w1, w2 = wit1[:, c], wit2[:, c]
        dec = "reject" if rslt[0, 0, c] == 0 else "fail to reject"
        print(f"{channel} channel -- MMD = {MMD[0, 0, c]:.4f} ({dec})")
        print(f"  {n1:<10} witness  mean {w1.mean():+.4f}   "
              f"range [{w1.min():+.4f}, {w1.max():+.4f}]")
        print(f"  {n2:<10} witness  mean {w2.mean():+.4f}   "
              f"range [{w2.min():+.4f}, {w2.max():+.4f}]")

        # ⚠ What separates the ensembles is the SHIFT between the two witness
        # distributions, not the sign of either one. Both means here are
        # negative; reading "positive means ensemble 1" off an absolute sign
        # would report a failure that is not there. Compare them to each other.
        shift = float(w1.mean() - w2.mean())
        pooled = float(np.std(np.concatenate([w1, w2])))
        print(f"  shift between the two means: {shift:+.4f}  "
              f"({shift / max(pooled, 1e-12):+.2f} pooled SDs)")
        # A threshold midway between the means, and how well it separates.
        cut = 0.5 * (w1.mean() + w2.mean())
        acc = 0.5 * (float(np.mean(w1 > cut)) + float(np.mean(w2 <= cut)))
        print(f"  splitting at the midpoint classifies {acc * 100:.0f}% "
              f"correctly (50% = chance)")

        k = min(3, len(w1))
        top1 = np.argsort(-np.abs(w1))[:k]
        top2 = np.argsort(-np.abs(w2))[:k]
        print(f"  most influential {n1}: indices {top1.tolist()} "
              f"(|w| up to {np.abs(w1).max():.4f})")
        print(f"  most influential {n2}: indices {top2.tolist()} "
              f"(|w| up to {np.abs(w2).max():.4f})")
        print()

    print("  Those indices are into the ORIGINAL per-ensemble order, so they")
    print("  name specific curves you can go and look at. That is the whole")
    print("  point: a witness turns a p-value into a list of exhibits.")

    # ---- figures ----------------------------------------------------------
    SST1 = sst_approx(SST1, X0, U_r)
    SST2 = sst_approx(SST2, X0, U_r)

    figs = plot_witness_shapes(SST1, SST2, wit1, wit2, test="both",
                               lbl=[n1, n2])
    sh.save_figure(figs, "mmd_04_witness_shapes")

    figs = plot_witness_hist(wit1, wit2, "both", [n1, n2])
    path = sh.save_figure(figs, "mmd_04_witness_hist")

    sh.notice("A p-value says THAT they differ; the witness says WHICH shapes "
              f"and lets an expert disagree. Figure: {path.name}")


if __name__ == "__main__":
    main()
