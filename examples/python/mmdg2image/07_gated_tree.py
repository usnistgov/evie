"""mmdG2Image step 7 — the gated tree: not just WHETHER, but WHICH factor.

SRQD separated undulation from scaling, so a two-sample test can do better than
"these differ". The gated tree asks three questions in a fixed order:

  1. a **joint** gate on the product kernel, at the FULL alpha
  2. only if it fires, the two **marginals** at alpha/2 each (Bonferroni)
  3. the coupling channel `H_C` is **deduced by elimination**, never tested

That third point is the contribution. If the joint law differs but neither
marginal does, the difference has to live in how the two factors are *coupled* --
and you get that conclusion without ever computing a copula.

⚠ Three things that are easy to get wrong:

* **`alpha` is the TOTAL budget.** `gmmd` applies the alpha/2 split itself. Pass
  a pre-halved alpha and the marginals silently run at alpha/4.
* **The FTE leaf is a DISJUNCTION**, not a coupling verdict. "Failed to explain"
  means *either* genuine coupling *or* a marginal difference too small for the
  marginal tests to see. Reporting it as "the coupling differs" overclaims.
* **Attribution is CATEGORICAL.** Codes 0-4 are names, not magnitudes; never
  color them with a sequential colormap.

Run:  python examples/python/mmdg2image/07_gated_tree.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import _shared as sh  # noqa: E402
from evie.mmd import ATTRIBUTION_LABELS, MMDParams, gmmd, sst_tPCA  # noqa: E402

SEED = 0
ALPHA = 0.05


def synthetic(kind: str, n: int = 120, rng=None):
    """Two 3-D factor pairs (T, S) with a KNOWN relationship.

    Constructed rather than measured, because the point is to show the tree
    reaching each leaf -- which needs cases whose right answer is known.
    """
    rng = rng or np.random.default_rng(SEED)
    T1, S1 = rng.normal(size=(3, n)), rng.normal(size=(3, n))
    T2, S2 = rng.normal(size=(3, n)), rng.normal(size=(3, n))
    if kind == "identical":
        pass
    elif kind == "undulation shifted":
        T2 = T2 + 0.9
    elif kind == "scaling shifted":
        S2 = S2 + 0.9
    elif kind == "both shifted":
        T2, S2 = T2 + 0.9, S2 + 0.9
    elif kind == "pure coupling":
        # Identical marginals BY CONSTRUCTION; only the T-S correlation flips.
        z = rng.normal(size=(3, n))
        T1, S1 = z, z * 0.8 + rng.normal(size=(3, n)) * 0.6
        w = rng.normal(size=(3, n))
        T2, S2 = w, -w * 0.8 + rng.normal(size=(3, n)) * 0.6
    return T1, S1, T2, S2


def main() -> None:
    sh.header("mmdg2image/07", "The gated decision tree")

    print(f"alpha = {ALPHA} TOTAL; gmmd splits it to alpha/2 = {ALPHA / 2} for")
    print(f"the marginals itself. Do not pre-halve it.\n")
    print(f"  {'case':<22}{'leaf':<18}{'H':>3}{'passes':>8}   explanation")
    print(f"  {'-' * 78}")

    cases = ["identical", "undulation shifted", "scaling shifted",
             "both shifted", "pure coupling"]
    rows = []
    for kind in cases:
        T1, S1, T2, S2 = synthetic(kind)
        with sh.quiet():
            out = gmmd(T1, S1, T2, S2, alpha=ALPHA, shuff=200, seed=SEED,
                       verbose=False)
        rows.append((kind, out))
        print(f"  {kind:<22}{out['leaf']:<18}{out['H']:>3}{out['passes']:>8}"
              f"   {out['explanation'][:34]}")

    print("\n  `passes` is the number of calibration passes actually spent. The")
    print("  gate alone costs 1; reaching the marginals costs 3. A tree that")
    print("  stops early is cheaper, which is the point of gating.")

    # ---- the FTE leaf, stated carefully -----------------------------------
    fte = [k for k, o in rows if o["leaf"] == "FTE"]
    if fte:
        print(f"\n  '{fte[0]}' reached the FTE leaf: the joint gate fired and")
        print("  neither marginal did, so H_C = 0 was DEDUCED, not tested.")
        print("  NOTE: FTE is a disjunction. It means genuine coupling OR a marginal")
        print("  difference below the power of the marginal tests. Reporting it")
        print("  as 'the coupling differs' would overclaim.")
        print("\n  It is also seed-sensitive at the nominal rate: pure coupling")
        print("  has identical marginals by construction, so both marginal tests")
        print("  face a TRUE null and each false-positives about alpha/2 of the")
        print("  time. A single-seed FTE demonstration has roughly a 5% chance")
        print("  of not reproducing. Report across replicates, or state the seed.")

    # ---- attribution codes ------------------------------------------------
    print(f"\n  attribution codes (CATEGORICAL -- names, not magnitudes):")
    for code, label in sorted(ATTRIBUTION_LABELS.items()):
        print(f"    {code}  {label}")
    print("    -1  never visited (the gate did not fire)")

    # ---- on real ensembles ------------------------------------------------
    X1, X2, (n1, n2) = sh.mmd_ensembles()
    r = 8 if not sh.FAST else 4
    params = MMDParams(sig=-1, shuff=200, alpha=ALPHA, stnd=False, test="both")
    with sh.quiet():
        SST1, SST2, X0, U_r, P0, L_r = sst_tPCA(
            r, sh.PARAMS.n_re, X1, X2, params, "periodic")
        real = gmmd(SST1.gr_coords, SST1.spd_coords,
                    SST2.gr_coords, SST2.spd_coords, alpha=ALPHA, shuff=200,
                    seed=SEED, verbose=False)
    print(f"\n  on the real ensembles ({n1} vs {n2}):")
    print(f"    leaf {real['leaf']}   -- {real['explanation']}")

    # ---- figure -----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 4.2))
    labels = [k for k, _ in rows]
    # Color by the leaf STRING gmmd actually returns. Note `gmmd` reports
    # `explained` while the grid-level attribution code distinguishes
    # explained_t / explained_l / explained_both -- the scalar call says which
    # marginal in its `explanation`, not in the leaf name.
    leaves = [o["leaf"] for _, o in rows]
    # Categorical palette, deliberately NOT a sequential colormap: these encode
    # a name, and a gradient would imply an ordering that does not exist.
    palette = ["#3987e5", "#199e70", "#c98500", "#008300", "#d55181"]
    order = list(dict.fromkeys(leaves))
    colours = [palette[order.index(lf) % len(palette)] for lf in leaves]
    ax.bar(range(len(rows)), [1] * len(rows), color=colours)
    for i, (k, o) in enumerate(rows):
        ax.text(i, 0.5, o["leaf"], ha="center", va="center", color="w",
                fontsize=9, rotation=90)
    ax.set_xticks(range(len(rows)), labels, rotation=20, ha="right", fontsize=8)
    ax.set_yticks([])
    ax.set_title("Each constructed case reaches its own leaf\n"
                 "(colors are categorical -- they encode a name, not a size)")
    path = sh.save_figure(fig, "mmd_07_gated_tree")

    sh.notice("The tree says WHICH factor differs, and deduces the third "
              f"channel rather than testing it. Figure: {path.name}")


if __name__ == "__main__":
    main()
