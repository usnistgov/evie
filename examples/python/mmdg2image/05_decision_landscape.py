"""mmdG2Image step 5 — the decision landscape and its ambiguity measure.

A grid of verdicts raises an obvious question: what if the cells disagree? The
decision landscape answers it quantitatively. For each retained rank `r` it
pools the outcomes across `n_re` into

    P(accept),  P(reject),  and  ambiguity = 4 . P(accept) . P(reject)

That ambiguity is a parabola peaking at **1 when the grid is split exactly
50/50** and falling to **0 when every cell agrees**, either way. It is not a
measure of how *different* the ensembles are -- it measures how much the answer
depends on the analysis choices, which is a different and often more important
thing to report.

A landscape needs a real grid: **at least 2 values of `r` and 2 of `n_re`**. With
a 1x1 grid there is nothing to aggregate, which is why notebook 06 cannot
produce one.

⚠ Convention: `rslt = 1` is fail-to-reject (accept), `rslt = 0` is reject.
Circles mark accept, crosses mark reject, in both languages.

Run:  python examples/python/mmdg2image/05_decision_landscape.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import _shared as sh  # noqa: E402
from evie.mmd import MMDParams, decision_land, shapemmd  # noqa: E402
from evie.plots import plot_decision  # noqa: E402

CHANNELS = ("Grassmannian", "SPD")


def main() -> None:
    sh.header("mmdg2image/05", "Decision landscapes and ambiguity")

    X1, X2, (n1, n2) = sh.mmd_ensembles()

    r_vals = [2, 4, 8, 16] if not sh.FAST else [2, 4, 8]
    nre_vals = [80, 120, 200] if not sh.FAST else [60, 100]
    params = MMDParams(sig=-1, shuff=150, alpha=0.05, stnd=False, test="both")

    print(f"  {n1}: {len(X1)}   {n2}: {len(X2)}")
    print(f"  grid {len(r_vals)} x {len(nre_vals)} = "
          f"{len(r_vals) * len(nre_vals)} cells per channel\n")

    with sh.quiet():
        MMD, rslt, tThresh, *_ = shapemmd(r_vals, nre_vals, X1, X2, params,
                                          "periodic")

    land = decision_land(np.asarray(r_vals), np.asarray(nre_vals), MMD, rslt)
    print(f"  ambig      {str(land.ambig.shape):12s}  (r, channel)")
    print(f"  pr_accept  {str(land.pr_accept.shape):12s}")
    print(f"  pr_reject  {str(land.pr_reject.shape):12s}\n")

    for c, channel in enumerate(CHANNELS):
        print(f"{channel}")
        print(f"  {'r':>5}{'P(accept)':>12}{'P(reject)':>12}{'ambiguity':>12}"
              f"   verdicts across n_re")
        for i, r in enumerate(r_vals):
            marks = "".join(
                "?" if np.isnan(rslt[i, j, c]) else
                ("o" if rslt[i, j, c] == 1 else "X")
                for j in range(len(nre_vals)))
            print(f"  {r:5d}{land.pr_accept[i, c]:12.3f}"
                  f"{land.pr_reject[i, c]:12.3f}{land.ambig[i, c]:12.3f}"
                  f"   {marks}")
        peak = int(np.nanargmax(land.ambig[:, c]))
        if land.ambig[peak, c] > 0:
            print(f"  most ambiguous at r = {r_vals[peak]} "
                  f"(ambiguity {land.ambig[peak, c]:.3f})")
        else:
            print("  ambiguity is 0 at every r: for each r, the n_re values agree")

        # ⚠ Whether the ROWS agree with each other is a separate question, and
        # this statistic cannot see it.
        row_votes = {tuple(rslt[i, :, c]) for i in range(len(r_vals))
                     if not np.isnan(rslt[i, 0, c])}
        rows = np.array([np.nanmean(rslt[i, :, c]) for i in range(len(r_vals))])
        if len(row_votes) > 1:
            flip = [r_vals[i] for i in range(len(r_vals))
                    if rows[i] != rows[0]]
            print(f"  WARNING: the ROWS disagree; the verdict changes at r = "
                  f"{flip[0]}.")
        print()

    print("  Ambiguity is computed ACROSS n_re AT FIXED r. It is 0 when a row")
    print("  is unanimous and 1 when a row splits 50/50, and it says how much")
    print("  the verdict depended on the landmark count.")
    print()
    print("  NOTE: it is blind to disagreement BETWEEN rows, by construction. Above,")
    print("  the Grassmannian channel accepts at r = 2 and rejects for every")
    print("  larger r, while reporting ambiguity 0 throughout -- because each")
    print("  row really is internally unanimous. Read the whole landscape; a")
    print("  single ambiguity number is not a summary of the grid.")
    print()
    print("  The r = 2 row is also a reminder that too few retained modes is")
    print("  not a neutral choice: at r = 2 the model cannot represent enough")
    print("  of the shape variation to see a difference that is really there.")

    # ---- figure -----------------------------------------------------------
    figs = plot_decision(np.asarray(r_vals), np.asarray(nre_vals), MMD, rslt)
    path = sh.save_figure(figs, "mmd_05_decision_landscape")

    sh.notice("A landscape reports how much the verdict depended on choices "
              f"you made. Figure: {path.name}")


if __name__ == "__main__":
    main()
