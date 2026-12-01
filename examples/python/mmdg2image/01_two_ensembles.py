"""mmdG2Image step 1 — two ensembles, and why exactly two.

A two-sample test compares two populations, so the dataset has to say which
shapes belong to which. The convention is that **subdirectory names are ensemble
labels**, and it is deliberately rigid:

* **Exactly two groups** are inferred automatically. Three or more raises rather
  than silently taking the first two -- the older behavior quietly discarded
  the rest and answered a question nobody asked.
* **Loose files at the top level become a group called `root`** when
  subdirectories also exist. That combination once became the second ensemble of
  a two-sample test on its own, so it is now the one two-group case that still
  demands an explicit choice.

Both failure modes produced a confident answer to the wrong question, which is
worse than an error.

`data/sun_temporal` is the shipped two-group set: the same SDO/AIA 193 channel
on two dates, one subdirectory each. The contrast is physical and its answer is
genuinely open -- which is the honest shape of the question this pipeline
exists to ask.

Run:  python examples/python/mmdg2image/01_two_ensembles.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import _shared as sh  # noqa: E402
from evie.img_seg import discover_groups  # noqa: E402


def main() -> None:
    sh.header("mmdg2image/01", "Splitting a directory into two ensembles")

    for name, path in (("single-dataset", sh.SUN_DIR),
                       ("two-sample", sh.SUN_TEMPORAL_DIR)):
        groups = discover_groups(path)
        print(f"  {name:14s} {path.name}/  ->  groups {groups}")

    print("\nusing sun_temporal (two dates, same channel)\n")
    bnd, labels, img_info = sh.segmented(sh.SUN_TEMPORAL_DIR, **sh.TEMPORAL_SEG)
    labels = np.asarray([str(x) for x in labels])
    names = sorted(set(labels))

    print(f"  images     : {len(img_info)}")
    print(f"  boundaries : {len(bnd)}")
    for g in names:
        print(f"    {g:<10} {int((labels == g).sum()):4d} shapes")

    # ---- the split itself -------------------------------------------------
    X1 = [b for b, l in zip(bnd, labels) if l == names[0]]
    X2 = [b for b, l in zip(bnd, labels) if l == names[1]]
    print(f"\n  X1 = {names[0]:<10} {len(X1)} curves")
    print(f"  X2 = {names[1]:<10} {len(X2)} curves")
    print("\n  Order is preserved within each ensemble, which is what lets a")
    print("  witness value later be traced back to the shape that produced it.")

    if len(names) != 2:
        print(f"\n  WARNING: {len(names)} groups found. A two-sample test compares two;")
        print("    name the pair explicitly rather than letting the first two win.")

    # ---- figure -----------------------------------------------------------
    fig, axes = plt.subplots(2, 6, figsize=(15, 5.4))
    for row, (g, X) in enumerate(zip(names, (X1, X2))):
        idx = np.linspace(0, len(X) - 1, 6).astype(int)
        for col, i in enumerate(idx):
            ax = axes[row, col]
            # (x, y), with y negated because image rows increase downward.
            ax.plot(X[i][:, 0], -X[i][:, 1], lw=1.1, color="#3987e5"
                    if row == 0 else "#e66767")
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(g, fontsize=11)
    fig.suptitle("The two ensembles MMD will compare")
    path = sh.save_figure(fig, "mmd_01_two_ensembles")

    sh.notice("Subdirectories are the labels. Exactly two, or say which two. "
              f"Figure: {path.name}")


if __name__ == "__main__":
    main()
