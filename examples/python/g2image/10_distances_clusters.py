"""G2Image step 10 — product distances, and grouping the ensemble.

Each shape now has two radii from the mean:

  * `dGr  = ||gr_coords||`  -- how unusual its *undulation* is
  * `dSPD = ||spd_coords||` -- how unusual its *scaling* is

`dProd` combines them after normalizing each to its own maximum. That
normalization is what makes the two comparable at all -- they are distances on
different manifolds in different units, and adding them raw would just let
whichever has the larger numeric range dominate.

Keeping the two axes separate is the entire selling point: a scatter of `dGr`
against `dSPD` says *which kind* of unusual a shape is, which a single combined
number cannot.

Clustering uses `evie.engine.clustering`, the shipped registry, rather than a
raw `scipy.linkage` call. Every method there carries a `caveat` string, and
reading it is not optional -- each makes an assumption that can manufacture
structure that is not in the data.

Run:  python examples/python/g2image/10_distances_clusters.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import _shared as sh  # noqa: E402
from evie.engine.clustering import available, get  # noqa: E402
from evie.planar_curves import sst_approx  # noqa: E402
from evie.plots import plot_distance_scatter, plot_sst  # noqa: E402


def main() -> None:
    sh.header("g2image/10", "Product distances and clustering")

    bnd, labels, _ = sh.segmented()
    sst = sh.sst_from(sh.srqd_result(bnd), labels)
    X0, gr, P0, spd = sh.pga(sst)
    sst.gr_coords, sst.spd_coords = gr.gr_coords, spd.spd_coords
    dGr, dSPD, dProd = sh.product_distances(gr.gr_coords, spd.spd_coords)
    sst.dGr, sst.dSPD, sst.dProd = dGr, dSPD, dProd
    N = len(dProd)

    print(f"{N} shapes\n")
    print(f"  {'':<8}{'min':>10}{'median':>11}{'max':>11}")
    for name, d in (("dGr", dGr), ("dSPD", dSPD), ("dProd", dProd)):
        print(f"  {name:<8}{d.min():10.4f}{np.median(d):11.4f}{d.max():11.4f}")

    # ⚠ Note the RANGES above, not just the medians. dSPD spans hundreds while
    # dGr spans about one -- they are distances on different manifolds in
    # different units. Adding them raw would let dSPD decide every ranking on
    # its own, which is why dProd normalizes each by its own maximum first.
    span_gr = dGr.max() - dGr.min()
    span_spd = dSPD.max() - dSPD.min()
    print(f"\ndSPD's range is {span_spd / span_gr:.0f}x dGr's. That is why dProd")
    print("  normalizes each factor by its own maximum before combining them;")
    print("  added raw, dSPD would decide every ranking by itself.")

    corr = float(np.corrcoef(dGr, dSPD)[0, 1])
    print(f"\ncorrelation between dGr and dSPD: {corr:+.3f}")
    if abs(corr) < 0.3:
        print("  Weak, so the two factors are close to independent here.")
    else:
        print("  Moderate -- bigger shapes do tend to be more undulating in this")
        print("  ensemble. They are related, but far from redundant: r^2 is only")
        print(f"  {corr ** 2:.2f}, so about {(1 - corr ** 2) * 100:.0f}% of the "
              f"variation in one is NOT")
        print("  explained by the other. Collapsing them to a single number would")
        print("  throw that away, and with it the ability to say WHICH factor")
        print("  drove a result.")

    # ---- clustering, through the registry ---------------------------------
    feats = np.column_stack([dGr, dSPD])
    k = 3
    print(f"\nclustering the (dGr, dSPD) plane into k = {k}, "
          f"across every shipped method:\n")
    results = {}
    for method in available():
        lab = np.asarray(get(method.key).fn(feats, k))
        counts = [int(c) for c in np.bincount(lab)[1:]]   # labels are 1-based
        results[method.key] = lab
        print(f"  {method.key:<10} {method.label:<26} sizes {counts}")

    # The six answers disagree, and that is the finding, not a nuisance: k is
    # imposed, not discovered. `single` chains almost everything into one group
    # while `ward` prefers equal sizes -- neither is wrong, they optimize
    # different things. Pick a method for a stated reason.
    chosen = "average"
    lab = results[chosen]
    caveat = get(chosen).caveat.replace("<i>", "").replace("</i>", "")
    print(f"\ncaveat for '{chosen}', which ships with the method and should be "
          f"read before\nbelieving the grouping:\n")
    for line in _wrap(caveat, 72):
        print(f"    {line}")

    # ---- figures ----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    plot_distance_scatter(dGr, dSPD, dProd, ax=ax)
    ax.set_title("Which KIND of unusual?\nundulation (x) against scaling (y)")
    sh.save_figure(fig, "g2image_10_distance_scatter")

    fig, axes = plt.subplots(1, k, figsize=(5.0 * k, 4.6))
    sst = sst_approx(sst, X0, gr.U_r)
    for c in range(1, k + 1):
        mask = lab == c
        sub = sst.subset(np.where(mask)[0])
        plot_sst(sub, color_by="prod", ax=axes[c - 1], colorbar=False)
        axes[c - 1].set_title(f"cluster {c}  ({int(mask.sum())} shapes)")
    fig.suptitle(f"Clusters from '{chosen}' linkage on (dGr, dSPD)")
    path = sh.save_figure(fig, "g2image_10_clusters")

    sh.notice("dProd ranks; the (dGr, dSPD) plane explains. Report both. "
              f"Figure: {path.name}")


def _wrap(text: str, width: int):
    words, line, out = text.split(), "", []
    for w in words:
        if len(line) + len(w) + 1 > width:
            out.append(line)
            line = w
        else:
            line = f"{line} {w}".strip()
    if line:
        out.append(line)
    return out


if __name__ == "__main__":
    main()
