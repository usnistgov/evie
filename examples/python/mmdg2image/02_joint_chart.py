"""mmdG2Image step 2 — put both ensembles in ONE chart.

Before two populations can be compared they have to be described in the same
coordinates. `sst_tPCA` does the whole single-dataset pipeline -- SRQD, the
Grassmannian mean, PGA, the SPD factor -- on the two ensembles **concatenated**,
then hands back each half's coordinates separately.

That joint step is not a convenience, it is the requirement. Run the pipeline
twice, once per ensemble, and you get two different intrinsic means, two
different tangent spaces and two different bases. The resulting coordinates
would not be comparable, and any distance between them would be meaningless
while looking perfectly well-typed.

⚠ Because PGA runs on the concatenation, `cut=True` here prunes the **combined**
ensemble, and every sample-indexed array has to be sliced by its own half of the
mask. Get that split wrong and shapes are silently attributed to the wrong
population -- with arrays that still have plausible shapes.

Run:  python examples/python/mmdg2image/02_joint_chart.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import _shared as sh  # noqa: E402
from evie.mmd import MMDParams, sst_tPCA  # noqa: E402


def main() -> None:
    sh.header("mmdg2image/02", "One chart for both ensembles")

    X1, X2, (n1, n2) = sh.mmd_ensembles()
    print(f"  {n1}: {len(X1)} curves")
    print(f"  {n2}: {len(X2)} curves")
    print(f"  ensembles are unequal in size, which MMD handles -- it compares"
          f"\n  distributions, not paired samples.\n")

    r = min(sh.PARAMS.r, len(X1) + len(X2) - 1)
    params = MMDParams(sig=-1, shuff=200, alpha=0.05, stnd=False, test="both")

    SST1, SST2, X0, U_r, P0, L_r = sst_tPCA(
        r, sh.PARAMS.n_re, X1, X2, params, "periodic")

    print(f"sst_tPCA(r={r}, n_re={sh.PARAMS.n_re}) on the CONCATENATION:\n")
    print(f"  X0   {str(X0.shape):14s}  ONE intrinsic mean for both ensembles")
    print(f"  U_r  {str(U_r.shape):14s}  ONE tangent basis")
    print(f"  P0   {str(np.shape(P0)):14s}  ONE SPD mean")
    print(f"\n  {n1}:  gr_coords {str(SST1.gr_coords.shape):12s} "
          f"spd_coords {str(SST1.spd_coords.shape)}")
    print(f"  {n2}:  gr_coords {str(SST2.gr_coords.shape):12s} "
          f"spd_coords {str(SST2.spd_coords.shape)}")
    print(f"\n  Both halves are expressed in the SAME basis. That is the only")
    print(f"  reason a distance between them means anything.")

    # ---- separation in the shared coordinates -----------------------------
    d1 = np.linalg.norm(SST1.gr_coords, axis=0)
    d2 = np.linalg.norm(SST2.gr_coords, axis=0)
    s1 = np.linalg.norm(SST1.spd_coords, axis=0)
    s2 = np.linalg.norm(SST2.spd_coords, axis=0)
    print(f"\n  {'':<12}{'dGr median':>13}{'dSPD median':>14}")
    print(f"  {n1:<12}{np.median(d1):13.4f}{np.median(s1):14.4f}")
    print(f"  {n2:<12}{np.median(d2):13.4f}{np.median(s2):14.4f}")
    print("\n  A gap here is suggestive, not a result -- eyeballing medians is")
    print("  not a hypothesis test. Example 03 does the test.")

    # ---- figure -----------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(d1, s1, s=22, alpha=0.7, label=n1, color="#3987e5")
    axes[0].scatter(d2, s2, s=22, alpha=0.7, label=n2, color="#e66767")
    axes[0].set_xlabel("||gr_coords||  undulation radius")
    axes[0].set_ylabel("||spd_coords||  scaling radius")
    axes[0].set_title("Both ensembles in the shared chart")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].scatter(SST1.gr_coords[0], SST1.gr_coords[1], s=22, alpha=0.7, label=n1,
                    color="#3987e5")
    axes[1].scatter(SST2.gr_coords[0], SST2.gr_coords[1], s=22, alpha=0.7, label=n2,
                    color="#e66767")
    axes[1].set_xlabel("PGA mode 1")
    axes[1].set_ylabel("PGA mode 2")
    axes[1].set_title("First two Grassmannian normal coordinates")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    path = sh.save_figure(fig, "mmd_02_joint_chart")

    sh.notice("One mean, one basis, both ensembles. Comparability is "
              f"constructed, not assumed. Figure: {path.name}")


if __name__ == "__main__":
    main()
