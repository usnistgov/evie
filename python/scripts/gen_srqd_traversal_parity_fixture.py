"""Generate the expected values embedded in matlab/Planar_Curves/check_srqd_traversal.m.

The MATLAB twins (SRQD.m's 'Traversal', chiral_reference.m) are held to the
Python reference (evie.planar_curves.srqd's ``traversal``,
evie.planar_curves.chiral_reference) by a fixture gate.  This script prints
the literals that gate embeds.  Every quantity is deterministic, so the two
languages must agree to rounding -- including which traversal each curve keeps.

Part A is chiral_reference itself.  Part B runs a closed-form ensemble of
closed curves with no mirror symmetry through SRQD under 'either', against
that reference, and records the traversal kept per curve, its margin, and the
pairwise chart-free distances (sst_pdist), which see both the undulation and
the scale factor.

Re-run it and update the literals only when the definition changes; a diff
that is NOT a definition change means one of the two languages has drifted.

Usage
-----
    python scripts/gen_srqd_traversal_parity_fixture.py
"""
import numpy as np

from evie.planar_curves import chiral_reference, srqd, sst_pdist

N_REF_A = 16
N_ENS, M_PTS, N_RE = 5, 200, 40


def fixture_b():
    """Closed curves with their first point repeated last, as contours are."""
    t = np.linspace(0.0, 2.0 * np.pi, M_PTS)
    curves = []
    for k in range(N_ENS):
        r = (1 + 0.3 * np.cos(2 * t + 0.4 * k) + 0.2 * np.sin(3 * t + 1.1)
             + 0.1 * np.cos(5 * t + 0.3 * k))
        curves.append(np.column_stack([r * np.cos(t), r * np.sin(t)]))
    return curves


def mat(name, M):
    rows = ["    " + " ".join(repr(float(v)) for v in row) for row in np.atleast_2d(M)]
    return f"{name} = [\n" + ";\n".join(rows) + "];"


def main():
    print("% ---- Part A: chiral_reference(16), (n+1)-by-2")
    print(mat("exp_a.ref", chiral_reference(N_REF_A)))

    sst = srqd(fixture_b(), N_RE, "periodic", chiral_reference(N_RE))
    r = sst_pdist(sst)
    iu = np.triu_indices(N_ENS, 1)
    print("% ---- Part B: traversal kept, margin, and sst_pdist upper triangle (i<j)")
    print(mat("exp_b.reversed", sst.reversed.astype(float)[None, :]))
    print(mat("exp_b.margin", sst.traversal_margin[None, :]))
    print(mat("exp_b.dGr", r.dGr[iu][None, :]))
    print(mat("exp_b.dSPD", r.dSPD[iu][None, :]))


if __name__ == "__main__":
    main()
