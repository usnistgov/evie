"""Generate the expected values embedded in matlab/Planar_Curves/check_sst_pdist_parity.m.

The MATLAB twins (sst_pdist.m, dist_SPD.m) are held to the Python reference
(evie.planar_curves.sst_pdist, evie.spd.dist_SPD) by a fixture gate.  This
script prints the literals that gate embeds.  Every quantity is deterministic,
so the two languages must agree to rounding.

Part A uses closed-form inputs (no RNG, no SRQD) and so isolates the distance
code.  Part B runs a closed-form ensemble through SRQD first, so it also
covers the front end that feeds the distances.  Part D takes the same
ensemble through SPD_intrinsicmean and SPD_PGA: the normal coordinates whose
radius is dSPD.

Re-run it and update the literals only when the definition of a distance
changes; a diff that is NOT a definition change means one of the two languages
has drifted.

Usage
-----
    python scripts/gen_sst_pdist_parity_fixture.py
"""
import numpy as np

from evie.planar_curves import srqd, sst_pdist
from evie.spd import SPD_PGA, SPD_intrinsicmean

# ---- Part A fixture: closed-form, mirrored verbatim in the MATLAB check ----
NA, NB, N_LM, D = 4, 5, 24, 2
WEIGHTS = (2.0, 0.5)
_t = 2 * np.pi * np.arange(N_LM) / N_LM


def fixture_a():
    XA = np.zeros((N_LM, D, NA))
    XB = np.zeros((N_LM, D, NB))
    PA = np.zeros((D, D, NA))
    PB = np.zeros((D, D, NB))
    for i in range(NA):
        XA[:, 0, i] = np.cos(_t + 0.3 * i) + 0.2 * np.sin(2 * _t)
        XA[:, 1, i] = (0.6 + 0.1 * i) * np.sin(_t) + 0.15 * np.cos(3 * _t + i)
        c = 0.2 * np.cos(i + 1)
        PA[:, :, i] = [[1.2 + 0.3 * np.sin(i + 1), c], [c, 0.7 + 0.1 * (i + 1)]]
    for j in range(NB):
        XB[:, 0, j] = np.cos(_t) + 0.25 * np.sin(2 * _t + 0.5 * j)
        XB[:, 1, j] = (0.5 + 0.08 * j) * np.sin(_t + 0.2 * j) + 0.1 * np.cos(2 * _t)
        c = -0.15 * np.sin(j + 1)
        PB[:, :, j] = [[0.9 + 0.2 * j, c], [c, 1.1 + 0.25 * np.cos(j + 1)]]
    return {"Xstnd": XA, "P": PA}, {"Xstnd": XB, "P": PB}


# ---- Part B fixture: closed ellipses in closed form, then SRQD --------------
N_ENS, M_PTS, N_RE = 6, 60, 40


def fixture_b():
    tg = 2 * np.pi * np.arange(M_PTS) / M_PTS
    curves = []
    for k in range(1, N_ENS + 1):
        a = 1.0 + 0.3 * np.sin(k)
        b = 0.6 + 0.1 * np.cos(2 * k)
        w = 0.08 * k
        curves.append(np.c_[(a + w * np.cos(3 * tg)) * np.cos(tg),
                            (b + 0.05 * np.sin(2 * tg + k)) * np.sin(tg)])
    # Pinned to the supplied traversal: this gate is about the distance code,
    # and its literals predate srqd's traversal option.  The 'either' default
    # has its own gate, gen_srqd_traversal_parity_fixture.py.
    return srqd(curves, N_RE, "periodic", traversal="given")


def mat(name, M):
    rows = ["    " + " ".join(repr(float(v)) for v in row) for row in np.atleast_2d(M)]
    return f"{name} = [\n" + ";\n".join(rows) + "];"


def main():
    A, B = fixture_a()
    r = sst_pdist(A, B, weights=WEIGHTS)
    print("% ---- Part A: expected (python/scripts/gen_sst_pdist_parity_fixture.py)")
    print(mat("exp_a.dGr", r.dGr))
    print(mat("exp_a.dSPD", r.dSPD))
    print(mat("exp_a.dProd", r.dProd))

    SST = fixture_b()
    rb = sst_pdist(SST)
    iu = np.triu_indices(N_ENS, 1)
    print("% ---- Part B: upper triangle, row-major (i<j)")
    print(mat("exp_b.dGr", rb.dGr[iu][None, :]))
    print(mat("exp_b.dSPD", rb.dSPD[iu][None, :]))

    # Part D: SPD_PGA's normal coordinates on the Part B ensemble.  Compared
    # through quantities the PGA basis's sign convention cannot change: each
    # sample's radius and the Gram matrix of the coordinates.
    P0 = SPD_intrinsicmean(SST.P, verbose=False)
    S = SPD_PGA(P0, SST.P, 3, verbose=False).spd_coords
    G = S.T @ S
    print("% ---- Part D: SPD_PGA radii, and the Gram upper triangle (i<j)")
    print(mat("exp_d.radius", np.linalg.norm(S, axis=0)[None, :]))
    print(mat("exp_d.gram", G[iu][None, :]))


if __name__ == "__main__":
    main()
