"""Generate the expected values embedded in matlab/Planar_Curves/check_pooled_sst_parity.m.

The MATLAB twin pooled_sst.m is held to the Python reference
(evie.planar_curves.pooled_sst) by a fixture gate. This script prints the
literals that gate embeds, and ``python/tests/test_pooled_sst_parity.py``
checks that the literals in the .m file still come out of Python, so neither
language can drift silently.

Three small ensembles of closed curves in closed form (no random phases), one
shared chiral_reference, traversal 'either'. The quantities compared are the
ones a PGA basis's sign convention cannot change: each sample's group,
geodesic distance from the mean, the two radii and dProd, and the Gram
matrices of the two sets of normal coordinates (upper triangle, i < j).

Re-run it and update the literals only when the definition of pooled_sst
changes; a diff that is NOT a definition change means one of the two
languages has drifted.

Usage
-----
    python scripts/gen_pooled_sst_parity_fixture.py
"""
import numpy as np

from evie.planar_curves import chiral_reference, pooled_sst

M, N_RE, R = 64, 24, 4
SIZES = (4, 3, 5)
_t = 2 * np.pi * np.arange(M) / M


def fixture():
    """The ensembles, mirrored verbatim in the MATLAB check."""
    ensembles = []
    for k, n in enumerate(SIZES):
        ens = []
        for i in range(n):
            rad = (1.0 + (0.15 + 0.05 * k) * np.cos(2 * _t + 0.4 * i)
                   + 0.08 * np.sin(3 * _t + 0.3 * k + 0.2 * i))
            ens.append(np.c_[rad * np.cos(_t), (0.8 + 0.05 * k) * rad * np.sin(_t)])
        ensembles.append(ens)
    return ensembles


def expected():
    """name -> flat array, in the order the MATLAB check lists them."""
    P = pooled_sst(fixture(), N_RE, R, ref_shape=chiral_reference, n_jobs=1)
    iu = np.triu_indices(sum(SIZES), 1)
    return {
        "group": P.group.astype(float),
        "dist": P.dist,
        "dGr": P.dGr,
        "dSPD": P.dSPD,
        "dProd": P.dProd,
        "gram_gr": (P.gr_coords.T @ P.gr_coords)[iu],
        "gram_spd": (P.spd_coords.T @ P.spd_coords)[iu],
    }


def main():
    print("% ---- expected (python/scripts/gen_pooled_sst_parity_fixture.py)")
    for name, values in expected().items():
        print(f"exp.{name} = [\n    " + " ".join(repr(float(v)) for v in values) + "];")


if __name__ == "__main__":
    main()
