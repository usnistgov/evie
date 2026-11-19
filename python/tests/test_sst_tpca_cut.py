"""Cut-locus removal through ``sst_tPCA``.

``Gr_PGA`` learned to prune in array mode, but ``sst_tPCA`` had no ``cut``
parameter, so the MMD pipeline could not *ask* for removal even though the
machinery honored it.  Threading it through is not a one-liner: ``sst_tPCA``
runs PGA on the two ensembles **concatenated**, so a prune renews every
sample-indexed array at once. If the SPD factor ran on samples the Grassmannian
had discarded the two manifolds would sit on different populations, and the
``[:N1]`` / ``[N1:]`` partition at the end would mis-attribute shapes to the
wrong ensemble -- silently, since every array would still have a plausible
shape.

Two layers here:

* the **propagation** tests fake a known ``kept`` mask, so they check the
  alignment logic directly rather than depending on where pi/4 happens to fall;
* one **end-to-end** test uses a genuinely dispersed ensemble that really does
  cross the convexity radius.

``test_both_entry_points_accept_cut`` is deliberately parametrized: the last
parameter added to this module (``ref_shape``) shipped forwarded-but-undeclared
on one of the two entry points and raised ``NameError`` in production. One
entry point is not coverage.

Author: Claude Code
"""

import numpy as np
import pytest

from evie.mmd.mmd import MMDParams
from evie.mmd.shapemmd import sst_tPCA, shapemmd, shape_gmmd
from evie.grassmannian.grassmannian import PGAResult
import importlib

# NOT `import evie.mmd.shapemmd as shapemmd_mod`: evie.mmd/__init__ exports
# `shapemmd` as a FUNCTION, which shadows the submodule of the same name, so
# that form binds the function and monkeypatching it fails with a confusing
# AttributeError. importlib returns the module itself.
shapemmd_mod = importlib.import_module('evie.mmd.shapemmd')


N_RE = 48
R = 4


@pytest.fixture(scope="module")
def params():
    return MMDParams(sig=-1, shuff=5, alpha=0.05, n_jobs=1)


def _closed(p):
    p = p - p.mean(axis=0)
    return np.vstack([p, p[0:1]])          # n+1'th point duplicates the first


def _harmonic(k, amp, seed, m=160):
    """Closed curve with k radial lobes.

    ``endpoint=False`` plus an explicit repeat of the first point: building on
    ``linspace(0, 2*pi, m)`` lets floating-point drift break closure at high k,
    which the periodic spline rejects outright.
    """
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 2.0 * np.pi, m, endpoint=False)
    rad = 1.0 + amp * np.cos(k * t + rng.uniform(0.0, 2.0 * np.pi))
    return _closed(np.column_stack([rad * np.cos(t), rad * np.sin(t)]))


def _population(n, seed0):
    """Tight, unremarkable shapes: gentle 2-lobe wobble."""
    return [_harmonic(2, 0.08, seed0 + i) for i in range(n)]


def _dispersed(n1=7, n2=7):
    """Two ensembles, each with one shape well past the convexity radius."""
    X1 = _population(n1, 0) + [_harmonic(24, 0.95, 50)]
    X2 = _population(n2, 100) + [_harmonic(24, 0.95, 150)]
    return X1, X2


def _fake_gr_pga_dropping(index):
    """Patch Gr_PGA so it reports having removed exactly one sample.

    Runs the real routine, then presents its output as though the cut loop had
    pruned ``index``. Exercises sst_tPCA's alignment logic without depending on
    the geometry.
    """
    real = shapemmd_mod.Gr_PGA

    def fake(X0, X_or_SST, r, sample_idx=None, verbose=True, cut=False):
        res = real(X0, X_or_SST, r, sample_idx, verbose=verbose, cut=False)
        if not cut:
            return res
        n = res.gr_coords.shape[1]
        kept = np.ones(n, dtype=bool)
        kept[index] = False
        return PGAResult(U_r=res.U_r, Sigma=res.Sigma, gr_coords=res.gr_coords[:, kept],
                         SST=None, X0=X0, kept=kept)

    return fake


class TestSstTpcaCut:
    # ---------------- backward compatibility ----------------

    def test_default_is_off_and_unchanged(self, params):
        X1, X2 = _dispersed()
        a1, a2, *_ = sst_tPCA(R, N_RE, X1, X2, params)
        b1, b2, *_ = sst_tPCA(R, N_RE, X1, X2, params, cut=False)
        assert a1.Xstnd.shape[2] == len(X1)
        assert a2.Xstnd.shape[2] == len(X2)
        assert np.array_equal(a1.Xstnd, b1.Xstnd)
        assert np.array_equal(a2.gr_coords, b2.gr_coords)

    # ---------------- propagation ----------------

    @pytest.mark.parametrize("drop,side", [(0, 1), (3, 1), (8, 2), (12, 2)])
    def test_prune_is_attributed_to_the_right_ensemble(
        self, params, monkeypatch, drop, side
    ):
        """A dropped sample must come off the side it actually belongs to."""
        X1, X2 = _dispersed()
        n1 = len(X1)
        monkeypatch.setattr(shapemmd_mod, "Gr_PGA",
                            _fake_gr_pga_dropping(drop))
        s1, s2, *_ = sst_tPCA(R, N_RE, X1, X2, params, cut=True)
        expected_side = 1 if drop < n1 else 2
        assert expected_side == side, "fixture indices drifted"
        assert s1.Xstnd.shape[2] == n1 - (1 if side == 1 else 0)
        assert s2.Xstnd.shape[2] == len(X2) - (1 if side == 2 else 0)

    def test_every_sample_indexed_array_stays_aligned(self, params, monkeypatch):
        """The failure mode is arrays of plausible but inconsistent lengths."""
        X1, X2 = _dispersed()
        monkeypatch.setattr(shapemmd_mod, "Gr_PGA", _fake_gr_pga_dropping(3))
        s1, s2, X0, U_r, P0, L_r = sst_tPCA(R, N_RE, X1, X2, params, cut=True)

        for sst in (s1, s2):
            n = sst.Xstnd.shape[2]
            assert sst.Xre.shape[2] == n
            assert sst.P.shape[2] == n
            assert sst.evals.shape[0] == n
            assert sst.b.shape[0] == n
            assert sst.gr_coords.shape[1] == n
            assert sst.spd_coords.shape[1] == n          # SPD ran on the survivors
            assert sst.dGr.shape[0] == n
            assert sst.dSPD.shape[0] == n
            assert sst.dProd.shape[0] == n

    def test_spd_factor_sees_the_same_population(self, params, monkeypatch):
        """Grassmannian and SPD must not end up on different sample sets."""
        X1, X2 = _dispersed()
        monkeypatch.setattr(shapemmd_mod, "Gr_PGA", _fake_gr_pga_dropping(2))
        s1, s2, *_ = sst_tPCA(R, N_RE, X1, X2, params, cut=True)
        total = s1.gr_coords.shape[1] + s2.gr_coords.shape[1]
        assert s1.spd_coords.shape[1] + s2.spd_coords.shape[1] == total
        assert total == len(X1) + len(X2) - 1

    def test_raises_when_a_side_is_gutted(self, params, monkeypatch):
        """A two-sample test needs two samples; say so rather than proceed."""
        X1, X2 = _dispersed()
        n1 = len(X1)

        real = shapemmd_mod.Gr_PGA

        def fake(X0, X_or_SST, r, sample_idx=None, verbose=True, cut=False):
            res = real(X0, X_or_SST, r, sample_idx, verbose=verbose, cut=False)
            if not cut:
                return res
            kept = np.ones(res.gr_coords.shape[1], dtype=bool)
            kept[:n1 - 1] = False           # leave ensemble 1 with a single shape
            return PGAResult(U_r=res.U_r, Sigma=res.Sigma, gr_coords=res.gr_coords[:, kept],
                             SST=None, X0=X0, kept=kept)

        monkeypatch.setattr(shapemmd_mod, "Gr_PGA", fake)
        with pytest.raises(ValueError, match="at least 2 shapes per side"):
            sst_tPCA(R, N_RE, X1, X2, params, cut=True)

    # ---------------- end to end ----------------

    def test_end_to_end_removes_a_real_outlier(self, params):
        """No patching: shapes that genuinely exceed pi/4 are dropped."""
        X1, X2 = _dispersed()
        off1, off2, *_ = sst_tPCA(R, N_RE, X1, X2, params, cut=False)
        norms = np.concatenate([
            np.sqrt(np.sum(off1.gr_coords ** 2, axis=0)),
            np.sqrt(np.sum(off2.gr_coords ** 2, axis=0)),
        ])
        assert np.any(norms >= np.pi / 4), "fixture no longer crosses pi/4"

        on1, on2, *_ = sst_tPCA(R, N_RE, X1, X2, params, cut=True)
        assert on1.Xstnd.shape[2] + on2.Xstnd.shape[2] < len(X1) + len(X2)
        survivors = np.concatenate([
            np.sqrt(np.sum(on1.gr_coords ** 2, axis=0)),
            np.sqrt(np.sum(on2.gr_coords ** 2, axis=0)),
        ])
        assert np.all(survivors < np.pi / 4)

    def test_same_survivors_as_the_matlab_check(self, params):
        """matlab/Planar_Curves/check_tpca_cut.m builds these exact curves
        (fixed phases, so MATLAB can reproduce them) and asserts the same
        survivors: exactly the two 24-lobe shapes go, one from each side.

        At n_re = 48 the 24-lobe shape at phase 0.5 sits 0.88 from the pooled
        mean, past pi/4; the two-lobe shapes sit at 0.13.  The phase matters:
        48 landmarks sample 24 lobes at two points each and can miss them (at
        phase 1.5 the same shape measures 0.14)."""
        def harmonic(k, amp, phase, m=160):
            t = np.arange(m) / m * 2.0 * np.pi
            rad = 1.0 + amp * np.cos(k * t + phase)
            return _closed(np.column_stack([rad * np.cos(t), rad * np.sin(t)]))

        X1 = [harmonic(2, 0.08, 0.9 * i) for i in range(1, 8)] + [harmonic(24, 0.95, 0.5)]
        X2 = ([harmonic(2, 0.08, 0.9 * i + 0.4) for i in range(1, 8)]
              + [harmonic(24, 0.95, 0.5)])
        s1, s2, *_ = sst_tPCA(R, N_RE, X1, X2, params, cut=True)
        expected = np.r_[np.ones(7, dtype=bool), False]
        assert np.array_equal(s1.kept, expected)
        assert np.array_equal(s2.kept, expected)

    # ---------------- entry points ----------------

    @pytest.mark.parametrize("entry", ["shapemmd", "shape_gmmd"])
    def test_both_entry_points_accept_cut(self, params, entry):
        """Regression guard, and not a hypothetical one.

        ``ref_shape`` was once added to ``shape_gmmd`` while ``shapemmd``
        forwarded it without declaring it -- an unbound global that raised
        ``NameError`` on the primary MMD path. Any new parameter on this module
        gets checked on both.
        """
        X1, X2 = _dispersed()
        if entry == "shapemmd":
            value = shapemmd([R], [N_RE], X1, X2, params, cut=True)[0][0, 0, 0]
        else:
            value = shape_gmmd([R], [N_RE], X1, X2, params, seed=1,
                               audit=False, cut=True).MMD[0, 0, 0]
        assert np.isfinite(value)
