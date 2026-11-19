"""Generate the expected values embedded in matlab/MMD/check_gmmd_parity.m.

The MATLAB gated-tree twin (gMMD.m, mmdFromGram.m, hsicTest.m) is held to the
Python reference by a fixture gate.  This script prints the literals that gate
embeds.  Re-run it and update the literals whenever the shared conventions in
docs/mmd-conventions.md change -- and only then; a change here that is not a
convention change means one of the two languages has drifted.

Only DETERMINISTIC quantities are emitted: the two per-factor bandwidths, the
gate and marginal statistics, and the per-ensemble HSIC statistics.  p-values
and thresholds are excluded on purpose -- MATLAB and Python seed independently
(docs/mmd-conventions.md section 7), so their permutation draws do not
correspond and comparing them would pin noise rather than agreement.

Usage
-----
    python scripts/gen_gmmd_parity_fixture.py
"""
import numpy as np

from evie.mmd.mmd import _standardize_pair, _resolve_bandwidth, _gaussian_gram

# ---- fixture: closed-form, no RNG, mirrored verbatim in check_gmmd_parity.m
R, S = 3, 3
N1, N2 = 12, 15

_i = np.arange(N1)
_j = np.arange(N2)

T1 = np.array([np.sin(1.0 + k + 2.0 * _i) for k in range(R)])
S1 = np.array([0.5 + np.cos(0.3 * (k + 1) * (_i + 1)) ** 2 for k in range(S)])
T2 = np.array([np.sin(1.0 + k + 2.0 * _j) + 0.4 for k in range(R)])
S2 = np.array([0.5 + np.cos(0.3 * (k + 1) * (_j + 1)) ** 2 * 1.3 for k in range(S)])


def _center(K):
    """Double-centering H K H by row/column mean subtraction."""
    return K - K.mean(axis=0, keepdims=True) - K.mean(axis=1, keepdims=True) + K.mean()


def deterministic(stnd):
    """Every quantity the parity test compares, for one ``stnd`` setting."""
    # Mirrors gmmd's own call order.  Unused at N < 1000 (no subsampling), but
    # constructed here so the order of RNG consumption matches if that changes.
    rng = np.random.default_rng(42)

    Xt, Yt = _standardize_pair(T1.T.copy(), T2.T.copy(), stnd)
    Xs, Ys = _standardize_pair(S1.T.copy(), S2.T.copy(), stnd)

    sigma_t = _resolve_bandwidth(Xt, Yt, -1, rng)
    sigma_s = _resolve_bandwidth(Xs, Ys, -1, rng)

    Kh = _gaussian_gram(np.vstack([Xt, Yt]), np.vstack([Xt, Yt]), sigma_t)
    Kq = _gaussian_gram(np.vstack([Xs, Ys]), np.vstack([Xs, Ys]), sigma_s)
    Kf = Kh * Kq

    def stat(K):
        kxx, kyy, kxy = K[:N1, :N1], K[N1:, N1:], K[:N1, N1:]
        return float(np.sqrt(max(0.0, kxx.mean() + kyy.mean() - 2 * kxy.mean())))

    return {
        'sigma_t': sigma_t,
        'sigma_s': sigma_s,
        'gate': stat(Kf),
        'marg_t': stat(Kh),
        'marg_l': stat(Kq),
        'hsic1': float(np.sum(_center(Kh[:N1, :N1]) * _center(Kq[:N1, :N1])) / N1 ** 2),
        'hsic2': float(np.sum(_center(Kh[N1:, N1:]) * _center(Kq[N1:, N1:])) / N2 ** 2),
    }


# ---------------------------------------------------------------------------
# Grid-level fixture (shape_gmmd / shapegMMD)
# ---------------------------------------------------------------------------
#
# NOTE ON TOLERANCE.  Unlike the scalar fixture above, the grid values are NOT
# comparable at machine precision between the two languages, and the gate does
# not ask them to be.  The gated tree itself is exact -- that is what the
# scalar section pins -- but the grid runs through sst_tPCA/SRQD first, whose
# spline reparameterization and quadrature differ between scipy and
# MATLAB/Octave at roughly 1e-3 relative.  That divergence is pre-existing and
# affects shapemmd identically; it is not introduced by the gated tree.
#
# What IS exact between the languages is the attribution: the categorical leaf each
# grid cell reaches.  That is the decision, and the gate requires it to match
# exactly while comparing the statistics at a documented relative tolerance.

GRID_R_VALS = [4, 8]
GRID_NRE_VALS = [40]


def _det_ensemble(n, a0, b0, m=60):
    """Closed planar ellipses built in closed form -- no RNG anywhere.

    Mirrored verbatim in check_gmmd_parity.m; keep the two in step.
    """
    t = np.linspace(0, 2 * np.pi, m, endpoint=False)
    return [
        np.column_stack([(a0 + 0.05 * np.sin(k)) * np.cos(t),
                         (b0 + 0.05 * np.cos(k)) * np.sin(t)])
        for k in range(1, n + 1)
    ]


def grid_fixture():
    """Grid-level values the MATLAB twin is compared against."""
    import contextlib
    import io

    from evie.mmd import shape_gmmd, MMDParams

    A = _det_ensemble(10, 1.0, 0.7)
    B = _det_ensemble(10, 1.4, 0.5)
    params = MMDParams(sig=-1, shuff=100, stnd=False, alpha=0.05)

    with contextlib.redirect_stdout(io.StringIO()):
        res = shape_gmmd(GRID_R_VALS, GRID_NRE_VALS, A, B, params, seed=7)

    return {
        'sigma_t': res.sigma_t[:, 0],
        'sigma_s': res.sigma_s[:, 0],
        'gate': res.MMD[:, 0, 0],
        'marg_t': res.MMD[:, 0, 1],
        'marg_l': res.MMD[:, 0, 2],
        'attribution': res.attribution[:, 0],
        'passes': res.passes[:, 0],
    }


def main():
    for stnd, prefix in ((False, 'exp_f'), (True, 'exp_t')):
        print(f"% stnd = {str(stnd).lower()}")
        for key, val in deterministic(stnd).items():
            print(f"{prefix}.{key:8s} = {val!r};")
        print()

    print("% grid-level fixture (compare statistics at RTOL, attribution exactly)")
    for key, arr in grid_fixture().items():
        body = ' '.join(repr(float(v)) if arr.dtype.kind == 'f' else str(int(v))
                        for v in arr)
        print(f"exp_g.{key:12s} = [{body}];")


if __name__ == '__main__':
    main()
