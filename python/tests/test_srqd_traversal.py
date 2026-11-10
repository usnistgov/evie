"""``srqd(..., traversal=...)``: registration that ignores the direction of traversal.

The alignment searches cyclic shifts of the landmark rows (closed curves) and
an orthogonal map of the coordinates.  Neither reverses the landmark order, so
under ``traversal='given'`` a curve traced backwards is fitted as its mirror
image traced forwards, and lands elsewhere on the Grassmannian.  Segmentation
traces holes opposite to outer boundaries, so one segmented image can hold
curves traced both ways.

``traversal='either'`` (the default) also fits the reversed order and keeps
the better fit.  The orthogonal map includes reflections, so a curve and its
mirror image then coincide as well.  The reference decides which of the two
represents a curve, so a mirror-symmetric reference ties every curve; srqd
warns about it.
"""
import warnings

import numpy as np
import pytest

from evie.planar_curves import (
    srqd, chiral_reference, arc_length_reparam, affine_trans, cycl_procrustes_fft,
    unique_lndmk,
)

N_RE = 64


def _closed(k, m=200):
    """A closed curve with no mirror symmetry, its first point repeated last
    (as skimage contours are), so reversing it keeps the starting vertex."""
    t = np.linspace(0.0, 2.0 * np.pi, m)
    r = (1 + 0.3 * np.cos(2 * t + 0.4 * k) + 0.2 * np.sin(3 * t + 1.1)
         + 0.1 * np.cos(5 * t + 0.3 * k))
    return np.column_stack([r * np.cos(t), r * np.sin(t)])


def _open(k, m=150):
    s = np.linspace(-1.0, 1.0, m)
    return np.column_stack([s, 0.4 * s ** 2 + 0.15 * s ** 3 + 0.05 * k * np.sin(3 * s)])


def _open_ref():
    """An asymmetric open reference with a row count other than N_RE."""
    return _open(7)[::3] * np.array([1.0, 1.3]) + np.array([0.0, 0.2])


def _mirror(c):
    """The mirror image, traced the original way round."""
    return (np.asarray(c) * np.array([1.0, -1.0]))[::-1].copy()


def _dgr(A, B):
    qa, qb = np.linalg.qr(A)[0], np.linalg.qr(B)[0]
    s = np.clip(np.linalg.svd(qa.T @ qb, compute_uv=False), -1.0, 1.0)
    return float(np.linalg.norm(np.arccos(s)))


def _max_dgr(a, b):
    return max(_dgr(a.Xstnd[:, :, i], b.Xstnd[:, :, i]) for i in range(a.Xstnd.shape[2]))


# arccos resolves angles only down to ~1e-8 (sqrt of machine epsilon).
SAME = 1e-6


# ---------------------------------------------------------------------------
# chiral_reference
# ---------------------------------------------------------------------------

class TestChiralReference:
    def test_shape_closure_and_centring(self):
        ref = chiral_reference(N_RE)
        assert ref.shape == (N_RE + 1, 2)
        assert np.array_equal(ref[0], ref[-1])
        assert np.abs(ref[:-1].mean(axis=0)).max() < 1e-12

    def test_uniform_in_arc_length(self):
        seg = np.linalg.norm(np.diff(chiral_reference(N_RE), axis=0), axis=1)
        assert seg.max() / seg.min() < 1.05

    def test_no_mirror_symmetry(self):
        """Its best fit to its own reversal falls well short of its fit to
        itself, so it cannot tie the two traversals of a curve."""
        Y = chiral_reference(N_RE)[:-1]
        f = cycl_procrustes_fft(Y, Y).obj.max()
        r = cycl_procrustes_fft(Y[::-1].copy(), Y).obj.max()
        assert (f - r) / f > 1e-3

    def test_no_rotational_symmetry(self):
        """The seam optimum is unique: no other cyclic shift fits it as well."""
        Y = chiral_reference(N_RE)[:-1]
        obj = cycl_procrustes_fft(Y, Y).obj
        assert int(np.argmax(obj)) == 0
        others = np.delete(obj, [0, 1, N_RE - 1])      # beyond the main lobe
        assert others.max() < 0.99 * obj[0]


# ---------------------------------------------------------------------------
# Closed curves
# ---------------------------------------------------------------------------

class TestClosed:
    C = [_closed(k) for k in range(5)]
    REF = chiral_reference(N_RE)

    def test_reversal_registers_to_the_same_point(self):
        a = srqd(self.C, N_RE, 'periodic', self.REF)
        b = srqd([c[::-1].copy() for c in self.C], N_RE, 'periodic', self.REF)
        assert _max_dgr(a, b) < SAME

    def test_mirror_image_registers_to_the_same_point(self):
        a = srqd(self.C, N_RE, 'periodic', self.REF)
        m = srqd([_mirror(c) for c in self.C], N_RE, 'periodic', self.REF)
        assert _max_dgr(a, m) < SAME

    def test_given_reads_the_reversed_curve_as_its_mirror_image(self):
        """The defect 'either' removes.  Under 'given' the reflection in the
        alignment identifies a curve with its mirror image only when that
        image keeps the landmark order (and so is traced the other way round);
        the curve traced backwards lands far away, exactly where its mirror
        image traced forwards lands."""
        kw = dict(traversal='given')
        a = srqd(self.C, N_RE, 'periodic', self.REF, **kw)
        flipped = srqd([c * np.array([1.0, -1.0]) for c in self.C], N_RE, 'periodic',
                       self.REF, **kw)
        b = srqd([c[::-1].copy() for c in self.C], N_RE, 'periodic', self.REF, **kw)
        m = srqd([_mirror(c) for c in self.C], N_RE, 'periodic', self.REF, **kw)
        assert _max_dgr(a, flipped) < SAME
        assert min(_dgr(a.Xstnd[:, :, i], b.Xstnd[:, :, i]) for i in range(5)) > 1e-2
        assert _max_dgr(b, m) < SAME

    def test_given_reproduces_the_previous_pipeline(self):
        """'given' is the closed path without the reversed fit, bit for bit."""
        res = srqd(self.C, N_RE, 'periodic', self.REF, traversal='given')
        for i, c in enumerate(self.C):
            cu = unique_lndmk(c)[0]
            if np.linalg.norm(cu[0] - cu[-1]) > 1e-10:
                cu = np.vstack([cu, cu[:1]])
            X, L, _, _ = arc_length_reparam(N_RE + 1, cu, 'periodic')
            w = np.full(N_RE, 1.0 / N_RE)
            X = (np.eye(N_RE) - np.ones((N_RE, 1)) @ w[None, :]) @ X[:-1]
            scl = np.max(np.linalg.norm(X, axis=1)) / np.max(np.linalg.norm(self.REF, axis=1))
            pr = cycl_procrustes_fft(X, scl * self.REF[:N_RE])
            at = affine_trans(pr.X_match, w)
            assert np.array_equal(res.Xstnd[:, :, i], at.X_pol)
            assert np.array_equal(res.P[:, :, i], L * at.P)
            assert np.array_equal(res.R[:, :, i], pr.O_star)

    def test_either_keeps_the_better_fit(self):
        """Each kept traversal is the one whose best cyclic fit is larger."""
        res = srqd(self.C, N_RE, 'periodic', self.REF)
        for i, c in enumerate(self.C):
            X, _, _, _ = arc_length_reparam(N_RE + 1, c, 'periodic')
            X = X[:-1] - X[:-1].mean(axis=0)
            f = cycl_procrustes_fft(X, self.REF[:N_RE]).obj.max()
            r = cycl_procrustes_fft(X[::-1].copy(), self.REF[:N_RE]).obj.max()
            assert res.reversed[i] == (r > f)
            assert res.traversal_margin[i] == pytest.approx(abs(f - r) / max(f, r), rel=1e-9)


# ---------------------------------------------------------------------------
# Open curves
# ---------------------------------------------------------------------------

class TestOpen:
    O = [_open(k) for k in range(5)]

    def test_reversal_and_mirror_register_to_the_same_point(self):
        ref = _open_ref()
        a = srqd(self.O, N_RE, 'natural', ref)
        b = srqd([c[::-1].copy() for c in self.O], N_RE, 'natural', ref)
        m = srqd([_mirror(c) for c in self.O], N_RE, 'natural', ref)
        assert _max_dgr(a, b) < SAME
        assert _max_dgr(a, m) < SAME

    def test_given_is_unaligned_as_before(self):
        """'given' leaves open curves exactly as before: no orthogonal map, and
        the reversed curve lands elsewhere."""
        ref = _open_ref()
        a = srqd(self.O, N_RE, 'natural', ref, traversal='given')
        b = srqd([c[::-1].copy() for c in self.O], N_RE, 'natural', ref, traversal='given')
        assert np.array_equal(a.R, np.repeat(np.eye(2)[:, :, None], 5, axis=2))
        assert min(_dgr(a.Xstnd[:, :, i], b.Xstnd[:, :, i]) for i in range(5)) > 1e-2
        for i, c in enumerate(self.O):
            X, L, _, _ = arc_length_reparam(N_RE, unique_lndmk(c)[0], 'natural')
            w = np.full(N_RE, 1.0 / N_RE)
            at = affine_trans((np.eye(N_RE) - np.ones((N_RE, 1)) @ w[None, :]) @ X, w)
            assert np.array_equal(a.Xstnd[:, :, i], at.X_pol)

    def test_default_reference_is_the_first_curve(self):
        a = srqd(self.O, N_RE, 'natural')
        X, _, _, _ = arc_length_reparam(N_RE, unique_lndmk(self.O[0])[0], 'natural')
        b = srqd(self.O, N_RE, 'natural', X)
        assert np.array_equal(a.Xstnd, b.Xstnd)
        assert not a.reversed[0]
        assert np.allclose(a.R[:, :, 0], np.eye(2))

    def test_space_curves(self):
        """d = 3: the orthogonal map is in O(3); reversal still coincides."""
        s = np.linspace(0.0, 1.0, 120)
        O3 = [np.column_stack([s, 0.3 * s ** 2 + 0.05 * k * s, 0.2 * s ** 3 - 0.1 * k * s ** 2])
              for k in range(4)]
        ref = O3[0] + np.column_stack([0 * s, 0.1 * s ** 4, 0.05 * np.sin(4 * s)])
        a = srqd(O3, 40, 'natural', ref)
        b = srqd([c[::-1].copy() for c in O3], 40, 'natural', ref)
        assert a.Xstnd.shape == (40, 3, 4)
        assert _max_dgr(a, b) < SAME

    def test_asymmetric_quadrature_is_refused(self):
        """Reversing rows with asymmetric weights would silently re-weight the
        curve, so 'either' refuses it; 'given' is unaffected."""
        w = np.linspace(1.0, 2.0, N_RE)
        w /= w.sum()
        with pytest.raises(ValueError, match="symmetric under reversal"):
            srqd(self.O, N_RE, 'natural', quad_weights=w)
        srqd(self.O, N_RE, 'natural', quad_weights=w, traversal='given')
        nodes = np.linspace(0.0, 1.0, N_RE) ** 1.5
        with pytest.raises(ValueError, match="symmetric about 1/2"):
            srqd(self.O, N_RE, 'natural', quad_nodes=nodes)


# ---------------------------------------------------------------------------
# The reference self-check
# ---------------------------------------------------------------------------

def _t():
    return np.linspace(0.0, 2.0 * np.pi, N_RE + 1)


@pytest.mark.parametrize("name, ref, stype, curves", [
    ("circle", np.column_stack([np.cos(_t()), np.sin(_t())]), 'periodic', TestClosed.C),
    # chiral_reference's harmonics at phase 0: mirror-symmetric about t = pi/2.
    ("sym_harmonics", np.column_stack([(1 + 0.55 * np.cos(2 * _t()) + 0.30 * np.sin(3 * _t())) * np.cos(_t()),
                                       (1 + 0.55 * np.cos(2 * _t()) + 0.30 * np.sin(3 * _t())) * np.sin(_t())]),
     'periodic', TestClosed.C),
    ("segment", np.column_stack([np.linspace(-1, 1, N_RE + 1), np.zeros(N_RE + 1)]), 'natural',
     TestOpen.O),
])
def test_mirror_symmetric_reference_warns(name, ref, stype, curves):
    with pytest.warns(UserWarning, match="mirror-symmetric"):
        srqd(curves, N_RE, stype, ref)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        srqd(curves, N_RE, stype, ref, traversal='given')


def test_asymmetric_reference_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        srqd(TestClosed.C, N_RE, 'periodic', chiral_reference(N_RE))
        srqd(TestOpen.O, N_RE, 'natural', _open_ref())


# ---------------------------------------------------------------------------
# Result fields, backends, validation, and the callers that forward it
# ---------------------------------------------------------------------------

def test_result_fields_and_subset():
    a = srqd(TestClosed.C, N_RE, 'periodic', chiral_reference(N_RE))
    assert a.reversed.dtype == bool and a.reversed.shape == (5,)
    assert np.all(np.isfinite(a.traversal_margin)) and np.all(a.traversal_margin >= 0)
    sub = a.subset(np.array([True, False, True, False, True]))
    assert np.array_equal(sub.reversed, a.reversed[[0, 2, 4]])
    assert np.array_equal(sub.traversal_margin, a.traversal_margin[[0, 2, 4]])
    g = srqd(TestClosed.C, N_RE, 'periodic', chiral_reference(N_RE), traversal='given')
    assert g.reversed is None and g.traversal_margin is None
    assert g.subset(np.arange(2)).reversed is None


def test_multiprocess_matches_sequential():
    curves = TestClosed.C + [c[::-1].copy() for c in TestClosed.C]
    ref = chiral_reference(N_RE)
    seq = srqd(curves, N_RE, 'periodic', ref, n_jobs=1, backend='sequential')
    par = srqd(curves, N_RE, 'periodic', ref, n_jobs=2, backend='multiprocess')
    assert np.array_equal(seq.Xstnd, par.Xstnd)
    assert np.array_equal(seq.reversed, par.reversed)
    assert np.array_equal(seq.traversal_margin, par.traversal_margin)


def test_traversal_is_validated():
    with pytest.raises(ValueError, match="traversal must be"):
        srqd(TestClosed.C, N_RE, 'periodic', traversal='ccw')


def test_callers_forward_traversal(monkeypatch):
    """sst_tPCA, shapemmd, shape_gmmd and pooled_sst all hand it to srqd."""
    import importlib
    from evie.mmd import MMDParams
    # The module, not the like-named function evie.mmd re-exports.
    sm = importlib.import_module('evie.mmd.shapemmd')
    from evie.planar_curves import pooled_sst

    seen = []
    real = sm.srqd

    def spy(*args, **kwargs):
        seen.append(kwargs.get('traversal'))
        return real(*args, **kwargs)

    monkeypatch.setattr(sm, 'srqd', spy)
    X1, X2 = TestClosed.C[:3], [c[::-1].copy() for c in TestClosed.C[2:]]
    ref = chiral_reference(N_RE)
    params = MMDParams(shuff=20, n_jobs=1)
    sm.sst_tPCA(2, N_RE, X1, X2, params, ref_shape=ref, traversal='given')
    sm.shapemmd([2], [N_RE], X1, X2, params, ref_shape=ref, traversal='given')
    sm.shape_gmmd([2], [N_RE], X1, X2, params, ref_shape=ref, traversal='given')
    sm.sst_tPCA(2, N_RE, X1, X2, params, ref_shape=ref)
    assert seen == ['given', 'given', 'given', 'either']

    assert pooled_sst([X1, X2], N_RE, 2, ref_shape=ref, n_jobs=1,
                      traversal='given').srqd.reversed is None
    assert pooled_sst([X1, X2], N_RE, 2, ref_shape=ref, n_jobs=1).srqd.reversed is not None
