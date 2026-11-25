"""Tests for the progress-callback + phase-factory plumbing.

Covers:

- ``crit_ensemble`` per-image prints gated behind ``verbose``.
- ``import_and_segment`` and ``srqd`` fire ``progress_callback`` once per
  file / per curve.
- ``_permutation_loop_chunked`` is bit-equivalent to the monolithic
  ``_permutation_loop_numba`` call and fires its callback per chunk.
- ``srqd_phase_total`` / ``mmd_phase_total`` size the per-n_re bar totals
  the workflow's phase factories use.
- ``sst_tPCA`` issues a single combined srqd call and partitions into
  ensemble-1/ensemble-2 outputs (numerical equivalence test).
- ``shapemmd`` invokes ``srqd_phase_factory`` and ``mmd_phase_factory``
  exactly once per n_re iteration in SRQD-then-MMD order.
"""

import io
import contextlib
import numpy as np
import pytest


# ---------------------------------------------------------------------------
# crit_ensemble verbose gating
# ---------------------------------------------------------------------------

class TestCritEnsembleVerbose:
    def test_default_silent(self):
        from evie.img_seg.segmentation import crit_ensemble
        # A square contour passes all default filters.
        contour = np.array([[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]],
                           dtype=float)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            crit_ensemble([contour])
        assert buf.getvalue() == ""

    def test_verbose_prints(self):
        from evie.img_seg.segmentation import crit_ensemble
        contour = np.array([[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]],
                           dtype=float)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            crit_ensemble([contour], verbose=True)
        out = buf.getvalue()
        assert "1 contours extracted" in out
        assert "1 contours are closed" in out


# ---------------------------------------------------------------------------
# import_and_segment progress callback
# ---------------------------------------------------------------------------

class TestImportAndSegmentProgress:
    def _make_layout(self, tmp_path, n=4):
        from PIL import Image
        for i in range(n):
            arr = np.zeros((40, 40), dtype=np.uint8)
            arr[10:30, 10:30] = 255
            Image.fromarray(arr).save(tmp_path / f"img_{i}.png")

    def test_callback_fires_once_per_file(self, tmp_path):
        from evie.img_seg import SegParams, import_and_segment
        self._make_layout(tmp_path, n=5)
        seen = []
        import_and_segment(
            str(tmp_path), SegParams(seg_type="mask", scale=0.0),
            progress_callback=lambda n: seen.append(n),
        )
        assert sum(seen) == 5
        assert all(n == 1 for n in seen)

    def test_curve_files_fire_once_per_file(self, tmp_path):
        """Curve datasets count files exactly as images do."""
        from evie.img_seg import SegParams, import_and_segment
        t = np.linspace(0, 2 * np.pi, 30, endpoint=False)
        for i in range(3):
            pts = np.column_stack([np.cos(t), (i + 1) * np.sin(t)])
            np.savetxt(tmp_path / f"c{i}.csv", np.vstack([pts, pts[:1]]),
                       delimiter=",")
        seen = []
        import_and_segment(str(tmp_path), SegParams(),
                           progress_callback=lambda n: seen.append(n))
        assert seen == [1, 1, 1]


# ---------------------------------------------------------------------------
# srqd progress callback
# ---------------------------------------------------------------------------

class TestSrqdProgress:
    def test_sequential_callback_per_curve(self):
        from evie.planar_curves import chiral_reference, srqd
        # The first curve is the default reference: the chiral archetype,
        # never a circle.
        base = chiral_reference(59)
        curves = [base, base * [1.1, 1.0], base * [1.0, 1.1]]
        seen = []
        srqd(
            curves, n_re=80, stype="periodic",
            n_jobs=1, backend="sequential",
            progress_callback=lambda n: seen.append(n),
        )
        assert sum(seen) == 3


# ---------------------------------------------------------------------------
# pMMD chunked dispatch
# ---------------------------------------------------------------------------

class TestPmmdChunking:
    def test_chunk_count_default(self):
        from evie.mmd.mmd import pmmd_chunk_count, PMMD_PROGRESS_CHUNKS
        assert pmmd_chunk_count(200) == PMMD_PROGRESS_CHUNKS
        assert pmmd_chunk_count(1) == 1
        assert pmmd_chunk_count(5) == 5
        assert pmmd_chunk_count(0) == 0

    def test_chunked_bit_equivalent_to_monolithic(self):
        """The same permutations must give identical MMD values whether the
        JIT'd kernel runs once over n_shuff or N times over chunks.

        Takes a pre-drawn permutation array rather than seeds: the loops no
        longer generate their own draws, because doing so made the answer
        depend on which executor ran. See test_mmd_executor_parity.py.
        """
        try:
            from evie.mmd.mmd import (
                _permutation_loop_chunked, _permutation_loop_numba,
                draw_permutations, HAS_NUMBA,
            )
        except ImportError:
            pytest.skip("numba not available")
        if not HAS_NUMBA:
            pytest.skip("numba not available")
        rng = np.random.default_rng(42)
        m, n = 8, 7
        total = m + n
        Kz = rng.standard_normal((total, total))
        Kz = (Kz + Kz.T) / 2  # symmetric (kernel matrix shape)
        n_shuff = 50
        perms = draw_permutations(total, n_shuff, rng)
        mono = _permutation_loop_numba(Kz, m, n, n_shuff, perms)
        chunked = _permutation_loop_chunked(Kz, m, n, n_shuff, perms)
        np.testing.assert_array_equal(mono, chunked)

    def test_chunked_callback_count(self):
        try:
            from evie.mmd.mmd import (
                _permutation_loop_chunked, draw_permutations,
                pmmd_chunk_count, HAS_NUMBA,
            )
        except ImportError:
            pytest.skip("numba not available")
        if not HAS_NUMBA:
            pytest.skip("numba not available")
        rng = np.random.default_rng(0)
        m, n = 5, 5
        total = m + n
        Kz = rng.standard_normal((total, total))
        Kz = (Kz + Kz.T) / 2
        n_shuff = 30
        seeds = draw_permutations(total, n_shuff, rng)
        ticks = []
        _permutation_loop_chunked(
            Kz, m, n, n_shuff, seeds,
            progress_callback=lambda n: ticks.append(n),
        )
        assert len(ticks) == pmmd_chunk_count(n_shuff)


# ---------------------------------------------------------------------------
# Per-phase progress totals (bar sizing for the workflow's phase factories)
# ---------------------------------------------------------------------------

class TestPhaseTotals:
    def test_srqd_phase_total_is_combined_curve_count(self):
        """SRQD bar covers one tick per curve in the combined ensemble."""
        from evie.mmd.shapemmd import srqd_phase_total
        assert srqd_phase_total(800, 1200) == 2000
        assert srqd_phase_total(0, 0) == 0

    def test_mmd_phase_total_is_grid_times_tests_times_chunks(self):
        from evie.mmd.shapemmd import mmd_phase_total
        from evie.mmd.mmd import MMDParams, pmmd_chunk_count
        params = MMDParams(shuff=200, test="both")
        assert mmd_phase_total(3, params) == 3 * 2 * pmmd_chunk_count(200)

    def test_mmd_phase_total_single_test(self):
        from evie.mmd.shapemmd import mmd_phase_total
        from evie.mmd.mmd import MMDParams, pmmd_chunk_count
        params = MMDParams(shuff=200, test="gr")
        assert mmd_phase_total(4, params) == 4 * 1 * pmmd_chunk_count(200)


# ---------------------------------------------------------------------------
# sst_tPCA / shapemmd plumbing — SRQD callback fires from inside sst_tPCA
# ---------------------------------------------------------------------------

class TestSstTpcaCallback:
    def _curves(self, n=8, npts=60):
        t = np.linspace(0, 2 * np.pi, npts)
        rng = np.random.default_rng(0)
        return [
            np.column_stack([
                np.cos(t) * (1 + 0.05 * rng.standard_normal(npts)),
                np.sin(t) * (1 + 0.05 * rng.standard_normal(npts)),
            ])
            for _ in range(n)
        ]

    def test_callback_fires_once_per_combined_curve(self):
        """sst_tPCA's combined-srqd dispatch fires one callback per curve
        across the concatenated ensemble (N1+N2 ticks total)."""
        from evie.mmd.shapemmd import sst_tPCA
        from evie.mmd.mmd import MMDParams
        X1, X2 = self._curves(n=4), self._curves(n=5)
        seen = []
        sst_tPCA(
            r=3, n_re=80, X1=X1, X2=X2, params=MMDParams(test="gr"),
            stype="periodic",
            progress_callback=lambda n: seen.append(n),
        )
        assert sum(seen) == len(X1) + len(X2)
        assert all(n == 1 for n in seen)

    def test_combined_srqd_partition_matches_separate_calls(self):
        """Numerical equivalence: combined srqd + partition produces the
        same SST1/SST2 batches as two separate srqd calls (the previous
        implementation).  Locks in the bit-equivalence promise."""
        import numpy as np
        from evie.mmd.shapemmd import sst_tPCA
        from evie.mmd.mmd import MMDParams
        from evie.planar_curves import srqd, arc_length_reparam
        X1, X2 = self._curves(n=4), self._curves(n=5)

        # Independently re-derive the ref shape that sst_tPCA builds.
        n_re = 80
        rnd = X1[0]
        ref_re, _, _, _ = arc_length_reparam(n_re + 1, rnd, "periodic")
        C = np.eye(n_re + 1) - np.ones((n_re + 1, n_re + 1)) / (n_re + 1)
        ref = C @ ref_re

        srqd1_ref = srqd(X1, n_re, "periodic", ref, n_jobs=1,
                         backend="sequential")
        srqd2_ref = srqd(X2, n_re, "periodic", ref, n_jobs=1,
                         backend="sequential")

        SST1, SST2, *_ = sst_tPCA(
            r=3, n_re=n_re, X1=X1, X2=X2,
            params=MMDParams(test="gr"), stype="periodic",
        )
        np.testing.assert_allclose(SST1.Xstnd, srqd1_ref.Xstnd)
        np.testing.assert_allclose(SST2.Xstnd, srqd2_ref.Xstnd)
        np.testing.assert_allclose(SST1.P, srqd1_ref.P)
        np.testing.assert_allclose(SST2.P, srqd2_ref.P)

    def test_step_callback_fires_for_karcher_and_tpca(self):
        """The four substep labels (Karcher Gr, tPCA Gr, Karcher SPD, tPCA
        SPD) each fire a step callback; a final ``None`` hides the spinner."""
        from evie.mmd.shapemmd import sst_tPCA
        from evie.mmd.mmd import MMDParams
        X1, X2 = self._curves(n=3), self._curves(n=4)
        labels = []
        sst_tPCA(
            r=2, n_re=60, X1=X1, X2=X2, params=MMDParams(test="gr"),
            stype="periodic",
            step=lambda label: labels.append(label),
        )
        assert any("Karcher mean (Grassmannian)" in (l or "") for l in labels)
        assert any("Grassmannian tPCA" in (l or "") for l in labels)
        assert any("Karcher mean (SPD)" in (l or "") for l in labels)
        assert any("SPD tPCA" in (l or "") for l in labels)
        # Final hide signal
        assert labels[-1] is None


# ---------------------------------------------------------------------------
# shapemmd phase factories — per-n_re Progress lifecycle
# ---------------------------------------------------------------------------

class TestShapemmdPhaseFactories:
    def _curves(self, n=8, npts=60):
        import numpy as np
        t = np.linspace(0, 2 * np.pi, npts)
        rng = np.random.default_rng(0)
        return [
            np.column_stack([
                np.cos(t) * (1 + 0.05 * rng.standard_normal(npts)),
                np.sin(t) * (1 + 0.05 * rng.standard_normal(npts)),
            ])
            for _ in range(n)
        ]

    def test_phase_factories_invoked_once_per_n_re(self):
        """Each n_re iteration enters and exits the SRQD phase, then the
        pMMD phase.  For two n_re values that's 2 SRQD + 2 pMMD lifecycles."""
        from contextlib import contextmanager
        from evie.mmd.shapemmd import shapemmd
        from evie.mmd.mmd import MMDParams
        X1, X2 = self._curves(n=4), self._curves(n=4)
        events = []

        @contextmanager
        def srqd_phase(n_re, n1, n2):
            events.append(("srqd_enter", n_re))
            yield (None, None)
            events.append(("srqd_exit", n_re))

        @contextmanager
        def mmd_phase(n_re, n_r):
            events.append(("mmd_enter", n_re))
            yield None
            events.append(("mmd_exit", n_re))

        shapemmd(
            r_vals=[2], nre_vals=[50, 60],
            X1=X1, X2=X2, params=MMDParams(test="gr", shuff=20),
            stype="periodic",
            srqd_phase_factory=srqd_phase,
            mmd_phase_factory=mmd_phase,
        )

        # Per n_re: srqd_enter, srqd_exit, mmd_enter, mmd_exit.  Order
        # matters — SRQD fully closes before pMMD opens, then next n_re.
        assert events == [
            ("srqd_enter", 50), ("srqd_exit", 50),
            ("mmd_enter", 50), ("mmd_exit", 50),
            ("srqd_enter", 60), ("srqd_exit", 60),
            ("mmd_enter", 60), ("mmd_exit", 60),
        ]

    def test_advance_callbacks_fire_from_correct_phase(self):
        """SRQD-phase advances should sum to N1+N2 per n_re iteration; MMD
        advances should sum to mmd_phase_total per iteration."""
        from contextlib import contextmanager
        from evie.mmd.shapemmd import shapemmd, mmd_phase_total
        from evie.mmd.mmd import MMDParams
        X1, X2 = self._curves(n=5), self._curves(n=4)
        params = MMDParams(test="gr", shuff=20)

        srqd_advances, mmd_advances = [], []

        @contextmanager
        def srqd_phase(n_re, n1, n2):
            yield (lambda n: srqd_advances.append(n), lambda label: None)

        @contextmanager
        def mmd_phase(n_re, n_r):
            yield lambda n: mmd_advances.append(n)

        shapemmd(
            r_vals=[2], nre_vals=[50],
            X1=X1, X2=X2, params=params, stype="periodic",
            srqd_phase_factory=srqd_phase,
            mmd_phase_factory=mmd_phase,
        )

        assert sum(srqd_advances) == len(X1) + len(X2)
        assert sum(mmd_advances) == mmd_phase_total(1, params)
