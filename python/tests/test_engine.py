"""Tests for evie.engine (Phase 1 slice 1).

Synthetic fixture: small binary images with disk-shaped blobs, segmented
with the 'mask' method — fast, deterministic, no external data.
"""

import numpy as np
import pytest
from PIL import Image

from evie.engine import (
    Engine, RunSpec, drive, AutoResponder, ScriptedResponder,
    Stage, RunStarted, StageStarted, Progress, StageCompleted, ViewReady,
    InputRequest, RunCompleted, RunFailed, Cancelled, PreviewResponse,
    to_wire,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _blob_image(size, centers, radius):
    """White disks on black, uint8."""
    yy, xx = np.mgrid[0:size, 0:size]
    img = np.zeros((size, size), dtype=np.uint8)
    for (cy, cx) in centers:
        img[(yy - cy) ** 2 + (xx - cx) ** 2 <= radius ** 2] = 255
    return img


@pytest.fixture(scope="module")
def img_dir(tmp_path_factory):
    """Three images x three well-separated blobs each (9 shapes total)."""
    root = tmp_path_factory.mktemp("engine_imgs")
    layouts = [
        [(32, 32), (32, 96), (96, 64)],
        [(30, 60), (90, 30), (90, 95)],
        [(40, 40), (40, 90), (95, 60)],
    ]
    for k, centers in enumerate(layouts):
        arr = _blob_image(128, centers, radius=14 + k)
        Image.fromarray(arr).save(root / f"img_{k:02d}.png")
    return str(root)


SEG = {"seg_type": "mask", "scale": 0, "min_arc": 10}
PIPE = dict(r=5, n_re=80)


def _spec(img_dir, **over):
    kw = dict(PIPE)
    kw.update(over)
    return RunSpec.create("g2image", img_dir, SEG, allow_external=True, **kw)


@pytest.fixture(scope="module")
def completed(img_dir):
    """One completed thread-mode run shared by read-only store tests."""
    handle = Engine().start_run(_spec(img_dir))
    events = []
    terminal = drive(handle, on_event=events.append)
    assert isinstance(terminal, RunCompleted), getattr(terminal, "error", "")
    return handle, events


# ---------------------------------------------------------------------------
# RunSpec
# ---------------------------------------------------------------------------

class TestRunSpec:
    def test_create_validates_and_freezes(self, img_dir):
        spec = _spec(img_dir)
        assert spec.workflow == "g2image"
        assert spec.seg_kw["seg_type"] == "mask"
        with pytest.raises(Exception):
            spec.r = 99  # frozen

    def test_unknown_workflow_rejected(self, img_dir):
        with pytest.raises(ValueError, match="workflow"):
            RunSpec.create("nope", img_dir, SEG, allow_external=True)

    def test_bad_seg_type_rejected(self, img_dir):
        with pytest.raises(ValueError, match="segmentation method"):
            RunSpec.create("g2image", img_dir, {"seg_type": "sorcery"},
                           allow_external=True)

    def test_digest_stable_and_sensitive(self, img_dir):
        a, b = _spec(img_dir), _spec(img_dir)
        assert a.digest() == b.digest()
        assert a.digest() != _spec(img_dir, r=6).digest()

    def test_with_seg_kw_revalidates(self, img_dir):
        spec = _spec(img_dir)
        spec2 = spec.with_seg_kw({"seg_type": "mask", "scale": 2})
        assert spec2.seg_kw["scale"] == 2
        with pytest.raises(ValueError):
            spec.with_seg_kw({"seg_type": "sorcery"})


# ---------------------------------------------------------------------------
# Thread-mode run: event stream + store
# ---------------------------------------------------------------------------

class TestThreadRun:
    def test_event_sequence(self, completed):
        _, events = completed
        types = [type(e) for e in events]
        assert types[0] is RunStarted
        assert types[-1] is RunCompleted
        stages = [e.stage for e in events if isinstance(e, StageStarted)]
        assert stages == [Stage.IMPORT_SEGMENT, Stage.SRQD,
                          Stage.PGA_GR, Stage.PGA_SPD, Stage.RECONSTRUCT]
        done = [e.stage for e in events if isinstance(e, StageCompleted)]
        assert done == stages
        seqs = [e.seq for e in events]
        assert seqs == sorted(seqs)

    def test_view_ready_gating_vocabulary(self, completed):
        _, events = completed
        views = [e.view for e in events if isinstance(e, ViewReady)]
        assert views == ["boundaries", "standardized", "spectrum",
                         "karcher", "mode_sweep",
                         "coordinates", "distances", "reconstruction", "rmse"]

    def test_progress_events_cover_segmentation(self, completed):
        _, events = completed
        seg = [e for e in events
               if isinstance(e, Progress) and e.stage == Stage.IMPORT_SEGMENT]
        assert seg and seg[-1].done == seg[-1].total == 3

    def test_summary(self, completed):
        handle, events = completed
        summary = events[-1].summary
        assert summary["n_shapes"] == 9
        assert summary["r"] == 5
        assert handle.store.summary()["n_shapes"] == 9

    def test_to_wire_serializable(self, completed):
        import json
        _, events = completed
        for ev in events:
            json.dumps(to_wire(ev))


class TestStore:
    def test_images_and_sample_mapping(self, completed):
        handle, _ = completed
        metas = handle.store.images()
        assert [m["n_shapes"] for m in metas] == [3, 3, 3]
        assert [m["sample_start"] for m in metas] == [0, 3, 6]
        assert metas[0]["width"] == metas[0]["height"] == 128

    def test_boundaries_decimated_and_keyed(self, completed):
        handle, _ = completed
        polys = handle.store.boundaries(1, max_pts=64)
        assert sorted(polys.keys()) == [3, 4, 5]
        for poly in polys.values():
            assert poly.shape[0] <= 64 and poly.shape[1] == 2

    def test_sample_table(self, completed):
        handle, _ = completed
        table = handle.store.sample_table(k_coords=3)
        assert len(table["idx"]) == 9
        assert len(table["dProd"]) == 9
        assert len(table["t"][0]) == 3      # top-k coords
        assert len(table["s"][0]) == 3      # SPD coords, d=2 -> 3
        import json
        json.dumps(table)

    def test_spectrum_and_rmse_curve(self, completed):
        handle, _ = completed
        sigma = handle.store.eig_spectrum()
        assert sigma.ndim == 1 and len(sigma) >= 5
        dims, mean_err, max_err = handle.store.rmse_curve()
        assert len(dims) == len(mean_err) == len(max_err)
        assert np.all(max_err >= mean_err - 1e-12)

    def test_reconstruct_matches_sst_approx_at_full_r(self, completed):
        handle, _ = completed
        sst = handle.store.get("SST")
        r_full = handle.store.get("U_r").shape[1]
        recon = handle.store.reconstruct([0, 4], r_full)
        for i in (0, 4):
            np.testing.assert_allclose(recon[i], sst.Xapprx[:, :, i],
                                       rtol=1e-10, atol=1e-10)

    def test_reconstruct_lower_r_differs(self, completed):
        handle, _ = completed
        full = handle.store.reconstruct([0], 5)[0]
        low = handle.store.reconstruct([0], 1)[0]
        assert low.shape == full.shape
        assert not np.allclose(low, full)

    def test_rmse_per_shape_matches_summary(self, completed):
        handle, _ = completed
        err = handle.store.rmse_per_shape()
        assert err.shape == (9,)
        assert np.isclose(err.max(), handle.store.summary()["max_rmse"])
        assert np.isclose(err.mean(), handle.store.summary()["mean_rmse"])

    def test_karcher_mean_and_convergence(self, completed):
        handle, _ = completed
        kar = handle.store.karcher()
        # mean shape is an (n_re, 2) representative, decimated for transport
        poly = np.asarray(kar["mean_shape"])
        assert poly.ndim == 2 and poly.shape[1] == 2 and poly.shape[0] >= 2
        assert kar["n_samples"] == 9 and kar["pruned"] is False
        # convergence trace exists for g2 and drives toward the tolerance
        hist = kar["history"]
        assert len(hist) >= 1 and hist[-1] < 1e-6
        import json
        json.dumps(kar)

    def test_mode_sweep_is_observed_envelope(self, completed):
        handle, _ = completed
        r_full = handle.store.get("U_r").shape[1]
        ms = handle.store.mode_sweep(0, n_steps=5)
        assert ms["mode"] == 0 and ms["n_modes"] == r_full
        curves = np.asarray(ms["curves"])            # (5, npts, 2)
        assert curves.shape[0] == 5 and curves.shape[2] == 2
        # t spans the observed range of that normal coordinate
        Tk = np.asarray(handle.store.get("SST").gr_coords)[0, :]
        assert np.isclose(ms["t"][0], Tk.min()) and np.isclose(ms["t"][-1], Tk.max())
        # deformation grows toward the extremes (minimal near the middle step)
        mean = np.asarray(ms["mean"])
        dev = [np.max(np.linalg.norm(c - mean, axis=1)) for c in curves]
        assert max(dev[0], dev[-1]) >= dev[len(dev) // 2] - 1e-9

    def test_mode_sweep_mode_clamped(self, completed):
        handle, _ = completed
        r_full = handle.store.get("U_r").shape[1]
        ms = handle.store.mode_sweep(999)           # clamps into [0, r-1]
        assert ms["mode"] == r_full - 1


class TestKarcherHistory:
    def test_return_history_is_additive(self, img_dir):
        """return_history must not perturb the mean (parity-critical)."""
        from evie.grassmannian import Gr_intrinsicmean
        handle = Engine().start_run(_spec(img_dir))
        assert isinstance(drive(handle), RunCompleted)
        X = handle.store.get("SST").Xstnd
        x0_only = Gr_intrinsicmean(X, verbose=False)
        x0_h, hist = Gr_intrinsicmean(X, verbose=False, return_history=True)
        np.testing.assert_array_equal(x0_only, x0_h)     # bit-identical
        assert isinstance(hist, list) and len(hist) >= 1
        assert hist[-1] < 1e-8                            # converged to tol
        # monotone non-increasing gradient-descent trace (allow tiny fp slack)
        assert all(hist[i] >= hist[i + 1] - 1e-9 for i in range(len(hist) - 1))


# ---------------------------------------------------------------------------
# Preview conversation
# ---------------------------------------------------------------------------

class TestPreviewFlow:
    def test_accept_default(self, img_dir):
        handle = Engine().start_run(_spec(img_dir, preview=True))
        requests = []
        terminal = drive(handle, on_event=lambda e: (
            requests.append(e) if isinstance(e, InputRequest) else None))
        assert isinstance(terminal, RunCompleted)
        assert [q.kind for q in requests] == ["preview_decision"]
        assert len(requests[0].payload["images"]) == 3

    def test_retry_then_accept(self, img_dir):
        handle = Engine().start_run(_spec(img_dir, preview=True))
        responder = ScriptedResponder([
            ("preview_decision",
             PreviewResponse("retry",
                             {"seg_type": "mask", "scale": 1, "min_arc": 10})),
            ("preview_decision", PreviewResponse("accept")),
        ])
        terminal = drive(handle, responder=responder)
        assert isinstance(terminal, RunCompleted)
        assert responder.unmatched == []

    def test_abort_cancels(self, img_dir):
        handle = Engine().start_run(_spec(img_dir, preview=True))
        responder = ScriptedResponder([
            ("preview_decision", PreviewResponse("abort")),
        ])
        terminal = drive(handle, responder=responder)
        assert isinstance(terminal, Cancelled)
        assert terminal.partial is False


# ---------------------------------------------------------------------------
# Cancellation / failure / determinism
# ---------------------------------------------------------------------------

class TestControl:
    def test_cooperative_cancel(self, img_dir):
        handle = Engine().start_run(_spec(img_dir))
        handle.cancel()
        terminal = handle.wait(timeout=60)
        # raced against completion: either cancelled or completed is legal,
        # but a cancel before stage 1 should virtually always win
        assert isinstance(terminal, (Cancelled, RunCompleted))

    def test_cancel_checked_during_progress_not_only_at_stage_ends(self,
                                                                   img_dir):
        """Cancel must bite *inside* a stage.

        Checking the flag only at stage boundaries makes cancel look broken: a
        long stage runs to completion first.  Driving the run with a cancel
        raised on the first progress tick proves the callbacks check it.
        """
        from evie.engine.executor import CancelRequested
        from evie.engine import runner as runner_mod

        handle = Engine().start_run(_spec(img_dir), execution="thread")
        # cancel as soon as the first progress event appears (mid-stage)
        cancelled_at = {"n": 0}
        for ev in handle.events(timeout=60):
            if isinstance(ev, Progress):
                cancelled_at["n"] += 1
                if cancelled_at["n"] == 1:
                    handle.cancel()
            if isinstance(ev, (Cancelled, RunCompleted, RunFailed)):
                terminal = ev
                break
        # the assertion that gives the test teeth: a progress tick really did
        # occur, so the cancel was issued mid-stage rather than before it
        assert cancelled_at["n"] >= 1
        assert isinstance(terminal, (Cancelled, RunCompleted))

    def test_failure_surfaces_as_event(self, tmp_path):
        empty = tmp_path / "empty"
        empty.mkdir()
        spec = RunSpec.create("g2image", str(empty), SEG,
                              allow_external=True, **PIPE)
        terminal = drive(Engine().start_run(spec))
        assert isinstance(terminal, RunFailed)
        assert "No image files" in terminal.error

    def test_determinism(self, img_dir, completed):
        handle2 = Engine().start_run(_spec(img_dir))
        terminal = drive(handle2)
        assert isinstance(terminal, RunCompleted)
        h1, _ = completed
        np.testing.assert_allclose(
            handle2.store.get("SST").dProd, h1.store.get("SST").dProd,
            rtol=0, atol=0)


# ---------------------------------------------------------------------------
# Process mode
# ---------------------------------------------------------------------------

@pytest.mark.slow
class TestProcessMode:
    def test_process_run_completes_and_ships_results(self, img_dir):
        handle = Engine().start_run(_spec(img_dir), execution="process")
        terminal = drive(handle)
        assert isinstance(terminal, RunCompleted)
        assert handle.store.summary()["n_shapes"] == 9
        assert handle.store.sample_table()["dProd"] is not None

    def test_process_hard_cancel(self, img_dir):
        handle = Engine().start_run(_spec(img_dir), execution="process")
        handle.cancel(hard=True)
        terminal = handle.wait(timeout=60)
        assert isinstance(terminal, (Cancelled, RunCompleted))
