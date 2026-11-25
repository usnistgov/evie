"""Tests for the mmdg2image engine runner + CLI parity."""

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image as PILImage
from unittest.mock import patch

from evie.theme import make_console
from evie.engine import (
    Engine, RunSpec, drive, EnsembleResults,
    Stage, StageStarted, Progress, StageCompleted, ViewReady,
    RunCompleted, RunFailed, Cancelled,
)


def _blob_image(size, centers, radius):
    yy, xx = np.mgrid[0:size, 0:size]
    img = np.zeros((size, size), dtype=np.uint8)
    for (cy, cx) in centers:
        img[(yy - cy) ** 2 + (xx - cx) ** 2 <= radius ** 2] = 255
    return img


@pytest.fixture(scope="module")
def two_group_dir(tmp_path_factory):
    """new/ and old/ subdirs, two images each, three blobs per image."""
    root = tmp_path_factory.mktemp("mmd_imgs")
    layouts = {
        "new": [[(32, 32), (32, 96), (96, 64)], [(30, 60), (90, 30), (90, 95)]],
        "old": [[(40, 40), (40, 90), (95, 60)], [(35, 70), (85, 35), (88, 92)]],
    }
    for label, per_img in layouts.items():
        sub = root / label
        sub.mkdir()
        for k, centers in enumerate(per_img):
            # old/ gets bigger blobs so the ensembles genuinely differ
            r = 13 if label == "new" else 17
            PILImage.fromarray(_blob_image(128, centers, r)).save(
                sub / f"img_{k:02d}.png")
    return str(root)


@pytest.fixture(scope="module")
def subdir_plus_root_dir(tmp_path_factory):
    """One subdir plus loose top-level images.

    Loose files get the 'root' label once any subdirectory exists, so this
    layout must not be inferred as a two-sample test of 'only' vs 'root'.
    """
    root = tmp_path_factory.mktemp("mmd_subdir_root")
    sub = root / "only"
    sub.mkdir()
    for k, centers in enumerate([[(32, 32), (32, 96), (96, 64)],
                                 [(30, 60), (90, 30), (90, 95)]]):
        PILImage.fromarray(_blob_image(128, centers, 13)).save(
            sub / f"img_{k:02d}.png")
    PILImage.fromarray(
        _blob_image(128, [(40, 40), (95, 60)], 17)).save(root / "stray.png")
    return str(root)


@pytest.fixture(scope="module")
def three_group_dir(tmp_path_factory):
    """Three subdirs — the silent-truncation case."""
    root = tmp_path_factory.mktemp("mmd_three")
    for label, r in (("a", 12), ("b", 15), ("c", 18)):
        sub = root / label
        sub.mkdir()
        for k, centers in enumerate([[(32, 32), (32, 96), (96, 64)],
                                     [(30, 60), (90, 30), (90, 95)]]):
            PILImage.fromarray(_blob_image(128, centers, r)).save(
                sub / f"img_{k:02d}.png")
    return str(root)


@pytest.fixture(scope="module")
def flat_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("mmd_flat")
    PILImage.fromarray(
        _blob_image(128, [(32, 32), (96, 96)], 14)).save(root / "only.png")
    return str(root)


SEG = {"seg_type": "mask", "scale": 0, "min_arc": 10}
GRID = dict(r_vals=[2, 3], nre_vals=[40, 60], shuff=25, test="both")


def _spec(img_dir, **over):
    kw = dict(GRID, allow_external=True)    # pytest temp dirs: outside data/
    kw.update(over)
    return RunSpec.create("mmdg2image", img_dir, SEG, **kw)


class TestSpecMMD:
    def test_requires_grids(self, two_group_dir):
        with pytest.raises(ValueError, match="r_vals"):
            RunSpec.create("mmdg2image", two_group_dir, SEG,
                           allow_external=True)

    def test_validates_grid_and_test(self, two_group_dir):
        with pytest.raises(ValueError):
            _spec(two_group_dir, r_vals=[0, 2])
        with pytest.raises(ValueError):
            _spec(two_group_dir, test="banana")

    def test_grid_values_have_the_one_ensemble_upper_limits(self, two_group_dir):
        """r_vals and nre_vals stop where r and n_re do: 500 and 2000."""
        _spec(two_group_dir, r_vals=[2, 500], nre_vals=[40, 2000])
        with pytest.raises(ValueError, match="r_vals entries must be <= 500"):
            _spec(two_group_dir, r_vals=[2, 501])
        with pytest.raises(ValueError, match="nre_vals entries must be <= 2000"):
            _spec(two_group_dir, nre_vals=[40, 2001])

    def test_a_huge_range_in_a_request_is_refused(self, two_group_dir):
        body = {"workflow": "mmdg2image", "img_dir": str(two_group_dir),
                "seg_kw": SEG, "r_vals": "1:1:1e9", "nre_vals": "40"}
        with pytest.raises(ValueError, match="at most 2000 values"):
            RunSpec.from_mapping(body, allow_external=True)

    def test_list_lengths_and_permutations_are_capped(self, two_group_dir):
        """Lists sent as lists, not text, hold at most 2000 values too, and a
        test takes at most 10,000 permutations."""
        assert _spec(two_group_dir, shuff=10000).shuff == 10000
        with pytest.raises(ValueError, match=r"shuff must be in \[1, 10000\]"):
            _spec(two_group_dir, shuff=10001)
        for key, vals in (("r_vals", [2] * 2001), ("nre_vals", [40] * 2001),
                          ("scales", [1.0] * 2001)):
            with pytest.raises(ValueError, match=f"{key} may hold at most 2000"):
                _spec(two_group_dir, **{key: vals})

    def test_per_label_seg_validated(self, two_group_dir):
        with pytest.raises(ValueError, match="segmentation method"):
            _spec(two_group_dir,
                  seg_kw_per_label={"new": {"seg_type": "sorcery"}})


@pytest.fixture(scope="module")
def completed(two_group_dir):
    np.random.seed(0)
    handle = Engine().start_run(_spec(two_group_dir))
    events = []
    terminal = drive(handle, on_event=events.append)
    assert isinstance(terminal, RunCompleted), getattr(terminal, "error", "")
    return handle, events, terminal


class TestMMDRun:
    def test_stages_and_views(self, completed):
        _, events, _ = completed
        stages = [e.stage for e in events if isinstance(e, StageStarted)]
        assert stages == [Stage.IMPORT_SEGMENT, Stage.MMD]
        views = [e.view for e in events if isinstance(e, ViewReady)]
        assert views == ["boundaries", "ensembles", "decisions", "witness",
                         "distances"]   # distances: unified per-sample view

    def test_split_summary(self, completed):
        _, events, terminal = completed
        imp = [e for e in events if isinstance(e, StageCompleted)
               and e.stage == Stage.IMPORT_SEGMENT][0]
        assert imp.summary["lbl"] == ["new", "old"]
        assert imp.summary["n1"] == 6 and imp.summary["n2"] == 6
        assert terminal.summary["n_shapes"] == 12

    def test_grid_results_in_store(self, completed):
        handle, _, _ = completed
        rslt = np.atleast_3d(np.asarray(handle.store.get("rslt")))
        assert rslt.shape == (2, 2, 2)          # r x n_re x tests
        assert np.asarray(handle.store.get("MMD")).shape[:2] == (2, 2)
        assert handle.store.get("wit1") is not None
        assert handle.store.get("lbl") == ["new", "old"]

    def test_phase_progress_labels(self, completed):
        _, events, _ = completed
        labels = {e.label for e in events if isinstance(e, Progress)}
        assert any(l.startswith("SRQD (n_re=40") for l in labels)
        assert any(l.startswith("pMMD (n_re=60") for l in labels)

    def test_single_group_aborts_with_partial_store(self, flat_dir):
        handle = Engine().start_run(_spec(flat_dir))
        terminal = drive(handle)
        assert isinstance(terminal, Cancelled)
        assert handle.store.get("single_group") is True
        assert len(handle.store.get("bnd")) == 2

    def test_subdir_plus_root_is_not_a_silent_two_sample(
            self, subdir_plus_root_dir):
        """The reported bug: one subfolder + loose files must NOT auto-compare.

        Before round 8 this ran happily as 'only' vs 'root' and produced a
        confident MMD result for a comparison nobody designed.
        """
        handle = Engine().start_run(_spec(subdir_plus_root_dir))
        terminal = drive(handle)
        assert isinstance(terminal, Cancelled)

    def test_subdir_plus_root_runs_when_chosen_explicitly(
            self, subdir_plus_root_dir):
        """...but it is still allowed when the user asks for it on purpose."""
        handle = Engine().start_run(
            _spec(subdir_plus_root_dir, group_a="only", group_b="root"))
        terminal = drive(handle)
        assert isinstance(terminal, RunCompleted)

    def test_three_groups_refuse_to_truncate(self, three_group_dir):
        """Extra groups must not be dropped silently."""
        handle = Engine().start_run(_spec(three_group_dir))
        terminal = drive(handle)
        assert isinstance(terminal, Cancelled)

    def test_explicit_groups_select_the_named_pair(self, three_group_dir):
        """An explicit choice picks that pair, not the first two."""
        handle = Engine().start_run(
            _spec(three_group_dir, group_a="b", group_b="c"))
        terminal = drive(handle)
        assert isinstance(terminal, RunCompleted)
        assert list(handle.store.get("lbl")) == ["b", "c"]

    def test_unknown_group_rejected_by_spec(self, three_group_dir):
        with pytest.raises(ValueError, match="unknown ensemble"):
            _spec(three_group_dir, group_a="a", group_b="nope")

    def test_groups_must_differ_and_pair(self, three_group_dir):
        with pytest.raises(ValueError, match="must differ"):
            _spec(three_group_dir, group_a="a", group_b="a")
        with pytest.raises(ValueError, match="together"):
            _spec(three_group_dir, group_a="a")

    def test_saved_set_runs_as_an_ordinary_dataset(self, three_group_dir,
                                                   flat_dir, tmp_path):
        """A saved ensemble set spanning directories runs with no special path.

        This is the whole design: the manifest resolves in
        _discover_file_label_pairs, so the runner never learns it is not a
        directory of subfolders.
        """
        from evie.ensembles import write_manifest
        from evie.img_seg import _discover_file_label_pairs
        a_dir = str(Path(three_group_dir) / "a")
        fa = [p.name for p, _ in _discover_file_label_pairs(a_dir)]
        fb = [p.name for p, _ in _discover_file_label_pairs(flat_dir)]
        dest = tmp_path / "study.ensemble"
        write_manifest(dest, [
            {"label": "mine", "sources": [
                {"dir": a_dir, "indices": [0, 1], "files": fa[:2]}]},
            {"label": "theirs", "sources": [
                {"dir": flat_dir, "indices": [0], "files": fb[:1]}]},
        ], name="study")

        handle = Engine().start_run(_spec(str(dest)))
        assert isinstance(drive(handle), RunCompleted)
        assert list(handle.store.get("lbl")) == ["mine", "theirs"]

    def test_saved_set_supports_per_ensemble_segmentation(self,
                                                          three_group_dir,
                                                          tmp_path):
        """Per-ensemble seg must work even though labels are not subdirectories.

        The runner cannot join a label onto img_dir for a saved set, so it
        selects each label's images by position instead.
        """
        from evie.ensembles import write_manifest
        from evie.img_seg import _discover_file_label_pairs
        a_dir = str(Path(three_group_dir) / "a")
        b_dir = str(Path(three_group_dir) / "b")
        fa = [p.name for p, _ in _discover_file_label_pairs(a_dir)]
        fb = [p.name for p, _ in _discover_file_label_pairs(b_dir)]
        dest = tmp_path / "perens.ensemble"
        write_manifest(dest, [
            {"label": "one", "sources": [
                {"dir": a_dir, "indices": [0, 1], "files": fa[:2]}]},
            {"label": "two", "sources": [
                {"dir": b_dir, "indices": [0, 1], "files": fb[:2]}]},
        ], name="perens")

        spec = _spec(str(dest), seg_kw_per_label={
            "one": {"seg_type": "mask", "scale": 0, "min_arc": 10},
            "two": {"seg_type": "mask", "scale": 0, "min_arc": 10},
        })
        handle = Engine().start_run(spec)
        assert isinstance(drive(handle), RunCompleted)
        infos = handle.store.get("img_info")
        assert {i.label for i in infos} == {"one", "two"}

    def test_saved_set_refuses_when_a_source_changed(self, three_group_dir,
                                                     tmp_path):
        """A renamed source file must stop the run, not shift membership.

        Indices address positions, so a changed directory would otherwise make
        the same manifest describe a different comparison — silently.
        """
        from evie.ensembles import write_manifest, resolve
        from evie.ensembles import EnsembleManifestError
        from evie.img_seg import _discover_file_label_pairs
        src = tmp_path / "src"
        src.mkdir()
        for k, centers in enumerate([[(32, 32)], [(60, 60)], [(90, 90)]]):
            PILImage.fromarray(_blob_image(128, centers, 12)).save(
                src / f"s{k}.png")
        names = [p.name for p, _ in _discover_file_label_pairs(src)]
        dest = tmp_path / "fragile.ensemble"
        write_manifest(dest, [
            {"label": "x", "sources": [
                {"dir": str(src), "indices": [0], "files": [names[0]]}]},
            {"label": "y", "sources": [
                {"dir": str(src), "indices": [1], "files": [names[1]]}]},
        ], name="fragile")
        # (temp folders lie outside the data root, hence allow_external)
        assert len(resolve(dest, allow_external=True)) == 2   # fine as saved

        (src / names[0]).rename(src / "zzz.png")   # reorders discovery
        with pytest.raises(EnsembleManifestError, match="changed since"):
            resolve(dest, allow_external=True)

    def test_saved_set_naming_itself_is_refused_not_recursed(self, tmp_path):
        """A set whose source is itself (or two sets naming each other) must
        raise the manifest error, which every caller already handles.

        It used to recurse until Python gave up.  RecursionError is not a
        manifest error, so nothing caught it, and one such directory under the
        data root made the dashboard's whole dataset list answer 500.
        """
        import json
        from evie.ensembles import (EnsembleManifestError, count_images,
                                    resolve)

        def _set(dest, source_dir):
            dest.mkdir()
            (dest / "manifest.json").write_text(json.dumps({
                "schema": 1, "name": dest.stem, "ensembles": [
                    {"label": "x", "sources": [{"dir": str(source_dir),
                                                "indices": [0]}]},
                    {"label": "y", "sources": [{"dir": str(source_dir),
                                                "indices": [1]}]}]}),
                encoding="utf-8")

        loop = tmp_path / "loop.ensemble"
        _set(loop, loop)
        with pytest.raises(EnsembleManifestError, match="leads back"):
            resolve(loop, allow_external=True)
        assert count_images(loop, allow_external=True) == 0   # not a crash

        ping, pong = tmp_path / "ping.ensemble", tmp_path / "pong.ensemble"
        _set(ping, pong)
        _set(pong, ping)
        with pytest.raises(EnsembleManifestError, match="leads back"):
            resolve(ping, allow_external=True)

    def test_saved_set_may_draw_on_another_saved_set(self, three_group_dir,
                                                     tmp_path):
        """Only a chain that returns to its start is refused; a set built from
        another set still resolves to that set's images."""
        from evie.ensembles import resolve, write_manifest
        from evie.img_seg import _discover_file_label_pairs
        a_dir = str(Path(three_group_dir) / "a")
        b_dir = str(Path(three_group_dir) / "b")
        fa = [p.name for p, _ in _discover_file_label_pairs(a_dir)]
        fb = [p.name for p, _ in _discover_file_label_pairs(b_dir)]
        inner = tmp_path / "inner.ensemble"
        write_manifest(inner, [
            {"label": "one", "sources": [
                {"dir": a_dir, "indices": [0, 1], "files": fa[:2]}]},
            {"label": "two", "sources": [
                {"dir": b_dir, "indices": [0, 1], "files": fb[:2]}]},
        ], name="inner")
        inner_files = [p for p, _ in resolve(inner, allow_external=True)]

        outer = tmp_path / "outer.ensemble"
        write_manifest(outer, [
            {"label": "left", "sources": [
                {"dir": str(inner), "indices": [0, 1]}]},
            {"label": "right", "sources": [
                {"dir": str(inner), "indices": [2, 3]}]},
        ], name="outer")
        got = resolve(outer, allow_external=True)
        assert [p for p, _ in got] == inner_files
        assert [lab for _, lab in got] == ["left", "left", "right", "right"]

    # -- allow_external travels on the spec ---------------------------------
    #
    # A saved set's sources are opened inside the run, on another thread or in
    # a child process, where the launcher's scope does not reach.  The spec is
    # what crosses, so it carries the launcher's choice.

    @staticmethod
    def _outside_set(tmp_path, three_group_dir):
        """A saved set whose sources (pytest temp dirs) lie outside the data
        root."""
        from evie.ensembles import write_manifest
        from evie.img_seg import _discover_file_label_pairs
        a_dir = str(Path(three_group_dir) / "a")
        b_dir = str(Path(three_group_dir) / "b")
        fa = [p.name for p, _ in _discover_file_label_pairs(a_dir)]
        fb = [p.name for p, _ in _discover_file_label_pairs(b_dir)]
        dest = tmp_path / "crossing.ensemble"
        write_manifest(dest, [
            {"label": "one", "sources": [
                {"dir": a_dir, "indices": [0, 1], "files": fa[:2]}]},
            {"label": "two", "sources": [
                {"dir": b_dir, "indices": [0, 1], "files": fb[:2]}]},
        ], name="crossing")
        return str(dest)

    def test_the_flag_reaches_a_run_in_a_child_process(self, three_group_dir,
                                                      tmp_path):
        dest = self._outside_set(tmp_path, three_group_dir)
        handle = Engine().start_run(_spec(dest), execution="process")
        assert isinstance(drive(handle), RunCompleted)

    def test_a_request_cannot_grant_itself_external_sources(self,
                                                           three_group_dir,
                                                           tmp_path):
        """from_mapping takes the flag from the launcher, never from the body
        of a request or a config file."""
        dest = self._outside_set(tmp_path, three_group_dir)
        body = {"workflow": "mmdg2image", "img_dir": dest, "seg_kw": SEG,
                "allow_external": True, **GRID}
        with pytest.raises(ValueError, match="outside the allowed"):
            RunSpec.from_mapping(body, allow_external=False)
        spec = RunSpec.from_mapping(body, allow_external=True)
        assert spec.allow_external is True

    def test_the_flag_is_kept_by_with_seg_kw_and_left_out_of_the_digest(
            self, two_group_dir):
        import evie.validation as validation
        root = Path(two_group_dir).parent
        with patch.object(validation, "_data_root", lambda: root):
            closed = _spec(two_group_dir, allow_external=False)
            opened = _spec(two_group_dir, allow_external=True)
            assert closed.allow_external is False
            assert opened.allow_external is True
            # launch policy, not what the run computes
            assert closed.digest() == opened.digest()
            # and a derived spec keeps it, rather than skipping the check
            again = closed.with_seg_kw({**SEG, "scale": 1.0})
            assert again.allow_external is False

    def test_r_equal_to_first_ensemble_size(self, two_group_dir):
        """r == len(ensemble 1) must not confuse the combined view.

        ``gr_coords`` is (r, N); testing only ``a1.shape[0] == SST1.N`` read a
        square ``gr_coords`` as row-indexed (N, d) and the assignment blew up.
        It depends only
        on numbers the user picks, so it was reachable straight from the UI.
        """
        handle = Engine().start_run(_spec(two_group_dir))
        drive(handle)
        n1 = int(handle.store.get("n1") or 0) or None
        # pick r equal to the first ensemble's sample count
        h2 = Engine().start_run(_spec(two_group_dir, r_vals=[n1 or 3],
                                      nre_vals=[40]))
        assert isinstance(drive(h2), RunCompleted)

    def test_discover_groups_matches_run_labels(self, subdir_plus_root_dir):
        """The selection list is exactly what a run produces."""
        from evie.img_seg import discover_groups
        assert discover_groups(subdir_plus_root_dir) == ["only", "root"]

    def test_ensembles_injection_skips_import(self, flat_dir):
        h1 = Engine().start_run(_spec(flat_dir))
        drive(h1)
        bnd = h1.store.get("bnd")
        ens = EnsembleResults(X1=[bnd[0]], X2=[bnd[1]], lbl=["a", "b"],
                              bnd=bnd, labels=h1.store.get("labels"),
                              img_info=h1.store.get("img_info"))
        np.random.seed(1)
        h2 = Engine().start_run(_spec(flat_dir), ensembles=ens)
        events = []
        terminal = drive(h2, on_event=events.append)
        assert isinstance(terminal, RunCompleted)
        imp = [e for e in events if isinstance(e, StageCompleted)
               and e.stage == Stage.IMPORT_SEGMENT][0]
        assert imp.summary["injected"] is True
        assert not any(isinstance(e, Progress)
                       and e.stage == Stage.IMPORT_SEGMENT for e in events)

    def test_per_label_segmentation(self, two_group_dir):
        np.random.seed(2)
        spec = _spec(two_group_dir, seg_kw_per_label={
            "new": {"seg_type": "mask", "scale": 0, "min_arc": 10},
            "old": {"seg_type": "mask", "scale": 1, "min_arc": 10},
        })
        handle = Engine().start_run(spec)
        terminal = drive(handle)
        assert isinstance(terminal, RunCompleted)
        assert terminal.summary["lbl"] == ["new", "old"]
        assert terminal.summary["n1"] == 6


class TestCliMMDOnEngine:
    def _run_cli(self, img_dir, sweep_scales=None):
        from evie.workflows import mmd_g2_image
        buf = io.StringIO()
        console = make_console(file=buf, force_terminal=False, width=110)
        captured = {}

        def _fake_prompt_save(console_, results, img_dir_, wf):
            captured["results"] = results
            return False

        # with sweep_scales, answer YES to the "Run scale sweep?" confirm
        # only (every other confirm keeps the quick-path default of no)
        def _confirm(prompt, *a, **k):
            return sweep_scales is not None and "scale sweep" in str(prompt)

        with patch("evie.save.prompt_save", _fake_prompt_save), \
             patch("evie.workflows.offer_plot_menu", return_value=[]), \
             patch("evie.workflows.render_plots_with_spinner",
                   return_value=True), \
             patch("evie.workflows.mmd_g2_image.save_session"), \
             patch("rich.prompt.Confirm.ask", side_effect=_confirm), \
             patch("evie.prompts.prompt_scale_sweep_params",
                   return_value=list(sweep_scales or [])), \
             patch("evie.plots.plot_scale_sweep", return_value=None), \
             patch("evie.load.prompt_scale_landscape", return_value=None), \
             patch("evie.workflows.mmd_g2_image._resolve_config_defaults",
                   return_value={"seg_type": "mask", "scale": 0,
                                 "min_arc": 10}), \
             patch("evie.workflows.mmd_g2_image._resolve_mmd_config",
                   return_value={"r_vals": [2, 3], "nre_vals": [40, 60],
                                 "alpha": 0.05, "shuff": 25, "test": "both"}):
            ok = mmd_g2_image.run(console, quick=True,
                                  img_dir_override=img_dir,
                                  allow_external=True)
        return ok, buf.getvalue(), captured.get("results")

    def test_quick_compare_matches_engine(self, two_group_dir):
        np.random.seed(7)
        ok, transcript, results = self._run_cli(two_group_dir)
        assert results is not None, transcript

        np.random.seed(7)
        handle = Engine().start_run(_spec(two_group_dir))
        assert isinstance(drive(handle), RunCompleted)

        # deterministic quantities must match exactly
        np.testing.assert_array_equal(results["MMD"],
                                      np.asarray(handle.store.get("MMD")))
        np.testing.assert_array_equal(results["U_r"],
                                      np.asarray(handle.store.get("U_r")))

    def test_transcript_milestones(self, two_group_dir):
        np.random.seed(7)
        _, transcript, _ = self._run_cli(two_group_dir)
        for line in (
            "--- Compare Ensembles (mmdG2Image) ---",
            "Ensemble 1 (new): 6 shapes",
            "Ensemble 2 (old): 6 shapes",
            "MMD Summary",
            "Permutations",
        ):
            assert line in transcript, f"missing: {line}\n---\n{transcript}"

    def test_scale_sweep_matches_engine(self, two_group_dir):
        """The engine's sweep stage is bit-identical to the interactive
        workflow's _run_scale_sweep (same seed, same RNG stream: main
        shapemmd → per-scale sweep_ensembles + shapemmd)."""
        np.random.seed(11)
        ok, transcript, results = self._run_cli(two_group_dir,
                                                sweep_scales=[0.0, 1.0])
        assert results is not None and "MMD_all" in results, transcript

        np.random.seed(11)
        handle = Engine().start_run(_spec(two_group_dir, scales=[0.0, 1.0]))
        assert isinstance(drive(handle), RunCompleted)
        for key in ("scale_vals", "MMD_all", "rslt_all", "tThresh_all",
                    "Nshp"):
            np.testing.assert_array_equal(
                np.asarray(results[key], dtype=float),
                np.asarray(handle.store.get(key), dtype=float),
                err_msg=key)


@pytest.fixture(scope="module")
def swept(two_group_dir):
    np.random.seed(3)
    handle = Engine().start_run(_spec(two_group_dir, scales=[0, 1.5]))
    events = []
    terminal = drive(handle, on_event=events.append)
    assert isinstance(terminal, RunCompleted), getattr(terminal, "error", "")
    return handle, events, terminal


class TestScaleSweep:
    def test_spec_validation(self, two_group_dir):
        assert _spec(two_group_dir).scales is None
        assert _spec(two_group_dir, scales=[0, 2]).scales == (0.0, 2.0)
        with pytest.raises(ValueError, match="scales"):
            _spec(two_group_dir, scales=[3])
        with pytest.raises(ValueError, match="scales"):
            _spec(two_group_dir, scales=[-1, 2])
        g2 = RunSpec.create("g2image", two_group_dir,
                            SEG, allow_external=True, scales=[1, 2])
        assert g2.scales is None

    def test_stages_views_and_arrays(self, swept):
        handle, events, terminal = swept
        stages = [e.stage for e in events if isinstance(e, StageStarted)]
        assert stages == [Stage.IMPORT_SEGMENT, Stage.MMD, Stage.SWEEP]
        views = [e.view for e in events if isinstance(e, ViewReady)]
        assert views[-1] == "sweep"
        done = [e for e in events if isinstance(e, StageCompleted)
                and e.stage == Stage.SWEEP][0]
        assert done.summary["n_scales"] == 2
        assert terminal.summary["n_scales"] == 2
        assert np.asarray(handle.store.get("MMD_all")).shape == (2, 2, 2, 2)
        assert np.asarray(handle.store.get("Nshp")).shape == (2, 2)
        # scale 0 re-segments with the run's own params → same ensemble sizes
        assert (np.asarray(handle.store.get("Nshp"))[0] == [6, 6]).all()

    def test_the_sweep_counts_its_segmentation(self, swept):
        """The sweep segments every image once, and counts them as the import
        does, instead of standing at 0 until that ends."""
        _, events, _ = swept
        seg = [e for e in events if isinstance(e, Progress)
               and e.stage == Stage.SWEEP and "segmenting the images" in e.label]
        assert [e.done for e in seg] == [0, 1, 2, 3, 4]      # four images
        assert {e.total for e in seg} == {4}

    def test_store_decisions(self, swept):
        handle, _, _ = swept
        d = handle.store.decisions()
        assert d["r_vals"] == [2, 3] and d["nre_vals"] == [40, 60]
        assert d["tests"] == ["gr", "spd"]
        assert np.asarray(d["ambig"], dtype=float).shape == (2, 2)
        assert d["scale"] is None
        ds = handle.store.decisions(scale=1)
        assert ds["scale"] == 1.5
        with pytest.raises(RuntimeError, match="out of range"):
            handle.store.decisions(scale=5)

    def test_store_sweep(self, swept):
        handle, _, _ = swept
        sw = handle.store.sweep()
        assert sw["scale_vals"] == [0.0, 1.5]
        assert np.asarray(sw["ambig"], dtype=float).shape == (2, 2, 2)
        g = np.asarray(sw["ambig_global"], dtype=float)
        assert g.shape == (2, 2)
        ok = ~np.isnan(g)
        assert ((g[ok] >= 0) & (g[ok] <= 1)).all()
        assert np.asarray(sw["rejects"]).shape == (2, 2)

    def test_store_raises_without_sweep_or_mmd(self, completed):
        handle, _, _ = completed
        handle.store.decisions()             # grid exists → fine
        with pytest.raises(RuntimeError, match="no scale sweep"):
            handle.store.sweep()
        from evie.engine.store import ResultStore
        with pytest.raises(RuntimeError, match="mmd run required"):
            ResultStore().decisions()


class TestSweepMaskCache:
    """The mask-cache fast path is BIT-IDENTICAL to full re-segmentation.

    scale only enters grey_seg at the final mask→boundary extraction
    (Gaussian-smoothed 0.5 level set), so segmenting once and replaying the
    extraction tail per scale must reproduce the re-segmenting path exactly
    — including scale=0 (the direct find_contours branch) and larger scales
    where the blur merges/kills contours before the arc-length filter.
    """

    @staticmethod
    def _assert_same(fast, slow):
        assert len(fast) == len(slow)
        for f, s in zip(fast, slow):
            np.testing.assert_array_equal(f, s)

    def test_fast_equals_slow_single_dir(self, two_group_dir):
        from evie.workflows.mmd_g2_image import (
            build_sweep_cache, sweep_ensembles,
        )
        cache = build_sweep_cache(two_group_dir, SEG)
        for scale in (0.0, 1.0, 2.5, 6.0):
            slow1, slow2 = sweep_ensembles(two_group_dir, SEG, scale,
                                           ["new", "old"])
            fast1, fast2 = sweep_ensembles(two_group_dir, SEG, scale,
                                           ["new", "old"], cache=cache)
            self._assert_same(fast1, slow1)
            self._assert_same(fast2, slow2)

    def test_fast_equals_slow_per_label(self, two_group_dir):
        from evie.workflows.mmd_g2_image import (
            build_sweep_cache, sweep_ensembles,
        )
        per = {"new": {"seg_type": "mask", "scale": 0, "min_arc": 10},
               "old": {"seg_type": "mask", "scale": 1, "min_arc": 10}}
        cache = build_sweep_cache(two_group_dir, SEG, seg_kw_per_label=per)
        for scale in (0.0, 2.0):
            slow1, slow2 = sweep_ensembles(two_group_dir, SEG, scale,
                                           ["new", "old"],
                                           seg_kw_per_label=per)
            fast1, fast2 = sweep_ensembles(two_group_dir, SEG, scale,
                                           ["new", "old"],
                                           seg_kw_per_label=per, cache=cache)
            self._assert_same(fast1, slow1)
            self._assert_same(fast2, slow2)


# ---------------------------------------------------------------------------
# cut in two-sample runs
# ---------------------------------------------------------------------------

class TestCutInTwoSampleRuns:
    """`cut` reached the single-ensemble runner only; two-sample runs dropped
    it silently.  Genuine exceedance of pi/4 is hard to produce on demand, so
    one removal is forced through Gr_PGA to test the plumbing end to end:
    the flag reaches shapemmd, the survivors are realigned with their
    boundaries, and the store is told the sample/boundary identity is gone."""

    @staticmethod
    def _drop_first(monkeypatch):
        # the MODULE: `import evie.mmd.shapemmd` yields the function of the
        # same name, which the package re-exports over the submodule
        import sys
        import evie.mmd.shapemmd  # noqa: F401  (ensure loaded)
        smmd = sys.modules["evie.mmd.shapemmd"]
        real = smmd.Gr_PGA

        def forced(X0, X, r, sample_idx=None, verbose=True, cut=False):
            if not cut:
                return real(X0, X, r, sample_idx, verbose=verbose)
            keep = np.ones(X.shape[2], dtype=bool)
            keep[0] = False                    # the first shape of ensemble 1
            sub = None if sample_idx is None else sample_idx[keep]
            res = real(X0, X[:, :, keep], r, sub, verbose=False)
            res.kept, res.X0 = keep, X0
            return res
        monkeypatch.setattr(smmd, "Gr_PGA", forced)

    def test_cut_reaches_shapemmd_and_realigns(self, two_group_dir, monkeypatch):
        self._drop_first(monkeypatch)
        handle = Engine().start_run(_spec(two_group_dir, cut=True))
        terminal = drive(handle)
        assert isinstance(terminal, RunCompleted), terminal
        assert terminal.summary["n_removed"] == 1
        store = handle.store
        assert store.get("pruned") is True
        n1, n2 = terminal.summary["n1"], terminal.summary["n2"]
        comb = store.get("SST")
        assert comb is not None and comb.N == n1 + n2 - 1
        assert list(comb.labels).count("new") == n1 - 1
        assert store.get("SST1").kept is not None and not store.get("SST1").kept[0]

    def test_without_cut_nothing_is_marked_pruned(self, two_group_dir):
        handle = Engine().start_run(_spec(two_group_dir))
        terminal = drive(handle)
        assert isinstance(terminal, RunCompleted)
        assert "n_removed" not in terminal.summary
        assert not handle.store.get("pruned", False)