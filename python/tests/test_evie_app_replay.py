"""Tests for the in-menu replay entry (``[r]`` -> ``_offer_replay``).

The replay used to fire as a startup gate before the main menu; it now
lives behind a menu entry so the main menu loads immediately.
"""

from io import StringIO
from unittest.mock import patch, MagicMock

from rich.console import Console

from evie.theme import EVIE_THEME


def _capture_console():
    buf = StringIO()
    return Console(file=buf, theme=EVIE_THEME, width=120,
                   color_system=None), buf


# ---------------------------------------------------------------------------
# _offer_replay
# ---------------------------------------------------------------------------

class TestOfferReplay:
    def test_returns_none_when_no_sessions(self):
        from evie.app import _offer_replay
        console, buf = _capture_console()
        with patch("evie.app.load_sessions", return_value=[]):
            assert _offer_replay(console, config=None) is None
        assert "No replayable sessions" in buf.getvalue()

    def test_returns_none_when_user_cancels(self):
        from evie.app import _offer_replay
        console, _ = _capture_console()
        rec = MagicMock(workflow="g2_image")
        with patch("evie.app.load_sessions", return_value=[rec]), \
             patch("evie.app.get_replayable_by_workflow",
                   return_value={"g2_image": rec}), \
             patch("evie.app.format_replay_table", return_value=""), \
             patch("evie.app.prompt_menu", return_value="q"):
            assert _offer_replay(console, config=None) is None

    def test_replays_g2_image_when_picked(self):
        from evie.app import _offer_replay
        console, _ = _capture_console()
        rec = MagicMock(workflow="g2_image")
        run_g2_mock = MagicMock(return_value=True)
        with patch("evie.app.load_sessions", return_value=[rec]), \
             patch("evie.app.get_replayable_by_workflow",
                   return_value={"g2_image": rec}), \
             patch("evie.app.format_replay_table", return_value=""), \
             patch("evie.app.prompt_menu", return_value="1"), \
             patch("evie.workflows.g2_image.run", run_g2_mock):
            saved = _offer_replay(console, config=None)
        assert saved is True
        run_g2_mock.assert_called_once()
        _, kwargs = run_g2_mock.call_args
        assert kwargs["replay"] is rec

    def test_replays_mmd_when_picked(self):
        from evie.app import _offer_replay
        console, _ = _capture_console()
        rec = MagicMock(workflow="mmd_g2_image")
        run_mmd_mock = MagicMock(return_value=False)
        with patch("evie.app.load_sessions", return_value=[rec]), \
             patch("evie.app.get_replayable_by_workflow",
                   return_value={"mmd_g2_image": rec}), \
             patch("evie.app.format_replay_table", return_value=""), \
             patch("evie.app.prompt_menu", return_value="2"), \
             patch("evie.workflows.mmd_g2_image.run", run_mmd_mock):
            saved = _offer_replay(console, config=None)
        assert saved is False
        run_mmd_mock.assert_called_once()
        _, kwargs = run_mmd_mock.call_args
        assert kwargs["replay"] is rec

    def test_workflow_exception_caught_and_returns_none(self):
        """If the replayed workflow raises, _offer_replay surfaces the
        traceback through the console but does not propagate."""
        from evie.app import _offer_replay
        console, buf = _capture_console()
        rec = MagicMock(workflow="g2_image")
        run_g2_mock = MagicMock(side_effect=RuntimeError("boom"))
        with patch("evie.app.load_sessions", return_value=[rec]), \
             patch("evie.app.get_replayable_by_workflow",
                   return_value={"g2_image": rec}), \
             patch("evie.app.format_replay_table", return_value=""), \
             patch("evie.app.prompt_menu", return_value="1"), \
             patch("evie.workflows.g2_image.run", run_g2_mock):
            assert _offer_replay(console, config=None) is None
        assert "boom" in buf.getvalue()

    def test_this_launchs_external_setting_reaches_the_replay(self):
        """A replay runs under the flag this launch was given, not under
        whatever the recorded session ran with."""
        from evie.app import _offer_replay
        for allowed in (False, True):
            console, _ = _capture_console()
            rec = MagicMock(workflow="g2_image")
            run_g2_mock = MagicMock(return_value=True)
            with patch("evie.app.load_sessions", return_value=[rec]), \
                 patch("evie.app.get_replayable_by_workflow",
                       return_value={"g2_image": rec}), \
                 patch("evie.app.format_replay_table", return_value=""), \
                 patch("evie.app.prompt_menu", return_value="1"), \
                 patch("evie.workflows.g2_image.run", run_g2_mock):
                _offer_replay(console, None, allowed)
            assert run_g2_mock.call_args[1]["allow_external"] is allowed


class TestReplayedDirectoryIsChecked:
    """The directory a replay opens comes from the session history FILE.  It
    used to go straight into the run: the spec skipped its own check on the
    strength of "validated above", and for a replay nothing above had."""

    def _record(self, workflow, img_dir):
        rec = MagicMock(workflow=workflow, img_dir=str(img_dir))
        rec.seg_kw = {"seg_type": "mask", "scale": 0.0, "min_arc": 5.0}
        rec.seg_kw_per_label = None
        rec.pipeline_kw = {"r": 5, "n_re": 80, "cut": False,
                           "r_vals": [2], "nre_vals": [50], "alpha": 0.05,
                           "shuff": 20, "test": "gr"}
        return rec

    def test_a_directory_outside_the_data_root_is_refused(self, tmp_path):
        import pytest
        from evie.workflows.g2_image import run as run_g2
        from evie.workflows.mmd_g2_image import run as run_mmd
        (tmp_path / "data").mkdir()
        outside = tmp_path / "elsewhere"
        outside.mkdir()
        for wf, run in (("g2_image", run_g2), ("mmd_g2_image", run_mmd)):
            console, _ = _capture_console()
            with patch("evie.validation._data_root",
                       return_value=tmp_path / "data"), \
                 patch("evie.engine.RunSpec.create") as create, \
                 patch("evie.session.format_replay_table", return_value=""):
                with pytest.raises(ValueError, match="outside the allowed"):
                    run(console, replay=self._record(wf, outside))
            assert not create.called, f"{wf}: a run was built anyway"

    def test_the_menu_says_why_without_a_traceback(self, tmp_path):
        from evie.app import _offer_replay
        (tmp_path / "data").mkdir()
        outside = tmp_path / "elsewhere"
        outside.mkdir()
        rec = self._record("g2_image", outside)
        console, buf = _capture_console()
        with patch("evie.validation._data_root",
                   return_value=tmp_path / "data"), \
             patch("evie.app.load_sessions", return_value=[rec]), \
             patch("evie.app.get_replayable_by_workflow",
                   return_value={"g2_image": rec}), \
             patch("evie.app.format_replay_table", return_value=""), \
             patch("evie.session.format_replay_table", return_value=""), \
             patch("evie.app.prompt_menu", return_value="1"):
            assert _offer_replay(console, config=None) is None
        said = buf.getvalue()
        assert "Cannot replay this session" in said
        assert "--allow-external-paths" in said
        assert "Traceback" not in said


# ---------------------------------------------------------------------------
# Main-menu wiring
# ---------------------------------------------------------------------------

class TestMainMenuHasReplay:
    def test_r_entry_present_in_main_menu(self):
        """``[r] Re-run a previous session`` should appear in the main menu."""
        import inspect
        from evie import app
        src = inspect.getsource(app.main)
        assert '"[r] Re-run a previous session"' in src
        # And the dispatch case must exist.
        assert 'choice == "r"' in src

    def test_no_pre_loop_replay_block(self):
        """The startup replay gate is gone — the only replay path is [r]."""
        import inspect
        from evie import app
        src = inspect.getsource(app.main)
        # The old startup block printed this header before the main loop;
        # it must no longer be inline in main().
        assert "Replayable sessions:" not in src
