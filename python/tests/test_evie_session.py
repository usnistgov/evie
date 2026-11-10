"""Tests for evie.session — session persistence and formatting."""

import json
from pathlib import Path

import pytest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evie.session import (
    SessionRecord, load_sessions, save_session, format_latest, get_replayable,
    get_replayable_by_workflow, format_replay_table,
)


@pytest.fixture
def session_file(tmp_path):
    return tmp_path / "sessions.json"


@pytest.fixture
def sample_record():
    return SessionRecord(
        timestamp="2026-03-06T10:30:00",
        workflow="g2_image",
        img_dir="/data/battery_images",
        n_shapes=42,
        r=40,
        n_re=500,
        summary="42 shapes, 2 clusters (battery_images)",
    )


class TestSessionRecord:
    def test_fields(self, sample_record):
        assert sample_record.workflow == "g2_image"
        assert sample_record.n_shapes == 42

    def test_dataclass_equality(self):
        a = SessionRecord("t", "w", "/d", 1, 2, 3, "s")
        b = SessionRecord("t", "w", "/d", 1, 2, 3, "s")
        assert a == b


class TestLoadSessions:
    def test_returns_empty_for_missing_file(self, session_file):
        assert load_sessions(session_file) == []

    def test_returns_empty_for_corrupt_json(self, session_file):
        session_file.write_text("not valid json{{{", encoding="utf-8")
        assert load_sessions(session_file) == []

    def test_returns_empty_for_wrong_structure(self, session_file):
        session_file.write_text('"just a string"', encoding="utf-8")
        assert load_sessions(session_file) == []

    def test_loads_valid_records(self, session_file, sample_record):
        from dataclasses import asdict
        data = [asdict(sample_record)]
        session_file.write_text(json.dumps(data), encoding="utf-8")
        records = load_sessions(session_file)
        assert len(records) == 1
        assert records[0] == sample_record


class TestSaveSession:
    def test_creates_file_and_parent_dirs(self, tmp_path, sample_record):
        path = tmp_path / "sub" / "dir" / "sessions.json"
        save_session(sample_record, path)
        assert path.exists()
        records = load_sessions(path)
        assert len(records) == 1
        assert records[0] == sample_record

    def test_appends_to_existing(self, session_file, sample_record):
        save_session(sample_record, session_file)
        second = SessionRecord("t2", "mmd_g2_image", "/d2", 10, 50, 500, "second")
        save_session(second, session_file)
        records = load_sessions(session_file)
        assert len(records) == 2
        assert records[0].workflow == "g2_image"
        assert records[1].workflow == "mmd_g2_image"

    def test_written_json_is_valid(self, session_file, sample_record):
        save_session(sample_record, session_file)
        data = json.loads(session_file.read_text(encoding="utf-8"))
        assert isinstance(data, list)
        assert data[0]["n_shapes"] == 42


class TestFormatLatest:
    def test_empty_list(self):
        assert format_latest([]) == ""

    def test_formats_last_record(self, sample_record):
        result = format_latest([sample_record])
        assert "2026-03-06" in result
        assert "42 shapes" in result

    def test_uses_last_of_multiple(self):
        first = SessionRecord("2026-01-01T00:00:00", "g2", "/a", 1, 1, 1, "first")
        last = SessionRecord("2026-03-06T12:00:00", "mmd", "/b", 99, 2, 2, "last run")
        result = format_latest([first, last])
        assert "last run" in result
        assert "2026-03-06" in result


class TestGetReplayable:
    def test_returns_none_for_empty(self):
        assert get_replayable([]) is None

    def test_returns_none_when_no_params(self):
        rec = SessionRecord("t", "g2_image", "/d", 1, 2, 3, "s")
        assert get_replayable([rec]) is None

    def test_returns_record_with_params(self):
        rec = SessionRecord(
            "t", "g2_image", "/d", 1, 2, 3, "s",
            seg_kw={"seg_type": "morph", "scale": 5.0},
            pipeline_kw={"r": 40, "n_re": 500, "cut": False},
        )
        assert get_replayable([rec]) is rec

    def test_skips_old_records_without_params(self):
        old = SessionRecord("t1", "g2_image", "/d", 1, 2, 3, "old")
        new = SessionRecord(
            "t2", "g2_image", "/d", 1, 2, 3, "new",
            seg_kw={"seg_type": "morph"},
            pipeline_kw={"r": 40, "n_re": 500, "cut": False},
        )
        assert get_replayable([old, new]) is new

    def test_back_compat_loading(self, tmp_path):
        """Old session files without seg_kw/pipeline_kw load cleanly."""
        path = tmp_path / "sessions.json"
        data = [{"timestamp": "t", "workflow": "g2_image", "img_dir": "/d",
                 "n_shapes": 1, "r": 2, "n_re": 3, "summary": "s"}]
        path.write_text(json.dumps(data), encoding="utf-8")
        records = load_sessions(path)
        assert len(records) == 1
        assert records[0].seg_kw is None
        assert get_replayable(records) is None


class TestGetReplayableByWorkflow:
    def _g2_rec(self, ts="t1", img_dir="/d"):
        return SessionRecord(
            ts, "g2_image", img_dir, 42, 40, 500,
            "42 shapes, 2 clusters",
            seg_kw={"seg_type": "morph", "scale": 5.0, "min_arc": 5.0},
            pipeline_kw={"r": 40, "n_re": 500, "cut": False},
        )

    def _mmd_rec(self, ts="t2", img_dir="/d"):
        return SessionRecord(
            ts, "mmd_g2_image", img_dir, 50, 50, 500,
            "23+27 shapes, 1/1 rejections",
            seg_kw={"seg_type": "morph", "scale": 5.0, "min_arc": 5.0},
            pipeline_kw={"r_vals": [50], "nre_vals": [500],
                         "alpha": 0.01, "shuff": 1000, "test": "both"},
        )

    def test_empty(self):
        assert get_replayable_by_workflow([]) == {}

    def test_single_g2(self):
        recs = [self._g2_rec()]
        result = get_replayable_by_workflow(recs)
        assert list(result.keys()) == ["g2_image"]

    def test_single_mmd(self):
        recs = [self._mmd_rec()]
        result = get_replayable_by_workflow(recs)
        assert list(result.keys()) == ["mmd_g2_image"]

    def test_both_workflows(self):
        recs = [self._g2_rec(), self._mmd_rec()]
        result = get_replayable_by_workflow(recs)
        assert "g2_image" in result
        assert "mmd_g2_image" in result

    def test_picks_most_recent_per_workflow(self):
        old = self._g2_rec(ts="t1")
        new = self._g2_rec(ts="t3")
        recs = [old, self._mmd_rec(ts="t2"), new]
        result = get_replayable_by_workflow(recs)
        assert result["g2_image"].timestamp == "t3"

    def test_skips_records_without_params(self):
        no_params = SessionRecord("t0", "g2_image", "/d", 1, 1, 1, "old")
        with_params = self._mmd_rec()
        result = get_replayable_by_workflow([no_params, with_params])
        assert "g2_image" not in result
        assert "mmd_g2_image" in result


class TestFormatReplayTable:
    def _render(self, rec):
        """Render a replay table to plain text for assertion checks."""
        from evie.theme import make_console
        from io import StringIO
        buf = StringIO()
        console = make_console(file=buf, force_terminal=True, width=100)
        console.print(format_replay_table(rec))
        return buf.getvalue()

    def test_g2_shows_all_params(self):
        rec = SessionRecord(
            "2026-03-08T10:00:00", "g2_image", "/data/battery_images",
            42, 40, 500, "42 shapes, 2 clusters (battery_images)",
            seg_kw={"seg_type": "morph", "scale": 5.0, "min_arc": 5.0,
                    "sub_reg": [[150, 850], [0, 1000]]},
            pipeline_kw={"r": 40, "n_re": 500, "cut": False},
        )
        text = self._render(rec)
        assert "G2Image" in text
        assert "battery_images" in text
        assert "morph" in text
        assert "5.0" in text
        assert "sub_reg" not in text  # label is "Sub-region"
        assert "Sub-region" in text
        assert "40" in text
        assert "500" in text
        assert "False" in text
        assert "2026-03-08" in text

    def test_mmd_shows_comparison_and_params(self):
        rec = SessionRecord(
            "2026-03-08T11:00:00", "mmd_g2_image", "/data/battery_images",
            50, 50, 500, "23+27 shapes, 1/1 rejections (battery_images)",
            seg_kw={"seg_type": "morph", "scale": 5.0, "min_arc": 5.0},
            pipeline_kw={"r_vals": [50], "nre_vals": [500],
                         "alpha": 0.01, "shuff": 1000, "test": "both"},
        )
        text = self._render(rec)
        assert "mmdG2Image" in text
        assert "23+27 shapes" in text
        assert "1/1 rejections" in text
        assert "morph" in text
        assert "[50]" in text
        assert "[500]" in text
        assert "0.01" in text
        assert "1000" in text
        assert "both" in text

    def test_no_sub_reg_omitted(self):
        rec = SessionRecord(
            "t", "g2_image", "/d", 1, 1, 1, "s",
            seg_kw={"seg_type": "morph", "scale": 5.0, "min_arc": 5.0},
            pipeline_kw={"r": 10, "n_re": 100, "cut": False},
        )
        text = self._render(rec)
        assert "Sub-region" not in text

    def test_per_subdir_methods_shown(self):
        """seg_kw_per_label populated: each subdir's method appears."""
        rec = SessionRecord(
            "2026-05-01T12:00:00", "mmd_g2_image", "/data/mixed",
            20, 50, 500, "8+12 shapes, 1/1 rejections (mixed)",
            seg_kw={"seg_type": "musketeer", "scale": 3.0, "min_arc": 5.0},
            seg_kw_per_label={
                "binary": {"seg_type": "mask", "scale": 0.0, "min_arc": 5.0},
                "gray": {"seg_type": "musketeer", "scale": 3.0, "min_arc": 5.0},
            },
            pipeline_kw={"r_vals": [50], "nre_vals": [500],
                         "alpha": 0.05, "shuff": 200, "test": "both"},
        )
        text = self._render(rec)
        assert "binary:" in text
        assert "gray:" in text
        # Both methods rendered
        assert "mask" in text
        assert "musketeer" in text


class TestSessionPerLabelRoundtrip:
    """Save → load round-trip preserves seg_kw_per_label."""

    def test_save_then_load_preserves_per_label(self, tmp_path):
        from evie.session import save_session, load_sessions, SessionRecord
        path = tmp_path / "sessions.json"
        rec = SessionRecord(
            "2026-05-01T12:00:00", "mmd_g2_image", "/data/mixed",
            20, 50, 500, "ok",
            seg_kw={"seg_type": "musketeer", "scale": 3.0, "min_arc": 5.0},
            pipeline_kw={"r_vals": [50], "nre_vals": [500],
                         "alpha": 0.05, "shuff": 200, "test": "gr"},
            seg_kw_per_label={
                "A": {"seg_type": "mask", "scale": 0.0, "min_arc": 5.0},
                "B": {"seg_type": "morph", "scale": 5.0, "min_arc": 5.0},
            },
        )
        save_session(rec, path=path)
        loaded = load_sessions(path=path)
        assert len(loaded) == 1
        assert loaded[0].seg_kw_per_label == {
            "A": {"seg_type": "mask", "scale": 0.0, "min_arc": 5.0},
            "B": {"seg_type": "morph", "scale": 5.0, "min_arc": 5.0},
        }

    def test_old_record_without_field_loads(self, tmp_path):
        """Pre-v2.1.0 sessions (no seg_kw_per_label key) still load."""
        import json
        from evie.session import load_sessions
        path = tmp_path / "sessions.json"
        legacy = [{
            "timestamp": "2026-04-01T00:00:00",
            "workflow": "mmd_g2_image",
            "img_dir": "/d",
            "n_shapes": 10,
            "r": 10,
            "n_re": 100,
            "summary": "ok",
            "seg_kw": {"seg_type": "morph"},
            "pipeline_kw": {"r_vals": [10], "nre_vals": [100],
                            "alpha": 0.05, "shuff": 100, "test": "gr"},
            "seg_kw2": None,
            "img_dir2": None,
        }]
        path.write_text(json.dumps(legacy))
        loaded = load_sessions(path=path)
        assert len(loaded) == 1
        assert loaded[0].seg_kw_per_label is None
