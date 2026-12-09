"""Tests for evie.config — .evierc config file loading and resolution."""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evie.config import (
    EvieConfig,
    load_config,
    resolve_defaults,
    resolve_mmd_defaults,
    save_profile,
    list_profiles,
    get_profile,
    _match_directory,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_SAMPLE_CONFIG = """\
[defaults]
seg_type = "morph"
scale = 5.0
min_arc = 20.0
r = 40
n_re = 500
cut = false

[profile.battery]
seg_type = "morph"
scale = 5.0
min_arc = 20.0
r = 150
n_re = 1000

[profile.airfoil]
seg_type = "edge"
canny_sigma = 2.0
scale = 3.0
min_arc = 10.0
r = 80
n_re = 500

[directories]
"battery_images" = "battery"
"airfoils" = "airfoil"

[mmd]
alpha = 0.05
shuff = 200
r_vals = [10, 50, 100]
nre_vals = [250, 500, 750]
test = "both"
"""


def _write_config(tmp_path, content=_SAMPLE_CONFIG):
    p = tmp_path / ".evierc"
    p.write_text(content, encoding="utf-8")
    return str(p)


# ---------------------------------------------------------------------------
# load_config
# ---------------------------------------------------------------------------

class TestLoadConfig:
    def test_loads_valid_config(self, tmp_path):
        path = _write_config(tmp_path)
        config = load_config(path)
        assert config.defaults["seg_type"] == "morph"
        assert config.defaults["r"] == 40
        assert config.defaults["cut"] is False

    def test_loads_profiles(self, tmp_path):
        path = _write_config(tmp_path)
        config = load_config(path)
        assert "battery" in config.profiles
        assert config.profiles["battery"]["r"] == 150
        assert "airfoil" in config.profiles
        assert config.profiles["airfoil"]["seg_type"] == "edge"

    def test_loads_directories(self, tmp_path):
        path = _write_config(tmp_path)
        config = load_config(path)
        assert config.directories["battery_images"] == "battery"
        assert config.directories["airfoils"] == "airfoil"

    def test_loads_mmd(self, tmp_path):
        path = _write_config(tmp_path)
        config = load_config(path)
        assert config.mmd["alpha"] == 0.05
        assert config.mmd["r_vals"] == [10, 50, 100]

    def test_missing_file_returns_empty(self):
        config = load_config("/nonexistent/.evierc")
        assert config.defaults == {}
        assert config.profiles == {}

    def test_no_path_no_file_returns_empty(self, tmp_path, monkeypatch):
        # Change to empty tmp dir so no .evierc is found
        monkeypatch.chdir(tmp_path)
        # Also ensure home doesn't have one (mock _search_config)
        from unittest.mock import patch
        with patch("evie.config._search_config", return_value=None):
            config = load_config()
        assert config.defaults == {}

    def test_source_path_recorded(self, tmp_path):
        path = _write_config(tmp_path)
        config = load_config(path)
        assert config.source_path == path


# ---------------------------------------------------------------------------
# resolve_defaults
# ---------------------------------------------------------------------------

class TestResolveDefaults:
    def test_defaults_only(self, tmp_path):
        path = _write_config(tmp_path)
        config = load_config(path)
        result = resolve_defaults("/data/unknown_dataset", config)
        assert result["seg_type"] == "morph"
        assert result["r"] == 40

    def test_directory_match_overrides(self, tmp_path):
        path = _write_config(tmp_path)
        config = load_config(path)
        result = resolve_defaults("/data/battery_images", config)
        # Battery profile overrides defaults
        assert result["r"] == 150
        assert result["n_re"] == 1000

    def test_suffix_match(self, tmp_path):
        path = _write_config(tmp_path)
        config = load_config(path)
        result = resolve_defaults("C:/Users/example/data/airfoils", config)
        assert result["seg_type"] == "edge"
        assert result["r"] == 80

    def test_no_match_returns_defaults(self, tmp_path):
        path = _write_config(tmp_path)
        config = load_config(path)
        result = resolve_defaults("/data/something_else", config)
        assert result["seg_type"] == "morph"
        assert result["r"] == 40

    def test_empty_config(self):
        config = EvieConfig()
        result = resolve_defaults("/any/path", config)
        assert result == {}


# ---------------------------------------------------------------------------
# resolve_mmd_defaults
# ---------------------------------------------------------------------------

class TestResolveMmdDefaults:
    def test_returns_mmd_section(self, tmp_path):
        path = _write_config(tmp_path)
        config = load_config(path)
        result = resolve_mmd_defaults(config)
        assert result["alpha"] == 0.05
        assert result["r_vals"] == [10, 50, 100]
        assert result["test"] == "both"


# ---------------------------------------------------------------------------
# _match_directory
# ---------------------------------------------------------------------------

class TestMatchDirectory:
    def test_name_match(self):
        dirs = {"battery_images": "battery", "airfoils": "airfoil"}
        assert _match_directory("/data/battery_images", dirs) == "battery"

    def test_no_match(self):
        dirs = {"battery_images": "battery"}
        assert _match_directory("/data/other", dirs) is None


# ---------------------------------------------------------------------------
# save_profile
# ---------------------------------------------------------------------------

class TestSaveProfile:
    def test_creates_new_config(self, tmp_path):
        config_path = str(tmp_path / ".evierc")
        params = {"seg_type": "edge", "scale": 3.0, "r": 80}
        result = save_profile("test_profile", params, config_path=config_path)
        assert Path(result).is_file()

        # Reload and verify
        config = load_config(result)
        assert "test_profile" in config.profiles
        assert config.profiles["test_profile"]["seg_type"] == "edge"

    def test_adds_to_existing(self, tmp_path):
        path = _write_config(tmp_path)
        params = {"seg_type": "slic", "scale": 2.0}
        save_profile("new_profile", params, config_path=path)

        config = load_config(path)
        assert "new_profile" in config.profiles
        # Original profiles should still exist
        assert "battery" in config.profiles

    def test_overwrites_existing_profile(self, tmp_path):
        path = _write_config(tmp_path)
        save_profile("battery", {"seg_type": "watershed", "scale": 8.0},
                     config_path=path)

        config = load_config(path)
        assert config.profiles["battery"]["seg_type"] == "watershed"


# ---------------------------------------------------------------------------
# list_profiles / get_profile
# ---------------------------------------------------------------------------

class TestProfileHelpers:
    def test_list_profiles(self, tmp_path):
        path = _write_config(tmp_path)
        config = load_config(path)
        names = list_profiles(config)
        assert "airfoil" in names
        assert "battery" in names

    def test_get_profile_exists(self, tmp_path):
        path = _write_config(tmp_path)
        config = load_config(path)
        profile = get_profile(config, "battery")
        assert profile is not None
        assert profile["r"] == 150

    def test_get_profile_missing(self, tmp_path):
        path = _write_config(tmp_path)
        config = load_config(path)
        assert get_profile(config, "nonexistent") is None


# ---------------------------------------------------------------------------
# Musketeer config
# ---------------------------------------------------------------------------

class TestMusketeerConfig:
    def test_musketeer_profile(self, tmp_path):
        config_text = """\
[profile.ebsd]
seg_type = "musketeer"
musketeer_methods = ["morph", "watershed", "adapt"]
musketeer_mode = "vote"
scale = 3.0

[profile.ebsd.musketeer_overrides.0]
morph_radius = 30

[profile.ebsd.musketeer_overrides.2]
adapt_block = 51
"""
        path = _write_config(tmp_path, config_text)
        config = load_config(path)
        profile = config.profiles["ebsd"]
        assert profile["seg_type"] == "musketeer"
        assert profile["musketeer_methods"] == ["morph", "watershed", "adapt"]
        assert profile["musketeer_overrides"][0]["morph_radius"] == 30
        assert profile["musketeer_overrides"][2]["adapt_block"] == 51


# ---------------------------------------------------------------------------
# save_run_config / render_run_config — the GUI's headless-config export
# ---------------------------------------------------------------------------

from evie.config import render_run_config, save_run_config


class TestRunConfigExport:
    """The exported .evierc must round-trip through the exact functions the
    headless --quick / --quick_compare paths consume."""

    SEG = {"seg_type": "morph", "scale": 3.0, "min_arc": 20.0,
           "tol_int": 1e-8, "keep_border": False,
           "sub_reg": ((10, 90), (5, 120)), "empty": None}

    def test_export_records_producing_version(self, tmp_path):
        """ADR-001 decision 2: an exported config says which EVIE wrote it.

        These files are carried to an HPC machine and re-run later, sometimes
        much later, so provenance has to travel with them — the same reason
        every .npz is stamped.
        """
        from evie import __version__
        p = tmp_path / "prov.evierc"
        src = os.path.join(os.sep + "anywhere", "MPEG7")
        save_run_config(str(p), "tuned", src, "g2image",
                        dict(self.SEG), pipeline={"r": 12, "n_re": 120,
                                                  "cut": False})
        # must survive the TOML round-trip, not just appear in the rendered
        # text.
        import tomllib
        with open(p, "rb") as f:
            assert tomllib.load(f)["evie_version"] == __version__
        # and must not break the consumer path
        assert load_config(str(p)).profiles

    def test_g2_round_trip_hpc_path(self, tmp_path):
        p = tmp_path / "cfg.evierc"
        # os.path.join, not a Windows literal: `Path(r"C:\a\MPEG7").name` is
        # "MPEG7" on Windows but the WHOLE string on POSIX, so a hardcoded
        # backslash path made this test assert different things per platform.
        src = os.path.join(os.sep + "anywhere", "MPEG7")
        save_run_config(str(p), "tuned", src, "g2image",
                        dict(self.SEG), pipeline={"r": 12, "n_re": 120,
                                                  "cut": False})
        cfg = load_config(str(p))
        # dataset-NAME binding: resolves on a different absolute path
        res = resolve_defaults("/hpc/scratch/MPEG7", cfg)
        assert res["seg_type"] == "morph" and res["scale"] == 3.0
        assert res["r"] == 12 and res["n_re"] == 120 and res["cut"] is False
        assert res["sub_reg"] == [[10, 90], [5, 120]]
        assert "empty" not in res          # None values are dropped

    def test_mmd_writes_mmd_section(self, tmp_path):
        p = tmp_path / "cfg.evierc"
        save_run_config(str(p), "cmp", "/data/MPEG7", "mmdg2image",
                        {"seg_type": "morph", "scale": 3.0},
                        mmd={"r_vals": [6, 10], "nre_vals": [100],
                             "alpha": 0.05, "shuff": 50, "test": "both"})
        cfg = load_config(str(p))
        mm = resolve_mmd_defaults(cfg)
        assert mm["r_vals"] == [6, 10] and mm["test"] == "both"
        # seg params still come from the directory-bound profile
        assert resolve_defaults("/other/MPEG7", cfg)["seg_type"] == "morph"

    def test_merge_preserves_other_profiles(self, tmp_path):
        p = tmp_path / "cfg.evierc"
        save_run_config(str(p), "first", "/d/A", "g2image",
                        {"seg_type": "morph", "scale": 1.0},
                        pipeline={"r": 5, "n_re": 50, "cut": False})
        save_run_config(str(p), "second", "/d/B", "g2image",
                        {"seg_type": "canny", "scale": 2.0},
                        pipeline={"r": 6, "n_re": 60, "cut": True})
        cfg = load_config(str(p))
        assert set(cfg.profiles) == {"first", "second"}
        assert resolve_defaults("/x/A", cfg)["seg_type"] == "morph"
        assert resolve_defaults("/x/B", cfg)["seg_type"] == "canny"

    def test_render_is_dry(self, tmp_path):
        p = tmp_path / "cfg.evierc"
        raw, text = render_run_config("t", "/d/DS", "g2image",
                                      {"seg_type": "morph"},
                                      pipeline={"r": 4, "n_re": 40,
                                                "cut": False},
                                      existing_path=str(p))
        assert "[profile.t]" in text and 'DS = "t"' in text
        assert not p.exists()

    @pytest.mark.parametrize("name", [
        "line\nbreak", "carriage\rreturn", "tab\there",
        'quote"and' + chr(92) + "backslash",
        "nul\x00del\x7f", "bell\x07escape\x1b",
        'ds"\n[run]\nworkflow = "evil',          # tries to start a table
        "caf" + chr(0xE9) + " " + chr(0x2600),    # non-ASCII stays as is
    ])
    def test_any_folder_name_round_trips(self, tmp_path, name):
        """A dataset folder name reads back exactly, whatever it holds.

        On Linux a folder name may contain a line break or another control
        character.  The name is written as a value (``[run] dataset``) and as
        a key (``[directories]``); TOML forbids raw control characters in
        both, so the writer must escape them, or the file will not load.
        """
        import tomllib
        _, text = render_run_config(
            "p", "/d/" + name, "g2image", {"seg_type": "morph"},
            pipeline={"r": 4, "n_re": 40, "cut": False},
            existing_path=str(tmp_path / "x.evierc"),
            run={"workflow": "g2image", "dataset": name})
        data = tomllib.loads(text)
        assert data["run"] == {"workflow": "g2image", "dataset": name}
        # The key is the folder's name as this platform reads the path: on
        # Windows a backslash is a separator, so it differs from ``name`` there.
        assert data["directories"] == {Path("/d/" + name).name: "p"}
