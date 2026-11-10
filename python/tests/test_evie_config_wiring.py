"""Tests for the config wiring into prompts, workflows, and the config menu.

They focus on the behavior that differentiates v1.0 from the partial wiring
that preceded it: config values must be surfaced as defaults in every prompt,
the ``--save-profile`` path must round-trip, and the management menu must
create/delete profiles without corrupting the TOML file.
"""

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rich.console import Console

from evie.config import EvieConfig, load_config, save_profile
from evie.prompts import (
    prompt_mmd_params,
    prompt_pipeline_params,
    prompt_seg_params,
)


# ---------------------------------------------------------------------------
# prompt_pipeline_params
# ---------------------------------------------------------------------------

class TestPromptPipelineParams:
    def test_defaults_pre_fill(self):
        """Config-provided r/n_re/cut should be the accepted defaults."""
        console = Console(record=True, width=80)
        # Press Enter 3 times to accept each pre-filled default
        with patch("rich.prompt.PromptBase.get_input", side_effect=["", "", ""]):
            r, n_re, cut = prompt_pipeline_params(
                console,
                defaults={"r": 150, "n_re": 1000, "cut": True},
            )
        assert r == 150
        assert n_re == 1000
        assert cut is True

    def test_no_defaults_uses_built_in(self):
        console = Console(record=True, width=80)
        with patch("rich.prompt.PromptBase.get_input", side_effect=["", "", ""]):
            r, n_re, cut = prompt_pipeline_params(console)
        assert (r, n_re, cut) == (40, 500, False)


# ---------------------------------------------------------------------------
# prompt_mmd_params
# ---------------------------------------------------------------------------

class TestPromptMmdParams:
    def test_defaults_pre_fill(self):
        console = Console(record=True, width=80)
        # Six prompts: r_vals, nre_vals, alpha, shuff, test, cut
        with patch("rich.prompt.PromptBase.get_input",
                   side_effect=["", "", "", "", "", ""]):
            out = prompt_mmd_params(
                console,
                defaults={
                    "r_vals": [10, 50, 100],
                    "nre_vals": [250, 500, 750],
                    "alpha": 0.1,
                    "shuff": 200,
                    "test": "gr",
                    "cut": True,
                },
            )
        assert out["r_vals"] == [10, 50, 100]
        assert out["nre_vals"] == [250, 500, 750]
        assert out["alpha"] == pytest.approx(0.1)
        assert out["shuff"] == 200
        assert out["test"] == "gr"
        assert out["cut"] is True

    def test_unknown_test_fallback(self):
        console = Console(record=True, width=80)
        with patch("rich.prompt.PromptBase.get_input",
                   side_effect=["", "", "", "", "", ""]):
            out = prompt_mmd_params(console, defaults={"test": "garbage"})
        assert out["test"] == "both"
        assert out["cut"] is False


# ---------------------------------------------------------------------------
# prompt_seg_params (confirm-and-accept path for config-seeded seg_type)
# ---------------------------------------------------------------------------

class TestPromptSegParamsConfirmSegType:
    def test_accepts_config_seg_type(self):
        """When defaults name a known seg_type, user confirming keeps it."""
        console = Console(record=True, width=80)
        # Inputs in order:
        #  1) Confirm "Use 'edge' method?"  -> Enter (default True)
        #  2) "Enter numbers to adjust..."  -> Enter (accept all params)
        with patch("rich.prompt.PromptBase.get_input",
                   side_effect=["", ""]):
            out = prompt_seg_params(
                console,
                img_dir=None,
                defaults={"seg_type": "edge", "scale": 3.0, "canny_sigma": 2.5,
                          "min_arc": 15.0},
            )
        assert out["seg_type"] == "edge"
        assert out["scale"] == pytest.approx(3.0)
        assert out["min_arc"] == pytest.approx(15.0)
        assert out["canny_sigma"] == pytest.approx(2.5)


# ---------------------------------------------------------------------------
# --save-profile round-trip via workflow helper
# ---------------------------------------------------------------------------

class TestSaveProfileRoundtrip:
    def test_save_profile_round_trip(self, tmp_path):
        """save_profile writes TOML that load_config can parse back."""
        cfg_path = tmp_path / ".evierc"
        params = {
            "seg_type": "morph",
            "scale": 5.0,
            "min_arc": 20.0,
            "morph_radius": 30,
            "r": 60,
            "n_re": 500,
            "cut": False,
        }
        save_profile("battery_test", params, config_path=str(cfg_path))
        cfg = load_config(str(cfg_path))

        assert "battery_test" in cfg.profiles
        got = cfg.profiles["battery_test"]
        assert got["seg_type"] == "morph"
        assert got["scale"] == pytest.approx(5.0)
        assert got["r"] == 60

    def test_save_profile_overwrite(self, tmp_path):
        cfg_path = tmp_path / ".evierc"
        save_profile("p", {"scale": 1.0}, config_path=str(cfg_path))
        save_profile("p", {"scale": 9.0}, config_path=str(cfg_path))
        cfg = load_config(str(cfg_path))
        assert cfg.profiles["p"]["scale"] == pytest.approx(9.0)


# ---------------------------------------------------------------------------
# config_menu — starter + delete round-trip
# ---------------------------------------------------------------------------

class TestConfigMenu:
    def test_create_starter_writes_file(self, tmp_path, monkeypatch):
        """_create_starter writes a valid TOML file that reloads cleanly."""
        from evie.config_menu import _create_starter

        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        console = Console(record=True, width=80)

        empty_cfg = EvieConfig()
        new_cfg = _create_starter(console, empty_cfg)

        assert (tmp_path / ".evierc").is_file()
        # Starter ships with [defaults] and [mmd]
        assert new_cfg.defaults.get("seg_type") == "morph"
        assert new_cfg.mmd.get("test") == "both"

    def test_delete_profile_drops_binding(self, tmp_path, monkeypatch):
        """Deleting a profile also removes directory bindings that reference it."""
        from evie.config_menu import _delete_profile

        cfg_path = tmp_path / ".evierc"
        # Seed a config file with a profile + binding
        cfg_path.write_text(
            '[defaults]\nscale = 1.0\n\n'
            '[profile.foo]\nscale = 2.0\n\n'
            '[directories]\n"somewhere" = "foo"\n',
            encoding="utf-8",
        )
        config = load_config(str(cfg_path))
        assert "foo" in config.profiles
        assert config.directories.get("somewhere") == "foo"

        console = Console(record=True, width=80)
        # Inputs: (1) profile-name prompt -> Enter (defaults to first/"foo")
        #         (2) confirm delete -> "y"
        with patch("rich.prompt.PromptBase.get_input",
                   side_effect=["", "y"]):
            new_cfg = _delete_profile(console, config)

        assert "foo" not in new_cfg.profiles
        assert "somewhere" not in new_cfg.directories


# ---------------------------------------------------------------------------
# Workflow config helpers — seg_kw seeding must not leak pipeline/MMD keys
# ---------------------------------------------------------------------------

class TestSeedSegKwFromDefaults:
    def test_g2_helper_strips_pipeline_keys(self):
        from evie.workflows.g2_image import _seed_seg_kw_from_defaults

        base = {"seg_type": "morph", "scale": 5.0}
        cfg = {"scale": 10.0, "r": 99, "n_re": 1000, "cut": True,
               "morph_radius": 42}
        out = _seed_seg_kw_from_defaults(base, cfg)

        assert out["scale"] == pytest.approx(10.0)
        assert out["morph_radius"] == 42
        assert "r" not in out
        assert "n_re" not in out
        assert "cut" not in out

    def test_mmd_helper_strips_pipeline_and_mmd_keys(self):
        from evie.workflows.mmd_g2_image import _seed_seg_kw_from_defaults

        base = {"seg_type": "morph", "scale": 5.0}
        cfg = {
            "scale": 7.0, "r": 40, "cut": False,
            "r_vals": [10, 50], "nre_vals": [500], "alpha": 0.05,
            "shuff": 200, "test": "gr",
            "morph_radius": 25,
        }
        out = _seed_seg_kw_from_defaults(base, cfg)
        assert out["scale"] == pytest.approx(7.0)
        assert out["morph_radius"] == 25
        for k in ("r", "cut", "r_vals", "nre_vals", "alpha", "shuff", "test"):
            assert k not in out
