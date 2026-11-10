"""Tests for the ``[performance]`` block of ``.evierc`` and its runtime override.

The performance block carries machine-specific tuning (today: the SRQD
multiprocess auto-dispatch threshold).  These tests cover:

1. :func:`evie.config.load_config` parses the section.
2. :func:`evie.config.apply_performance_overrides` mutates the parallel module.
3. :func:`evie.config.save_performance_setting` round-trips through TOML.
4. :func:`evie.planar_curves.parallel.select_backend` honours an override via
   the lazy autoload, so standalone scripts pick it up without explicit wiring.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evie.config import (
    EvieConfig,
    apply_performance_overrides,
    load_config,
    save_performance_setting,
)
from evie.planar_curves import parallel as _parallel


@pytest.fixture(autouse=True)
def _restore_parallel_state():
    """Pin parallel-module state to the bundled default before each test.

    The previous version saved + restored whatever value the module
    happened to hold at fixture-setup time.  That broke when other test
    files (or ``select_backend``'s lazy autoload reading the developer's
    own ``~/.evierc``) had already mutated the threshold before this
    file was collected — ``test_bundled_default_threshold_is_1000`` then
    asserted against the bundled literal but the runtime value was
    whatever the user had calibrated.

    Resetting to ``_BUNDLED_DEFAULT_THRESHOLD`` at setup makes every test
    in this file see the pristine module state regardless of suite order
    or developer config.  The teardown restores whatever was there
    before so we don't leak state into other files.
    """
    saved_threshold = _parallel._MULTIPROCESS_THRESHOLD_N
    saved_flag = _parallel._threshold_autoloaded
    _parallel._MULTIPROCESS_THRESHOLD_N = _parallel._BUNDLED_DEFAULT_THRESHOLD
    _parallel._threshold_autoloaded = False
    yield
    _parallel._MULTIPROCESS_THRESHOLD_N = saved_threshold
    _parallel._threshold_autoloaded = saved_flag


# ---------------------------------------------------------------------------
# load_config
# ---------------------------------------------------------------------------

class TestLoadPerformance:
    def test_parses_performance_section(self, tmp_path):
        p = tmp_path / ".evierc"
        p.write_text(
            "[performance]\nsrqd_mp_threshold = 1500\n",
            encoding="utf-8",
        )
        config = load_config(str(p))
        assert config.performance == {"srqd_mp_threshold": 1500}

    def test_missing_section_yields_empty_dict(self, tmp_path):
        p = tmp_path / ".evierc"
        p.write_text("[defaults]\nseg_type = \"morph\"\n", encoding="utf-8")
        config = load_config(str(p))
        assert config.performance == {}

    def test_empty_evieconfig_has_empty_perf(self):
        assert EvieConfig().performance == {}


# ---------------------------------------------------------------------------
# apply_performance_overrides
# ---------------------------------------------------------------------------

class TestApplyOverrides:
    def test_mutates_threshold_when_set(self):
        cfg = EvieConfig(performance={"srqd_mp_threshold": 750})
        applied = apply_performance_overrides(cfg)
        assert applied == {"srqd_mp_threshold": 750}
        assert _parallel._MULTIPROCESS_THRESHOLD_N == 750

    def test_no_op_when_section_absent(self):
        baseline = _parallel._MULTIPROCESS_THRESHOLD_N
        cfg = EvieConfig()
        applied = apply_performance_overrides(cfg)
        assert applied == {}
        assert _parallel._MULTIPROCESS_THRESHOLD_N == baseline

    def test_marks_autoload_done(self):
        _parallel._threshold_autoloaded = False
        cfg = EvieConfig(performance={"srqd_mp_threshold": 800})
        apply_performance_overrides(cfg)
        assert _parallel._threshold_autoloaded is True

    def test_warns_on_non_integer_threshold(self):
        cfg = EvieConfig(performance={"srqd_mp_threshold": "not-a-number"})
        with pytest.warns(UserWarning):
            applied = apply_performance_overrides(cfg)
        assert applied == {}


# ---------------------------------------------------------------------------
# save_performance_setting
# ---------------------------------------------------------------------------

class TestSavePerformanceSetting:
    def test_round_trip(self, tmp_path):
        cfg_path = str(tmp_path / ".evierc")
        path = save_performance_setting(
            "srqd_mp_threshold", 1100, config_path=cfg_path,
        )
        assert path == cfg_path
        config = load_config(path)
        assert config.performance["srqd_mp_threshold"] == 1100

    def test_extra_metadata_persisted(self, tmp_path):
        cfg_path = str(tmp_path / ".evierc")
        save_performance_setting(
            "srqd_mp_threshold", 1100,
            config_path=cfg_path,
            extra={
                "srqd_mp_threshold_calibrated_at": "2026-04-28T10:00:00",
                "srqd_mp_threshold_calibrated_on": "workstation-a",
            },
        )
        config = load_config(cfg_path)
        assert config.performance["srqd_mp_threshold_calibrated_at"] == \
            "2026-04-28T10:00:00"
        assert config.performance["srqd_mp_threshold_calibrated_on"] == "workstation-a"

    def test_preserves_other_sections(self, tmp_path):
        cfg_path = tmp_path / ".evierc"
        cfg_path.write_text(
            "[defaults]\nseg_type = \"morph\"\n[mmd]\nalpha = 0.05\n",
            encoding="utf-8",
        )
        save_performance_setting(
            "srqd_mp_threshold", 900, config_path=str(cfg_path),
        )
        config = load_config(str(cfg_path))
        assert config.defaults["seg_type"] == "morph"
        assert config.mmd["alpha"] == 0.05
        assert config.performance["srqd_mp_threshold"] == 900


# ---------------------------------------------------------------------------
# select_backend lazy autoload
# ---------------------------------------------------------------------------

class TestSelectBackendOverride:
    def test_explicit_apply_then_select_backend(self):
        # Threshold set explicitly via apply_performance_overrides; auto-pick
        # should now treat 800 as "below threshold" (sequential) when the
        # threshold is 1000, and "at threshold" (multiprocess) when 800.
        cfg = EvieConfig(performance={"srqd_mp_threshold": 800})
        apply_performance_overrides(cfg)
        backend, _ = _parallel.select_backend(
            'auto', n_jobs=4, n_curves=800,
        )
        assert backend == 'multiprocess'
        backend, _ = _parallel.select_backend(
            'auto', n_jobs=4, n_curves=799,
        )
        assert backend == 'sequential'

    def test_lazy_autoload_consults_evierc(self, tmp_path, monkeypatch):
        # Drop a config in tmp and chdir into it so _search_config picks it up.
        cfg_path = tmp_path / ".evierc"
        cfg_path.write_text(
            "[performance]\nsrqd_mp_threshold = 600\n",
            encoding="utf-8",
        )
        monkeypatch.chdir(tmp_path)
        # Reset the autoload flag so select_backend re-runs the lazy load.
        _parallel._reset_threshold_autoload()
        # Without explicit apply, the first select_backend call should pick
        # up the .evierc value via the lazy autoload.
        backend, _ = _parallel.select_backend(
            'auto', n_jobs=4, n_curves=700,
        )
        assert backend == 'multiprocess'  # 700 >= 600
        assert _parallel._MULTIPROCESS_THRESHOLD_N == 600
        assert _parallel._threshold_autoloaded is True

    def test_bundled_default_threshold_is_1000(self):
        # Pin the bundled default so a future edit to the constant doesn't
        # silently move the auto-pick boundary.  N=999 must stay sequential,
        # N=1000 must flip to multiprocess (at n_jobs > 1).  Asserts against
        # the documented ``_BUNDLED_DEFAULT_THRESHOLD`` constant directly so
        # the test won't be fooled by a prior in-process mutation; the
        # autouse fixture has also reset the runtime variable to the
        # bundled default before this test runs.
        assert _parallel._BUNDLED_DEFAULT_THRESHOLD == 1000
        assert _parallel._MULTIPROCESS_THRESHOLD_N == \
            _parallel._BUNDLED_DEFAULT_THRESHOLD
        # Mark autoload done so the lazy hook doesn't pick up a stray
        # ~/.evierc that might be present on the developer machine.
        _parallel._threshold_autoloaded = True
        backend_lo, _ = _parallel.select_backend(
            'auto', n_jobs=4, n_curves=999,
        )
        backend_hi, _ = _parallel.select_backend(
            'auto', n_jobs=4, n_curves=1000,
        )
        assert backend_lo == 'sequential'
        assert backend_hi == 'multiprocess'

    def test_legacy_backend_strings_rejected(self):
        # The 'cuda' and 'numba' SRQD backends were removed in v2.0.x.
        # Passing them now raises ValueError instead of silently routing
        # through a thread pool.
        for old in ('cuda', 'numba'):
            with pytest.raises(ValueError, match="Unknown SRQD backend"):
                _parallel.select_backend(old, n_jobs=4)

    def test_lazy_autoload_swallows_failures(self, monkeypatch):
        # Simulate a corrupt config: load_config raises.
        def _raise(*args, **kwargs):
            raise RuntimeError("boom")
        monkeypatch.setattr("evie.config.load_config", _raise)
        _parallel._reset_threshold_autoload()
        # Should not propagate the error; fallback is the bundled default.
        backend, _ = _parallel.select_backend(
            'auto', n_jobs=4, n_curves=2000,
        )
        assert backend == 'multiprocess'  # 2000 >= 1000 default
