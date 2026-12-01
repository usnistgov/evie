"""``python -m evie --headless``: one complete config in, results and a log out.

What matters about a headless run is what it does when nobody is watching:
it must never wait for input, never draw, never run with a setting the config
did not state, and never exit 0 without having saved.  Each test pins one of
those.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image as PILImage

from evie.config import load_config, save_run_config
from evie.headless import (EXIT_CONFIG, EXIT_OK, EXIT_RUN, HeadlessConfigError,
                           resolve_run, run_headless)

SEG = {"seg_type": "mask", "scale": 0.0, "min_arc": 10.0}
MMD = {"r_vals": [2], "nre_vals": [50], "alpha": 0.05, "shuff": 20,
       "test": "both"}
LAYOUTS = [[(32, 32), (32, 96), (96, 64)], [(30, 60), (90, 30), (90, 95)]]


def _blob_image(size, centers, radius):
    yy, xx = np.mgrid[0:size, 0:size]
    img = np.zeros((size, size), dtype=np.uint8)
    for (cy, cx) in centers:
        img[(yy - cy) ** 2 + (xx - cx) ** 2 <= radius ** 2] = 255
    return img


def _groups(root, radii):
    for label, r in radii.items():
        (root / label).mkdir()
        for k, centers in enumerate(LAYOUTS):
            PILImage.fromarray(_blob_image(128, centers, r)).save(
                root / label / f"img_{k:02d}.png")
    return root


@pytest.fixture(scope="module")
def two_groups(tmp_path_factory):
    return _groups(tmp_path_factory.mktemp("hl_two"), {"new": 13, "old": 17})


@pytest.fixture(scope="module")
def three_groups(tmp_path_factory):
    return _groups(tmp_path_factory.mktemp("hl_three"),
                   {"a": 12, "b": 15, "c": 18})


def _mmd_config(path, data_dir, **run_extra):
    run = {"workflow": "mmdg2image", "profile": "p",
           "dataset": Path(data_dir).name, **run_extra}
    save_run_config(str(path), "p", str(data_dir), "mmdg2image", SEG,
                    mmd=MMD, run=run)
    return str(path)


def _run(config, data_dir, tmp_path, **kw):
    out = tmp_path / "res.npz"
    code = run_headless(config, str(data_dir), allow_external=True,
                        output=str(out), **kw)
    return code, out, tmp_path / "res.log"


# -- runs -----------------------------------------------------------------------

def test_mmd_run_saves_results_and_a_log(two_groups, tmp_path):
    cfg = _mmd_config(tmp_path / "run.evierc", two_groups, seed=0)
    code, out, log = _run(cfg, two_groups, tmp_path)
    assert code == EXIT_OK
    saved = np.load(out, allow_pickle=False)
    assert saved["rslt"].shape == (1, 1, 2)
    assert {str(saved["lbl0"]), str(saved["lbl1"])} == {"new", "old"}
    text = log.read_text(encoding="utf-8")
    assert "run specification" in text          # every value, in the log
    assert "agentic AI models" in text          # the dashboard engine's notice
    assert '"shuff": 20' in text
    # the pipeline's own printed reports are in the record, not just the console
    assert "import_and_segment:" in text
    assert "Karcher" in text
    # and the same routine-by-routine conversation the dashboard terminal shows
    assert "sst_tPCA(n_re=50" in text and "pmmd(r=2, n_re=50, test=gr)" in text
    assert f"saved {out}" in text


def test_g2image_run(two_groups, tmp_path):
    cfg = tmp_path / "g2.evierc"
    save_run_config(str(cfg), "p", str(two_groups / "new"), "g2image", SEG,
                    pipeline={"r": 2, "n_re": 50, "cut": False},
                    run={"workflow": "g2image", "profile": "p"})
    code, out, _ = _run(str(cfg), two_groups / "new", tmp_path)
    assert code == EXIT_OK
    assert np.load(out, allow_pickle=False)["dProd"].shape == (6,)


def test_scale_sweep_and_groups_come_from_run_table(three_groups, tmp_path):
    """What a profile cannot hold -- ensembles, a sweep -- rides in [run]."""
    cfg = _mmd_config(tmp_path / "sweep.evierc", three_groups,
                      group_a="a", group_b="c", scales=[0.0, 1.0])
    code, out, _ = _run(cfg, three_groups, tmp_path)
    assert code == EXIT_OK
    saved = np.load(out, allow_pickle=False)
    assert [str(saved["lbl0"]), str(saved["lbl1"])] == ["a", "c"]
    assert list(saved["scale_vals"]) == [0.0, 1.0]


def test_ambiguous_groups_stop_without_saving(three_groups, tmp_path):
    """Three ensembles and no choice: the engine refuses, and a headless run
    must report failure rather than exit 0 with nothing written."""
    cfg = _mmd_config(tmp_path / "amb.evierc", three_groups)
    code, out, log = _run(cfg, three_groups, tmp_path)
    assert code == EXIT_RUN
    assert not out.exists()
    assert "3 groups found" in log.read_text(encoding="utf-8")


# -- strictness -----------------------------------------------------------------

def test_every_missing_key_is_reported_at_once(two_groups, tmp_path):
    cfg = tmp_path / "thin.evierc"
    cfg.write_text('[run]\nworkflow = "mmdg2image"\nprofile = "p"\n\n'
                   '[profile.p]\nseg_type = "mask"\n', encoding="utf-8")
    with pytest.raises(HeadlessConfigError) as exc:
        resolve_run(load_config(str(cfg)), str(two_groups))
    msg = str(exc.value)
    for key in ("scale", "min_arc", "r_vals", "nre_vals", "alpha", "shuff",
                "test"):
        assert f"{key}: missing" in msg


def test_unknown_run_key_is_refused(two_groups, tmp_path):
    """A misspelt key silently ignored would run a comparison nobody chose."""
    cfg = _mmd_config(tmp_path / "typo.evierc", two_groups, grup_a="new")
    code, out, _ = _run(cfg, two_groups, tmp_path)
    assert code == EXIT_CONFIG
    assert not out.exists()


@pytest.mark.parametrize("bad", ["../escape.log", "sub/run.log", "D:/data/run.log",
                                 "/etc/run.log", "C:run.log", "run.log:stream", ".."])
def test_config_may_not_choose_a_directory(two_groups, tmp_path, bad):
    """A config travels; one shared with you must not pick where files land.

    Were it allowed to, a shared file could append its log to (or overwrite)
    any file the person running it can write.
    """
    for key in ("log", "output"):
        cfg = _mmd_config(tmp_path / f"far_{key}.evierc", two_groups, **{key: bad})
        with pytest.raises(HeadlessConfigError, match="plain file name"):
            resolve_run(load_config(cfg), str(two_groups))


def test_a_named_output_lands_in_the_results_directory(two_groups, tmp_path,
                                                        monkeypatch):
    results = tmp_path / "results"
    monkeypatch.setenv("EVIE_RESULTS_DIR", str(results))
    cfg = _mmd_config(tmp_path / "named.evierc", two_groups,
                      output="mine", log="mine-log", seed=0)
    assert run_headless(cfg, str(two_groups), allow_external=True) == EXIT_OK
    assert (results / "mine.npz").is_file()
    assert (results / "mine-log.log").is_file()


def test_config_without_run_table_is_refused(tmp_path):
    cfg = tmp_path / "plain.evierc"
    cfg.write_text('[defaults]\nscale = 2.0\n', encoding="utf-8")
    with pytest.raises(HeadlessConfigError, match=r"no \[run\] table"):
        resolve_run(load_config(str(cfg)), str(tmp_path))


def test_data_directory_is_required(tmp_path):
    cfg = tmp_path / "nodir.evierc"
    save_run_config(str(cfg), "p", "anywhere", "mmdg2image", SEG, mmd=MMD,
                    run={"workflow": "mmdg2image", "profile": "p"})
    with pytest.raises(HeadlessConfigError, match="pass --dir"):
        resolve_run(load_config(str(cfg)), None)


def test_unstated_optional_settings_are_named(two_groups, tmp_path):
    cfg = _mmd_config(tmp_path / "opt.evierc", two_groups)
    _, filled, _ = resolve_run(load_config(cfg), str(two_groups))
    assert "tol_int" in filled and "scale" not in filled


# -- the dashboard export and the real entry point ------------------------------

def test_dashboard_export_runs_headless_unchanged(two_groups, tmp_path,
                                                 monkeypatch):
    """The file the dashboard writes is a complete run, including what it
    used to drop: per-subdirectory segmentation and the seed."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from evie.gui import create_app
    # the dashboard writes only into evie's own folders: make tmp_path one
    monkeypatch.setenv("EVIE_RESULTS_DIR", str(tmp_path))
    client = TestClient(create_app(token="t", allow_external=True),
                        base_url="http://localhost")
    target = tmp_path / "exported.evierc"
    r = client.post("/api/export_config", headers={"x-evie-token": "t"}, json={
        "workflow": "mmdg2image", "img_dir": str(two_groups), "seg_kw": SEG,
        "seg_kw_per_label": {"new": SEG, "old": {**SEG, "min_arc": 12.0}},
        "r_vals": "2", "nre_vals": "50", "shuff": 20, "test": "gr",
        "seed": 3, "path": str(target)})
    assert r.status_code == 200, r.text
    assert "--headless" in r.json()["command"]

    run = load_config(str(target)).run
    assert run["seg_kw_per_label"]["old"]["min_arc"] == 12.0
    assert run["seed"] == 3
    code, out, _ = _run(str(target), two_groups, tmp_path)
    assert code == EXIT_OK
    assert "seg_kw_per_label_json" in np.load(out, allow_pickle=False)


def test_entry_point_never_reads_stdin(two_groups, tmp_path):
    """The real command, stdin closed.  A prompt anywhere would hit EOF."""
    cfg = _mmd_config(tmp_path / "cli.evierc", two_groups, seed=0)
    out = tmp_path / "cli.npz"
    proc = subprocess.run(
        [sys.executable, "-m", "evie", "--headless", "--config", cfg,
         "--dir", str(two_groups), "--allow-external-paths",
         "--output", str(out)],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert out.exists() and out.with_suffix(".log").exists()


def test_headless_refuses_interactive_flags():
    proc = subprocess.run(
        [sys.executable, "-m", "evie", "--headless", "--quick",
         "--config", "x.evierc"],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 2
    assert "cannot be combined with --quick" in proc.stderr
