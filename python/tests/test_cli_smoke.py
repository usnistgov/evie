"""The evie.cli reference scripts run end to end.

These scripts are deliberately flat recipes that call ``evie.*`` directly, so a
reader can follow the pipeline top to bottom and adapt it. Nothing else calls
them, which is exactly how a recipe breaks without anyone noticing -- so each
one runs here on a tiny synthetic dataset.

They are run in-process through ``main()`` with ``--no-plot``. The settings
(mask segmentation, no smoothing, a small grid) are chosen for speed and say
nothing about good defaults.
"""

import sys

import numpy as np
import pytest
from PIL import Image as PILImage

from evie.cli import g2_image as g2_cli
from evie.cli import mmd_g2_image as mmd_cli

FAST_SEG = ["--seg-type", "mask", "--scale", "0", "--min-arc", "10"]


def _blob_image(size, centers, radius):
    yy, xx = np.mgrid[0:size, 0:size]
    img = np.zeros((size, size), dtype=np.uint8)
    for (cy, cx) in centers:
        img[(yy - cy) ** 2 + (xx - cx) ** 2 <= radius ** 2] = 255
    return img


LAYOUTS = [[(32, 32), (32, 96), (96, 64)], [(30, 60), (90, 30), (90, 95)]]


def _make_groups(root, radii):
    for label, r in radii.items():
        sub = root / label
        sub.mkdir()
        for k, centers in enumerate(LAYOUTS):
            PILImage.fromarray(_blob_image(128, centers, r)).save(
                sub / f"img_{k:02d}.png")
    return root


@pytest.fixture(scope="module")
def two_groups(tmp_path_factory):
    return _make_groups(tmp_path_factory.mktemp("cli_two"), {"new": 13, "old": 17})


@pytest.fixture(scope="module")
def three_groups(tmp_path_factory):
    return _make_groups(tmp_path_factory.mktemp("cli_three"),
                        {"a": 12, "b": 15, "c": 18})


def _run(module, argv, monkeypatch):
    monkeypatch.setattr(sys, "argv", [module.__name__] + argv)
    return module.main()


def test_g2image_runs_and_records_its_settings(two_groups, tmp_path,
                                               monkeypatch, capsys):
    out = tmp_path / "g2.npz"
    code = _run(g2_cli, ["--img-dir", str(two_groups / "new"), *FAST_SEG,
                         "--r", "2", "--n-re", "50", "--no-plot",
                         "--save-results", str(out)], monkeypatch)
    assert code == 0
    printed = capsys.readouterr().out
    assert "Segmentation used:" in printed
    assert "sub_reg  = none (full frame)" in printed

    saved = np.load(out)
    assert saved["dProd"].shape == (6,)
    assert str(saved["seg_type"]) == "mask"
    assert float(saved["min_arc"]) == 10.0
    assert saved["sub_reg"].size == 0


def test_mmd_g2image_runs_and_records_its_settings(two_groups, tmp_path,
                                                   monkeypatch, capsys):
    out = tmp_path / "mmd.npz"
    code = _run(mmd_cli, ["--data-path", str(two_groups), *FAST_SEG,
                          "--r", "2", "--n-re", "50", "--shuff", "20",
                          "--no-plot", "--output", str(out)], monkeypatch)
    assert code == 0
    printed = capsys.readouterr().out
    assert "groups   = inferred" in printed
    assert "min_arc = 10.0" in printed

    saved = np.load(out)
    assert saved["rslt"].shape == (1, 1, 2)
    assert list(saved["groups"]) == ["new", "old"]
    assert str(saved["seg_type"]) == "mask"


def test_mmd_g2image_refuses_to_guess_between_three_groups(three_groups,
                                                           monkeypatch):
    """Taking the first two of three would silently drop the third."""
    with pytest.raises(SystemExit) as exc:
        _run(mmd_cli, ["--data-path", str(three_groups), *FAST_SEG,
                       "--no-plot"], monkeypatch)
    msg = str(exc.value)
    assert "3 ensembles found" in msg
    assert "--groups" in msg


def test_mmd_g2image_compares_the_groups_it_is_told(three_groups, tmp_path,
                                                    monkeypatch):
    out = tmp_path / "mmd_ac.npz"
    code = _run(mmd_cli, ["--data-path", str(three_groups), *FAST_SEG,
                          "--groups", "a", "c",
                          "--r", "2", "--n-re", "50", "--shuff", "20",
                          "--no-plot", "--output", str(out)], monkeypatch)
    assert code == 0
    assert list(np.load(out)["groups"]) == ["a", "c"]


def test_mmd_g2image_rejects_an_unknown_group(two_groups, monkeypatch):
    with pytest.raises(SystemExit, match="unknown ensemble 'nope'"):
        _run(mmd_cli, ["--data-path", str(two_groups), *FAST_SEG,
                       "--groups", "new", "nope", "--no-plot"], monkeypatch)
