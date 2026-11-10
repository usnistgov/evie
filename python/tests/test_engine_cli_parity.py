"""CLI-on-engine regression gate.

The re-based ``evie.workflows.g2_image.run`` must produce the same numerical
results as a direct engine run, and its console transcript must carry the
same milestone lines the pre-engine workflow printed.
"""

import io

import numpy as np
import pytest
from PIL import Image as PILImage
from unittest.mock import patch

from evie.theme import make_console
from evie.engine import Engine, RunSpec, drive, RunCompleted


def _blob_image(size, centers, radius):
    yy, xx = np.mgrid[0:size, 0:size]
    img = np.zeros((size, size), dtype=np.uint8)
    for (cy, cx) in centers:
        img[(yy - cy) ** 2 + (xx - cx) ** 2 <= radius ** 2] = 255
    return img


@pytest.fixture(scope="module")
def img_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("cli_parity_imgs")
    layouts = [
        [(32, 32), (32, 96), (96, 64)],
        [(30, 60), (90, 30), (90, 95)],
    ]
    for k, centers in enumerate(layouts):
        arr = _blob_image(128, centers, radius=15)
        PILImage.fromarray(arr).save(root / f"img_{k:02d}.png")
    return str(root)


def _run_cli_quick(img_dir):
    """Run the workflow in quick mode, non-interactively, capturing output."""
    from evie.workflows import g2_image

    buf = io.StringIO()
    console = make_console(file=buf, force_terminal=False, width=100)

    captured = {}

    def _fake_prompt_save(console_, results, img_dir_, wf):
        captured["results"] = results
        return False

    # quick mode defaults: r=40, n_re=500, morph — override via config-free
    # seeding is fine; we shrink via the config-defaults hook instead of
    # prompts by patching default_seg_kw/pipeline seeds.
    with patch("evie.save.prompt_save", _fake_prompt_save), \
         patch("evie.workflows.offer_plot_menu", return_value=[]), \
         patch("evie.workflows.render_plots_with_spinner", return_value=True), \
         patch("evie.workflows.g2_image.save_session"), \
         patch("evie.workflows.g2_image._resolve_config_defaults",
               return_value={"seg_type": "mask", "scale": 0, "min_arc": 10,
                             "r": 5, "n_re": 80}):
        ok = g2_image.run(console, quick=True, img_dir_override=img_dir,
                          allow_external=True)
    return ok, buf.getvalue(), captured.get("results")


class TestCliOnEngine:
    def test_quick_run_completes_and_saves_same_arrays(self, img_dir):
        ok, transcript, results = _run_cli_quick(img_dir)
        assert results is not None, transcript

        spec = RunSpec.create(
            "g2image", img_dir,
            {"seg_type": "mask", "scale": 0, "min_arc": 10},
            r=5, n_re=80, allow_external=True)
        handle = Engine().start_run(spec)
        assert isinstance(drive(handle), RunCompleted)
        sst = handle.store.get("SST")

        # identical arrays: the CLI shell must not perturb the engine's math
        np.testing.assert_array_equal(results["dProd"], sst.dProd)
        np.testing.assert_array_equal(results["U_r"], handle.store.get("U_r"))
        np.testing.assert_array_equal(results["X0"], handle.store.get("X0"))

    def test_transcript_milestones(self, img_dir):
        _, transcript, _ = _run_cli_quick(img_dir)
        for line in (
            "--- Analyze Shapes (G2Image) ---",
            "Extracted 6 shapes",
            "Grassmannian PGA: r=5, N=6",
            "SPD PGA: 3 components",
            "G2Image Summary",
            "Mean recon. RMSE",
        ):
            assert line in transcript, f"missing: {line}\n---\n{transcript}"

    def test_failure_message_matches_legacy(self, tmp_path):
        empty = tmp_path / "empty"
        empty.mkdir()
        from evie.workflows import g2_image
        buf = io.StringIO()
        console = make_console(file=buf, force_terminal=False, width=100)
        with patch("evie.workflows.g2_image._resolve_config_defaults",
                   return_value={"seg_type": "mask", "r": 5, "n_re": 80}):
            ok = g2_image.run(console, quick=True,
                              img_dir_override=str(empty),
                              allow_external=True)
        assert ok is False
        assert "No image files found" in buf.getvalue()
