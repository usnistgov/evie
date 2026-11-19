"""Tests for evie.save — results persistence and path formatting."""

import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evie.save import (
    save_results,
    build_save_dict_g2,
    build_save_dict_mmd,
    default_save_path,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def fake_sst():
    """Minimal SST-like object for testing."""
    N, n_re, r = 5, 20, 3
    return SimpleNamespace(
        Xre=np.random.randn(n_re, 2, N),
        Xstnd=np.random.randn(n_re, 2, N),
        P=np.random.randn(2, 2, N),
        b=np.random.randn(N, 2),
        evals=np.random.randn(N, 2),
        gr_coords=np.random.randn(r, N),
        spd_coords=np.random.randn(3, N),
        dGr=np.random.randn(N),
        dSPD=np.random.randn(N),
        dProd=np.random.randn(N),
        Xapprx=np.random.randn(n_re, 2, N),
        labels=np.array(["a", "b", "a", "b", "a"]),
    )


@pytest.fixture
def fake_sst_partial():
    """SST-like object with some None fields."""
    N, n_re = 3, 10
    return SimpleNamespace(
        Xre=np.random.randn(n_re, 2, N),
        Xstnd=np.random.randn(n_re, 2, N),
        P=np.random.randn(2, 2, N),
        b=np.random.randn(N, 2),
        evals=np.random.randn(N, 2),
        gr_coords=None,
        spd_coords=None,
        dGr=None,
        dSPD=None,
        dProd=None,
        Xapprx=None,
        labels=np.array(["x", "y", "x"]),
    )


@pytest.fixture
def g2_kwargs(fake_sst):
    n_re, r = 20, 3
    return dict(
        SST=fake_sst,
        X0=np.random.randn(n_re, 2),
        U_r=np.random.randn(2 * n_re, r),
        Sigma=np.random.randn(r),
        P0=np.random.randn(2, 2),
        r=r,
        n_re=n_re,
        CUT=False,
        seg_kw={"seg_type": "morph", "scale": 5, "min_arc": 10},
        img_dir="/data/images",
        rmse_result=None,
    )


# ---------------------------------------------------------------------------
# build_save_dict_g2
# ---------------------------------------------------------------------------

class TestBuildSaveDictG2:
    def test_all_keys_present(self, g2_kwargs):
        d = build_save_dict_g2(**g2_kwargs)
        expected = {
            "Xre", "Xstnd", "P", "b", "evals", "gr_coords", "spd_coords",
            "dGr", "dSPD", "dProd", "Xapprx", "labels",
            "X0", "P0", "U_r", "Sigma",
            "r", "n_re", "cut", "seg_type", "scale", "min_arc", "img_dir",
            "workflow", "seg_kw_json",
        }
        assert expected == set(d.keys())

    def test_none_fields_excluded(self, fake_sst_partial, g2_kwargs):
        g2_kwargs["SST"] = fake_sst_partial
        d = build_save_dict_g2(**g2_kwargs)
        for key in ["gr_coords", "spd_coords", "dGr", "dSPD", "dProd", "Xapprx"]:
            assert key not in d

    def test_rmse_result_fields(self, g2_kwargs):
        rmse = SimpleNamespace(err=np.array([0.1, 0.2, 0.3]), err_dim=np.random.randn(5, 3))
        g2_kwargs["rmse_result"] = rmse
        d = build_save_dict_g2(**g2_kwargs)
        assert "err" in d
        assert "err_dim" in d
        np.testing.assert_array_equal(d["err"], rmse.err)

    def test_rmse_result_none_excluded(self, g2_kwargs):
        d = build_save_dict_g2(**g2_kwargs)
        assert "err" not in d
        assert "err_dim" not in d

    def test_seg_kw_json(self, g2_kwargs):
        import json
        d = build_save_dict_g2(**g2_kwargs)
        seg_kw_json = json.loads(str(d["seg_kw_json"]))
        assert seg_kw_json["seg_type"] == "morph"
        assert seg_kw_json["scale"] == 5

    def test_sub_reg_saved(self, g2_kwargs):
        g2_kwargs["seg_kw"]["sub_reg"] = ((150, 850), (0, 1000))
        d = build_save_dict_g2(**g2_kwargs)
        assert "sub_reg" in d

    def test_array_shapes(self, g2_kwargs):
        d = build_save_dict_g2(**g2_kwargs)
        assert d["X0"].shape == (20, 2)
        assert d["U_r"].shape == (40, 3)
        assert d["Sigma"].shape == (3,)
        assert d["P0"].shape == (2, 2)

    def test_img_info_persisted(self, g2_kwargs):
        """img_info populates per-image metadata fields (mirrors mmd save)."""
        from evie.img_seg.image_io import ImageInfo
        info = [
            ImageInfo(img=np.zeros((4, 4), dtype=np.uint8),
                      boundaries=[np.zeros((3, 2)) for _ in range(4)],
                      dx=0.0, dy=0.0, label="batch", name="img_001",
                      method_used="morph"),
            ImageInfo(img=np.zeros((4, 4), dtype=np.uint8),
                      boundaries=[np.zeros((3, 2)) for _ in range(2)],
                      dx=0.0, dy=0.0, label="batch", name="img_002",
                      method_used="morph"),
        ]
        g2_kwargs["img_info"] = info
        d = build_save_dict_g2(**g2_kwargs)
        assert list(d["img_names"]) == ["img_001", "img_002"]
        assert list(d["img_labels"]) == ["batch", "batch"]
        assert list(d["img_shape_counts"]) == [4, 2]

    def test_img_info_omitted_when_none(self, g2_kwargs):
        """No img_info argument → no per-image fields in save dict."""
        d = build_save_dict_g2(**g2_kwargs)
        for k in ("img_names", "img_labels", "img_shape_counts"):
            assert k not in d


# ---------------------------------------------------------------------------
# build_save_dict_mmd
# ---------------------------------------------------------------------------

class TestBuildSaveDictMmd:
    def test_prefixed_keys(self, fake_sst):
        sst2 = SimpleNamespace(**{k: getattr(fake_sst, k) for k in vars(fake_sst)})
        d = build_save_dict_mmd(
            SST1=fake_sst, SST2=sst2,
            X0=np.eye(2), U_r=np.eye(4, 2),
            MMD=np.array([[0.1]]), rslt=np.array([[1]]),
            tThresh=np.array([[0.05]]),
            r_vals=[3], nre_vals=[20],
            params=SimpleNamespace(alpha=0.05, shuff=200, test="boot"),
            seg_kw={"seg_type": "morph", "scale": 5, "min_arc": 10},
            img_dir="/data/images",
        )
        # Check prefixed keys exist
        assert "sst1_Xre" in d
        assert "sst2_Xre" in d
        assert "X0" in d
        assert "U_r" in d
        assert "MMD" in d
        assert "rslt" in d
        assert "r_vals" in d
        assert "nre_vals" in d
        assert "workflow" in d
        assert str(d["workflow"]) == "mmd_g2_image"
        assert "seg_kw_json" in d

    def test_lbl_saved(self, fake_sst):
        sst2 = SimpleNamespace(**{k: getattr(fake_sst, k) for k in vars(fake_sst)})
        d = build_save_dict_mmd(
            SST1=fake_sst, SST2=sst2,
            X0=np.eye(2), U_r=np.eye(4, 2),
            MMD=np.array([[0.1]]), rslt=np.array([[1]]),
            tThresh=np.array([[0.05]]),
            r_vals=[3], nre_vals=[20],
            params=SimpleNamespace(alpha=0.05, shuff=200, test="boot"),
            seg_kw={"seg_type": "morph", "scale": 5, "min_arc": 10},
            img_dir="/data/images",
            lbl=["groupA", "groupB"],
        )
        assert str(d["lbl0"]) == "groupA"
        assert str(d["lbl1"]) == "groupB"

    def test_none_ssts_handled(self):
        d = build_save_dict_mmd(
            SST1=None, SST2=None,
            X0=None, U_r=None,
            MMD=np.array([[0.1]]), rslt=np.array([[0]]),
            tThresh=np.array([[0.05]]),
            r_vals=[3], nre_vals=[20],
            params=SimpleNamespace(alpha=0.05, shuff=200, test="boot"),
            seg_kw={"seg_type": "morph", "scale": 5, "min_arc": 10},
            img_dir="/data/images",
        )
        # No sst1_/sst2_ keys
        sst_keys = [k for k in d if k.startswith("sst1_") or k.startswith("sst2_")]
        assert len(sst_keys) == 0
        # Core MMD results still present
        assert "MMD" in d
        assert "rslt" in d


# ---------------------------------------------------------------------------
# save / load round-trip
# ---------------------------------------------------------------------------

class TestProvenanceStamp:
    """ADR-001 decision 2: a saved .npz must say what produced it.

    Under the SST-as-compression contract the file IS the result, and these
    files outlive the session that wrote them by years.
    """

    def test_version_and_timestamp_recorded(self, tmp_path, g2_kwargs):
        from evie import __version__
        d = build_save_dict_g2(**g2_kwargs)
        path = str(tmp_path / "prov.npz")
        save_results(d, path)

        loaded = np.load(path, allow_pickle=False)
        assert str(loaded["evie_version"]) == __version__
        assert str(loaded["saved_at"])          # ISO timestamp present

    def test_caller_dict_not_mutated(self, tmp_path, g2_kwargs):
        """Stamping must not leak back into the caller's dict."""
        d = build_save_dict_g2(**g2_kwargs)
        save_results(d, str(tmp_path / "nomutate.npz"))
        assert "evie_version" not in d
        assert "saved_at" not in d

    def test_resave_preserves_original_version(self, tmp_path, g2_kwargs):
        """Re-saving loaded results keeps the ORIGINAL producing version.

        Otherwise a load-and-resave silently relabels old numbers with today's
        version — the reproducibility hole this stamp exists to close.
        """
        d = build_save_dict_g2(**g2_kwargs)
        d["evie_version"] = np.array("1.0.0-ancient")
        save_results(d, str(tmp_path / "resave.npz"))

        loaded = np.load(str(tmp_path / "resave.npz"), allow_pickle=False)
        assert str(loaded["evie_version_src"]) == "1.0.0-ancient"
        from evie import __version__
        assert str(loaded["evie_version"]) == __version__


class TestSaveLoadRoundtrip:
    def test_roundtrip(self, tmp_path, g2_kwargs):
        d = build_save_dict_g2(**g2_kwargs)
        path = str(tmp_path / "test_results.npz")
        out = save_results(d, path)
        assert os.path.exists(out)

        loaded = np.load(out, allow_pickle=False)
        np.testing.assert_array_equal(loaded["Xre"], d["Xre"])
        np.testing.assert_array_equal(loaded["X0"], d["X0"])
        np.testing.assert_array_equal(loaded["Sigma"], d["Sigma"])

    def test_string_params_preserved(self, tmp_path, g2_kwargs):
        d = build_save_dict_g2(**g2_kwargs)
        path = str(tmp_path / "test_strings.npz")
        save_results(d, path)

        loaded = np.load(path, allow_pickle=False)
        assert str(loaded["img_dir"]) == "/data/images"
        assert str(loaded["seg_type"]) == "morph"

    def test_seg_kw_json_musketeer_roundtrip(self, tmp_path, g2_kwargs):
        import json
        g2_kwargs["seg_kw"] = {
            "seg_type": "musketeer",
            "musketeer_methods": ["morph", "watershed", "edge"],
            "musketeer_mode": "vote",
            "musketeer_overrides": {0: {"morph_radius": 30}},
            "scale": 5.0,
            "min_arc": 20.0,
        }
        d = build_save_dict_g2(**g2_kwargs)
        path = str(tmp_path / "test_musketeer.npz")
        save_results(d, path)

        loaded = np.load(path, allow_pickle=False)
        seg_kw = json.loads(str(loaded["seg_kw_json"]))
        assert seg_kw["seg_type"] == "musketeer"
        assert seg_kw["musketeer_methods"] == ["morph", "watershed", "edge"]
        assert seg_kw["musketeer_mode"] == "vote"
        assert seg_kw["musketeer_overrides"]["0"]["morph_radius"] == 30


# ---------------------------------------------------------------------------
# default_save_path
# ---------------------------------------------------------------------------

class TestDefaultSavePath:
    def test_format(self):
        img_dir = os.path.join("data", "battery_images")
        path = default_save_path(img_dir, "g2_image")
        assert path.endswith(".npz")
        basename = os.path.basename(path)
        assert re.match(r"evie_g2_image_battery_images_\d{8}_\d{6}\.npz$", basename)
        # Should be in results/ directory, not img_dir
        assert "results" in path

    def test_mmd_workflow(self):
        path = default_save_path("/tmp/mydata", "mmd_g2_image")
        assert "mmd_g2_image" in path
        assert "mydata" in path
        assert path.endswith(".npz")
        assert "results" in path
