"""Results files are never unpickled, and evie never writes one that would need it.

A NumPy object array can only be read with ``allow_pickle=True``, and unpickling
runs whatever code the file carries.  Results files are exactly what people pass
around, so a loader that unpickles turns "open my results" into code execution.

Each payload below would create a marker directory inside pytest's temporary
directory if it ever ran.  Nothing else.
"""

import os
from types import SimpleNamespace

import numpy as np
import pytest

from evie.load import discover_results, load_results
from evie.save import build_save_dict_g2, build_save_dict_mmd, save_results


class _Payload:
    """Unpickling this calls os.makedirs(target)."""

    def __init__(self, target):
        self.target = target

    def __reduce__(self):
        return (os.makedirs, (self.target,))


def _hostile(path, marker, key="note"):
    np.savez(path, gr_coords=np.zeros((2, 2)),
             **{key: np.array([_Payload(str(marker))], dtype=object)})


class TestLoadersNeverUnpickle:
    def test_listing_a_folder_runs_nothing(self, tmp_path):
        """The terminal UI's load menu lists results/ before anything is chosen."""
        marker = tmp_path / "ran"
        _hostile(tmp_path / "colleague_results.npz", marker)
        found = discover_results(str(tmp_path))
        assert not marker.exists()
        assert [r["filename"] for r in found] == ["colleague_results.npz"]

    def test_loading_refuses_python_objects_and_runs_nothing(self, tmp_path):
        """TUI --load and the dashboard's Load both go through load_results."""
        marker = tmp_path / "ran"
        path = tmp_path / "evie_g2_image_demo_20261004_120000.npz"
        _hostile(path, marker, key="img_names")
        with pytest.raises(ValueError, match="stored as Python objects"):
            load_results(str(path))
        assert not marker.exists()

    def test_the_dashboard_load_route_runs_nothing(self, tmp_path, monkeypatch):
        pytest.importorskip("fastapi")
        from fastapi.testclient import TestClient
        from evie.gui import create_app
        # In the results folder, so the route opens it and the READER refuses
        # it (a path outside evie's folders would be refused before that).
        monkeypatch.setenv("EVIE_RESULTS_DIR", str(tmp_path))
        marker = tmp_path / "ran"
        path = tmp_path / "evie_g2_image_demo_20261004_120000.npz"
        _hostile(path, marker, key="img_names")
        client = TestClient(create_app(token="t"), base_url="http://localhost")
        r = client.post("/api/load", json={"path": str(path)},
                        headers={"x-evie-token": "t"})
        assert r.status_code == 422
        assert "Python objects" in r.json()["detail"]
        assert not marker.exists()


def _img_info():
    return [SimpleNamespace(name="apple-1.png", label="apples", boundaries=[1, 2]),
            SimpleNamespace(name="bat-1.png", label="bats", boundaries=[1])]


class TestWritersNeverNeedPickle:
    def test_g2_results_round_trip_without_pickle(self, tmp_path):
        data = build_save_dict_g2(
            SST=None, X0=np.eye(4, 2), U_r=np.eye(4), Sigma=np.ones(4),
            P0=np.eye(2), r=2, n_re=4, CUT=False,
            seg_kw={"seg_type": "mask", "scale": 2, "min_arc": 5},
            img_dir="/data/MPEG7", img_info=_img_info())
        out = save_results(data, str(tmp_path / "g2.npz"))
        back = load_results(out)
        assert list(back["img_names"]) == ["apple-1.png", "bat-1.png"]
        assert list(back["img_labels"]) == ["apples", "bats"]

    def test_mmd_results_round_trip_without_pickle(self, tmp_path):
        params = SimpleNamespace(alpha=0.05, shuff=10, test="gr", sig=-1, stnd=False)
        data = build_save_dict_mmd(
            SST1=None, SST2=None, X0=None, U_r=None,
            MMD=np.zeros((1, 1, 1)), rslt=np.ones((1, 1, 1)),
            tThresh=np.zeros((1, 1, 1)), r_vals=[2], nre_vals=[40],
            params=params, seg_kw={"seg_type": "mask"}, img_dir="/data/MPEG7",
            lbl=("apples", "bats"), img_info=_img_info())
        back = load_results(save_results(data, str(tmp_path / "mmd.npz")))
        assert str(back["lbl0"]) == "apples"
        assert list(back["img_names"]) == ["apple-1.png", "bat-1.png"]

    def test_save_refuses_what_only_pickle_could_read(self, tmp_path):
        with pytest.raises(TypeError, match="refusing to save 'bad'"):
            save_results({"bad": np.array([{"a": 1}], dtype=object)},
                         str(tmp_path / "x.npz"))

    def test_save_turns_strings_into_text_and_leaves_out_none(self, tmp_path):
        out = save_results({"names": np.array(["a", "b"], dtype=object),
                            "absent": None, "r": 3}, str(tmp_path / "y.npz"))
        with np.load(out, allow_pickle=False) as z:
            assert z["names"].dtype.kind == "U"
            assert "absent" not in z.files
            assert int(z["r"]) == 3
