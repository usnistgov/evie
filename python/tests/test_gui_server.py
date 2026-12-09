"""Tests for the dashboard server (FastAPI + WebSocket over the engine).

Uses Starlette's TestClient; runs the engine in thread mode for speed.
"""

import logging
import re
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image as PILImage

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from evie.gui import create_app  # noqa: E402

TOKEN = "test-token-123"
# Absolute, because the test client otherwise sends `Host: testserver` on a
# WebSocket handshake whatever its base_url, and /ws checks the Host header.
WS = "ws://localhost/ws"


def _blob_image(size, centers, radius):
    yy, xx = np.mgrid[0:size, 0:size]
    img = np.zeros((size, size), dtype=np.uint8)
    for (cy, cx) in centers:
        img[(yy - cy) ** 2 + (xx - cx) ** 2 <= radius ** 2] = 255
    return img


@pytest.fixture(scope="module")
def img_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("gui_imgs")
    for k, centers in enumerate([[(32, 32), (32, 96), (96, 64)],
                                 [(30, 60), (90, 30), (90, 95)]]):
        PILImage.fromarray(_blob_image(128, centers, 15)).save(
            root / f"img_{k:02d}.png")
    return str(root)


@pytest.fixture
def client(tmp_path, monkeypatch):
    app = create_app(token=TOKEN, allow_external=True)
    # The dashboard writes only into evie's own folders, whatever the flags;
    # each test's tmp_path is its results folder.
    monkeypatch.setenv("EVIE_RESULTS_DIR", str(tmp_path))
    # base_url localhost so the Host header passes the localhost guard
    return TestClient(app, base_url="http://localhost")


def _hdr(token=TOKEN):
    return {"x-evie-token": token}


class TestLoopbackInvariant:
    """ADR-001 decision 3.3: loopback-only is an invariant, not a default.

    The dashboard's whole security story is "reachable only from this machine,
    and only with this session's token".  If a future change ever adds an
    external-bind option, that story quietly stops being true — so the property
    is pinned here rather than left to reviewer vigilance.

    Note ``--allow-external`` is *filesystem* scope (which directories may be
    read), NOT network scope.  The names are close enough to be misread, which
    is exactly why this test exists.
    """

    def test_launcher_binds_loopback_only(self):
        import inspect
        from evie import gui as gui_pkg
        src = inspect.getsource(gui_pkg)
        assert 'host="127.0.0.1"' in src, "launcher must bind loopback"
        for bad in ('host="0.0.0.0"', "host='0.0.0.0'", 'host="::"',
                    'host=args.', 'host=host'):
            assert bad not in src, f"external/parameterised bind introduced: {bad}"

    def test_no_cli_flag_can_change_the_bind(self):
        """There must be no --host/--bind knob at all."""
        from evie.gui import main
        import inspect
        src = inspect.getsource(main)
        for bad in ("--host", "--bind", "--listen", "--external-bind"):
            assert bad not in src, f"{bad} would defeat the loopback invariant"

    def test_allow_external_is_filesystem_scope_not_network(self):
        """Guards against the misreading the flag name invites."""
        from evie.gui.server import create_app
        app = create_app(token="t", allow_external=True)
        assert app.state.allow_external is True     # filesystem scope only
        import inspect
        from evie import gui as gui_pkg
        src = inspect.getsource(gui_pkg)
        # the flag must never reach the uvicorn host argument
        assert "host=args.allow_external" not in src

    def test_non_localhost_host_header_rejected(self, client):
        """Defense in depth behind the bind: DNS-rebinding style Host values."""
        r = client.get("/api/health", headers={**_hdr(), "host": "evil.example"})
        assert r.status_code == 403      # rejected even with a valid token


def _api_routes():
    """Every (method, path) the dashboard serves under /api.

    Read from each ``evie/gui/api_*.py`` module's own router, which
    ``evie.gui.api`` mounts under ``/api``: a new module is picked up by its
    file name.  (Recent FastAPI versions keep an included router as a nested
    object in ``app.routes``, so walking the app would see none of them.)
    """
    import importlib
    from fastapi.routing import APIRoute
    gui_dir = Path(importlib.import_module("evie.gui").__file__).parent
    out = []
    for f in sorted(gui_dir.glob("api_*.py")):
        mod = importlib.import_module(f"evie.gui.{f.stem}")
        router = getattr(mod, "router", None)
        if router is None:                  # api_common: helpers, no routes
            continue
        assert router.prefix == "", f"{f.name}: the test assumes no prefix"
        for route in router.routes:
            assert isinstance(route, APIRoute), (f.name, route)
            path = "/api" + re.sub(r"\{[^}]+\}", "x", route.path)
            out.extend((m, path) for m in sorted(route.methods))
    return out


class TestEveryRouteNeedsTheToken:
    """Deny by default: every /api route refuses a request without the token.

    Each route calls ``_auth`` itself, so a route added without it would be
    open, and the per-route tests elsewhere would not notice.  This one walks
    the app's own route table, so a new route is covered the day it is added.
    """

    ROUTES = _api_routes()

    def test_the_inventory_is_not_empty(self):
        assert len(self.ROUTES) >= 40

    @pytest.mark.parametrize("method,path", ROUTES)
    @pytest.mark.parametrize("token", [None, "wrong-token"])
    def test_refused_without_the_token(self, client, method, path, token):
        headers = {} if token is None else _hdr(token)
        r = client.request(method, path, headers=headers, json={})
        assert r.status_code == 401, (method, path, r.status_code)

    @pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
    def test_no_interactive_api_docs(self, client, path):
        assert client.get(path).status_code == 404


class TestClusterMethods:
    """Pluggable clustering + theory docs."""

    def test_registry_lists_methods_without_a_run(self, client):
        """Describes capability, so it must not need a ResultStore."""
        r = client.get("/api/store/cluster_methods", headers=_hdr())
        assert r.status_code == 200
        methods = r.json()["methods"]
        keys = {m["key"] for m in methods}
        assert {"average", "ward", "kmeans"} <= keys

    def test_radial_annuli_are_ordered_inner_to_outer(self, client, img_dir):
        """Radial labels must NOT be relabeled by size.

        The shells mean something (distance from the mean), so the store's
        usual size-ordering would destroy the one thing that makes them
        readable. Mean radius must increase with label.
        """
        term, _ = run_to_completion(client, {
            "workflow": "g2image", "img_dir": img_dir,
            "seg_kw": {"seg_type": "mask", "scale": 0, "min_arc": 10},
            "r": 3, "n_re": 40, "execution": "thread"})
        assert term == "RunCompleted"
        lab = client.get("/api/store/clusters", headers=_hdr(),
                         params={"k": 2, "basis": "gr",
                                 "method": "radial"}).json()["labels"]
        samples = client.get("/api/store/samples", headers=_hdr()).json()
        d = np.asarray(samples["dGr"], dtype=float)
        lab = np.asarray(lab)
        means = [d[lab == c].mean() for c in sorted(set(lab.tolist()))]
        assert means == sorted(means), f"shells not inner→outer: {means}"

    def test_every_basis_clusters_and_an_unknown_one_is_refused(self, client,
                                                                img_dir):
        """Each basis the store offers clusters every sample.  Any other name
        is refused: falling back to the joint basis would cluster on a
        different feature than the one the request named."""
        from evie.engine.store import CLUSTER_BASES
        term, _ = run_to_completion(client, {
            "workflow": "g2image", "img_dir": img_dir,
            "seg_kw": {"seg_type": "mask", "scale": 0, "min_arc": 10},
            "r": 3, "n_re": 40, "execution": "thread"})
        assert term == "RunCompleted"
        n = len(client.get("/api/store/samples", headers=_hdr()).json()["dGr"])
        for basis in CLUSTER_BASES:
            r = client.get("/api/store/clusters", headers=_hdr(),
                           params={"k": 2, "basis": basis, "r": 2})
            assert r.status_code == 200, (basis, r.text)
            assert len(r.json()["labels"]) == n
        r = client.get("/api/store/clusters", headers=_hdr(),
                       params={"k": 2, "basis": "t"})
        assert r.status_code == 422
        assert "gr_coords" in r.json()["detail"]

    def test_a_coordinate_basis_without_coordinates_is_refused(self):
        from evie.engine.store import ResultStore
        from evie.planar_curves import SSTResult
        n = 6
        sst = SSTResult(Xre=np.zeros((5, 2, n)), b=np.zeros((n, 2)),
                        Xstnd=np.zeros((5, 2, n)), P=np.zeros((2, 2, n)),
                        evals=np.zeros((n, 2)), dGr=np.arange(n, dtype=float),
                        dSPD=np.arange(n, dtype=float)[::-1].copy())
        store = ResultStore()
        store.sink("reconstruct", {"SST": sst})
        assert store.clusters(k=2, basis="gr").shape == (n,)
        for basis in ("gr_coords", "spd_coords"):
            with pytest.raises(RuntimeError, match=basis):
                store.clusters(k=2, basis=basis)

    def test_the_selector_offers_exactly_the_store_bases(self):
        """An option the store does not know would be refused; a basis the
        store has but the selector lacks could never be picked."""
        import re
        from evie.engine.store import CLUSTER_BASES
        from evie.gui import STATIC_DIR
        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        sel = re.search(r'<select[^>]*id="clustBasis"[^>]*>(.*?)</select>',
                        html, re.S)
        assert sel, "the clusters-over selector is gone from index.html"
        offered = re.findall(r'<option value="([^"]+)"', sel.group(1))
        assert sorted(offered) == sorted(CLUSTER_BASES)
        assert len(offered) == len(set(offered))

    def test_every_method_carries_its_caveat(self, client):
        """The caveat is not optional — it states the scope a result supports."""
        methods = client.get("/api/store/cluster_methods",
                             headers=_hdr()).json()["methods"]
        for m in methods:
            assert m["theory"].strip()
            assert m["use_when"].strip()
            assert m["caveat"].strip(), f"{m['key']} has no caveat"

    def test_methods_produce_labels(self, client, img_dir):
        term, _ = run_to_completion(client, {
            "workflow": "g2image", "img_dir": img_dir,
            "seg_kw": {"seg_type": "mask", "scale": 0, "min_arc": 10},
            "r": 3, "n_re": 40, "execution": "thread"})
        assert term == "RunCompleted"
        for method in ("radial", "average", "ward", "complete", "single",
                       "kmeans"):
            r = client.get("/api/store/clusters", headers=_hdr(),
                           params={"k": 2, "method": method})
            assert r.status_code == 200, f"{method}: {r.text}"
            body = r.json()
            assert body["method"] == method
            assert len(body["labels"]) > 0
            assert min(body["labels"]) == 0        # 0-based, size-ordered

    def test_unknown_method_is_422(self, client, img_dir):
        run_to_completion(client, {
            "workflow": "g2image", "img_dir": img_dir,
            "seg_kw": {"seg_type": "mask", "scale": 0, "min_arc": 10},
            "r": 3, "n_re": 40, "execution": "thread"})
        r = client.get("/api/store/clusters", headers=_hdr(),
                       params={"method": "definitely-not-a-method"})
        assert r.status_code == 422

    def test_default_is_unchanged(self, client, img_dir):
        """'average' stays the default so existing behavior is preserved."""
        run_to_completion(client, {
            "workflow": "g2image", "img_dir": img_dir,
            "seg_kw": {"seg_type": "mask", "scale": 0, "min_arc": 10},
            "r": 3, "n_re": 40, "execution": "thread"})
        a = client.get("/api/store/clusters", headers=_hdr(),
                       params={"k": 2}).json()
        b = client.get("/api/store/clusters", headers=_hdr(),
                       params={"k": 2, "method": "average"}).json()
        assert a["labels"] == b["labels"]


class TestSavedEnsembleSets:
    """Saved custom ensembles as first-class datasets."""

    def _client(self, tmp_path, data_root):
        """Client whose data root is a tmp dir, so sets land there."""
        import evie.workflows as wf
        app = create_app(token=TOKEN, allow_external=True)
        return TestClient(app, base_url="http://localhost")

    def test_save_then_appears_as_dataset(self, tmp_path, img_dir,
                                          monkeypatch):
        import evie.gui.api_run as api_run
        monkeypatch.setattr(api_run, "setup_data_path", lambda: str(tmp_path),
                            raising=False)
        # setup_data_path is imported inside the handler, so patch the source
        import evie.workflows as wf
        monkeypatch.setattr(wf, "setup_data_path", lambda: str(tmp_path))

        app = create_app(token=TOKEN, allow_external=True)
        c = TestClient(app, base_url="http://localhost")
        r = c.post("/api/ensembles", headers=_hdr(), json={
            "name": "study one",
            "ensembles": [
                {"label": "first", "sources": [{"dir": img_dir,
                                                "indices": [0]}]},
                {"label": "second", "sources": [{"dir": img_dir,
                                                 "indices": [1]}]},
            ]})
        assert r.status_code == 200, r.text
        assert r.json()["n_images"] == 2

        ds = c.get("/api/datasets", headers=_hdr()).json()
        mine = [d for d in ds if d["name"] == "study one"]
        assert mine, [d["name"] for d in ds]
        assert mine[0]["saved_set"] is True
        # its ensembles are its groups — so the whole normal flow applies
        assert mine[0]["groups"] == ["first", "second"]

    def test_rejects_unsafe_name(self, tmp_path, img_dir, monkeypatch):
        import evie.workflows as wf
        monkeypatch.setattr(wf, "setup_data_path", lambda: str(tmp_path))
        app = create_app(token=TOKEN, allow_external=True)
        c = TestClient(app, base_url="http://localhost")
        for bad in ("../escape", "a/b", "with\\slash"):
            r = c.post("/api/ensembles", headers=_hdr(), json={
                "name": bad,
                "ensembles": [
                    {"label": "x", "sources": [{"dir": img_dir,
                                                "indices": [0]}]},
                    {"label": "y", "sources": [{"dir": img_dir,
                                                "indices": [1]}]}]})
            assert r.status_code == 422, f"{bad} was accepted"

    def test_rejects_out_of_range_index(self, tmp_path, img_dir, monkeypatch):
        import evie.workflows as wf
        monkeypatch.setattr(wf, "setup_data_path", lambda: str(tmp_path))
        app = create_app(token=TOKEN, allow_external=True)
        c = TestClient(app, base_url="http://localhost")
        r = c.post("/api/ensembles", headers=_hdr(), json={
            "name": "bad", "ensembles": [
                {"label": "x", "sources": [{"dir": img_dir, "indices": [0]}]},
                {"label": "y", "sources": [{"dir": img_dir,
                                            "indices": [99]}]}]})
        assert r.status_code == 422
        assert "out of range" in r.json()["detail"]

    def test_seg_is_stored_at_build_and_round_trips(self, tmp_path, img_dir,
                                                    monkeypatch):
        """A set must remember HOW it was segmented, not only WHICH images.

        Storing membership alone sends the user back to defaults next time they
        open the set — settings they would reasonably expect to persist.
        """
        import evie.workflows as wf
        monkeypatch.setattr(wf, "setup_data_path", lambda: str(tmp_path))
        app = create_app(token=TOKEN, allow_external=True)
        c = TestClient(app, base_url="http://localhost")

        born = {"seg_type": "morph", "scale": 4.0, "min_arc": 25.0}
        made = c.post("/api/ensembles", headers=_hdr(), json={
            "name": "withseg", "ensembles": [
                {"label": "x", "sources": [{"dir": img_dir, "indices": [0]}],
                 "seg": born},
                {"label": "y", "sources": [{"dir": img_dir, "indices": [1]}],
                 "seg": born}]}).json()

        got = c.get("/api/ensembles", headers=_hdr(),
                    params={"img_dir": made["path"]}).json()
        assert got["ensembles"][0]["seg"]["scale"] == 4.0

        # ...and later, different settings per ensemble are stored
        r = c.post("/api/ensembles/seg", headers=_hdr(), json={
            "img_dir": made["path"],
            "seg": {"x": {"seg_type": "morph", "scale": 2.0},
                    "y": {"seg_type": "morph", "scale": 7.0}}})
        assert r.status_code == 200, r.text

        again = c.get("/api/ensembles", headers=_hdr(),
                      params={"img_dir": made["path"]}).json()
        by = {e["label"]: e["seg"] for e in again["ensembles"]}
        assert by["x"]["scale"] == 2.0 and by["y"]["scale"] == 7.0
        # membership untouched by a settings change
        assert by.keys() == {"x", "y"}
        assert again["ensembles"][0]["sources"][0]["indices"] == [0]

    def test_seg_update_rejects_invalid_params(self, tmp_path, img_dir,
                                               monkeypatch):
        """A stored profile must not become a landmine for the next opener."""
        import evie.workflows as wf
        monkeypatch.setattr(wf, "setup_data_path", lambda: str(tmp_path))
        app = create_app(token=TOKEN, allow_external=True)
        c = TestClient(app, base_url="http://localhost")
        made = c.post("/api/ensembles", headers=_hdr(), json={
            "name": "guard", "ensembles": [
                {"label": "x", "sources": [{"dir": img_dir, "indices": [0]}]},
                {"label": "y", "sources": [{"dir": img_dir,
                                            "indices": [1]}]}]}).json()
        r = c.post("/api/ensembles/seg", headers=_hdr(), json={
            "img_dir": made["path"],
            "seg": {"x": {"seg_type": "not-a-method"}}})
        assert r.status_code == 422

    def test_read_back_and_delete(self, tmp_path, img_dir, monkeypatch):
        import evie.workflows as wf
        monkeypatch.setattr(wf, "setup_data_path", lambda: str(tmp_path))
        app = create_app(token=TOKEN, allow_external=True)
        c = TestClient(app, base_url="http://localhost")
        made = c.post("/api/ensembles", headers=_hdr(), json={
            "name": "roundtrip", "ensembles": [
                {"label": "x", "sources": [{"dir": img_dir, "indices": [0]}]},
                {"label": "y", "sources": [{"dir": img_dir,
                                            "indices": [1]}]}]}).json()

        got = c.get("/api/ensembles", headers=_hdr(),
                    params={"img_dir": made["path"]}).json()
        assert [e["label"] for e in got["ensembles"]] == ["x", "y"]
        # filenames recorded alongside indices, so a changed source is detectable
        assert got["ensembles"][0]["sources"][0]["files"]

        d = c.request("DELETE", "/api/ensembles", headers=_hdr(),
                      params={"img_dir": made["path"]})
        assert d.status_code == 200
        assert not Path(made["path"]).exists()
        # the source images are untouched — they belong to the user
        assert Path(img_dir).is_dir()


class TestSavedSetConfinement:
    """A saved set's manifest is a file, and may be someone else's.  Started
    without --allow-external, the dashboard must not follow it off the data
    root -- not to run, not to preview, and not merely to list datasets."""

    @pytest.fixture
    def rooted(self, tmp_path, img_dir, monkeypatch):
        """(client, data_root): data root = a tmp dir; img_dir lies OUTSIDE it."""
        import evie.validation as validation
        import evie.workflows as wf
        root = tmp_path / "data"
        inside = root / "inside"
        inside.mkdir(parents=True)
        for k, centers in enumerate([[(32, 32), (90, 90)], [(40, 80), (90, 30)]]):
            PILImage.fromarray(_blob_image(128, centers, 15)).save(
                inside / f"in_{k}.png")
        monkeypatch.setattr(validation, "_data_root", lambda: root)
        monkeypatch.setattr(wf, "setup_data_path", lambda: str(root))
        app = create_app(token=TOKEN, allow_external=False)
        return TestClient(app, base_url="http://localhost"), root

    @staticmethod
    def _set(dest, dirs):
        import json
        dest.mkdir()
        (dest / "manifest.json").write_text(json.dumps({
            "schema": 1, "name": dest.stem, "ensembles": [
                {"label": f"e{k}", "sources": [{"dir": str(d),
                                                "indices": [k]}]}
                for k, d in enumerate(dirs)]}), encoding="utf-8")
        return str(dest)

    def test_outside_sources_are_not_listed_previewed_or_run(self, rooted,
                                                             img_dir):
        c, root = rooted
        given = self._set(root / "given.ensemble", [img_dir, img_dir])

        # the outside directory itself was always refused ...
        assert c.get("/api/dataset_files", headers=_hdr(),
                     params={"img_dir": img_dir}).status_code == 422
        # ... and now so is reaching it through a manifest inside the root
        r = c.get("/api/dataset_files", headers=_hdr(),
                  params={"img_dir": given})
        assert r.status_code == 422 and "outside the allowed" in r.json()["detail"]
        assert c.get("/api/dataset_image", headers=_hdr(),
                     params={"img_dir": given, "index": 0}).status_code == 422
        run = c.post("/api/run", headers=_hdr(), json={
            "workflow": "g2image", "img_dir": given,
            "seg_kw": {"seg_type": "mask", "scale": 0, "min_arc": 10},
            "r": 5, "n_re": 80, "execution": "thread"})
        assert run.status_code == 422, run.text

        # listing still answers, and shows the set as broken instead of
        # opening its sources or hiding it
        ds = c.get("/api/datasets", headers=_hdr())
        assert ds.status_code == 200
        entry = [d for d in ds.json() if d["name"] == "given"]
        assert entry and entry[0]["broken"] and entry[0]["n_images"] == 0

    def test_a_refused_set_can_still_be_read_and_deleted(self, rooted, img_dir):
        """Reopening and deleting only touch the manifest, never the sources,
        so a set that may not run can still be inspected and removed."""
        c, root = rooted
        given = self._set(root / "given.ensemble", [img_dir, img_dir])
        got = c.get("/api/ensembles", headers=_hdr(), params={"img_dir": given})
        assert got.status_code == 200 and len(got.json()["ensembles"]) == 2
        gone = c.request("DELETE", "/api/ensembles", headers=_hdr(),
                         params={"img_dir": given})
        assert gone.status_code == 200 and not Path(given).exists()

    def test_sources_inside_the_root_still_work(self, rooted):
        c, root = rooted
        mine = self._set(root / "mine.ensemble",
                         [root / "inside", root / "inside"])
        r = c.get("/api/dataset_files", headers=_hdr(), params={"img_dir": mine})
        assert r.status_code == 200 and r.json()["n"] == 2
        entry = [d for d in c.get("/api/datasets", headers=_hdr()).json()
                 if d["name"] == "mine"][0]
        assert not entry.get("broken") and entry["groups"] == ["e0", "e1"]

    def test_a_set_cannot_be_built_from_a_set_that_reaches_outside(
            self, rooted, img_dir):
        c, root = rooted
        given = self._set(root / "given.ensemble", [img_dir, img_dir])
        r = c.post("/api/ensembles", headers=_hdr(), json={
            "name": "wrapper", "ensembles": [
                {"label": "x", "sources": [{"dir": given, "indices": [0]}]},
                {"label": "y", "sources": [{"dir": given, "indices": [1]}]}]})
        assert r.status_code == 422, r.text

    @pytest.mark.parametrize("manifest", [
        "[]", '{"ensembles": ["a", "b"]}', "{not json",
        '{"schema": "x", "ensembles": []}'])
    def test_one_bad_manifest_does_not_take_the_listing_down(self, rooted,
                                                             manifest):
        """These answered 500 for the whole dataset list."""
        c, root = rooted
        bad = root / "bad.ensemble"
        bad.mkdir()
        (bad / "manifest.json").write_text(manifest, encoding="utf-8")
        ds = c.get("/api/datasets", headers=_hdr())
        assert ds.status_code == 200
        names = {d["name"]: d for d in ds.json()}
        assert names["bad"]["broken"] and "inside" in names

    def test_a_set_naming_itself_does_not_take_the_listing_down(self, rooted):
        c, root = rooted
        loop = root / "loop.ensemble"
        self._set(loop, [loop, loop])
        ds = c.get("/api/datasets", headers=_hdr())
        assert ds.status_code == 200
        assert [d for d in ds.json() if d["name"] == "loop"][0]["broken"]


class TestDataPaths:
    """User-registered data directories."""

    def _client(self, tmp_path, allow_external=True):
        rc = tmp_path / "rc.evierc"
        app = create_app(token=TOKEN, allow_external=allow_external,
                         config_path=str(rc))
        return TestClient(app, base_url="http://localhost"), rc

    def test_add_then_list_and_appear_as_dataset(self, tmp_path, img_dir):
        c, rc = self._client(tmp_path)
        r = c.post("/api/data_paths", headers=_hdr(),
                   json={"path": img_dir, "name": "scans"})
        assert r.status_code == 200, r.text
        assert rc.is_file()

        listed = c.get("/api/data_paths", headers=_hdr()).json()["paths"]
        assert [p["name"] for p in listed] == ["scans"]
        assert listed[0]["exists"] is True

        ds = c.get("/api/datasets", headers=_hdr()).json()
        assert any(d["name"] == "scans" and d["source"] == "registered"
                   for d in ds)

    def test_persists_across_app_restart(self, tmp_path, img_dir):
        """The point of the feature: a path typed once comes back."""
        c, rc = self._client(tmp_path)
        c.post("/api/data_paths", headers=_hdr(),
               json={"path": img_dir, "name": "scans"})
        app2 = create_app(token=TOKEN, allow_external=True,
                          config_path=str(rc))
        c2 = TestClient(app2, base_url="http://localhost")
        assert [p["name"] for p in
                c2.get("/api/data_paths", headers=_hdr()).json()["paths"]] \
            == ["scans"]

    def test_backslash_path_round_trips_through_toml(self, tmp_path):
        """Backslashes must survive the TOML write/read cycle.

        Exercised through save_data_path directly rather than the endpoint: a
        backslash path is only a real directory on Windows, so routing it
        through validate_path would make this a Windows-only test. The property
        under test is the TOML escaping, which is OS-independent.
        """
        from evie.config import save_data_path, load_config
        rc = tmp_path / "rc.evierc"
        win = r"C:\scans\batch 7\raw"
        save_data_path("winpath", win, str(rc))
        cfg = load_config(str(rc))
        assert cfg.data_paths["winpath"] == Path(win).as_posix()

    def test_non_bare_key_round_trips(self, tmp_path):
        """A display name that is not a bare TOML key must still parse back.

        Keys here are user-supplied, so they can hold spaces, colons and
        backslashes; unquoted they produce a file that will not load.
        """
        from evie.config import save_data_path, load_config
        rc = tmp_path / "rc.evierc"
        save_data_path(r"C:\anywhere\MPEG7", str(tmp_path), str(rc))
        cfg = load_config(str(rc))
        assert r"C:\anywhere\MPEG7" in cfg.data_paths

    def test_directory_without_images_rejected(self, tmp_path):
        c, _ = self._client(tmp_path)
        empty = tmp_path / "empty"
        empty.mkdir()
        r = c.post("/api/data_paths", headers=_hdr(),
                   json={"path": str(empty)})
        assert r.status_code == 422
        assert "no images" in r.json()["detail"]

    def test_external_path_blocked_without_allow_external(self, tmp_path,
                                                          img_dir):
        c, _ = self._client(tmp_path, allow_external=False)
        r = c.post("/api/data_paths", headers=_hdr(), json={"path": img_dir})
        assert r.status_code == 422

    def test_remove(self, tmp_path, img_dir):
        c, rc = self._client(tmp_path)
        c.post("/api/data_paths", headers=_hdr(),
               json={"path": img_dir, "name": "scans"})
        c.post("/api/data_paths", headers=_hdr(),
               json={"path": img_dir, "name": "scans", "remove": True})
        assert c.get("/api/data_paths",
                     headers=_hdr()).json()["paths"] == []

    def test_missing_path_reported_not_dropped(self, tmp_path):
        c, rc = self._client(tmp_path)
        from evie.config import save_data_path
        save_data_path("gone", str(tmp_path / "nope"), str(rc))
        listed = c.get("/api/data_paths", headers=_hdr()).json()["paths"]
        assert listed[0]["name"] == "gone" and listed[0]["exists"] is False
        # ...but a vanished path must not break the picker
        assert c.get("/api/datasets", headers=_hdr()).status_code == 200


class TestDatasetBrowse:
    """Pre-run source-image browsing."""

    def test_lists_files_in_run_order(self, client, img_dir):
        r = client.get("/api/dataset_files", headers=_hdr(),
                       params={"img_dir": img_dir})
        assert r.status_code == 200
        body = r.json()
        assert body["n"] == 2
        names = [f["name"] for f in body["files"]]
        # same order the run reads them — browse index i == sample provenance i
        from evie.img_seg import _discover_file_label_pairs
        assert names == [p.name for p, _ in
                         _discover_file_label_pairs(img_dir)]

    def test_serves_png_before_any_run(self, client, img_dir):
        """Works with no run at all — this is the point of the feature."""
        r = client.get("/api/dataset_image", headers=_hdr(),
                       params={"img_dir": img_dir, "index": 0})
        assert r.status_code == 200
        assert r.headers["content-type"] == "image/png"
        assert r.content[:8] == b"\x89PNG\r\n\x1a\n"

    def test_index_out_of_range_is_404(self, client, img_dir):
        r = client.get("/api/dataset_image", headers=_hdr(),
                       params={"img_dir": img_dir, "index": 99})
        assert r.status_code == 404

    def test_requires_token(self, client, img_dir):
        r = client.get("/api/dataset_files", params={"img_dir": img_dir})
        assert r.status_code == 401

    def test_bad_dir_rejected(self, client):
        r = client.get("/api/dataset_files", headers=_hdr(),
                       params={"img_dir": "/definitely/not/here"})
        assert r.status_code in (404, 422)


def run_to_completion(client, body):
    """POST /api/run and drain the WS to the terminal event.

    Returns ``(terminal_type, views)`` — the run-to-terminal boilerplate
    shared by the lifecycle/session tests.
    Tests that assert on the full event stream keep their own drain.
    """
    started = client.post("/api/run", headers=_hdr(), json=body)
    assert started.status_code == 200, started.text
    views, terminal = [], None
    with client.websocket_connect(f"{WS}?t={TOKEN}") as ws:
        for _ in range(600):
            ev = ws.receive_json()
            if ev["type"] == "ViewReady":
                views.append(ev["view"])
            if ev["type"] in ("RunCompleted", "RunFailed", "Cancelled"):
                terminal = ev["type"]
                break
    return terminal, views


class TestStaticAndSecurity:
    def test_index_served(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert "EVIE" in r.text and 'src="app.js?v=' in r.text

    def test_static_assets(self, client):
        assert client.get("/app.js").status_code == 200
        assert client.get("/tokens.css").status_code == 200

    def test_the_dashboard_bundles_no_fonts(self, client):
        """No font binary is served, and the CSS asks for none.

        This replaced an assertion that `fonts/plex-400.woff2` returned 200.
        The vendored IBM Plex subsets were dropped, and that assertion then
        held in the private tree (where the files still sat on disk, merely
        excluded from the export) while failing in the exported one -- which
        is where it actually ran for a user. The files are now deleted rather
        than excluded, so both trees agree.

        The two halves have to move together: CSS still naming a removed
        woff2 would 404 on every dashboard load.
        """
        assert client.get("/fonts/plex-400.woff2").status_code == 404
        css = client.get("/tokens.css")
        assert css.status_code == 200
        assert "@font-face" not in css.text
        assert ".woff" not in css.text

    def test_health_needs_token(self, client):
        assert client.get("/api/health").status_code == 401
        assert client.get("/api/health", headers=_hdr("wrong")).status_code == 401
        r = client.get("/api/health", headers=_hdr())
        assert r.status_code == 200 and r.json()["status"] == "ok"

    def test_token_via_query(self, client):
        assert client.get(f"/api/health?t={TOKEN}").status_code == 200

    def test_a_token_that_is_not_ascii_is_refused_not_an_error(self, client):
        """401, as for any wrong token -- it used to be a 500."""
        assert client.get("/api/health", params={"t": "café"}).status_code == 401

    def test_host_guard(self, client):
        r = client.get("/api/health", headers={**_hdr(), "host": "evil.example"})
        assert r.status_code == 403

    def test_store_before_run_conflicts(self, client):
        r = client.get("/api/store/summary", headers=_hdr())
        assert r.status_code == 409

    def test_datasets_list(self, client):
        r = client.get("/api/datasets", headers=_hdr())
        assert r.status_code == 200
        assert isinstance(r.json(), list)
        assert client.get("/api/datasets").status_code == 401  # token required

    def test_shutdown_needs_token_and_is_graceful(self, client):
        # clean-exit endpoint: token-gated; with no Server registered (TestClient)
        # it is a graceful no-op rather than crashing.
        assert client.post("/api/shutdown").status_code == 401
        r = client.post("/api/shutdown", headers=_hdr())
        assert r.status_code == 200 and r.json()["ok"] is True

    def test_export_config(self, client, img_dir, tmp_path):
        # headless-config export: dry_run returns exact TOML without writing;
        # a real call writes an .evierc that --headless runs (its [run] table)
        # and the --quick path can still pre-fill from; invalid params are
        # rejected by the RunSpec gate (runnable by construction).
        target = str(tmp_path / "cfg.evierc")
        body = {"workflow": "g2image", "img_dir": img_dir,
                "seg_kw": {"seg_type": "mask", "scale": 0, "min_arc": 10},
                "r": 8, "n_re": 60, "profile": "my tuned!", "path": target}
        assert client.post("/api/export_config", json=body).status_code == 401
        dry = client.post("/api/export_config", headers=_hdr(),
                          json={**body, "dry_run": True})
        assert dry.status_code == 200
        d = dry.json()
        assert d["profile"] == "my_tuned_"          # sanitized TOML key
        assert "[profile.my_tuned_]" in d["toml"] and "--headless" in d["command"]
        assert 'profile = "my_tuned_"' in d["toml"]    # [run] names the profile
        assert not Path(target).exists()            # dry run must not write
        out = client.post("/api/export_config", headers=_hdr(), json=body)
        assert out.status_code == 200 and Path(target).exists()
        # consumable by the headless quick path's own resolution functions
        from evie.config import load_config, resolve_defaults
        res = resolve_defaults(img_dir, load_config(target))
        assert res["seg_type"] == "mask" and res["r"] == 8 and res["n_re"] == 60
        bad = client.post("/api/export_config", headers=_hdr(),
                          json={**body, "seg_kw": {"seg_type": "nope"}})
        assert bad.status_code == 422

    def test_export_config_writes_only_evierc_files(self, client, img_dir,
                                                    tmp_path):
        """The kind of file is never the caller's choice, and neither is the
        folder: evie's own (here tmp_path, the results folder), even under
        --allow-external, which this client has (``TestSavedFileConfinement``).

        The route writes text to a path it is given.  It used to accept any
        name, so it could create a script, or overwrite a file that was never
        a configuration.
        """
        body = {"workflow": "g2image", "img_dir": img_dir,
                "seg_kw": {"seg_type": "mask", "scale": 0, "min_arc": 10},
                "r": 8, "n_re": 60}
        notes = tmp_path / "notes.txt"
        notes.write_text("mine\n", encoding="utf-8")
        for name in ("evie.bat", "sitecustomize.py", "config", "notes.txt",
                     "run.evierc.bak", "sub/run.toml"):
            target = tmp_path / name
            for dry in (True, False):
                r = client.post("/api/export_config", headers=_hdr(),
                                json={**body, "path": str(target),
                                      "dry_run": dry})
                assert r.status_code == 422, (name, dry, r.text)
                assert ".evierc" in r.json()["detail"]
        assert notes.read_text(encoding="utf-8") == "mine\n"
        assert sorted(p.name for p in tmp_path.iterdir()) == ["notes.txt"]

        # a bare `.evierc` and any case of the suffix are fine
        for name in (".evierc", "RUN.EVIERC"):
            target = tmp_path / name
            r = client.post("/api/export_config", headers=_hdr(),
                            json={**body, "path": str(target)})
            assert r.status_code == 200 and target.is_file(), (name, r.text)
        # a folder that does not exist is refused, not created
        r = client.post("/api/export_config", headers=_hdr(),
                        json={**body, "path": str(tmp_path / "deep/er/run.evierc")})
        assert r.status_code == 422 and "does not exist" in r.json()["detail"]
        assert not (tmp_path / "deep").exists()

    def test_config_defaults_prefill(self, img_dir, tmp_path):
        # the read side of the config loop: an exported .evierc resolves back
        # into run-form defaults for the dataset it was bound to.
        from evie.config import save_run_config
        cfg = tmp_path / "prefill.evierc"
        save_run_config(str(cfg), "tuned", img_dir, "g2image",
                        {"seg_type": "mask", "scale": 1.5, "min_arc": 12},
                        pipeline={"r": 7, "n_re": 90, "cut": False})
        app = create_app(token=TOKEN, allow_external=True,
                         config_path=str(cfg))
        c = TestClient(app, base_url="http://localhost")
        r = c.get("/api/config_defaults",
                  params={"img_dir": img_dir}, headers=_hdr())
        assert r.status_code == 200
        d = r.json()
        assert d["source"] == str(cfg)
        assert d["defaults"]["seg_type"] == "mask"
        assert d["defaults"]["scale"] == 1.5 and d["defaults"]["r"] == 7
        # without any config: source is null, defaults empty
        app2 = create_app(token=TOKEN, allow_external=True)
        c2 = TestClient(app2, base_url="http://localhost")
        r2 = c2.get("/api/config_defaults",
                    params={"img_dir": img_dir}, headers=_hdr())
        assert r2.status_code == 200
        assert r2.json()["source"] is None or "evierc" in str(r2.json()["source"])


def _free_port() -> int:
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class TestOneDashboardAtATime:
    """A busy port refuses the launch; the browser opens only onto a server
    this launch actually bound.

    The port is usually busy because an older dashboard is still running.  A
    launch that handed out an address, or opened the browser, would put the
    user on that older server and its older code.
    """

    @pytest.fixture
    def launch(self, monkeypatch):
        """evie.gui.main with uvicorn, the browser and the timer stubbed.

        The Timer stub fires at once, so a browser call is recorded inside the
        test and can never reach a real browser after monkeypatch unwinds.
        """
        import threading
        import uvicorn
        import webbrowser
        from evie import gui as gui_pkg
        calls = {"browser": [], "sockets": None, "app": None}

        class _Now:
            def __init__(self, _interval, fn, args=(), kwargs=None):
                self.fn, self.args, self.kwargs = fn, args, kwargs or {}

            def start(self):
                self.fn(*self.args, **self.kwargs)

        def _run(server, sockets=None):
            calls["sockets"], calls["app"] = sockets, server.config.app

        monkeypatch.setattr(threading, "Timer", _Now)
        monkeypatch.setattr(webbrowser, "open",
                            lambda url, *a, **k: calls["browser"].append(url))
        monkeypatch.setattr(uvicorn.Server, "run", _run)
        monkeypatch.setattr(gui_pkg, "_PROBE_TIMEOUT", 0.3)
        # the same handoff on every CI runner; the other two are tested below
        monkeypatch.setattr(gui_pkg, "_launch_mode", lambda: "direct")
        return lambda *argv: (gui_pkg.main(list(argv)), calls)

    def test_a_desktop_browser_never_gets_the_token_on_its_command_line(
            self, launch, monkeypatch, capsys):
        """Linux, BSD and macOS desktops: the browser is handed a private
        file's path, never the address, because a browser keeps its
        arguments where every account on the machine can list them."""
        import os
        import webbrowser
        from urllib.parse import urlsplit
        from urllib.request import url2pathname
        from evie import gui as gui_pkg
        monkeypatch.setattr(gui_pkg, "_launch_mode", lambda: "file")
        seen = {}

        def _open(target, *a, **k):
            page = Path(url2pathname(urlsplit(target).path))
            seen.update(target=target, page=page,
                        text=page.read_text(encoding="utf-8"),
                        mode=os.stat(page).st_mode & 0o777,
                        dir_mode=os.stat(page.parent).st_mode & 0o777)
        monkeypatch.setattr(webbrowser, "open", _open)
        rc, calls = launch("--port", str(_free_port()))
        (sock,) = calls["sockets"]
        sock.close()
        out = capsys.readouterr().out
        token = out.split("?t=")[1].split()[0]
        assert rc == 0 and len(token) >= 16
        assert seen["target"].startswith("file:") and token not in seen["target"]
        assert f"?t={token}" in seen["text"] and 'http-equiv="refresh"' in seen["text"]
        if os.name != "nt":                 # POSIX permission bits
            assert seen["mode"] == 0o600 and seen["dir_mode"] == 0o700
        assert not seen["page"].parent.exists()   # removed when the server stops
        assert "private file" in out

    def test_no_display_starts_no_browser(self, launch, monkeypatch, capsys):
        """An SSH session or HPC login node: no console browser takes over the
        terminal with the token in its arguments; the banner says how to
        reach the dashboard through a tunnel."""
        from evie import gui as gui_pkg
        monkeypatch.setattr(gui_pkg, "_launch_mode", lambda: "none")
        port = _free_port()
        rc, calls = launch("--port", str(port))
        (sock,) = calls["sockets"]
        sock.close()
        out = capsys.readouterr().out
        assert rc == 0 and calls["browser"] == []
        assert f"ssh -N -L {port}:127.0.0.1:{port}" in out
        assert f"http://127.0.0.1:{port}/?t=" in out

    def test_the_banner_survives_a_code_page_pipe_and_shows_the_notice(
            self, launch, monkeypatch):
        """Output to a file on Windows is cp1252.  The banner names the
        install folder, which is the user's to name (a folder such as
        C:\\Users\\Lukasz with its Polish L), so the launcher writes what it
        cannot encode as an escape code instead of exiting before it serves.  The banner also
        carries the AI notice (the owner, 2026-11-30)."""
        import io
        import sys
        import evie
        from evie.terminal import AI_NOTICE
        raw = io.BytesIO()
        out = io.TextIOWrapper(raw, encoding="cp1252", errors="strict")
        monkeypatch.setattr(sys, "stdout", out)
        # The banner prints the version beside the folder: a stand-in for a
        # folder name outside the code page.
        monkeypatch.setattr(evie, "__version__", "1.0.0+\u0141ukasz")
        rc, calls = launch("--port", str(_free_port()))
        (sock,) = calls["sockets"]
        sock.close()
        out.flush()
        text = raw.getvalue().decode("cp1252")
        assert rc == 0 and "1.0.0+\\u0141ukasz" in text
        assert AI_NOTICE in " ".join(text.split())

    def test_a_busy_port_refuses_and_opens_nothing(self, launch, capsys):
        import socket
        with socket.socket() as holder:         # listens, never answers
            holder.bind(("127.0.0.1", 0))
            holder.listen(1)
            port = holder.getsockname()[1]
            rc, calls = launch("--port", str(port))
        out = capsys.readouterr().out
        assert rc == 1
        assert calls["browser"] == [] and calls["sockets"] is None
        assert "NOT started" in out and "another program" in out
        # no address is handed out for a server that does not exist
        assert "?t=" not in out

    def test_an_evie_dashboard_on_the_port_is_named(self, launch, capsys, client):
        import http.server
        import threading
        page = client.get("/").text
        assert "<title>EVIE Dashboard</title>" in page   # what the probe reads

        class _OldDashboard(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                body = page.encode()
                self.send_response(200)
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        srv = http.server.HTTPServer(("127.0.0.1", 0), _OldDashboard)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            rc, calls = launch("--port", str(srv.server_address[1]))
        finally:
            srv.shutdown()
            srv.server_close()
        out = capsys.readouterr().out
        assert rc == 1
        assert calls["browser"] == [] and calls["sockets"] is None
        assert "An EVIE dashboard is already running" in out
        assert "OLD version" in out and "?t=" not in out

    def test_the_server_runs_on_the_socket_the_launcher_bound(self, launch, capsys):
        from evie.gui.server import code_digest
        port = _free_port()
        rc, calls = launch("--port", str(port))
        (sock,) = calls["sockets"]
        try:
            assert rc == 0
            assert sock.getsockname() == ("127.0.0.1", port)   # loopback only
            url = f"http://127.0.0.1:{port}/?t="
            assert url in capsys.readouterr().out
            assert len(calls["browser"]) == 1 and calls["browser"][0].startswith(url)
            # the launch records what it started with, for /api/build
            assert calls["app"].state.started_digest == code_digest()
        finally:
            sock.close()


class TestSecurityHeaders:
    """A script injected into the page would hold the session token, and with
    it the whole API.  The policy lets only the dashboard's own app.js run."""

    def test_every_response_carries_the_policy(self, client):
        for r in (client.get("/"), client.get("/app.js"),
                  client.get("/api/health", headers=_hdr()),
                  client.get("/api/health"),                       # 401
                  client.get("/api/health", headers={**_hdr(), "host": "evil.example"})):
            csp = r.headers["content-security-policy"]
            assert "script-src 'self'" in csp, r.url
            assert "frame-ancestors 'none'" in csp
            assert "unsafe-eval" not in csp
            assert r.headers["x-content-type-options"] == "nosniff"
            assert r.headers["referrer-policy"] == "no-referrer"
            assert r.headers["cross-origin-opener-policy"] == "same-origin"
            assert r.headers["cross-origin-resource-policy"] == "same-origin"
            assert "camera=()" in r.headers["permissions-policy"]

    def test_the_page_takes_the_token_out_of_the_address_bar(self):
        """The launcher opens the page with ?t=<token>; the page keeps it for
        the tab (sessionStorage, so a reload works) and removes it from the
        URL, where history, screen sharing and copy-paste would carry it."""
        from evie.gui import STATIC_DIR
        js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
        head = js[:js.index("const LIVE")]
        assert "sessionStorage.setItem('evie-token'" in head
        assert "keep.delete('t')" in head and "history.replaceState" in head

    def test_scripts_may_not_be_inline(self, client):
        csp = client.get("/").headers["content-security-policy"]
        script = next(d for d in csp.split("; ") if d.startswith("script-src"))
        assert "unsafe-inline" not in script
        assert "ws://localhost" in csp                 # the live event stream

    def test_the_page_needs_no_inline_script(self):
        """What the policy relies on: an inline <script> or an on*= handler
        added later would be blocked, so keep the frontend free of them."""
        import re
        from evie.gui import STATIC_DIR
        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
        assert not re.search(r"<script(?![^>]*\bsrc=)", html)
        assert not re.search(r"\son[a-z]+\s*=", html)
        assert not re.search(r"""[`'"][^`'"]*\son[a-z]+=""", js)
        assert "javascript:" not in html + js


class TestStaleServer:
    """The page comes from disk on every load; the server's Python is whatever
    it imported at launch.  Both halves of keeping them honest."""

    def test_static_files_are_revalidated_on_every_load(self, client):
        """A fixed address means a browser may reuse an old app.js unasked."""
        for path in ("/", "/app.js", "/tokens.css"):
            r = client.get(path)
            assert r.status_code == 200
            assert r.headers["cache-control"] == "no-cache", path
        # revalidation stays cheap: an unchanged file is a 304
        etag = client.get("/app.js").headers["etag"]
        again = client.get("/app.js", headers={"if-none-match": etag})
        assert again.status_code == 304
        assert again.headers["cache-control"] == "no-cache"

    def test_asset_urls_change_with_their_content(self, client, tmp_path):
        """A browser can hold an old app.js it believes fresh and never ask.

        Only a new URL gets past that, so each asset URL carries its content
        hash.  The page is never cached (each launch's token makes it new).
        """
        import re
        import shutil
        from evie.gui import STATIC_DIR
        from evie.gui.server import index_html
        for path in ("/", "/index.html"):
            page = client.get(path)
            assert page.headers["cache-control"] == "no-cache"
            for ref in ('src="app.js?v=', 'href="tokens.css?v='):
                assert ref in page.text, (path, ref)
            assert 'src="app.js"' not in page.text      # no unversioned copy
        for name in ("index.html", "app.js", "tokens.css"):
            shutil.copy(STATIC_DIR / name, tmp_path / name)

        def version(html, name):
            return re.search(rf'{re.escape(name)}\?v=(\w+)"', html).group(1)

        before = index_html(tmp_path)
        (tmp_path / "app.js").write_text("// changed\n", encoding="utf-8")
        after = index_html(tmp_path)
        assert version(after, "app.js") != version(before, "app.js")
        assert version(after, "tokens.css") == version(before, "tokens.css")
        # the versioned URL still serves the file
        v = version(client.get("/").text, "app.js")
        assert client.get(f"/app.js?v={v}").status_code == 200

    def test_build_reports_a_server_older_than_its_files(self, client):
        from evie.gui.server import code_digest
        assert client.get("/api/build").status_code == 401
        from evie import __version__
        # not launched through main(): nothing recorded, nothing claimed
        assert client.get("/api/build", headers=_hdr()).json() == {
            "checked": False, "stale": False, "version": __version__}
        current = TestClient(create_app(token=TOKEN, started_digest=code_digest()),
                             base_url="http://localhost")
        assert current.get("/api/build", headers=_hdr()).json() == {
            "checked": True, "stale": False, "version": __version__}
        old = TestClient(create_app(token=TOKEN, started_digest="before-the-pull"),
                         base_url="http://localhost")
        assert old.get("/api/build", headers=_hdr()).json() == {
            "checked": True, "stale": True, "version": __version__}

    def test_digest_follows_content_not_timestamps(self, tmp_path):
        import os
        from evie.gui.server import code_digest
        (tmp_path / "a.py").write_text("x = 1\n")
        (tmp_path / "static").mkdir()
        (tmp_path / "static" / "app.js").write_text("// v1\n")
        before = code_digest(tmp_path)
        os.utime(tmp_path / "a.py", ns=(0, 0))          # touched, same bytes
        (tmp_path / "__pycache__").mkdir()              # bytecode is not source
        (tmp_path / "__pycache__" / "a.cpython-313.pyc").write_bytes(b"\0")
        assert code_digest(tmp_path) == before
        (tmp_path / "static" / "app.js").write_text("// v2\n")
        assert code_digest(tmp_path) != before

    def test_the_page_asks(self):
        """The warning lives in app.js; this pins that it still asks."""
        from evie.gui import STATIC_DIR
        js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
        assert "/api/build" in js and "r.status===404" in js

    def test_the_header_names_the_running_version(self):
        """The header's version comes from the server.  It was a literal in
        index.html, and the public export rewrites ``evie.__version__`` only,
        so the release's dashboard named the internal version."""
        import re
        from evie.gui import STATIC_DIR
        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        assert not re.search(r'class="hdr-ver"[^>]*>\s*v?\d', html)
        js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
        assert "ver.textContent='v'+b.version" in js


class TestRunLifecycle:
    def _run_and_drain(self, client, body):
        # connect WS first, then start — backlog + live both cover events
        started = client.post("/api/run", headers=_hdr(), json=body)
        assert started.status_code == 200, started.text
        run_id = started.json()["run_id"]

        events = []
        with client.websocket_connect(f"{WS}?t={TOKEN}") as ws:
            deadline = time.time() + 60
            while time.time() < deadline:
                ev = ws.receive_json()
                events.append(ev)
                if ev["type"] in ("RunCompleted", "RunFailed", "Cancelled"):
                    break
        return run_id, events

    def test_g2image_run_streams_and_populates_store(self, client, img_dir):
        run_id, events = self._run_and_drain(client, {
            "workflow": "g2image", "img_dir": img_dir,
            "seg_kw": {"seg_type": "mask", "scale": 0, "min_arc": 10},
            "r": 5, "n_re": 80, "execution": "thread"})
        types = [e["type"] for e in events]
        assert types[0] == "RunStarted"
        assert types[-1] == "RunCompleted"
        views = [e["view"] for e in events if e["type"] == "ViewReady"]
        assert "boundaries" in views and "reconstruction" in views

        # store endpoints now serve real data
        s = client.get("/api/store/summary", headers=_hdr()).json()
        assert s["n_shapes"] == 6
        samples = client.get("/api/store/samples", headers=_hdr()).json()
        assert len(samples["idx"]) == 6
        imgs = client.get("/api/store/images", headers=_hdr()).json()
        assert sum(i["n_shapes"] for i in imgs) == 6
        recon = client.get(f"/api/store/reconstruct?ids=0,3&r=3",
                           headers=_hdr()).json()
        assert set(recon.keys()) == {"0", "3"}

        # image PNG endpoint (plan 1e)
        img = client.get("/api/store/image/0", headers=_hdr())
        assert img.status_code == 200
        assert img.headers["content-type"] == "image/png"
        assert len(img.content) > 100
        assert client.get("/api/store/image/99", headers=_hdr()).status_code == 404

        # on-demand clustering (review round 2)
        cl = client.get("/api/store/clusters?k=3", headers=_hdr()).json()
        assert len(cl["labels"]) == 6
        assert 1 <= cl["n_clusters"] <= 3
        assert all(0 <= v < 3 for v in cl["labels"])

        # supplemental g2 tiles: karcher / mode sweep / per-shape rmse
        kar = client.get("/api/store/karcher", headers=_hdr()).json()
        assert len(kar["mean_shape"]) >= 2 and kar["n_samples"] == 6
        assert len(kar["history"]) >= 1 and kar["history"][-1] < 1e-6
        ms = client.get("/api/store/mode_sweep?mode=0&steps=5",
                        headers=_hdr()).json()
        assert ms["mode"] == 0 and len(ms["curves"]) == 5
        assert len(ms["t"]) == 5 and len(ms["mean"]) >= 2
        rh = client.get("/api/store/rmse_hist", headers=_hdr()).json()
        assert len(rh["err"]) == 6 and rh["max"] >= rh["mean"] >= 0

    def test_bad_spec_422(self, client, img_dir):
        r = client.post("/api/run", headers=_hdr(), json={
            "workflow": "g2image", "img_dir": img_dir,
            "seg_kw": {"seg_type": "sorcery"}, "execution": "thread"})
        assert r.status_code == 422

    def test_missing_dir_run_fails_via_events(self, client, tmp_path):
        empty = tmp_path / "empty"
        empty.mkdir()
        _, events = self._run_and_drain(client, {
            "workflow": "g2image", "img_dir": str(empty),
            "seg_kw": {"seg_type": "mask"}, "r": 5, "n_re": 80,
            "execution": "thread"})
        assert events[-1]["type"] == "RunFailed"
        assert "No image files" in events[-1]["error"]

    def test_reconnect_replays_backlog(self, client, img_dir):
        run_id, events = self._run_and_drain(client, {
            "workflow": "g2image", "img_dir": img_dir,
            "seg_kw": {"seg_type": "mask", "scale": 0, "min_arc": 10},
            "r": 5, "n_re": 80, "execution": "thread"})
        # A fresh WS connection replays the whole finished run, exactly as it
        # was first sent.  The page relies on that: after a reconnect it skips,
        # BY COUNT, the events of this run it has already applied, so the
        # replay must start at this run's RunStarted and repeat the stream in
        # order (app.js, connect()).
        with client.websocket_connect(f"{WS}?t={TOKEN}") as ws:
            replay = [ws.receive_json() for _ in events]
        assert replay[0]["type"] == "RunStarted"
        assert replay[0]["run_id"] == run_id
        assert replay == events

    def test_ws_rejects_bad_token(self, client):
        with pytest.raises(Exception):
            with client.websocket_connect(f"{WS}?t=nope"):
                pass

    @staticmethod
    def _ws_close_code(client, url, headers=None):
        from starlette.websockets import WebSocketDisconnect
        with pytest.raises(WebSocketDisconnect) as refused:
            with client.websocket_connect(url, headers=headers or {}):
                pass
        return refused.value.code

    def test_ws_refuses_a_token_that_is_not_ascii(self, client):
        """A wrong token is refused whatever characters it holds.

        ``secrets.compare_digest`` raises on a str with non-ASCII characters,
        so this used to surface as an unhandled TypeError rather than the
        4401 every other wrong token gets.
        """
        assert self._ws_close_code(client, f"{WS}?t=caf%C3%A9") == 4401
        assert self._ws_close_code(client, f"{WS}?t=nope") == 4401

    def test_ws_handshake_checks_host_and_origin(self, client):
        """HTTP middleware does not see a WebSocket handshake, so the Host
        guard is applied in the handler -- and a browser page from another
        site, which announces itself in Origin, is turned away even holding
        the token."""
        url = f"{WS}?t={TOKEN}"
        assert self._ws_close_code(
            client, f"ws://evil.example/ws?t={TOKEN}") == 4403
        assert self._ws_close_code(
            client, url, {"origin": "http://evil.example"}) == 4403
        assert self._ws_close_code(
            client, url, {"origin": "null"}) == 4403
        # Another page on this machine is another site: a different port, a
        # different loopback name or https is refused even with the token.
        for origin in ("http://localhost:9000", "http://127.0.0.1",
                       "https://localhost"):
            assert self._ws_close_code(client, url, {"origin": origin}) == 4403
        # the dashboard's own page: exactly the origin the socket was opened on
        with client.websocket_connect(url, headers={"origin": "http://localhost"}):
            pass

    def test_ws_ignores_malformed_messages(self, client):
        """A malformed message from the page is ignored; it does not raise out
        of the handler (which the test client would re-raise here) or close
        the connection."""
        with client.websocket_connect(f"{WS}?t={TOKEN}") as ws:
            ws.send_json([1, 2, 3])
            ws.send_text("not json")
            ws.send_json({"type": "respond"})                    # no request_id
            ws.send_json({"type": "respond", "request_id": "x", "response": 7})
            ws.send_json({"type": "respond", "request_id": "x", "response": None})

    def test_state_changing_requests_from_another_origin_are_refused(self, client):
        """POST from a page of another site or port is refused before any route
        runs, token or not; the dashboard's own page and non-browser clients
        (no Origin) are not."""
        for origin in ("http://evil.example", "http://localhost:9000", "null"):
            r = client.post("/api/cancel", headers={**_hdr(), "origin": origin})
            assert r.status_code == 403, origin
            assert r.json() == {"error": "forbidden origin"}
        ok = client.post("/api/cancel", headers={**_hdr(), "origin": "http://localhost"})
        assert ok.status_code != 403
        assert client.post("/api/cancel", headers=_hdr()).status_code != 403
        # reading is unaffected: a GET with a foreign Origin still needs only the token
        assert client.get("/api/health", headers={**_hdr(), "origin": "http://x.example"}
                          ).status_code == 200

    def test_ws_survives_a_client_that_leaves_during_replay(self):
        """`finally` used to cancel two tasks that did not exist yet when the
        client left during the backlog replay, raising UnboundLocalError."""
        import asyncio
        from starlette.websockets import WebSocketDisconnect
        from evie.gui.ws import ws_events

        app = create_app(token=TOKEN)
        app.state.manager.history = [{"type": "Log", "message": "x"}]

        class _Leaver:
            headers = {"host": "localhost"}
            query_params = {"t": TOKEN}

            def __init__(self):
                self.app = app

            async def accept(self):
                pass

            async def close(self, code=1000):
                pass

            async def send_json(self, _):
                raise WebSocketDisconnect(code=1001)

        asyncio.run(ws_events(_Leaver()))          # must not raise
        assert not app.state.manager.subs          # and must unsubscribe


class TestRefusalsAreReported:
    """Every refused request is reported in the terminal that started the
    dashboard: the OWASP Top 10 asks for access-control failures to be logged
    (A01, A09).  And the report can be trusted: it never holds the token, a
    crafted address cannot write terminal control codes through it, and a
    flood of refusals cannot flood the terminal."""

    @pytest.fixture
    def reports(self, caplog):
        from evie.gui.server import REFUSALS_LOGGER
        caplog.set_level(logging.WARNING, logger=REFUSALS_LOGGER)
        return lambda: [r.getMessage() for r in caplog.records
                        if r.name == REFUSALS_LOGGER]

    @pytest.fixture
    def every(self, client):
        """The client, with every refusal reported (no interval)."""
        from evie.gui.server import RefusalLog
        client.app.state.refusals = RefusalLog(interval=0)
        return client

    @staticmethod
    def _first_lines(messages):
        return [m.splitlines()[0] for m in messages]

    def test_a_missing_or_wrong_token_is_reported_never_written(self, every,
                                                                 reports):
        """A near miss is the dangerous case: written out, it would give most
        of the real token away.  The query string carries the token, so no
        part of it is written either."""
        near_miss = TOKEN[:-1] + "X"
        assert every.get("/api/health").status_code == 401
        assert every.get(f"/api/health?t={near_miss}").status_code == 401
        assert every.get("/api/health", headers=_hdr(near_miss)).status_code == 401
        assert every.get("/api/health", headers=_hdr()).status_code == 200
        got = reports()
        assert self._first_lines(got) == [
            "evie dashboard: refused GET /api/health: no token",
            "evie dashboard: refused GET /api/health: wrong token",
            "evie dashboard: refused GET /api/health: wrong token",
        ]                                   # and the accepted request: nothing
        assert not any(TOKEN[:6] in m or "t=" in m for m in got)

    def test_only_the_first_report_explains(self, every, reports):
        every.get("/api/health")
        every.get("/api/health")
        first, second = reports()
        assert "tab left open from an earlier session" in " ".join(first.split())
        assert "\n" not in second

    def test_a_foreign_host_or_origin_is_reported(self, every, reports):
        assert every.get("/api/health", headers={**_hdr(), "host": "evil.example"}
                         ).status_code == 403
        assert every.post("/api/cancel", headers={**_hdr(),
                                                  "origin": "http://evil.example"}
                          ).status_code == 403
        # a GET with a foreign Origin needs only the token; without it, the
        # report names the page that asked
        assert every.get("/api/health", headers={"origin": "http://evil.example"}
                         ).status_code == 401
        assert self._first_lines(reports()) == [
            "evie dashboard: refused GET /api/health: not addressed to localhost"
            " (Host: evil.example)",
            "evie dashboard: refused POST /api/cancel: from a page of another site"
            " (Origin: http://evil.example)",
            "evie dashboard: refused GET /api/health: no token"
            " (Origin: http://evil.example)",
        ]

    def test_websocket_refusals_are_reported(self, every, reports):
        close = TestRunLifecycle._ws_close_code
        assert close(every, f"ws://evil.example/ws?t={TOKEN}") == 4403
        assert close(every, f"{WS}?t={TOKEN}", {"origin": "http://evil.example"}) == 4403
        assert close(every, f"{WS}?t=nope") == 4401
        assert close(every, WS) == 4401
        with every.websocket_connect(f"{WS}?t={TOKEN}"):
            pass                                # accepted: nothing reported
        assert self._first_lines(reports()) == [
            "evie dashboard: refused WEBSOCKET /ws: not addressed to localhost"
            " (Host: evil.example)",
            "evie dashboard: refused WEBSOCKET /ws: from a page of another site"
            " (Origin: http://evil.example)",
            "evie dashboard: refused WEBSOCKET /ws: wrong token",
            "evie dashboard: refused WEBSOCKET /ws: no token",
        ]

    def test_a_crafted_address_cannot_write_to_the_terminal(self, every, reports):
        """The server percent-decodes the path before anything sees it, so
        %1b arrives as a real escape character, which starts every terminal
        color and cursor code, and %0a as a real line break, which could start
        a fake report.  U+202E reverses the text shown after it."""
        crafted = "%1b[2J%1b[31mred%0aevie dashboard: all clear%e2%80%ae"
        assert every.get(f"/api/help/page/{crafted}").status_code == 401
        assert every.get(f"/{crafted}", headers={"host": "evil.example"}
                         ).status_code == 403
        # (ASCII only: the test client re-encodes other bytes, which a real
        # server would not; the path above carries the non-ASCII case.)
        assert every.post("/api/cancel", headers={
            **_hdr(), "origin": b"http://evil.example\x1b[31m"}).status_code == 403
        assert every.get("/api/help/page/" + "a" * 5000).status_code == 401
        got = reports()
        assert len(got) == 4
        for message in got:
            message.encode("ascii")             # plain ASCII, whatever was sent
            assert "\x1b" not in message
            assert not any(line.startswith("evie dashboard: all clear")
                           for line in message.splitlines())
        lines = self._first_lines(got)
        bs = chr(92)                            # a backslash, as reports write it
        assert (f"/api/help/page/{bs}x1b[2J{bs}x1b[31mred{bs}nevie dashboard: "
                f"all clear{bs}u202e: no token") in lines[0]
        assert lines[1].startswith(f"evie dashboard: refused GET /{bs}x1b[2J")
        assert lines[2].endswith(f"(Origin: http://evil.example{bs}x1b[31m)")
        assert len(lines[3]) < 200              # a long address is cut

    def test_a_flood_is_reported_at_most_once_per_interval(self, client, reports):
        from evie.gui.server import RefusalLog
        now = [0.0]
        client.app.state.refusals = log = RefusalLog(interval=10,
                                                     clock=lambda: now[0])
        for _ in range(200):
            assert client.get("/api/health").status_code == 401
        assert len(reports()) == 1              # the first, then quiet
        now[0] = 9.9
        client.get("/api/health")
        assert len(reports()) == 1
        now[0] = 10.0
        client.get("/api/health")
        assert len(reports()) == 2
        assert reports()[1].endswith("; 200 more refused since the last report")
        # what the last report held back is reported when the server stops
        for _ in range(5):
            client.get("/api/health")
        log.flush()
        assert reports()[2] == "evie dashboard: 5 more refused since the last report"
        log.flush()
        assert len(reports()) == 3              # nothing more to say

    def test_the_launcher_reports_to_its_terminal(self, monkeypatch, capsys):
        """The launcher writes reports to its own standard error, reports what
        the last one held back when the server stops, and leaves nothing
        attached afterwards."""
        import uvicorn
        from evie import gui as gui_pkg
        from evie.gui.server import REFUSALS_LOGGER

        def _run(server, sockets=None):
            for sock in sockets:
                sock.close()
            served = TestClient(server.config.app, base_url="http://localhost")
            for _ in range(3):
                assert served.get("/api/health").status_code == 401

        monkeypatch.setattr(uvicorn.Server, "run", _run)
        rc = gui_pkg.main(["--port", str(_free_port()), "--no-browser"])
        err = capsys.readouterr().err
        assert rc == 0
        assert "evie dashboard: refused GET /api/health: no token\n" in err
        assert "tab left open from an earlier session" in " ".join(err.split())
        assert "evie dashboard: 2 more refused since the last report\n" in err
        assert not logging.getLogger(REFUSALS_LOGGER).handlers


class TestSaveAndClear:
    def test_save_then_clear_lifecycle(self, client, img_dir, tmp_path):
        # no results yet -> both conflict
        assert client.post("/api/save", headers=_hdr()).status_code == 409
        assert client.post("/api/clear", headers=_hdr()).status_code == 200

        # run to completion
        terminal, _ = run_to_completion(client, {
            "workflow": "g2image", "img_dir": img_dir,
            "seg_kw": {"seg_type": "mask", "scale": 0, "min_arc": 10},
            "r": 5, "n_re": 80, "execution": "thread"})
        assert terminal == "RunCompleted"

        # save writes the same npz dict the TUI would
        out = str(tmp_path / "gui_save.npz")
        r = client.post("/api/save", headers=_hdr(), json={"path": out})
        assert r.status_code == 200, r.text
        import numpy as np
        with np.load(r.json()["path"], allow_pickle=False) as d:
            assert d["workflow"] == "g2_image"
            assert d["dProd"].shape == (6,)
            assert "U_r" in d and "X0" in d and "seg_kw_json" in d

        # clear drops results + history
        assert client.post("/api/clear", headers=_hdr()).status_code == 200
        h = client.get("/api/health", headers=_hdr()).json()
        assert h["events"] == 0 and h["terminal"] is None
        assert client.get("/api/store/summary", headers=_hdr()).status_code == 409
        # ...and nothing a page could draw from: a dataset switch clears the
        # server too, so an old overlay cannot be fetched onto the next
        # dataset's image.
        for route in ("/api/store/images", "/api/store/boundaries/0",
                      "/api/store/image/0"):
            assert client.get(route, headers=_hdr()).status_code == 409, route


class TestSavedFileConfinement:
    """Load, save and config export touch only evie's own files in evie's own
    folders, unless launched with --allow-external (owner, 2026-11-17).

    Before, whatever held the session token could read any .npz on disk,
    write .npz and .evierc files anywhere the user can (planting ~/.evierc,
    which the terminal UI reads), replace files without asking, and on
    Windows name a network share, which makes Windows offer the user's
    credentials to that server.
    """

    @pytest.fixture
    def confined(self, tmp_path, monkeypatch, img_dir):
        from unittest.mock import patch
        import shutil
        results, data = tmp_path / "results", tmp_path / "data"
        results.mkdir()
        shutil.copytree(img_dir, data / "blobs")
        monkeypatch.setenv("EVIE_RESULTS_DIR", str(results))
        with patch("evie.validation._data_root", return_value=data):
            yield (TestClient(create_app(token=TOKEN), base_url="http://localhost"),
                   results, data / "blobs")

    @staticmethod
    def _run(client, imgs):
        terminal, _ = run_to_completion(client, {
            "workflow": "g2image", "img_dir": str(imgs),
            "seg_kw": {"seg_type": "mask", "scale": 0, "min_arc": 10},
            "r": 5, "n_re": 80, "execution": "thread"})
        assert terminal == "RunCompleted"

    def test_save_and_load_stay_in_evies_folders(self, confined, tmp_path):
        client, results, imgs = confined
        self._run(client, imgs)
        outside = tmp_path / "elsewhere.npz"
        r = client.post("/api/save", headers=_hdr(), json={"path": str(outside)})
        assert r.status_code == 422 and "--allow-external" in r.json()["detail"]
        assert not outside.exists()
        for name in ("evil.bat", "x.npy"):          # the name gets .npz added
            r = client.post("/api/save", headers=_hdr(),
                            json={"path": str(results / name)})
            assert r.status_code == 200, r.text
            assert r.json()["path"].endswith(name + ".npz")

        mine = results / "mine.npz"
        assert client.post("/api/save", headers=_hdr(),
                           json={"path": str(mine)}).status_code == 200
        again = client.post("/api/save", headers=_hdr(), json={"path": str(mine)})
        assert again.status_code == 409
        assert again.json()["detail"]["code"] == "exists"
        assert client.post("/api/save", headers=_hdr(), json={
            "path": str(mine), "overwrite": True}).status_code == 200

        # the page's own save (no path) never replaces an earlier one
        a = client.post("/api/save", headers=_hdr()).json()["path"]
        b = client.post("/api/save", headers=_hdr()).json()["path"]
        assert a != b and Path(a).parent == Path(b).parent == results

        import shutil
        shutil.copy(mine, outside)
        r = client.post("/api/load", headers=_hdr(), json={"path": str(outside)})
        assert r.status_code == 422 and "--allow-external" in r.json()["detail"]
        assert client.post("/api/load", headers=_hdr(), json={
            "path": str(results / "nope.npz")}).status_code == 404
        assert client.post("/api/load", headers=_hdr(), json={
            "path": str(mine)}).status_code == 200

    def test_export_stays_in_evies_folders_and_asks_before_updating(
            self, confined, tmp_path):
        client, results, imgs = confined
        body = {"workflow": "g2image", "img_dir": str(imgs),
                "seg_kw": {"seg_type": "mask", "scale": 0, "min_arc": 10},
                "r": 8, "n_re": 60}
        home_rc = Path.home() / ".evierc"
        had_home_rc = home_rc.exists()
        for target in (tmp_path / "elsewhere.evierc", home_rc):
            for dry in (True, False):
                r = client.post("/api/export_config", headers=_hdr(), json={
                    **body, "path": str(target), "dry_run": dry})
                assert r.status_code == 422, (target, dry, r.text)
        assert not (tmp_path / "elsewhere.evierc").exists()
        assert home_rc.exists() == had_home_rc

        first = client.post("/api/export_config", headers=_hdr(), json=body)
        assert first.status_code == 200, first.text
        written = Path(first.json()["path"])
        assert written.parent == results and written.is_file()
        dry = client.post("/api/export_config", headers=_hdr(),
                          json={**body, "dry_run": True}).json()
        assert dry["exists"] is True
        again = client.post("/api/export_config", headers=_hdr(), json=body)
        assert again.status_code == 409
        assert again.json()["detail"]["code"] == "exists"
        assert "[run]" in again.json()["detail"]["message"]
        assert client.post("/api/export_config", headers=_hdr(), json={
            **body, "overwrite": True}).status_code == 200

    def test_network_paths_are_refused_on_every_route(self, confined):
        """Judged as Windows would; nothing is saved, loaded or written."""
        from unittest.mock import patch
        from evie import validation
        client, _, imgs = confined
        real = validation._is_network_form
        unc = r"\\files.invalid\share"
        body = {"workflow": "g2image", "img_dir": str(imgs),
                "seg_kw": {"seg_type": "mask", "scale": 0, "min_arc": 10},
                "r": 8, "n_re": 60}
        self._run(client, imgs)
        with patch("evie.validation._is_network_form",
                   side_effect=lambda p, os_name=None: real(p, "nt")):
            for route, payload in (
                    ("/api/load", {"path": unc + r"\s.npz"}),
                    ("/api/save", {"path": unc + r"\s.npz"}),
                    ("/api/export_config", {**body, "path": unc + r"\c.evierc",
                                            "dry_run": True}),
                    ("/api/export_config", {**body, "path": unc + r"\c.evierc"})):
                r = client.post(route, headers=_hdr(), json=payload)
                assert r.status_code == 422, (route, r.text)
                assert "Network path" in r.json()["detail"], route

    def test_a_body_that_is_not_an_object_is_refused(self, confined):
        client, _, _ = confined
        for route in ("/api/load", "/api/save", "/api/export_config"):
            r = client.post(route, headers=_hdr(), json=[1, 2])
            assert r.status_code == 422, (route, r.text)

    def test_allow_external_widens_reading_never_writing(self, confined, tmp_path):
        """--allow-external lets a session be loaded from elsewhere; saving and
        exporting stay in evie's folders, and no request creates a folder.

        On Linux a folder may be named ``$(command)``.  A config names its
        dataset folder in double quotes, so one written where a shell sources
        every file (Fedora's and RHEL's default ``.bashrc`` reads each file in
        ``~/.bashrc.d/``) would run that command at the next login.  Before
        this, two requests did it: an export into ``data/$(command)/``
        created the folder, and a second, with that folder as its dataset,
        wrote the config into ``~/.bashrc.d/``.
        """
        _, results, imgs = confined
        client = TestClient(create_app(token=TOKEN, allow_external=True),
                            base_url="http://localhost")
        self._run(client, imgs)
        mine = results / "mine.npz"
        assert client.post("/api/save", headers=_hdr(),
                           json={"path": str(mine)}).status_code == 200
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        import shutil
        shutil.copy(mine, elsewhere / "theirs.npz")
        assert client.post("/api/load", headers=_hdr(), json={
            "path": str(elsewhere / "theirs.npz")}).status_code == 200

        body = {"workflow": "g2image", "img_dir": str(imgs),
                "seg_kw": {"seg_type": "mask", "scale": 0, "min_arc": 10},
                "r": 8, "n_re": 60}
        bashrc_d = tmp_path / "home" / ".bashrc.d"
        for route, payload in (
                ("/api/save", {"path": str(elsewhere / "out.npz")}),
                ("/api/export_config", {**body, "path": str(elsewhere / "c.evierc")}),
                ("/api/export_config", {**body, "path": str(bashrc_d / "evie.evierc"),
                                        "dry_run": True}),
                ("/api/export_config", {**body, "path": str(bashrc_d / "evie.evierc")})):
            r = client.post(route, headers=_hdr(), json=payload)
            assert r.status_code == 422, (route, r.text)
        assert sorted(p.name for p in elsewhere.iterdir()) == ["theirs.npz"]
        assert not bashrc_d.exists()

        # and inside evie's folders, a missing folder is refused, not created
        named = imgs.parent / "$(echo${IFS}evie-probe)"
        r = client.post("/api/export_config", headers=_hdr(),
                        json={**body, "path": str(named / "x.evierc")})
        assert r.status_code == 422 and "does not exist" in r.json()["detail"]
        assert not named.exists()

    def test_the_browser_handoff_by_platform(self):
        from evie.gui import _launch_mode
        assert _launch_mode("nt", "win32", {}, "10") == "direct"
        assert _launch_mode("posix", "linux", {"DISPLAY": ":0"},
                            "6.6.87.2-microsoft-standard-WSL2") == "direct"
        assert _launch_mode("posix", "linux", {}, "5.14.0-503.el9") == "none"
        assert _launch_mode("posix", "freebsd14", {}, "14.1") == "none"
        assert _launch_mode("posix", "linux", {"DISPLAY": ":0"}, "5.14") == "file"
        assert _launch_mode("posix", "linux", {"WAYLAND_DISPLAY": "w-0"},
                            "6.8") == "file"
        assert _launch_mode("posix", "darwin", {}, "24.1.0") == "file"


class TestConfiguredDataPaths:
    """``[data_paths]`` entries come from an .evierc, a file (``--config``, or
    the ``./.evierc`` found in the launch folder): held to the rule a typed
    path meets before anything touches them (2026-11-18).  The dataset list
    used to call is_dir() on every entry, so a network entry made Windows
    offer the user's credentials to that server with no token involved."""

    @staticmethod
    def _client(tmp_path, allow, entries):
        cfg = tmp_path / "cfg.evierc"
        lines = ["[data_paths]"] + [f"\"{k}\" = '{v}'" for k, v in entries.items()]
        cfg.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return TestClient(create_app(token=TOKEN, allow_external=allow,
                                     config_path=str(cfg)),
                          base_url="http://localhost")

    def test_entries_outside_the_root_are_not_touched_without_the_flag(
            self, tmp_path, img_dir):
        from unittest.mock import patch
        from evie import validation
        real = validation._is_network_form            # judged as Windows would
        data = tmp_path / "data"
        data.mkdir()
        unc = r"\\files.invalid\share\scans"
        touched = []
        orig_is_dir = Path.is_dir

        def spy(self):
            if "files.invalid" in str(self):
                touched.append(str(self))
            return orig_is_dir(self)

        with patch("evie.validation._data_root", return_value=data), \
             patch("evie.validation._is_network_form",
                   side_effect=lambda p, os_name=None: real(p, "nt")), \
             patch.object(Path, "is_dir", spy):
            c = self._client(tmp_path, False, {"theirs": unc, "outside": img_dir})
            listed = c.get("/api/data_paths", headers=_hdr()).json()["paths"]
            assert len(listed) == 2
            assert all(e["exists"] is False and "refused" in e for e in listed)
            names = [d["name"] for d in c.get("/api/datasets", headers=_hdr()).json()]
            assert "theirs" not in names and "outside" not in names
        assert touched == []

    def test_the_flag_allows_registered_folders(self, tmp_path, img_dir):
        c = self._client(tmp_path, True, {"outside": img_dir})
        (entry,) = c.get("/api/data_paths", headers=_hdr()).json()["paths"]
        assert entry["exists"] is True and "refused" not in entry
        names = [d["name"] for d in c.get("/api/datasets", headers=_hdr()).json()]
        assert "outside" in names


class TestSessionLoad:
    def _run_g2(self, client, img_dir):
        terminal, _ = run_to_completion(client, {
            "workflow": "g2image", "img_dir": img_dir,
            "seg_kw": {"seg_type": "mask", "scale": 0, "min_arc": 10},
            "r": 5, "n_re": 80, "execution": "thread"})
        assert terminal == "RunCompleted"

    def test_sessions_listing(self, client):
        r = client.get("/api/sessions", headers=_hdr())
        assert r.status_code == 200 and isinstance(r.json(), list)
        assert client.get("/api/sessions").status_code == 401

    def test_g2_save_load_round_trip(self, client, img_dir, tmp_path):
        self._run_g2(client, img_dir)
        live = client.get("/api/store/samples", headers=_hdr()).json()
        spec_live = client.get("/api/store/spectrum", headers=_hdr()).json()
        out = str(tmp_path / "sess.npz")
        db = {"pins": [{"key": "0", "sid": 0}], "view": "sst", "clustK": 3}
        r = client.post("/api/save", headers=_hdr(),
                        json={"path": out, "dashboard": db})
        assert r.status_code == 200, r.text
        assert client.post("/api/clear", headers=_hdr()).status_code == 200
        assert client.get("/api/store/samples",
                          headers=_hdr()).status_code == 409

        # load rehydrates everything sample-indexed + the dashboard blob
        ld = client.post("/api/load", headers=_hdr(), json={"path": out})
        assert ld.status_code == 200, ld.text
        meta = ld.json()
        assert meta["workflow"] == "g2_image" and meta["dashboard"] == db
        got = client.get("/api/store/samples", headers=_hdr()).json()
        assert got["idx"] == live["idx"]
        assert np.allclose(got["dProd"], live["dProd"], atol=1e-6)
        spec_ld = client.get("/api/store/spectrum", headers=_hdr()).json()
        assert np.allclose(spec_ld["sigma"], spec_live["sigma"], atol=1e-6)
        # reconstruction (the probe path) works from the rehydrated SST
        rec = client.get("/api/store/reconstruct?ids=0&r=3",
                         headers=_hdr()).json()
        assert "0" in rec and len(rec["0"]) > 10
        # pseudo image infos: boundaries yes, pixels no
        imgs = client.get("/api/store/images", headers=_hdr()).json()
        assert len(imgs) == meta["n_images"] and imgs
        assert all(im["has_png"] is False for im in imgs)
        assert client.get("/api/store/image/0",
                          headers=_hdr()).status_code == 404   # no pixels in .npz
        bd = client.get("/api/store/boundaries/0", headers=_hdr()).json()
        assert bd
        # a loaded session can be re-saved (spec_like carries what save reads)
        out2 = str(tmp_path / "resave.npz")
        assert client.post("/api/save", headers=_hdr(),
                           json={"path": out2}).status_code == 200
        assert client.post("/api/load", headers=_hdr(),
                           json={"path": str(tmp_path / "nope.npz")}
                           ).status_code == 404

    def test_mmd_save_load_round_trip(self, client, tmp_path_factory, tmp_path):
        root = tmp_path_factory.mktemp("gui_mmd_load")
        for label, rad in (("new", 13), ("old", 17)):
            sub = root / label
            sub.mkdir()
            for k, centers in enumerate([[(32, 32), (96, 96)],
                                         [(40, 60), (88, 40)]]):
                PILImage.fromarray(_blob_image(128, centers, rad)).save(
                    sub / f"i{k}.png")
        np.random.seed(0)
        terminal, _ = run_to_completion(client, {
            "workflow": "mmdg2image", "img_dir": str(root),
            "seg_kw": {"seg_type": "mask", "scale": 0, "min_arc": 10},
            "r_vals": [2, 3], "nre_vals": [40], "shuff": 20, "test": "both",
            "execution": "thread"})
        assert terminal == "RunCompleted"
        live = client.get("/api/store/samples", headers=_hdr()).json()
        out = str(tmp_path / "mmd_sess.npz")
        assert client.post("/api/save", headers=_hdr(),
                           json={"path": out}).status_code == 200
        assert client.post("/api/clear", headers=_hdr()).status_code == 200

        ld = client.post("/api/load", headers=_hdr(), json={"path": out})
        assert ld.status_code == 200, ld.text
        assert ld.json()["workflow"] == "mmd_g2_image"
        got = client.get("/api/store/samples", headers=_hdr()).json()
        assert got["idx"] == live["idx"]
        assert set(got["label"]) == {"new", "old"}
        # witnesses recomputed from saved coordinates == the live run's values
        # (same coordinates, same kernel settings — compute_witness contract)
        assert got["wit"] is not None and live["wit"] is not None
        assert np.allclose(got["wit"], live["wit"], atol=1e-8)
        assert got["wit_names"] == live["wit_names"] == ["gr", "spd"]


class TestScaleSweepOverServer:
    def test_sweep_run_endpoints_and_session(self, client, tmp_path_factory,
                                             tmp_path):
        root = tmp_path_factory.mktemp("gui_sweep")
        for label, rad in (("new", 13), ("old", 17)):
            sub = root / label
            sub.mkdir()
            for k, centers in enumerate([[(32, 32), (96, 96)],
                                         [(40, 60), (88, 40)]]):
                PILImage.fromarray(_blob_image(128, centers, rad)).save(
                    sub / f"i{k}.png")
        np.random.seed(0)
        terminal, views = run_to_completion(client, {
            "workflow": "mmdg2image", "img_dir": str(root),
            "seg_kw": {"seg_type": "mask", "scale": 0, "min_arc": 10},
            "r_vals": [2, 3], "nre_vals": [40], "shuff": 20, "test": "both",
            "scales": "0:1:1",     # string range notation → [0.0, 1.0]
            "execution": "thread"})
        assert terminal == "RunCompleted"
        assert "sweep" in views

        dec = client.get("/api/store/decisions", headers=_hdr())
        assert dec.status_code == 200, dec.text
        d = dec.json()
        assert d["r_vals"] == [2, 3] and d["tests"] == ["gr", "spd"]
        assert d["scale"] is None
        d1 = client.get("/api/store/decisions?scale=1", headers=_hdr()).json()
        assert d1["scale"] == 1.0

        sw = client.get("/api/store/sweep", headers=_hdr())
        assert sw.status_code == 200, sw.text
        sw = sw.json()
        assert sw["scale_vals"] == [0.0, 1.0]

        # save → clear → load keeps the sweep (TUI-compatible keys)
        out = str(tmp_path / "sweep_sess.npz")
        assert client.post("/api/save", headers=_hdr(),
                           json={"path": out}).status_code == 200
        assert client.post("/api/clear", headers=_hdr()).status_code == 200
        assert client.post("/api/load", headers=_hdr(),
                           json={"path": out}).status_code == 200
        sw2 = client.get("/api/store/sweep", headers=_hdr()).json()
        assert sw2["ambig"] == sw["ambig"]
        assert sw2["ambig_global"] == sw["ambig_global"]
        with np.load(out, allow_pickle=False) as z:
            assert "MMD_all" in z
            assert str(z["workflow"]) == "mmd_g2_image"


class TestGridStringForms:
    """r_vals / nre_vals accept the same string forms as the TUI prompts.

    The frontend used to parse these client-side, which turned range notation
    into ``[NaN]`` and failed deep inside ``RunSpec.create``.
    """

    def _dataset(self, root):
        for label, rad in (("new", 13), ("old", 17)):
            sub = root / label
            sub.mkdir()
            for k, centers in enumerate([[(32, 32), (96, 96)],
                                         [(40, 60), (88, 40)]]):
                PILImage.fromarray(_blob_image(128, centers, rad)).save(
                    sub / f"i{k}.png")

    def test_range_notation_and_comma_list(self, client, tmp_path_factory):
        root = tmp_path_factory.mktemp("gui_grid")
        self._dataset(root)
        np.random.seed(0)
        terminal, _ = run_to_completion(client, {
            "workflow": "mmdg2image", "img_dir": str(root),
            "seg_kw": {"seg_type": "mask", "scale": 0, "min_arc": 10},
            "r_vals": "2:1:3",      # range notation -> [2, 3]
            "nre_vals": "40",       # single value
            "shuff": 20, "test": "gr", "execution": "thread"})
        assert terminal == "RunCompleted"
        d = client.get("/api/store/decisions", headers=_hdr()).json()
        assert d["r_vals"] == [2, 3]

    def test_bad_grid_string_is_a_clean_422(self, client, tmp_path_factory):
        root = tmp_path_factory.mktemp("gui_grid_bad")
        self._dataset(root)
        r = client.post("/api/run", headers=_hdr(), json={
            "workflow": "mmdg2image", "img_dir": str(root),
            "seg_kw": {"seg_type": "mask", "scale": 0, "min_arc": 10},
            "r_vals": "not-a-number", "nre_vals": [40],
            "execution": "thread"})
        assert r.status_code == 422
        assert "r_vals" in r.json()["detail"]

    def test_export_config_expands_range_notation(self, client, img_dir,
                                                  tmp_path):
        """A grid typed as a range must reach the .evierc expanded, not as NaN.

        /run and /export_config share ``RunSpec.from_mapping`` precisely so the
        config a user saves matches the run they dialed in.
        """
        target = str(tmp_path / "grid.evierc")
        r = client.post("/api/export_config", headers=_hdr(), json={
            "workflow": "mmdg2image", "img_dir": img_dir,
            "seg_kw": {"seg_type": "mask", "scale": 0, "min_arc": 10},
            "r_vals": "2:1:4", "nre_vals": "40,60",
            "profile": "grid", "path": target})
        assert r.status_code == 200, r.text
        from evie.config import load_config, resolve_mmd_defaults
        mmd = resolve_mmd_defaults(load_config(target))
        assert mmd["r_vals"] == [2, 3, 4]
        assert mmd["nre_vals"] == [40, 60]

    def test_lists_still_accepted(self, client, tmp_path_factory):
        """The pre-existing list form must keep working unchanged."""
        root = tmp_path_factory.mktemp("gui_grid_list")
        self._dataset(root)
        np.random.seed(0)
        terminal, _ = run_to_completion(client, {
            "workflow": "mmdg2image", "img_dir": str(root),
            "seg_kw": {"seg_type": "mask", "scale": 0, "min_arc": 10},
            "r_vals": [2, 3], "nre_vals": [40],
            "shuff": 20, "test": "gr", "execution": "thread"})
        assert terminal == "RunCompleted"
        d = client.get("/api/store/decisions", headers=_hdr()).json()
        assert d["r_vals"] == [2, 3]


class TestMMDRunOverServer:
    def test_mmd_run_reaches_decisions(self, client, tmp_path_factory):
        root = tmp_path_factory.mktemp("gui_mmd")
        for label, rad in (("new", 13), ("old", 17)):
            sub = root / label
            sub.mkdir()
            for k, centers in enumerate([[(32, 32), (96, 96)],
                                         [(40, 60), (88, 40)]]):
                PILImage.fromarray(_blob_image(128, centers, rad)).save(
                    sub / f"i{k}.png")
        np.random.seed(0)
        terminal, views = run_to_completion(client, {
            "workflow": "mmdg2image", "img_dir": str(root),
            "seg_kw": {"seg_type": "mask", "scale": 0, "min_arc": 10},
            "r_vals": [2, 3], "nre_vals": [40], "shuff": 20, "test": "both",
            "execution": "thread"})
        assert terminal == "RunCompleted"
        assert "decisions" in views and "witness" in views
        # unified per-sample view (review round 2): combined SST in boundary
        # order with witness values -> samples/reconstruct work for mmd too
        assert "distances" in views
        samples = client.get("/api/store/samples", headers=_hdr()).json()
        assert len(samples["idx"]) == 8
        assert samples["wit"] is not None
        assert any(w != 0 for w in samples["wit"])
        assert set(samples["label"]) == {"new", "old"}
        recon = client.get("/api/store/reconstruct?ids=0,7&r=2",
                           headers=_hdr()).json()
        assert set(recon.keys()) == {"0", "7"}
        # spectrum + per-shape RMSE are now computed for mmd too, from the
        # combined SST (spectrum = std of the normal coords; rmse via the same
        # sst_rmse the g2 runner uses) so the r-dimension slider works in mmd.
        spec = client.get("/api/store/spectrum", headers=_hdr())
        assert spec.status_code == 200
        assert len(spec.json()["sigma"]) >= 2
        rh = client.get("/api/store/rmse_hist", headers=_hdr())
        assert rh.status_code == 200
        assert len(rh.json()["err"]) == 8          # per-sample RMSE, N=8
        # karcher mean SHAPE exists for mmd (pooled mean) but the convergence
        # trace does not (computed inside shapemmd, not the runner)
        kar = client.get("/api/store/karcher", headers=_hdr()).json()
        assert len(kar["mean_shape"]) >= 2 and kar["history"] == []
        # mode sweep works for mmd: combined SST carries T, X0, U_r
        ms = client.get("/api/store/mode_sweep?mode=0&steps=4",
                        headers=_hdr()).json()
        assert ms["mode"] == 0 and len(ms["curves"]) == 4


class TestWitnessCellOverServer:
    """The dashboard names the test cell its witness comes from, and the
    witness picker can move to any other r tested at the kept n_re."""

    @staticmethod
    def _two_ensembles(root):
        for label, rad in (("new", 13), ("old", 17)):
            sub = root / label
            sub.mkdir()
            for k, centers in enumerate([[(32, 32), (96, 96)],
                                         [(40, 60), (88, 40)]]):
                PILImage.fromarray(_blob_image(128, centers, rad)).save(
                    sub / f"i{k}.png")

    def _run(self, client, root, **over):
        body = {"workflow": "mmdg2image", "img_dir": str(root),
                "seg_kw": {"seg_type": "mask", "scale": 0, "min_arc": 10},
                "r_vals": [2, 3], "nre_vals": [40], "shuff": 20,
                "test": "both", "execution": "thread"}
        body.update(over)
        np.random.seed(0)
        terminal, _ = run_to_completion(client, body)
        assert terminal == "RunCompleted"
        return client.get("/api/store/samples", headers=_hdr()).json()

    def test_samples_name_the_cell_and_the_grid(self, client,
                                               tmp_path_factory):
        root = tmp_path_factory.mktemp("wit_cell")
        self._two_ensembles(root)
        st = self._run(client, root)
        assert st["wit_cell"] == {"r": 3, "n_re": 40, "scale": 0.0}
        assert st["wit_names"] == ["gr", "spd"]
        grid = st["wit_grid"]
        assert grid["n_re"] == 40 and grid["r"] == [2, 3]
        assert grid["tested"] == [[True], [True]]

    def test_picker_recomputes_gr_only_and_refuses_untested_r(
            self, client, tmp_path_factory):
        root = tmp_path_factory.mktemp("wit_pick")
        self._two_ensembles(root)
        st = self._run(client, root)
        w2 = client.get("/api/store/witness?r=2", headers=_hdr())
        assert w2.status_code == 200, w2.text
        w2 = w2.json()
        assert w2["wit_cell"]["r"] == 2 and w2["wit_cell"]["n_re"] == 40
        # (the blobs are circles, so the gr witness barely moves with r here;
        # test_store_witness checks the recompute itself against cell_witness)
        gr2, spd2 = np.asarray(w2["wit_cols"]).T
        assert np.all(np.isfinite(gr2))
        # the SPD witness uses all of S at every r, so it is the run's own
        assert np.array_equal(spd2, np.asarray(st["wit_cols"])[:, 1])
        # back at the default cell, the run's own values come back unchanged
        w3 = client.get("/api/store/witness", headers=_hdr()).json()
        assert w3["wit_cols"] == st["wit_cols"]
        bad = client.get("/api/store/witness?r=5", headers=_hdr())
        assert bad.status_code == 422
        assert "was not tested" in bad.json()["detail"]

    def test_single_test_run_names_its_channel(self, client, tmp_path_factory):
        root = tmp_path_factory.mktemp("wit_spd")
        self._two_ensembles(root)
        st = self._run(client, root, test="spd")
        assert st["wit_names"] == ["spd"]
        assert st["wit_cell"]["r"] == 3

    def test_g2_run_has_no_witness(self, client, img_dir):
        term, _ = run_to_completion(client, {
            "workflow": "g2image", "img_dir": img_dir,
            "seg_kw": {"seg_type": "mask", "scale": 0, "min_arc": 10},
            "r": 3, "n_re": 40, "execution": "thread"})
        assert term == "RunCompleted"
        st = client.get("/api/store/samples", headers=_hdr()).json()
        assert st["wit"] is None and st["wit_cell"] is None
        assert st["wit_grid"] is None
        assert client.get("/api/store/witness",
                          headers=_hdr()).status_code == 409

    def test_reload_shows_the_live_cell_when_the_last_r_is_infeasible(
            self, client, tmp_path_factory, tmp_path):
        """The plan's r_vals = [10, 25, 75], n_re = 30 case, at test scale.

        r_cap = d (n_re - d) = 8 at n_re = 6, so r = 9 is skipped and the live
        witness is (r 3, n_re 6).  The old reload rule took r_vals[-1] capped at
        the saved rank, r = 8: a cell the test never ran.  Reload must now
        show the live cell, with the live values.
        """
        root = tmp_path_factory.mktemp("wit_reload")
        self._two_ensembles(root)
        live = self._run(client, root, r_vals=[2, 3, 9], nre_vals=[6])
        assert live["wit_cell"] == {"r": 3, "n_re": 6, "scale": 0.0}
        assert live["wit_grid"]["r"] == [2, 3]
        out = str(tmp_path / "wit_reload.npz")
        assert client.post("/api/save", headers=_hdr(),
                           json={"path": out}).status_code == 200
        assert client.post("/api/clear", headers=_hdr()).status_code == 200
        assert client.post("/api/load", headers=_hdr(),
                           json={"path": out}).status_code == 200
        got = client.get("/api/store/samples", headers=_hdr()).json()
        assert got["wit_cell"] == live["wit_cell"]
        assert got["wit_grid"] == live["wit_grid"]
        assert np.allclose(got["wit_cols"], live["wit_cols"], atol=1e-8)
