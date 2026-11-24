"""Run lifecycle routes: datasets, health, run, respond, cancel, shutdown."""

import numpy as np
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response

from .api_common import (_auth, _manager, _count_images, _dataset_modality,
                         spec_from_body)

router = APIRouter()

def _sources_scope(request: Request):
    """The scope in which this server's routes open a saved set's sources:
    allowed only when the server was started with --allow-external."""
    from evie.validation import allowing_external_sources
    return allowing_external_sources(bool(request.app.state.allow_external))


def _describe_dataset(d: Path, source: str,
                      allow_external: bool = False) -> Optional[Dict[str, Any]]:
    """One dataset entry, or None when the directory holds no images."""
    from evie.validation import allowing_external_sources
    with allowing_external_sources(allow_external):
        return _describe(d, source, allow_external)


def _describe(d: Path, source: str,
              allow_external: bool) -> Optional[Dict[str, Any]]:
    from evie.ensembles import is_ensemble_dir, ENSEMBLE_SUFFIX
    saved_set = is_ensemble_dir(d)
    if saved_set:
        # A saved ensemble set holds a manifest, not images, so the usual
        # "skip directories with no images" rule would hide it entirely.
        display = d.name[:-len(ENSEMBLE_SUFFIX)] if d.name.endswith(
            ENSEMBLE_SUFFIX) else d.name
        from evie.ensembles import resolve
        from evie.validation import validate_ensemble_sources
        try:
            # Before anything opens a source: the manifest may be someone
            # else's, and listing datasets must not follow it off the data
            # root (or onto a network share) just because it is there.
            validate_ensemble_sources(str(d), allow_external=allow_external)
            n = len(resolve(d))
        except (OSError, ValueError):
            # A set that cannot resolve (a source moved, changed, or is not
            # allowed) is shown as broken, not dropped: the user can reopen it
            # and fix it, or delete it.  EnsembleManifestError is a ValueError.
            return {"name": display, "path": str(d), "n_images": 0,
                    "groups": [], "source": source, "saved_set": True,
                    "broken": True}
    else:
        n = _count_images(d)
        display = d.name
    if n == 0:
        return None
    from evie.img_seg import discover_groups
    try:
        groups = discover_groups(d)
    except (OSError, FileNotFoundError, ValueError):
        return {"name": display, "path": str(d), "n_images": 0, "groups": [],
                "source": source, "saved_set": True, "broken": True}
    # Modality drives which parameter block the run form shows.  Reported per
    # dataset rather than inferred client-side from filenames, so the UI and the
    # engine cannot disagree about what a directory is.
    return {"name": display, "path": str(d), "n_images": n,
            "groups": groups, "source": source, "saved_set": saved_set,
            "modality": _dataset_modality(d)}


def _registered_path(request: Request, raw: str) -> Optional[Path]:
    """A ``[data_paths]`` entry, if this launch may touch it; else None.

    The entries come from an .evierc, which is a file: the user's own, one
    passed with ``--config``, or the ``./.evierc`` the search finds in
    whatever folder the dashboard was started from (a cloned repository, say).
    A file that names a path gets no more trust than the path, so an entry is
    looked at only inside the data root, or anywhere with --allow-external.
    Without the flag, a network location is refused from its text, before
    anything asks whether it exists: asking makes Windows offer that server
    the user's credentials (found 2026-11-18: the dataset list called
    is_dir() on every entry, unchecked).
    """
    from evie.validation import inside_data_root
    if request.app.state.allow_external or inside_data_root(str(raw)):
        return Path(raw)
    return None


@router.get("/data_paths")
def list_data_paths(request: Request) -> Dict[str, Any]:
    """User-registered image directories."""
    _auth(request)
    from evie.config import load_config
    cfg = load_config(request.app.state.config_path)
    out = []
    for name, path in cfg.data_paths.items():
        p = _registered_path(request, path)
        if p is None:
            out.append({"name": name, "path": str(path), "exists": False,
                        "refused": "outside the data root; this launch does not "
                                   "allow that (--allow-external)"})
            continue
        # a remembered path can vanish (unplugged drive, renamed dir) — report
        # it as missing rather than dropping it silently or raising
        out.append({"name": name, "path": str(p), "exists": p.is_dir()})
    return {"paths": out, "config": cfg.source_path}


@router.post("/data_paths")
async def add_data_path(request: Request) -> Dict[str, Any]:
    """Register (or forget) an image directory outside the data root."""
    _auth(request)
    body = await request.json()
    path = str(body.get("path", "")).strip()
    if not path:
        raise HTTPException(status_code=422, detail="path is required")
    from evie.config import save_data_path
    if body.get("remove"):
        cfg_file = save_data_path(str(body.get("name") or Path(path).name),
                                  path, request.app.state.config_path,
                                  remove=True)
        return {"ok": True, "config": cfg_file, "removed": True}
    # same gate a run uses: an external path is only allowed when the server
    # was started with --allow-external
    root = _validated_dir(request, path)
    if _count_images(root) == 0:
        raise HTTPException(
            status_code=422,
            detail=f"no images found under {root.name} "
                   "(looked for .tif/.tiff/.png/.jpg/.jpeg/.bmp)")
    name = str(body.get("name") or root.name).strip() or root.name
    cfg_file = save_data_path(name, str(root), request.app.state.config_path)
    return {"ok": True, "name": name, "path": str(root), "config": cfg_file}


@router.post("/ensembles")
async def create_ensemble_set(request: Request) -> Dict[str, Any]:
    """Save a hand-built ensemble set as a new dataset.

    Writes ``<data root>/<name>.ensemble/manifest.json``.  From then on the set
    is an ordinary dataset: it appears in the picker, its ensembles are its
    groups, and per-ensemble segmentation runs through the existing
    per-subdirectory UI.  That is the point of persisting it rather than
    passing membership as a one-shot run parameter.
    """
    _auth(request)
    body = await request.json()
    name = str(body.get("name") or "").strip()
    if not name:
        raise HTTPException(status_code=422, detail="a set name is required")
    # the name becomes a directory: keep it to characters that cannot escape
    # the data root or confuse the picker
    import re
    if not re.fullmatch(r"[A-Za-z0-9 _.-]{1,64}", name):
        raise HTTPException(
            status_code=422,
            detail="name may use letters, digits, space, dot, dash, "
                   "underscore (max 64)")

    entries = body.get("ensembles") or []
    if len(entries) < 2:
        raise HTTPException(status_code=422,
                            detail="a saved set needs at least 2 ensembles")

    from evie.workflows import setup_data_path
    from evie.img_seg import _discover_file_label_pairs
    from evie.ensembles import ENSEMBLE_SUFFIX, write_manifest

    clean: List[Dict[str, Any]] = []
    seen_labels = set()
    for ent in entries:
        label = str(ent.get("label") or "").strip()
        if not label:
            raise HTTPException(status_code=422,
                                detail="each ensemble needs a label")
        if label in seen_labels:
            raise HTTPException(status_code=422,
                                detail=f"duplicate ensemble label {label!r}")
        seen_labels.add(label)

        sources = []
        n_sel = 0
        for src in (ent.get("sources") or []):
            # same gate a run uses; --allow-external still governs.  A source
            # may itself be a saved set, whose own sources are then held to it.
            src_dir = _validated_input(request, str(src.get("dir", "")))
            try:
                with _sources_scope(request):
                    available = _discover_file_label_pairs(src_dir)
            except (OSError, ValueError) as exc:
                raise HTTPException(status_code=422,
                                    detail=f"{label}: {exc}")
            idxs = sorted({int(i) for i in (src.get("indices") or [])})
            bad = [i for i in idxs if not (0 <= i < len(available))]
            if bad:
                raise HTTPException(
                    status_code=422,
                    detail=f"{label}: image index/indices {bad} out of range "
                           f"for {src_dir.name} (has {len(available)})")
            if not idxs:
                continue
            sources.append({
                "dir": str(src_dir),
                "indices": idxs,
                # names recorded so a later change to this directory is
                # detected instead of silently redefining the comparison
                "files": [available[i][0].name for i in idxs],
            })
            n_sel += len(idxs)
        if n_sel == 0:
            raise HTTPException(status_code=422,
                                detail=f"ensemble {label!r} selects no images")
        clean.append({"label": label, "sources": sources,
                      "seg": ent.get("seg") or None})

    dest = Path(setup_data_path()) / f"{name}{ENSEMBLE_SUFFIX}"
    existed = dest.is_dir()
    try:
        write_manifest(dest, clean, name=name)
    except OSError as exc:
        raise HTTPException(status_code=422, detail=f"cannot write set: {exc}")
    return {"ok": True, "name": name, "path": str(dest),
            "replaced": existed,
            "n_images": sum(len(s["indices"]) for e in clean
                            for s in e["sources"])}


@router.get("/ensembles")
def read_ensemble_set(request: Request, img_dir: str) -> Dict[str, Any]:
    """Manifest contents, so the builder can reopen a saved set for editing."""
    _auth(request)
    root = _validated_dir(request, img_dir)
    from evie.ensembles import read_manifest, EnsembleManifestError
    try:
        return read_manifest(root)
    except EnsembleManifestError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/ensembles/seg")
async def update_ensemble_seg(request: Request) -> Dict[str, Any]:
    """Store the segmentation each ensemble was analyzed with.

    Membership is not touched.  Called when a saved set is run, so reopening
    it later restores the settings it was last analyzed with rather than
    silently reverting to defaults.
    """
    _auth(request)
    body = await request.json()
    root = _validated_dir(request, str(body.get("img_dir", "")))
    seg = body.get("seg") or {}
    if not isinstance(seg, dict):
        raise HTTPException(status_code=422, detail="seg must be an object")
    from evie.ensembles import (is_ensemble_dir, update_seg,
                                EnsembleManifestError)
    if not is_ensemble_dir(root):
        raise HTTPException(status_code=404,
                            detail=f"{root.name} is not a saved ensemble set")
    # validate each block through the same gate a run uses, so a malformed
    # stored profile cannot become a landmine for the next person who opens it
    from evie.validation import validate_seg_params
    clean = {}
    for label, params in seg.items():
        if params is None:
            clean[str(label)] = None
            continue
        try:
            clean[str(label)] = dict(validate_seg_params(dict(params)))
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=422,
                                detail=f"{label}: {exc}")
    try:
        update_seg(root, clean)
    except EnsembleManifestError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return {"ok": True, "labels": sorted(clean)}


@router.delete("/ensembles")
def delete_ensemble_set(request: Request, img_dir: str) -> Dict[str, Any]:
    """Delete a saved set.  Only ever removes the manifest directory itself —
    never the source images, which live elsewhere and belong to the user."""
    _auth(request)
    root = _validated_dir(request, img_dir)
    from evie.ensembles import is_ensemble_dir, MANIFEST_NAME
    if not is_ensemble_dir(root):
        raise HTTPException(status_code=404,
                            detail=f"{root.name} is not a saved ensemble set")
    try:
        (root / MANIFEST_NAME).unlink()
        root.rmdir()            # fails if anything else is inside — deliberate
    except OSError as exc:
        raise HTTPException(status_code=422,
                            detail=f"cannot delete set: {exc}")
    return {"ok": True, "deleted": str(root)}


@router.get("/datasets")
def datasets(request: Request) -> List[Dict[str, Any]]:
    """Datasets under the data root, plus user-registered directories."""
    _auth(request)
    from evie.workflows import setup_data_path
    out: List[Dict[str, Any]] = []
    seen = set()
    root = Path(setup_data_path())
    if not root.is_dir():
        return _registered_datasets(request, out, seen)
    for d in sorted(root.iterdir()):
        if not d.is_dir() or d.name.startswith("."):
            continue
        # No image pre-filter here: _describe_dataset decides, because a saved
        # ensemble set holds a manifest rather than images and would be skipped
        # by an image count before it was ever described.
        #
        # Groups come from the same discovery the runner uses, so the picker
        # cannot advertise a different split than the run produces.  This is
        # why 'root' shows up for a dataset with one subfolder plus loose
        # top-level images: those images form a group of their own, so the
        # pair is a two-sample test and the picker must say so.
        entry = _describe_dataset(d, "data-root",
                                  request.app.state.allow_external)
        if entry is None:
            continue
        out.append(entry)
        seen.add(str(d.resolve()))
    return _registered_datasets(request, out, seen)


def _registered_datasets(request: Request, out: List[Dict[str, Any]],
                         seen: set) -> List[Dict[str, Any]]:
    """Append the user's remembered directories to the dataset list.

    A remembered path that has gone away (unplugged drive, renamed folder) is
    skipped here rather than breaking the picker; /data_paths still reports it
    with ``exists: false`` so it can be seen and removed.
    """
    from evie.config import load_config
    try:
        cfg = load_config(request.app.state.config_path)
    except Exception:                                        # noqa: BLE001
        return out
    for name, path in cfg.data_paths.items():
        d = _registered_path(request, path)       # never touched unless allowed
        if d is None or not d.is_dir():
            continue
        key = str(d.resolve())
        if key in seen:            # already listed from the data root
            continue
        entry = _describe_dataset(d, "registered",
                                  request.app.state.allow_external)
        if entry is None:
            continue
        entry["name"] = name or entry["name"]
        out.append(entry)
        seen.add(key)
    return out


def _validated_dir(request: Request, img_dir: str) -> Path:
    """Resolve a caller-supplied directory through the same gate as a run."""
    from evie.validation import validate_path
    try:
        return Path(validate_path(
            str(img_dir), allow_external=request.app.state.allow_external))
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=422, detail=str(exc))


def _validated_input(request: Request, img_dir: str) -> Path:
    """A directory whose IMAGES are about to be listed or read.

    ``_validated_dir``, and for a saved ensemble set also the source
    directories its manifest names.  Routes that only read or rewrite the
    manifest itself (reopen, re-segment, delete) stay on ``_validated_dir``,
    so a set with a disallowed source can still be opened, fixed or removed.
    """
    root = _validated_dir(request, img_dir)
    from evie.validation import validate_ensemble_sources
    try:
        validate_ensemble_sources(
            str(root), allow_external=request.app.state.allow_external)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return root


@router.get("/dataset_files")
def dataset_files(request: Request, img_dir: str) -> Dict[str, Any]:
    """Source images in a dataset, BEFORE any run.

    Ordering comes from ``_discover_file_label_pairs``, the same function the
    run uses, so browsing index *i* here and sample provenance later refer to
    the same file.  Nothing is segmented — this is the "look before you run"
    pass the TUI's preview loop gives, without the accept/retry round-trip.
    """
    _auth(request)
    root = _validated_input(request, img_dir)
    from evie.img_seg import _discover_file_label_pairs
    try:
        with _sources_scope(request):
            pairs = _discover_file_label_pairs(root)
    except (OSError, ValueError) as exc:    # incl. a saved set that cannot resolve
        raise HTTPException(status_code=404, detail=str(exc))
    return {"img_dir": str(root), "n": len(pairs),
            "files": [{"index": i, "name": p.name, "label": lab}
                      for i, (p, lab) in enumerate(pairs)]}


@router.get("/dataset_image")
def dataset_image(request: Request, img_dir: str, index: int,
                  max_px: int = 1400):
    """One source image by index, PNG-encoded, before segmentation."""
    _auth(request)
    root = _validated_input(request, img_dir)
    from evie.img_seg import _discover_file_label_pairs, load_image
    try:
        with _sources_scope(request):
            pairs = _discover_file_label_pairs(root)
    except (OSError, ValueError) as exc:    # incl. a saved set that cannot resolve
        raise HTTPException(status_code=404, detail=str(exc))
    if not (0 <= index < len(pairs)):
        raise HTTPException(status_code=404,
                            detail=f"index {index} out of range (n={len(pairs)})")
    path = pairs[index][0]
    try:
        arr = np.asarray(load_image(path))
    except Exception as exc:                                  # noqa: BLE001
        raise HTTPException(status_code=422,
                            detail=f"cannot read {path.name}: {exc}")
    if arr.ndim == 3:                      # multi-frame volume: show frame 0
        arr = arr[0] if arr.shape[0] < arr.shape[-1] else arr[..., 0]
    if arr.dtype != np.uint8:
        a = arr.astype(np.float64)
        lo, hi = float(a.min()), float(a.max())
        arr = (np.zeros_like(a, dtype=np.uint8) if hi <= lo
               else ((a - lo) / (hi - lo) * 255).astype(np.uint8))
    from io import BytesIO
    from PIL import Image
    im = Image.fromarray(arr, mode="L")
    if max(im.size) > max_px:
        s = max_px / max(im.size)
        im = im.resize((max(1, round(im.width * s)),
                        max(1, round(im.height * s))))
    buf = BytesIO()
    im.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png",
                    headers={"cache-control": "no-store"})


@router.get("/health")
def health(request: Request) -> Dict[str, Any]:
    _auth(request)
    mgr = _manager(request)
    terminal = getattr(mgr.handle, "terminal", None)
    return {
        "status": "ok",
        "running": mgr.running(),
        "terminal": type(terminal).__name__ if terminal else None,
        "events": len(mgr.history),
    }


@router.get("/build")
def build(request: Request) -> Dict[str, Any]:
    """Is this server still running the evie that is on disk?

    ``stale`` is true once the package changed after launch (a pull into an
    editable install, or a reinstall into this venv): the page in the browser
    is then the new one while this process runs the old code.  The page warns
    and asks for a restart.  A server too old to have this route answers 404,
    which the page reads the same way.

    ``version`` is the evie this process runs, which the page shows in its
    header.  It replaced a literal in ``index.html`` that drifted: the public
    export rewrites ``evie.__version__`` but not the page, so the release's
    header named the internal version.
    """
    _auth(request)
    from evie import __version__
    started = request.app.state.started_digest
    if started is None:
        return {"checked": False, "stale": False, "version": __version__}
    from .server import code_digest
    return {"checked": True, "stale": code_digest() != started,
            "version": __version__}


@router.post("/run")
async def start_run(request: Request) -> Dict[str, Any]:
    _auth(request)
    body = await request.json()
    spec = spec_from_body(request, body)
    try:
        run_id = _manager(request).start(
            spec, execution=body.get("execution", "process"))
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return {"run_id": run_id, "spec_digest": spec.digest()}


@router.post("/respond")
async def respond(request: Request) -> Dict[str, Any]:
    _auth(request)
    body = await request.json()
    mgr = _manager(request)
    if mgr.handle is None:
        raise HTTPException(status_code=409, detail="no run")
    from evie.engine import coerce_response, default_response
    kind = body.get("kind", "")
    resp = (coerce_response(kind, body["response"])
            if body.get("response") is not None else default_response(kind))
    try:
        mgr.handle.respond(body["request_id"], resp)
    except RuntimeError as exc:          # e.g. a loaded session has no run
        raise HTTPException(status_code=409, detail=str(exc))
    return {"ok": True}


@router.post("/cancel")
async def cancel(request: Request) -> Dict[str, Any]:
    _auth(request)
    body = await request.json() if int(request.headers.get(
        "content-length") or 0) else {}
    mgr = _manager(request)
    if mgr.handle is None:
        raise HTTPException(status_code=409, detail="no run")
    mgr.handle.cancel(hard=bool(body.get("hard", False)))
    return {"ok": True}


@router.post("/shutdown")
async def shutdown(request: Request) -> Dict[str, Any]:
    """Clean exit: hard-cancel any active computation, then ask uvicorn to stop
    gracefully.  The dashboard's ⏻ button calls this so the user never has to
    Ctrl-C the terminal.  No-op on the shutdown itself if the launcher didn't
    register a Server (e.g. tests using TestClient)."""
    _auth(request)
    mgr = _manager(request)
    if mgr.handle is not None and mgr.running():
        try:
            mgr.handle.cancel(hard=True)
        except Exception:
            pass
    server = getattr(request.app.state, "server", None)
    if server is not None:
        server.should_exit = True   # uvicorn exits its serve loop after this response
    return {"ok": True, "status": "shutting down"}

