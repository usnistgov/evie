"""Results lifecycle routes: save, sessions, load, config, clear."""

import numpy as np
from pathlib import Path
from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException, Request

from .api_common import _auth, _manager, spec_from_body

router = APIRouter()

@router.post("/save")
async def save(request: Request) -> Dict[str, Any]:
    """Save the finished run's results to .npz — same dict + default path
    the CLI's prompt_save uses, so files interchange with the TUI loader."""
    _auth(request)
    body = await request.json() if int(request.headers.get(
        "content-length") or 0) else {}
    mgr = _manager(request)
    if mgr.handle is None or mgr.spec is None:
        raise HTTPException(status_code=409, detail="no results to save")
    if mgr.running():
        raise HTTPException(status_code=409, detail="run still active")
    store, spec = mgr.handle.store, mgr.spec
    from evie.save import (save_results, default_save_path,
                           build_save_dict_from_store)
    data, wf_name = build_save_dict_from_store(store, spec)

    # dashboard workspace state (pins, view, tiles, …): stored as a JSON
    # string key; the CLI loader reads named keys only, so it is ignored there
    if isinstance(body.get("dashboard"), dict):
        import json as _json
        data["dashboard_json"] = np.array(_json.dumps(body["dashboard"]))

    path = body.get("path") or default_save_path(spec.img_dir, wf_name)
    out = save_results(data, path)
    import os
    return {"path": out, "size_mb": round(os.path.getsize(out) / 2**20, 2)}


@router.get("/sessions")
def sessions(request: Request) -> List[Dict[str, Any]]:
    """Saved sessions under <repo>/results (newest first)."""
    _auth(request)
    from evie.save import results_dir
    results = results_dir()
    out = []
    if results.is_dir():
        for p in sorted(results.glob("evie_*.npz"),
                        key=lambda q: q.stat().st_mtime, reverse=True):
            # filename convention: evie_<workflow>_<dataset>_<ts>.npz — match
            # the workflow PREFIX so a dataset name containing "mmd" can't
            # mislabel a g2 session
            wf = ("mmd_g2_image" if p.stem.startswith("evie_mmd_g2_image_")
                  else "g2_image")
            out.append({
                "name": p.name, "path": str(p),
                "size_mb": round(p.stat().st_size / 2**20, 2),
                "mtime": int(p.stat().st_mtime),
                "workflow": wf,
            })
    return out


@router.post("/load")
async def load(request: Request) -> Dict[str, Any]:
    """Load a saved session (.npz) so all /store/* endpoints serve it.

    Token-gated, localhost, single user.  The file is read without unpickling
    (``evie.load.load_results``), so a results file from someone else cannot
    run code by being opened; one that stores Python objects is refused.
    """
    _auth(request)
    body = await request.json()
    path = Path(str(body.get("path", "")))
    if path.suffix != ".npz" or not path.is_file():
        raise HTTPException(status_code=404, detail=f"no such session: {path}")
    mgr = _manager(request)
    if mgr.running():
        raise HTTPException(status_code=409, detail="a run is active")
    from .loadsession import load_session
    try:
        store, spec, meta = load_session(str(path))
    except Exception as exc:
        raise HTTPException(status_code=422,
                            detail=f"could not load session: {exc}")
    mgr.load(store, spec)
    return meta


@router.get("/config_defaults")
def config_defaults(request: Request, img_dir: str) -> Dict[str, Any]:
    """Resolved .evierc defaults for a dataset — the read side of the config
    loop (the GUI reads back what it writes).  Source priority:

    1. an explicit ``--config`` passed to the gui launcher;
    2. the GUI's own default export for this dataset,
       ``results/evie_config_<ds>.evierc``;
    3. the TUI's standard search (``./.evierc`` then ``~/.evierc``).

    Returns the merged ``[defaults]``+profile dict (via ``resolve_defaults``,
    the same resolution ``--quick`` uses) plus the ``[mmd]`` section and the
    source path (null when no config was found).
    """
    _auth(request)
    from evie.validation import validate_path
    try:
        img_dir = validate_path(img_dir, allow_external=bool(
            getattr(request.app.state, "allow_external", False)))
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    from evie.config import load_config, resolve_defaults, resolve_mmd_defaults
    ds = Path(img_dir).name
    explicit = getattr(request.app.state, "config_path", None)
    from evie.save import results_dir
    own = results_dir() / f"evie_config_{ds}.evierc"
    if explicit and Path(explicit).is_file():
        cfg = load_config(str(explicit))
    elif own.is_file():
        cfg = load_config(str(own))
    else:
        cfg = load_config(None)          # ./.evierc → ~/.evierc search
    return {"source": cfg.source_path,
            "defaults": resolve_defaults(img_dir, cfg),
            "mmd": resolve_mmd_defaults(cfg)}


@router.post("/export_config")
async def export_config(request: Request) -> Dict[str, Any]:
    """Export the dashboard's dialed-in run settings as a runnable .evierc.

    Body mirrors /api/run (workflow, img_dir, seg_kw, pipeline/mmd params) plus
    ``profile`` (name), ``path`` (target file) and ``dry_run``.  The settings
    are validated through the same ``RunSpec.create`` gate as a real run, so
    an exported config is runnable by construction; the values written are the
    *validated* ones.  ``dry_run=True`` returns the exact TOML text without
    writing (the save-overlay preview).  The response carries the headless
    command that consumes the file:

        python -m evie --headless --config <file> --dir <data>

    The file's ``[run]`` table carries what a profile cannot -- ensembles,
    scale sweep, seed, per-subdirectory segmentation -- so the headless run is
    the run dialed in here, not an approximation of it.  The dataset path is
    deliberately NOT written: ``--dir`` supplies it, so the same file works
    wherever the data lives (HPC).
    """
    _auth(request)
    body = await request.json()
    import re as _re
    spec = spec_from_body(request, {"img_dir": "", **body})

    ds_name = Path(spec.img_dir).name
    profile = _re.sub(r"[^A-Za-z0-9_-]", "_",
                      str(body.get("profile") or ds_name)) or ds_name
    if body.get("path"):
        path = str(body["path"])
        # The folder is the caller's choice; the kind of file is not.  This
        # route writes text wherever it is told, so without this rule whatever
        # holds the session token could create a file of any type (a script in
        # a start-up folder, say) or overwrite one.  It applies to the dry run
        # too, so the overlay says so before anything is written.
        if not Path(path).name.lower().endswith(".evierc"):
            raise HTTPException(
                status_code=422,
                detail="a configuration is saved as an .evierc file: the "
                       "file name must end in .evierc")
    else:
        from evie.save import results_dir
        path = str(results_dir() / f"evie_config_{ds_name}.evierc")

    pipeline = ({"r": spec.r, "n_re": spec.n_re, "cut": spec.cut}
                if spec.workflow == "g2image" else None)
    mmd = ({"r_vals": list(spec.r_vals), "nre_vals": list(spec.nre_vals),
            "alpha": spec.alpha, "shuff": spec.shuff, "test": spec.test,
            "cut": spec.cut}
           if spec.workflow == "mmdg2image" else None)
    run = {"workflow": spec.workflow, "profile": profile, "dataset": ds_name}
    if spec.workflow == "mmdg2image":
        for key in ("group_a", "group_b", "scales", "seg_kw_per_label"):
            if getattr(spec, key) is not None:
                run[key] = getattr(spec, key)
    if spec.seed is not None:
        run["seed"] = spec.seed
    command = (f"python -m evie --headless --config {Path(path).name} "
               f"--dir <path-to>/{ds_name}")

    from evie.config import render_run_config, save_run_config
    if body.get("dry_run"):
        _, toml_text = render_run_config(profile, spec.img_dir, spec.workflow,
                                         dict(spec.seg_kw), pipeline=pipeline,
                                         mmd=mmd, existing_path=path, run=run)
        return {"dry_run": True, "toml": toml_text, "path": path,
                "profile": profile, "command": command}
    out = save_run_config(path, profile, spec.img_dir, spec.workflow,
                          dict(spec.seg_kw), pipeline=pipeline, mmd=mmd,
                          run=run)
    return {"path": out, "profile": profile, "command": command}


@router.post("/clear")
async def clear(request: Request) -> Dict[str, Any]:
    """Discard the finished run's results and event history."""
    _auth(request)
    try:
        _manager(request).clear()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return {"ok": True}


# ---- ResultStore read model -------------------------------------------------
