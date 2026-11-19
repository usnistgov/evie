"""Read-side /store/* routes over the ResultStore."""

import numpy as np
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response

from .api_common import _auth, _store

router = APIRouter()

@router.get("/store/summary")
def store_summary(request: Request) -> Dict[str, Any]:
    _auth(request)
    return _store(request).summary()


@router.get("/store/samples")
def store_samples(request: Request, k: int = 8) -> Dict[str, Any]:
    _auth(request)
    try:
        return _store(request).sample_table(k_coords=k)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@router.get("/store/witness")
def store_witness(request: Request, r: Optional[int] = None) -> Dict[str, Any]:
    """The witness at test cell (r, n_re), n_re being the one the run kept.

    Same fields as the witness part of /store/samples.  ``r`` defaults to the
    largest r tested at that n_re; any other r must be one that was tested
    there (422 otherwise), because a witness names the test it came from.
    """
    _auth(request)
    try:
        w = _store(request).witness(r=r)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    if w is None:
        raise HTTPException(status_code=409,
                            detail="this run has no witness to show")
    return w


@router.get("/store/images")
def store_images(request: Request):
    _auth(request)
    return _store(request).images()


@router.get("/store/image/{image_id}")
def store_image(request: Request, image_id: int, max_px: int = 1400):
    _auth(request)
    try:
        png = _store(request).image_png(image_id, max_px=max_px)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return Response(content=png, media_type="image/png",
                    headers={"cache-control": "no-store"})


@router.get("/store/boundaries/{image_id}")
def store_boundaries(request: Request, image_id: int, max_pts: int = 256):
    _auth(request)
    try:
        polys = _store(request).boundaries(image_id, max_pts=max_pts)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return {str(k): np.asarray(v).tolist() for k, v in polys.items()}


@router.get("/store/cluster_methods")
def store_cluster_methods(request: Request):
    """Available clustering methods + their theory blurbs.

    Served rather than hardcoded in the frontend so a method added to the
    registry appears in the UI, with its caveat, without touching the JS.
    Needs no run — it describes capability, not results.
    """
    _auth(request)
    from evie.engine.clustering import available
    return {"methods": [
        {"key": m.key, "label": m.label, "theory": m.theory,
         "use_when": m.use_when, "caveat": m.caveat, "takes_k": m.takes_k,
         "ordered": m.ordered}
        for m in available()]}


@router.get("/store/clusters")
def store_clusters(request: Request, k: int = 4, basis: str = "joint",
                   r: Optional[int] = None, method: str = "average"):
    _auth(request)
    try:
        lab = _store(request).clusters(k=k, basis=basis, r=r, method=method)
    except ValueError as exc:            # unknown method or basis name
        raise HTTPException(status_code=422, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return {"k": int(k), "basis": str(basis).lower(),
            "method": str(method).lower(),
            "labels": lab.tolist(),
            "n_clusters": int(lab.max()) + 1 if lab.size else 0}


@router.get("/store/spectrum")
def store_spectrum(request: Request):
    _auth(request)
    try:
        return {"sigma": _store(request).eig_spectrum().tolist()}
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@router.get("/store/rmse_curve")
def store_rmse(request: Request):
    _auth(request)
    try:
        dims, mean_err, max_err = _store(request).rmse_curve()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return {"dims": dims.tolist(), "mean": mean_err.tolist(),
            "max": max_err.tolist()}


@router.get("/store/rmse_hist")
def store_rmse_hist(request: Request):
    """Per-shape RMSE (sample-indexed) for the reconstruction-error histogram."""
    _auth(request)
    try:
        err = _store(request).rmse_per_shape()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return {"err": err.tolist(), "mean": float(err.mean()),
            "max": float(err.max())}


@router.get("/store/karcher")
def store_karcher(request: Request):
    """Karcher mean shape + convergence trace (mean shape g2/mmd, trace g2)."""
    _auth(request)
    try:
        return _store(request).karcher()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@router.get("/store/mode_sweep")
def store_mode_sweep(request: Request, mode: int = 0, steps: int = 7):
    """Geodesic deformation of the mean along PGA mode *mode* (0-based)."""
    _auth(request)
    try:
        return _store(request).mode_sweep(mode, n_steps=steps)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@router.get("/store/reconstruct")
def store_reconstruct(request: Request, ids: str, r: int,
                      physical: bool = True):
    _auth(request)
    try:
        sample_ids = [int(x) for x in ids.split(",") if x != ""]
        out = _store(request).reconstruct(sample_ids, r, physical=physical)
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return {str(k): v.tolist() for k, v in out.items()}


@router.get("/store/decisions")
def store_decisions(request: Request, scale: Optional[int] = None):
    """Decision landscape over (r, n_re); ``scale`` = sweep index for the
    per-scale landscape (mirrors the TUI's prompt_scale_landscape)."""
    _auth(request)
    try:
        return _store(request).decisions(scale=scale)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@router.get("/store/sweep")
def store_sweep(request: Request):
    """Scale-sweep ambiguity summary (per-r heatmap + global per-scale)."""
    _auth(request)
    try:
        return _store(request).sweep()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
