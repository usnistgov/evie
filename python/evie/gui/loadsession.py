"""Rehydrate a ResultStore from a saved EVIE session (.npz).

The saved file follows the SST-as-compression contract
(``project_sst_compression_principle``): it carries the full SST (including
``Xre``, the reparameterized boundary geometry), the manifold basis, spectra
and RMSE arrays, plus per-image name/label/count metadata — but **not** the
source images.  Everything sample-indexed therefore rehydrates exactly;
the image panel gets pseudo image-infos whose boundaries come from the SST's
own ``Xre`` spans (``has_png=False`` — the frontend shows a provenance note
instead of a photo).  mmd witnesses are not saved: the store recomputes them
on request from the saved coordinates and kernel settings
(``ResultStore.witness``, through ``evie.mmd.channel_witness``, the recompute
the TUI load path also uses), at the same default cell a live run shows.  The
unified per-sample view is rebuilt with the runner's own ``combine_ensembles``
— identical math to a live run.
"""

import json
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from evie.engine.store import ResultStore, seg_scale
# single source of truth: serialization (save) and rehydration (here) must
# never drift on the SST field list
from evie.save import _SST_FIELDS


def _arr(data: Dict[str, Any], key: str) -> Optional[np.ndarray]:
    v = data.get(key)
    return None if v is None else np.asarray(v)


def _scalar(data: Dict[str, Any], key: str, default=None):
    v = data.get(key)
    if v is None:
        return default
    v = np.asarray(v)
    if v.ndim == 0 or v.size == 1:
        item = v.item() if v.ndim == 0 else v.flat[0]
        return item.decode("utf-8") if isinstance(item, bytes) else item
    return v


def _build_sst(data: Dict[str, Any], prefix: str = ""):
    """SSTResult from (optionally prefixed) saved fields, or None."""
    from evie.planar_curves import SSTResult
    key = (lambda n: f"{prefix}_{n}" if prefix else n)
    kw = {}
    for name in _SST_FIELDS:
        v = _arr(data, key(name))
        if v is not None:
            kw[name] = v
    if "Xre" not in kw or "Xstnd" not in kw:
        return None
    for req in ("b", "P", "evals"):
        if req not in kw:
            return None
    return SSTResult(**kw)


class _PseudoImageInfo:
    """Image metadata without pixels — boundaries come from the SST's Xre."""

    def __init__(self, name: str, label: str, boundaries: List[np.ndarray]):
        self.name = name
        self.label = label
        self.boundaries = boundaries
        self.img = None                       # no pixels in a session file
        self.method_used = ""
        # display frame = boundary bounding box (+5% pad); the frontend
        # normalizes as (x - dx)/width so overlays land correctly
        pts = np.vstack([np.asarray(b) for b in boundaries]) if boundaries \
            else np.zeros((1, 2))
        x0, y0 = pts[:, 0].min(), pts[:, 1].min()
        x1, y1 = pts[:, 0].max(), pts[:, 1].max()
        pad = 0.05 * max(x1 - x0, y1 - y0, 1.0)
        self.dx = float(x0 - pad)
        self.dy = float(y0 - pad)
        self.img_shape = (int(np.ceil(y1 - y0 + 2 * pad)) or 1,
                          int(np.ceil(x1 - x0 + 2 * pad)) or 1)


def _pseudo_infos(data: Dict[str, Any], sst) -> Optional[List[_PseudoImageInfo]]:
    """Per-image infos with boundaries sliced from the SST's Xre spans."""
    names = data.get("img_names")
    labels = data.get("img_labels")
    counts = data.get("img_shape_counts")
    if names is None or labels is None or counts is None or sst is None:
        return None
    counts = [int(c) for c in np.asarray(counts).tolist()]
    if sum(counts) != sst.N:
        return None    # e.g. cut-locus pruned run: identity mapping invalid
    infos, start = [], 0
    for name, label, n_b in zip(np.asarray(names).tolist(),
                                np.asarray(labels).tolist(), counts):
        bounds = [np.asarray(sst.Xre[:, :, i]) for i in range(start, start + n_b)]
        infos.append(_PseudoImageInfo(str(name), str(label), bounds))
        start += n_b
    return infos


def load_session(path: str) -> Tuple[ResultStore, SimpleNamespace, Dict[str, Any]]:
    """Rehydrate ``(store, spec_like, meta)`` from a saved .npz session.

    ``spec_like`` is a plain namespace (not a RunSpec: the saved img_dir may
    not exist on this machine, and RunSpec validates paths) carrying exactly
    the attributes /api/save reads, so a loaded session can be re-saved.
    ``meta`` includes the parsed ``dashboard`` state blob when present.
    """
    from evie.load import _reconstruct_seg_kw_per_label, load_results
    data = load_results(str(path))
    workflow = str(_scalar(data, "workflow", "g2_image"))
    seg_kw = json.loads(str(_scalar(data, "seg_kw_json", "{}")) or "{}")
    img_dir = str(_scalar(data, "img_dir", ""))
    store = ResultStore()

    if workflow == "mmd_g2_image":
        sst1 = _build_sst(data, "sst1")
        sst2 = _build_sst(data, "sst2")
        seg_kw_per_label = _reconstruct_seg_kw_per_label(data)
        lbl = [str(_scalar(data, "lbl0", "A")), str(_scalar(data, "lbl1", "B"))]
        # boundary-discovery-order labels from the per-image metadata
        labels_arr = None
        if data.get("img_labels") is not None and data.get("img_shape_counts") is not None:
            labels_arr = np.repeat(
                np.asarray(data["img_labels"]).astype(str),
                np.asarray(data["img_shape_counts"]).astype(int))
        store.sink("mmd", {
            "MMD": _arr(data, "MMD"), "rslt": _arr(data, "rslt"),
            "tThresh": _arr(data, "tThresh"),
            "SST1": sst1, "SST2": sst2,
            "X0": _arr(data, "X0"), "U_r": _arr(data, "U_r"),
            "r_vals": _arr(data, "r_vals"), "nre_vals": _arr(data, "nre_vals"),
            "lbl": lbl, "test": str(_scalar(data, "test", "both")),
            "sig": float(_scalar(data, "sig", -1)),
            "stnd": bool(_scalar(data, "stnd", False)),
            "seg_scale": seg_scale(seg_kw, seg_kw_per_label),
        })
        # scale sweep (optional): same keys the TUI merges into its save dict;
        # rehydrating them lights the dland/ssweep tiles and survives re-save
        if data.get("scale_vals") is not None:
            store.sink("mmd_sweep", {
                k: _arr(data, k) for k in
                ("scale_vals", "MMD_all", "rslt_all", "tThresh_all", "Nshp")
                if data.get(k) is not None})
        comb = None
        if labels_arr is not None:
            from evie.engine.runner import combine_ensembles
            combined = combine_ensembles(sst1, sst2, labels_arr, lbl)
            if combined is not None:
                comb, r_eff = combined
                store.sink("mmd_samples", {"SST": comb, "r": int(r_eff)})
        infos = _pseudo_infos(data, comb)
        n_shapes = comb.N if comb is not None else (
            (sst1.N if sst1 else 0) + (sst2.N if sst2 else 0))
        spec = SimpleNamespace(
            workflow="mmdg2image", img_dir=img_dir, seg_kw=seg_kw, cut=False,
            r_vals=tuple(np.asarray(_arr(data, "r_vals")).astype(int).tolist())
            if _arr(data, "r_vals") is not None else (),
            nre_vals=tuple(np.asarray(_arr(data, "nre_vals")).astype(int).tolist())
            if _arr(data, "nre_vals") is not None else (),
            alpha=float(_scalar(data, "alpha", 0.05)),
            shuff=int(_scalar(data, "shuff", 200)),
            test=str(_scalar(data, "test", "both")),
            seg_kw_per_label=seg_kw_per_label,
        )
    else:
        sst = _build_sst(data)
        if sst is None:
            raise ValueError("file has no SST arrays — not an EVIE session?")
        rmse = None
        if data.get("err") is not None and data.get("err_dim") is not None:
            rmse = SimpleNamespace(err=_arr(data, "err"),
                                   err_dim=_arr(data, "err_dim"))
        store.sink("loaded", {
            "SST": sst,
            "X0": _arr(data, "X0"), "U_r": _arr(data, "U_r"),
            "Sigma": _arr(data, "Sigma"), "P0": _arr(data, "P0"),
            "r": int(_scalar(data, "r", 0)) or None,
            "n_re": int(_scalar(data, "n_re", 0)) or None,
            "rmse_result": rmse,
        })
        infos = _pseudo_infos(data, sst)
        n_shapes = sst.N
        spec = SimpleNamespace(
            workflow="g2image", img_dir=img_dir, seg_kw=seg_kw,
            cut=bool(_scalar(data, "cut", False)),
            r_vals=None, nre_vals=None, alpha=0.05, shuff=200, test="both",
            seg_kw_per_label=None,
        )

    if infos is not None:
        store.sink("images", {"img_info": infos})
    store.sink("session", {"session_loaded": True})

    dashboard = None
    raw_db = _scalar(data, "dashboard_json", None)
    if raw_db:
        try:
            dashboard = json.loads(str(raw_db))
        except (json.JSONDecodeError, TypeError):
            dashboard = None
    meta = {
        "workflow": workflow,
        "img_dir": img_dir,
        "n_shapes": int(n_shapes),
        "n_images": len(infos) if infos is not None else 0,
        "dashboard": dashboard,
        "path": str(path),
        # pre-v2.1.0 files lack per-image metadata (img_names/labels/counts):
        # no image panel, and for mmd no unified per-sample view — the
        # frontend surfaces this honestly instead of showing empty panels
        "partial": infos is None,
    }
    return store, spec, meta
