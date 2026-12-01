"""Save EVIE workflow results to .npz files."""

import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.prompt import Confirm, Prompt


_SST_FIELDS = [
    "Xre", "Xstnd", "P", "b", "evals",
    "gr_coords", "spd_coords", "dGr", "dSPD", "dProd", "Xapprx", "labels",
    "touches_border", "frame_frac",
]


def results_dir(create: bool = False) -> Path:
    """The single home for saved sessions and exported configs.

    Sessions drawer, config export and default save paths all resolve through
    here so the location can never drift.  Resolution order:

    1. ``$EVIE_RESULTS_DIR`` if set — explicit override, and the only way to
       relocate results without editing code.
    2. ``<repo_root>/results`` when running from a clone or an editable
       install.  Detected by ``python/pyproject.toml`` being present, which is
       true of the repo layout and false anywhere else.
    3. ``~/.evie/results`` otherwise.

    Step 3 is why this is not a bare ``parents[2]`` hop any more.  In an
    installed wheel ``parents[2]`` lands *inside* ``site-packages`` (or its
    parent), so results were being written into the Python installation --
    somewhere the user will never look, may not be able to write to, and that
    vanishes on the next reinstall.  The repo-layout case is unchanged and
    still resolves to exactly the same directory it always did.
    """
    override = os.environ.get("EVIE_RESULTS_DIR")
    if override:
        d = Path(override).expanduser()
    else:
        pkg_parent = Path(__file__).resolve().parents[1]      # .../python
        if (pkg_parent / "pyproject.toml").is_file():
            d = pkg_parent.parent / "results"                 # <repo_root>/results
        else:
            d = Path.home() / ".evie" / "results"
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def _serialize_sst(sst, prefix: str = "") -> dict:
    """Serialize SST dataclass fields into a dict for np.savez_compressed."""
    d = {}
    if sst is None:
        return d
    for name in _SST_FIELDS:
        val = getattr(sst, name, None)
        if val is not None:
            key = f"{prefix}_{name}" if prefix else name
            d[key] = np.asarray(val)
    return d


def _plain_arrays(data: dict) -> dict:
    """Every value as an array that reads back WITHOUT unpickling.

    A Python-object array can only be read with ``allow_pickle=True``, and
    unpickling runs whatever code the file carries -- so a results file holding
    one would make opening a colleague's results a code-execution vector.  The
    loaders never unpickle; this makes sure nothing evie writes would need it.

    - ``None`` is left out: the loaders already read an absent key as its
      default, so this changes no meaning.
    - A sequence of strings becomes a text array.
    - Anything else that would still be an object array is refused, naming
      the key, rather than written in a form no loader will read.
    """
    out = {}
    for key, val in data.items():
        if val is None:
            continue
        arr = np.asarray(val)
        if arr.dtype == object:
            if all(isinstance(x, str) for x in arr.ravel()):
                arr = arr.astype(str)
            else:
                raise TypeError(
                    f"refusing to save {key!r}: it would be stored as Python "
                    f"objects, which can only be read back by unpickling "
                    f"(and unpickling runs any code a file contains). Store "
                    f"numbers, booleans or strings instead.")
        out[key] = arr
    return out


def save_results(data: dict, path: str) -> str:
    """Save a results dictionary to a compressed .npz file.

    Every saved file is stamped with the version that wrote it (ADR-001,
    decision 2).  Under the SST-as-compression contract the ``.npz`` *is* the
    result — everything else is recomputed from it — so a file that cannot be
    tied to the code that produced it is a reproducibility hole, and these
    files outlive the sessions that made them by years.

    Stamping happens here rather than in the ``build_save_dict_*`` helpers
    because this is the single choke point every writer passes through (CLI and
    dashboard alike), so no future caller can forget.  The same choke point
    guarantees no saved array needs unpickling to read (``_plain_arrays``).

    Returns the resolved output path.
    """
    from evie import __version__

    data = dict(data)          # never mutate the caller's dict
    # Re-saving loaded results: keep the ORIGINAL producing version rather than
    # silently relabelling old numbers with today's version.
    if "evie_version" in data:
        data.setdefault("evie_version_src", data["evie_version"])
    data["evie_version"] = np.array(__version__)
    data["saved_at"] = np.array(datetime.now().isoformat(timespec="seconds"))

    np.savez_compressed(path, **_plain_arrays(data))
    # np.savez_compressed adds .npz if not present
    if not path.endswith(".npz"):
        path = path + ".npz"
    return path


def build_save_dict_g2(
    SST,
    X0,
    U_r,
    Sigma,
    P0,
    r,
    n_re,
    CUT,
    seg_kw,
    img_dir,
    rmse_result=None,
    img_info=None,
) -> dict:
    """Pack G2Image results into a dict suitable for np.savez_compressed."""
    d = _serialize_sst(SST)

    # Manifold means and basis
    d["X0"] = np.asarray(X0)
    d["P0"] = np.asarray(P0)
    d["U_r"] = np.asarray(U_r)
    d["Sigma"] = np.asarray(Sigma)

    # Scalar / string parameters
    d["r"] = np.array(r)
    d["n_re"] = np.array(n_re)
    d["cut"] = np.array(CUT)
    d["seg_type"] = np.array(seg_kw.get("seg_type", ""))
    d["scale"] = np.array(seg_kw.get("scale", 0))
    d["min_arc"] = np.array(seg_kw.get("min_arc", 0))
    d["img_dir"] = np.array(img_dir)
    d["workflow"] = np.array("g2_image")
    d["seg_kw_json"] = np.array(json.dumps(seg_kw))
    if seg_kw.get("sub_reg") is not None:
        d["sub_reg"] = np.array(seg_kw["sub_reg"])
    if rmse_result is not None:
        d["err"] = np.asarray(rmse_result.err)
        d["err_dim"] = np.asarray(rmse_result.err_dim)
    # Per-image metadata (added v2.1.0): file names, subdir labels, and
    # shape counts in discovery order.  Mirrors build_save_dict_mmd.  Text
    # arrays, never dtype=object: those read back only by unpickling.
    if img_info:
        d["img_names"] = np.array([str(info.name) for info in img_info], dtype=str)
        d["img_labels"] = np.array([str(info.label) for info in img_info], dtype=str)
        d["img_shape_counts"] = np.array([len(info.boundaries) for info in img_info],
                                          dtype=int)

    return d


def build_save_dict_mmd(
    SST1,
    SST2,
    X0,
    U_r,
    MMD,
    rslt,
    tThresh,
    r_vals,
    nre_vals,
    params,
    seg_kw,
    img_dir,
    lbl=None,
    seg_kw_per_label=None,
    img_info=None,
) -> dict:
    """Pack mmdG2Image results into a dict suitable for np.savez_compressed."""
    d = {}
    d.update(_serialize_sst(SST1, prefix="sst1"))
    d.update(_serialize_sst(SST2, prefix="sst2"))

    # Shared basis
    if X0 is not None:
        d["X0"] = np.asarray(X0)
    if U_r is not None:
        d["U_r"] = np.asarray(U_r)

    # MMD results
    d["MMD"] = np.asarray(MMD)
    d["rslt"] = np.asarray(rslt)
    d["tThresh"] = np.asarray(tThresh)

    # Parameters — full MMDParams replay set so the loaded path can
    # recompute witness functions (and any other downstream view) with
    # bit-identical kernel choices.  See project_sst_compression_principle.md.
    d["r_vals"] = np.asarray(r_vals)
    d["nre_vals"] = np.asarray(nre_vals)
    d["alpha"] = np.array(getattr(params, "alpha", 0.05))
    d["shuff"] = np.array(getattr(params, "shuff", 200))
    d["test"] = np.array(getattr(params, "test", ""))
    d["sig"] = np.array(float(getattr(params, "sig", -1)))
    d["stnd"] = np.array(bool(getattr(params, "stnd", False)))
    d["seg_type"] = np.array(seg_kw.get("seg_type", ""))
    d["scale"] = np.array(seg_kw.get("scale", 0))
    d["min_arc"] = np.array(seg_kw.get("min_arc", 0))
    d["img_dir"] = np.array(img_dir)
    d["workflow"] = np.array("mmd_g2_image")
    d["seg_kw_json"] = np.array(json.dumps(seg_kw))
    if seg_kw_per_label is not None:
        d["seg_kw_per_label_json"] = np.array(json.dumps(seg_kw_per_label))
    if seg_kw.get("sub_reg") is not None:
        d["sub_reg"] = np.array(seg_kw["sub_reg"])
    if lbl is not None:
        d["lbl0"] = np.array(lbl[0])
        d["lbl1"] = np.array(lbl[1])
    # Per-image metadata (added v2.1.0): file names, subdir labels, and
    # shape counts in discovery order.  Lets the load workflow show a
    # selectable index table during re-segmentation.  Text arrays, never
    # dtype=object: those read back only by unpickling.
    if img_info:
        d["img_names"] = np.array([str(info.name) for info in img_info], dtype=str)
        d["img_labels"] = np.array([str(info.label) for info in img_info], dtype=str)
        d["img_shape_counts"] = np.array([len(info.boundaries) for info in img_info],
                                          dtype=int)

    # Witness arrays are intentionally NOT saved — they are recomputed on
    # load from the saved Grassmannian/SPD coordinates plus the saved
    # ``sig``/``stnd`` settings, using ``evie.mmd.compute_witness``.  This
    # is the SST-as-compression contract (see
    # project_sst_compression_principle.md).

    return d


def build_save_dict_from_store(store, spec) -> "tuple[dict, str]":
    """Pack a finished engine run's results; return ``(data, workflow_name)``.

    The one place an engine ``ResultStore`` becomes a saved ``.npz``, shared by
    the dashboard's save button and headless runs so the two write identical
    files -- which the TUI loader then reads unchanged.  *workflow_name* is the
    file-name form (``g2_image`` / ``mmd_g2_image``) that ``default_save_path``
    and the loader expect.
    """
    if spec.workflow == "g2image":
        data = build_save_dict_g2(
            SST=store.get("SST"), X0=store.get("X0"), U_r=store.get("U_r"),
            Sigma=store.get("Sigma"), P0=store.get("P0"), r=store.get("r"),
            n_re=store.get("n_re"), CUT=spec.cut, seg_kw=dict(spec.seg_kw),
            img_dir=spec.img_dir, rmse_result=store.get("rmse_result"),
            img_info=store.get("img_info"))
        return data, "g2_image"

    from evie.mmd.shapemmd import MMDParams
    params = MMDParams(sig=-1, shuff=spec.shuff, alpha=spec.alpha,
                       stnd=False, test=spec.test)
    data = build_save_dict_mmd(
        SST1=store.get("SST1"), SST2=store.get("SST2"),
        X0=store.get("X0"), U_r=store.get("U_r"),
        MMD=store.get("MMD"), rslt=store.get("rslt"),
        tThresh=store.get("tThresh"),
        r_vals=list(spec.r_vals), nre_vals=list(spec.nre_vals),
        params=params, seg_kw=dict(spec.seg_kw), img_dir=spec.img_dir,
        lbl=store.get("lbl"),
        seg_kw_per_label=spec.seg_kw_per_label,
        img_info=store.get("img_info"))
    # scale sweep: the same keys the TUI's _run_scale_sweep merges, so the
    # loader's display_mmd_sweep reads these files unchanged
    if store.get("scale_vals") is not None:
        for k in ("scale_vals", "MMD_all", "rslt_all", "tThresh_all", "Nshp"):
            v = store.get(k)
            if v is not None:
                data[k] = np.asarray(v)
    return data, "mmd_g2_image"


def default_save_path(img_dir: str, workflow: str) -> str:
    """Generate a default save path: <repo_root>/results/evie_<workflow>_<dataset>_<timestamp>.npz."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    dir_name = Path(img_dir).name
    fname = f"evie_{workflow}_{dir_name}_{ts}.npz"
    return str(results_dir(create=True) / fname)


def prompt_save(
    console: Console,
    data: dict,
    img_dir: str,
    workflow: str,
) -> bool:
    """Ask user whether to save results. Returns True if saved."""
    console.print()
    do_save = Confirm.ask(
        "  Save results to .npz?",
        default=False,
        console=console,
    )
    if not do_save:
        return False

    default_path = default_save_path(img_dir, workflow)
    path = Prompt.ask(
        "  Save path",
        default=default_path,
        console=console,
    )

    try:
        out = save_results(data, path)
        size_mb = os.path.getsize(out) / (1024 * 1024)
        console.print(f"  Saved to {out} ({size_mb:.1f} MB)")
        return True
    except Exception as e:
        console.print(f"  [error]Save failed: {e}[/]")
        return False
