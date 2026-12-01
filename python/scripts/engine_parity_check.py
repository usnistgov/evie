#!/usr/bin/env python
"""Engine numerical parity check.

Confirms that ``evie.engine`` reproduces the *pre-engine* G2Image pipeline
bit-for-bit.  This is the check the automated test suite CANNOT do: the CLI
re-base replaced the old workflow in the same commit, so there is no live
old-vs-new comparison — only CLI-on-engine vs direct-engine (engine vs
itself).  This script closes that gap.

How it works
------------
* **Reference path** (`reference_compute`): the exact primitive sequence the
  historical ``workflows/g2_image.py`` ran — transcribed below.  Run with
  ``--show-source`` to print the historical compute section straight from
  git (``5c54504^:.../g2_image.py``) so you can confirm the transcription is
  faithful.  These are the SAME trusted primitives (srqd, Gr_PGA, SPD_PGA,
  sst_approx, sst_rmse) that the 589 module tests cover.
* **Engine path**: an ``evie.engine`` run; results read from the ResultStore.

Both are fed the SAME segmented boundaries and identical parameters, so the
only thing under test is the engine's ORCHESTRATION.  Segmentation is
deterministic (fixed reference curve, no RNG), so the two paths segment
identically.  Both use ``chiral_reference``: a circle would tie every seam
and, under ``srqd``'s default ``traversal='either'``, every traversal too.  The
historical source that ``--show-source`` prints still builds a circle.

A PASS (bit-identical dProd / U_r / X0 / Sigma / S / err) proves the engine
did not perturb the computation.

Usage
-----
    python scripts/engine_parity_check.py [IMG_DIR] [--r 40] [--n_re 500]
                                          [--cut] [--show-source]

IMG_DIR defaults to ``data/battery_images`` (the real 2298-shape ensemble —
the most meaningful test; takes a minute) if present, else a small synthetic
dataset written to a temp dir.
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

try:                                    # Windows consoles default to cp1252
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

REPO_PY = Path(__file__).resolve().parents[1]          # .../TDA-SST/python
if str(REPO_PY) not in sys.path:
    sys.path.insert(0, str(REPO_PY))

PRE_ENGINE_REV = "5c54504^"    # c538916: original g2_image.py, pre CLI re-base


# ---------------------------------------------------------------------------
# Reference path — transcribed from the historical workflows/g2_image.py.
# Confirm against `--show-source`.
# ---------------------------------------------------------------------------
def reference_compute(bnd, labels, n_re, r, cut):
    from evie.planar_curves import srqd, SSTResult, sst_approx, sst_rmse, chiral_reference
    from evie.grassmannian import Gr_intrinsicmean, Gr_PGA
    from evie.spd import SPD_intrinsicmean, SPD_PGA

    N = len(bnd)
    ref_shp = chiral_reference(n_re)     # was a unit circle; see the module docstring

    srqd_result = srqd(bnd, n_re, "periodic", ref_shp, n_jobs=-1, verbose=False)

    if r > N:                                   # historical clamp
        r = max(1, int(0.9 * N))

    SST = SSTResult(
        Xre=srqd_result.Xre, b=srqd_result.b, Xstnd=srqd_result.Xstnd,
        P=srqd_result.P, evals=srqd_result.evals, labels=labels,
    )

    X0 = Gr_intrinsicmean(SST.Xstnd, verbose=False)
    if cut:
        gr_pga = Gr_PGA(X0, SST, r, verbose=False, cut=True)
        U_r, T = gr_pga.U_r, gr_pga.gr_coords
        SST, X0 = gr_pga.SST, gr_pga.X0
        r = U_r.shape[1]
    else:
        gr_pga = Gr_PGA(X0, SST.Xstnd, r, verbose=False)
        U_r, T = gr_pga.U_r, gr_pga.gr_coords
    Sigma = gr_pga.Sigma
    SST.gr_coords = T[:r, :]

    P0 = SPD_intrinsicmean(SST.P, verbose=False)
    spd_pga = SPD_PGA(P0, SST.P, 3, verbose=False)
    SST.spd_coords = spd_pga.spd_coords

    SST = sst_approx(SST, X0, U_r, n_jobs=-1)
    rmse_result = sst_rmse(SST, X0, U_r, T)

    dGr = np.sqrt(np.sum(T[:r, :] ** 2, axis=0))
    dSPD = np.sqrt(np.sum(SST.spd_coords ** 2, axis=0))
    dGr_max = max(np.max(dGr), 1e-12)
    dSPD_max = max(np.max(dSPD), 1e-12)
    dProd = np.sqrt((dGr / dGr_max) ** 2 + (dSPD / dSPD_max) ** 2)

    return dict(dProd=dProd, dGr=dGr, dSPD=dSPD, U_r=U_r, X0=X0,
                Sigma=Sigma, spd_coords=SST.spd_coords, err=rmse_result.err,
                r=r, N=len(dProd))


def engine_compute(img_dir, seg_kw, n_re, r, cut):
    from evie.engine import Engine, RunSpec, drive, RunCompleted
    spec = RunSpec.create("g2image", str(img_dir), seg_kw,
                          r=r, n_re=n_re, cut=cut, allow_external=True)
    handle = Engine().start_run(spec)          # thread mode
    term = drive(handle)
    if not isinstance(term, RunCompleted):
        raise RuntimeError(f"engine run did not complete: {term}")
    st = handle.store
    sst = st.get("SST")
    return dict(dProd=sst.dProd, dGr=sst.dGr, dSPD=sst.dSPD,
                U_r=st.get("U_r"), X0=st.get("X0"), Sigma=st.get("Sigma"),
                spd_coords=sst.spd_coords, err=st.get("rmse_result").err,
                r=st.get("r"), N=sst.N)


def _synthetic_dataset(root: Path):
    from PIL import Image
    root.mkdir(parents=True, exist_ok=True)
    shapes = [
        [(60, 60, 30, 20, 0.3), (60, 180, 25, 25, 0.0), (170, 90, 18, 40, 1.0)],
        [(70, 70, 35, 15, 0.8), (160, 160, 28, 28, 0.0), (60, 180, 20, 30, 0.2)],
        [(90, 90, 22, 22, 0.0), (170, 60, 30, 18, 0.5), (60, 170, 24, 24, 0.0)],
    ]
    yy, xx = np.mgrid[0:240, 0:240]
    for k, shs in enumerate(shapes):
        img = np.zeros((240, 240), np.uint8)
        for (cy, cx, ry, rx, rot) in shs:
            c, s = np.cos(rot), np.sin(rot)
            X = (xx - cx) * c + (yy - cy) * s
            Y = -(xx - cx) * s + (yy - cy) * c
            img[(X / rx) ** 2 + (Y / ry) ** 2 <= 1] = 255
        Image.fromarray(img).save(root / f"synthetic_{k:02d}.png")
    return dict(seg_type="mask", scale=0, min_arc=10)


def main():
    ap = argparse.ArgumentParser(description="Engine numerical parity check")
    ap.add_argument("img_dir", nargs="?", default=None)
    ap.add_argument("--r", type=int, default=40)
    ap.add_argument("--n_re", type=int, default=500)
    ap.add_argument("--cut", action="store_true")
    ap.add_argument("--show-source", action="store_true",
                    help="print the historical compute section from git and exit")
    args = ap.parse_args()

    if args.show_source:
        print(f"# historical compute section: git show {PRE_ENGINE_REV}:"
              f"python/evie/workflows/g2_image.py (lines ~99-252)\n")
        src = subprocess.run(
            ["git", "show", f"{PRE_ENGINE_REV}:python/evie/workflows/g2_image.py"],
            cwd=REPO_PY.parent, capture_output=True, text=True).stdout.splitlines()
        print("\n".join(src[98:252]))
        return 0

    from evie.img_seg import SegParams, import_and_segment

    # Resolve dataset + seg params.  A dataset arg uses morph defaults, with
    # the workflow's per-dataset defaults applied when recognized (e.g.
    # battery_images gets its sub_reg via apply_battery_defaults) so real
    # ensembles segment exactly as the CLI would.  Default is a small
    # synthetic set — the orchestration proof is dataset-independent.
    tmp = None
    if args.img_dir:
        img_dir = Path(args.img_dir)
        seg_kw = dict(seg_type="morph", scale=5, min_arc=20)
        try:
            from evie.workflows import apply_battery_defaults
            apply_battery_defaults(str(img_dir), seg_kw)
        except Exception:
            pass
        print(f"[dataset] {img_dir} (real ensembles may take a minute)")
    else:
        tmp = Path(tempfile.mkdtemp(prefix="evie_parity_"))
        import atexit
        import shutil
        atexit.register(shutil.rmtree, tmp, ignore_errors=True)  # never left behind
        seg_kw = _synthetic_dataset(tmp)
        img_dir = tmp
        print(f"[dataset] synthetic: {img_dir}\n"
              f"          (pass a real dir, e.g. data/battery_images, for the "
              f"definitive test)")

    print(f"[params]  r={args.r} n_re={args.n_re} cut={args.cut} seg={seg_kw}\n")

    # Segment ONCE for the reference path (deterministic; engine segments
    # identically from the same dir).
    print("[segment] importing & segmenting for the reference path...")
    bnd, labels, _ = import_and_segment(img_dir, SegParams(**seg_kw))
    print(f"          {len(bnd)} boundaries\n")

    print("[ref]     running the historical primitive sequence...")
    ref = reference_compute(bnd, labels, args.n_re, args.r, args.cut)
    print("[engine]  running evie.engine on the same directory...")
    eng = engine_compute(img_dir, seg_kw, args.n_re, args.r, args.cut)

    if tmp:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)

    # Compare
    print(f"\n[shapes]  ref N={ref['N']}  engine N={eng['N']}  "
          f"| ref r={ref['r']}  engine r={eng['r']}")
    if ref["N"] != eng["N"]:
        print("!! sample counts differ (segmentation mismatch); aborting compare")
        return 2

    keys = ["dProd", "dGr", "dSPD", "U_r", "X0", "Sigma", "spd_coords", "err"]
    all_ok = True
    print(f"\n{'quantity':>8}  {'max|diff|':>12}  {'bit-identical':>13}")
    print("-" * 40)
    for k in keys:
        a, b = np.asarray(ref[k]), np.asarray(eng[k])
        if a.shape != b.shape:
            print(f"{k:>8}  {'shape '+str(a.shape)+' vs '+str(b.shape):>12}  {'NO':>13}")
            all_ok = False
            continue
        exact = np.array_equal(a, b)
        maxd = 0.0 if a.size == 0 else float(np.max(np.abs(a - b)))
        print(f"{k:>8}  {maxd:12.3e}  {('YES' if exact else 'no'):>13}")
        all_ok = all_ok and exact

    print("-" * 40)
    if all_ok:
        print("\nPASS: the engine reproduces the pre-engine pipeline "
              "bit-for-bit.")
        return 0
    print("\nFAIL: differences found. If max|diff| is ~1e-12 the cause is "
          "harmless FP reassociation (e.g. parallel reduction order); if "
          "larger, investigate the runner orchestration.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
