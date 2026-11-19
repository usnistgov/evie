"""
Rank a folder of EBSD scans by the integral Betti score.

Walks a directory of ``.ctf`` / ``.ang`` files, runs each through grain
reconstruction -> SST -> two-parameter bifiltration, reduces each scan's
beta_1 count surface to one scalar with ``evie.tda.betti_integral_score``, and
writes a CSV ordered by that score.

WHY TWO STAGES
--------------
The score is a double integral over an (epsilon, sublevel) domain.  Comparing
two scans is only meaningful if that domain is the SAME for both, and both axes
default to per-scan quantities:

  * ``eps``  defaults to the 95th percentile of the scan's OWN centroid
    pairwise distances;
  * ``lvls`` defaults to percentiles of the scan's OWN dProd.

Scored with defaults, two scans are integrals over different domains and
ranking them against each other is meaningless.  So stage A computes and
caches the per-scan geometry, stage B derives ONE shared grid from all of them
and scores every scan on it.

Stage A is the expensive half (~5-30 s/scan) and its results are cached to
``.npz``, so stage B can be re-run with different grids or cutoffs for free.

TRUNCATION
----------
A scan whose surface has not turned over inside the epsilon window has a score
that is only a LOWER BOUND.  Those rows are flagged ``converged=False`` and the
run prints a warning.  Do not rank across a mix of converged and unconverged
scans without saying so.

Usage
-----
    python scripts/rank_ebsd_betti.py data/ice_ebsd --out ranked.csv
    python scripts/rank_ebsd_betti.py data/ebsd --max-filtration 500 --r 100
    python scripts/rank_ebsd_betti.py data/ebsd --stage b   # re-score from cache

Requires the [tda] and [ebsd] extras:
    pip install -e "python/[tda,ebsd]"

Author: Claude Code
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

try:                                    # Windows consoles default to cp1252
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

REPO_PY = Path(__file__).resolve().parents[1]          # .../TDA-SST/python
if str(REPO_PY) not in sys.path:
    sys.path.insert(0, str(REPO_PY))


# ---------------------------------------------------------------------------
# Stage A -- per-scan geometry (expensive, cached)
# ---------------------------------------------------------------------------

def _scan_geometry(path, args):
    """One scan -> (centroids in physical units, dProd per grain).

    Mirrors notebook 07 step-for-step; see that notebook for the narrative.
    """
    from evie.ebsd import load_ebsd, reconstruct_grains, grain_boundaries
    from evie.ebsd.grains import EBSDParams
    from evie.img_seg import SegParams
    from evie.planar_curves import srqd, polygon_centroid
    from evie.grassmannian import Gr_intrinsicmean, Gr_PGA
    from evie.spd import SPD_intrinsicmean, SPD_PGA

    omap = load_ebsd(path)
    grains = reconstruct_grains(omap, EBSDParams(
        misorientation_threshold=args.misorientation,
        min_pixels=args.min_pixels,
    ))
    boundaries = grain_boundaries(
        grains, SegParams(scale=args.scale, min_arc=args.min_arc))
    if len(boundaries) < args.min_grains:
        raise ValueError(
            f"only {len(boundaries)} usable grain curves (need >= "
            f"{args.min_grains}); the scan may be mostly unindexed"
        )

    # grain_boundaries returns PIXEL coordinates; omap.step is (dy, dx).  Scale
    # each axis by its own step -- hex .ang grids routinely have
    # YStep = XStep*sqrt(3)/2 and a single factor would stretch y.
    dy, dx = omap.step
    scale = np.array([dx, dy])
    centroids = np.array([polygon_centroid(b) for b in boundaries]) * scale

    # SST: Grassmannian shape + SPD scaling -> product distance per grain.
    sst = srqd(boundaries, n_re=args.n_re, stype="periodic",
               n_jobs=args.jobs, verbose=False)
    X0 = Gr_intrinsicmean(sst.Xstnd, verbose=False)
    gr_pga = Gr_PGA(X0, sst.Xstnd, args.r, verbose=False)
    dGr = np.sqrt(np.sum(gr_pga.gr_coords ** 2, axis=0))

    # SPD factor runs at the FULL d(d+1)/2, not at r -- a 3-D tangent space has
    # no nuisance modes to drop.  Matches sst_tPCA.m, which passes spd_dim.
    P0 = SPD_intrinsicmean(sst.P, verbose=False)
    d = sst.P.shape[0]
    spd_pga = SPD_PGA(P0, sst.P, d * (d + 1) // 2, verbose=False)
    dSPD = np.sqrt(np.sum(spd_pga.spd_coords ** 2, axis=0))

    # Same normalization as engine/runner.py:296 and g2_image.py.  dProd is
    # per-scan normalized, which is what makes a SHARED lvls grid meaningful.
    dProd = np.sqrt(
        (dGr / max(np.max(dGr), 1e-12)) ** 2 + (dSPD / max(np.max(dSPD), 1e-12)) ** 2
    )
    return centroids, dProd


def _cache_path(cache_dir, path):
    return Path(cache_dir) / f"{Path(path).stem}.npz"


def run_stage_a(pairs, args):
    """Compute (or load) per-scan geometry.  Returns {name: (centroids, dProd)}."""
    cache_dir = Path(args.cache)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out, failures = {}, []

    for i, (path, _label) in enumerate(pairs, 1):
        name = Path(path).name
        cp = _cache_path(cache_dir, path)
        if cp.exists() and not args.refresh:
            z = np.load(cp)
            out[name] = (z["centroids"], z["dProd"])
            print(f"  [{i}/{len(pairs)}] {name}: cached "
                  f"({len(z['dProd'])} grains)")
            continue
        t0 = time.time()
        try:
            centroids, dProd = _scan_geometry(path, args)
        except Exception as exc:                    # one bad scan must not
            failures.append((name, str(exc)))       # abort a long batch
            print(f"  [{i}/{len(pairs)}] {name}: FAILED -- {exc}")
            continue
        np.savez_compressed(cp, centroids=centroids, dProd=dProd)
        out[name] = (centroids, dProd)
        print(f"  [{i}/{len(pairs)}] {name}: {len(dProd)} grains "
              f"({time.time() - t0:.1f}s)")

    return out, failures


# ---------------------------------------------------------------------------
# Stage B -- shared grid, score (cheap)
# ---------------------------------------------------------------------------

def nn_spacing(centroids):
    """Median nearest-neighbor centroid distance -- the scan's grain scale."""
    from scipy.spatial import cKDTree
    # k=2: the nearest neighbor of a point is itself at distance 0.
    d, _ = cKDTree(centroids).query(centroids, k=2)
    return float(np.median(d[:, 1]))


def _shared_grids(geom, args):
    """One eps grid and one lvls grid valid for every scan.

    THE LENGTH SCALE IS NORMALIZED PER SCAN, and that is load-bearing.

    An absolute epsilon window cannot compare scans whose grains differ in
    size.  On the two shipped ice scans the median nearest-neighbor centroid
    spacing is 46 um and 308 um -- 6.7x apart.  A 300 um window resolves the
    first scan's neighborhood structure and is BELOW ONE GRAIN SPACING for the
    second; a window suited to the second (~1850 um) makes the first scan's
    Rips complex enormous and washes its structure out.  Deriving the window
    from raw pairwise distances is worse still: the 95th percentile is ~20000
    um, essentially the map extent, where a dimension-2 Rips complex on ~1800
    points has order 1e9 triangles and does not terminate.

    So each scan's centroids are divided by its own grain spacing and epsilon
    is measured in **grain spacings**, not micrometers.  Combined with dProd
    (already per-scan normalized), both axes of the surface are dimensionless
    and the double integral is genuinely comparable across scans.

    ``--absolute`` opts out and keeps micrometers, for a set of scans already
    known to share a grain scale.
    """
    scales = {name: (1.0 if args.absolute else nn_spacing(c))
              for name, (c, _) in geom.items()}

    if args.max_filtration is not None:
        max_filt = float(args.max_filtration)
    else:
        # Default ceiling in grain spacings.  6 reproduces the notebook's
        # 300 um on PIL176 (median spacing 46.2 um -> 300/46.2 = 6.5).
        max_filt = float(args.nn_multiple)
        if args.absolute:
            max_filt = float(args.nn_multiple) * max(
                nn_spacing(c) for c, _ in geom.values())

    pooled = np.concatenate([d for _, d in geom.values()])
    lvls = np.linspace(
        np.percentile(pooled, args.percentile_lo * 100),
        np.percentile(pooled, args.percentile_hi * 100),
        args.n_lvls,
    )
    eps = np.linspace(0.0, max_filt, args.n_eps)
    return eps, lvls, scales


def run_stage_b(geom, args):
    from evie.tda import betti_count_surface, betti_integral_score

    eps, lvls, scales = _shared_grids(geom, args)
    unit = "um" if args.absolute else "grain spacings"
    print(f"\nShared grid: eps 0 -> {eps[-1]:.3g} {unit} ({args.n_eps} pts), "
          f"lvls {lvls[0]:.4f} -> {lvls[-1]:.4f} ({args.n_lvls} pts)")
    if not args.absolute:
        for name, s in scales.items():
            print(f"  {name}: grain spacing {s:.1f} um "
                  f"-> window {eps[-1] * s:.0f} um")

    rows = []
    for name, (centroids, dProd) in geom.items():
        bifilt = betti_count_surface(
            centroids / scales[name], dProd,
            eps=eps, lvls=lvls, drop_infinite=False,
        )
        sc = betti_integral_score(bifilt, min_persistence=args.min_persistence)
        rows.append({
            "file": name,
            "n_grains": len(dProd),
            "grain_spacing_um": scales[name],
            "score": sc.score,
            "peak_eps": sc.peak_eps,
            "peak_lvl": sc.peak_lvl,
            "converged": sc.converged,
            "n_infinite": sc.n_infinite,
        })
    rows.sort(key=lambda r: r["score"], reverse=True)
    return rows, eps, lvls


# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data_dir", help="directory of .ctf / .ang scans")
    p.add_argument("--out", default="ranked_betti.csv", help="output CSV path")
    p.add_argument("--cache", default=None,
                   help="stage-A cache dir (default: <data_dir>/.betti_cache)")
    p.add_argument("--stage", choices=["a", "b", "ab"], default="ab",
                   help="'a' geometry only, 'b' score from cache, 'ab' both")
    p.add_argument("--refresh", action="store_true",
                   help="recompute stage A even when cached")
    # SST
    p.add_argument("--n-re", type=int, default=500, help="SRQD resample count")
    p.add_argument("--r", type=int, default=150, help="Grassmannian PGA rank")
    p.add_argument("--jobs", type=int, default=-1, help="SRQD workers")
    # segmentation / reconstruction
    p.add_argument("--misorientation", type=float, default=10.0,
                   help="grain boundary threshold, degrees")
    p.add_argument("--min-pixels", type=int, default=10)
    p.add_argument("--min-arc", type=float, default=5.0)
    # 3.0 was SegParams' default when this ranking was computed and reported;
    # stated here so the global default moving (to 2.0) cannot change it.
    p.add_argument("--scale", type=float, default=3.0,
                   help="Gaussian smoothing scale for grain boundaries")
    p.add_argument("--min-grains", type=int, default=20,
                   help="skip a scan with fewer usable grain curves")
    # bifiltration / score
    p.add_argument("--n-lvls", type=int, default=12)
    p.add_argument("--n-eps", type=int, default=50)
    p.add_argument("--percentile-lo", type=float, default=0.05)
    p.add_argument("--percentile-hi", type=float, default=0.50)
    p.add_argument("--nn-multiple", type=float, default=6.0,
                   help="eps ceiling in grain spacings (default 6, which "
                        "reproduces the notebook's 300 um on PIL176)")
    p.add_argument("--absolute", action="store_true",
                   help="keep micrometres instead of normalising each scan by "
                        "its grain spacing. Only valid when every scan shares "
                        "a grain scale -- otherwise the scores are not "
                        "comparable. See _shared_grids.")
    p.add_argument("--max-filtration", type=float, default=None,
                   help="force the eps ceiling (grain spacings, or um with "
                        "--absolute) instead of deriving it")
    p.add_argument("--min-persistence", type=float, default=0.0,
                   help="drop H1 bars shorter than this before counting")
    args = p.parse_args()

    from evie.img_seg.image_io import _discover_file_label_pairs
    from evie.ebsd.io import EBSD_EXTS

    data_dir = Path(args.data_dir)
    if args.cache is None:
        args.cache = data_dir / ".betti_cache"

    pairs = [(pp, ll) for pp, ll in _discover_file_label_pairs(data_dir)
             if Path(pp).suffix.lower() in EBSD_EXTS]
    if not pairs:
        print(f"No .ctf/.ang files under {data_dir}", file=sys.stderr)
        return 1
    print(f"Found {len(pairs)} EBSD scan(s) under {data_dir}\n")

    print("Stage A -- grain reconstruction + SST")
    geom, failures = run_stage_a(pairs, args)
    if not geom:
        print("No scan produced usable geometry.", file=sys.stderr)
        return 1
    if args.stage == "a":
        print(f"\nStage A complete; cache in {args.cache}")
        return 0

    rows, eps, lvls = run_stage_b(geom, args)

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "n_grains", "grain_spacing_um", "score",
                    "peak_eps", "peak_lvl", "converged", "n_infinite"])
        for r in rows:
            w.writerow([r["file"], r["n_grains"],
                        f"{r['grain_spacing_um']:.3f}", f"{r['score']:.6f}",
                        f"{r['peak_eps']:.6f}", f"{r['peak_lvl']:.6f}",
                        r["converged"], r["n_infinite"]])

    print(f"\n{'file':<38} {'grains':>7} {'spacing':>9} {'score':>12} "
          f"{'peak_eps':>9} conv")
    for r in rows:
        print(f"{r['file']:<38} {r['n_grains']:>7} "
              f"{r['grain_spacing_um']:>9.1f} {r['score']:>12.4f} "
              f"{r['peak_eps']:>9.2f} {'yes' if r['converged'] else 'NO'}")
    print(f"\nWrote {args.out}")

    unconverged = [r["file"] for r in rows if not r["converged"]]
    if unconverged:
        print(
            "\n*** WARNING: the beta_1 surface never turned over for "
            f"{len(unconverged)} scan(s):\n    " + "\n    ".join(unconverged) +
            "\n    Their peak sits on the last eps grid point, so each score is "
            "a LOWER BOUND\n    and the ranking against them is not "
            "trustworthy. Re-run with a larger\n    --max-filtration until "
            "every row reports converged=yes.",
            file=sys.stderr,
        )
    if failures:
        print(f"\n{len(failures)} scan(s) failed and are absent from the "
              "ranking:", file=sys.stderr)
        for name, err in failures:
            print(f"    {name}: {err}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
