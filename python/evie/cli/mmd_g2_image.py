#!/usr/bin/env python3
"""
mmd_g2_image.py - MMD hypothesis test on image-derived shape boundaries.

This script:
1. Reads image directories (subfolders define ensembles) via import_and_segment
2. Segments boundaries
3. Runs product-manifold MMD two-sample hypothesis tests (shapemmd)
4. Optionally sweeps over Gaussian smoothing scales

Mirrors the MATLAB implementation in matlab/EBC/mmdG2Image.m

Author: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
Python port: Claude Code

Usage:
    python mmd_g2_image.py [--data-path /path/to/battery_images]
"""

import sys
import os
import argparse
import numpy as np
from pathlib import Path

from evie.img_seg import SegParams, import_and_segment
from evie.img_seg.segmentation import SEG_METHODS
from evie.workflows import BATTERY_SUB_REG
from evie.mmd.shapemmd import shapemmd, MMDParams
from evie.utils import setup_paths
from evie.planar_curves import chiral_reference, sst_approx
from evie.plots import plot_sst, plot_segimg, plot_decision, plot_scale_sweep
from evie.terminal import tolerate_unencodable_output

# Optional imports for visualization
try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def main():
    # A file name outside the Windows code page must not crash the run when
    # its output goes to a file (evie.terminal explains).
    tolerate_unencodable_output()
    parser = argparse.ArgumentParser(
        description="MMD hypothesis test on image-derived shape boundaries"
    )
    parser.add_argument(
        '--data-path', type=str, default=None,
        help="Path to image directory with subfolders (e.g. new/ and old/)"
    )
    parser.add_argument(
        '--r', type=int, nargs='+', default=[50],
        help="Reduced dimensionality for PGA, can be multiple values (default: 50)"
    )
    parser.add_argument(
        '--n-re', type=int, nargs='+', default=[500],
        help="Number of landmarks for reparameterization, can be multiple values (default: 500)"
    )
    parser.add_argument(
        '--scale', type=float, default=SegParams.scale,
        help=f"Gaussian smoothing scale (default: {SegParams.scale})"
    )
    parser.add_argument(
        '--min-arc', type=float, default=SegParams.min_arc,
        help=f"Shortest boundary kept, in pixels (default: {SegParams.min_arc}). "
             "Small on purpose, so nothing is discarded before you have seen "
             "it. On the 2048x2048 solar frames that admits many short "
             "contours; raise it (e.g. --min-arc 50) to compare only the "
             "larger structures."
    )
    parser.add_argument(
        '--seg-type', type=str, default='morph', choices=list(SEG_METHODS),
        help="Segmentation method (default: morph). 'morph' is a top-hat, "
             "i.e. a TEXTURE operator, and is right for the solar frames. It "
             "is wrong for bilevel silhouettes such as data/MPEG7, which have "
             "no texture -- it shatters each shape into fragments (174 curves "
             "from 40 images) instead of tracing its one outline. Use 'mask' "
             "there (40 curves from 40 images)."
    )
    parser.add_argument(
        '--keep-border', action='store_true',
        help="Keep shapes touching the image frame, closing them along the "
             "frame edge, instead of discarding them. Needed for data/MPEG7: "
             "9 of the 20 bats run off the frame, so without it the ensembles "
             "arrive as 20 apples against 11 bats -- an imbalance produced by "
             "the shape of the silhouette, which is exactly what the test is "
             "supposed to be measuring."
    )
    parser.add_argument(
        '--groups', type=str, nargs=2, default=None, metavar=('A', 'B'),
        help="The two ensembles (subfolder names) to compare. Required when "
             "the directory holds more than two, or one subfolder beside loose "
             "images; with exactly two subfolders they are used as found."
    )
    parser.add_argument(
        '--alpha', type=float, default=0.01,
        help="Significance level (default: 0.01)"
    )
    parser.add_argument(
        '--shuff', type=int, default=1000,
        help="Number of bootstrap permutations (default: 1000)"
    )
    parser.add_argument(
        '--test', type=str, default='both', choices=['gr', 'spd', 'both'],
        help="Which test to run (default: both)"
    )
    parser.add_argument(
        '--no-plot', action='store_true',
        help="Disable plotting"
    )
    parser.add_argument(
        '--scales', type=float, nargs='+', default=None,
        help="Gaussian smoothing scales for parameter study (e.g. --scales 0 3 5 7 10 15)"
    )
    parser.add_argument(
        '--output', type=str, default=None,
        help="Save results to .npz file"
    )

    args = parser.parse_args()

    # Setup paths
    if args.data_path:
        BAT_DATA = args.data_path
    else:
        DATA_PATH = setup_paths()
        # data/sun_temporal: MMD needs TWO groups, and this holds one EUV
        # channel at two observation times, one subdirectory each.  Same
        # instrument, same channel, different day -- the contrast is physical
        # and its answer genuinely open.  It is what examples/ and notebook 06
        # use, and it matches mmdG2Image.m.
        #
        # MPEG7 (apples vs bats) contrasts by shape CLASS instead, so the
        # answer is knowable -- useful as a fast check that the machinery runs.
        # It is fetched rather than shipped (./scripts/fetch_mpeg7.sh): no
        # license accompanies CE-Shape-1, so we do not redistribute it.
        # It needs two flags, and each one matters:
        #     --data-path data/MPEG7 --seg-type mask --keep-border
        # 'morph' is a top-hat, a TEXTURE operator; these silhouettes are
        # bilevel and have no texture, so it shatters each into fragments
        # (174 curves from 40 images, median arc 75 px) rather than tracing
        # the one outline each image contains.  'mask' gives 40 from 40.
        # Without --keep-border the 9 frame-touching bats vanish,
        # leaving 20 apples against 11 bats.
        #
        # data/sun itself leads the single-dataset demos and holds one image,
        # so it cannot drive a two-sample test.
        #
        # Battery imagery was the previous default and ships again as of
        # 2026-09-13 (NLR cleared it; credit them -- see
        # data/battery_images/README.md).  sun_temporal stays the default
        # because its contrast is physical and its answer genuinely open.  The
        # sub-region crop below still keys on 'battery' in the path, so
        # `--data-path data/battery_images` restores the old behavior exactly.
        BAT_DATA = os.path.join(DATA_PATH, "sun_temporal")

    print("=" * 70)
    print("MMD G2 Image - Product Manifold Shape Hypothesis Testing")
    print("=" * 70)

    # MMD parameters
    params = MMDParams(
        sig=-1,              # median heuristic
        shuff=args.shuff,
        alpha=args.alpha,
        stnd=False,
        test=args.test
    )

    # Image segmentation parameters
    img_params = SegParams(
        seg_type=args.seg_type,
        scale=args.scale,
        min_arc=args.min_arc,
        tol_int=1e-8,
        keep_border=args.keep_border,
        check_criteria=True
    )

    # Grid dimensions
    r_vals = args.r
    nre_vals = args.n_re
    scale_vals = args.scales if args.scales else [args.scale]
    is_sweep = len(scale_vals) > 1

    # Number of tests
    num_tests = 2 if args.test == 'both' else 1
    resp_labels = {
        'gr': ['Grassmannian'], 'spd': ['SPD'],
        'both': ['Grassmannian', 'SPD'],
    }[args.test]

    # Use import_and_segment to load all images; subfolders = ensembles
    if not os.path.isdir(BAT_DATA):
        print(f"\nError: Data directory not found: {BAT_DATA}")
        return 1

    # Set sub-region for battery data
    if 'battery' in BAT_DATA.lower():
        img_params.sub_reg = BATTERY_SUB_REG

    # Every setting the run uses, printed AFTER the ones decided here rather
    # than passed in (the battery crop) -- a run you cannot reproduce from its
    # own log is not much of a result.  The same values are saved with
    # --output.  Note alpha/shuffles here differ from the engine and the
    # dashboard (0.05 / 200); this script favors more permutations.
    print(f"\nParameters:")
    print(f"  data     = {BAT_DATA}")
    print(f"  groups   = {args.groups if args.groups else 'inferred (exactly two subfolders)'}")
    print(f"  seg_type = {img_params.seg_type}, min_arc = {img_params.min_arc}, "
          f"keep_border = {img_params.keep_border}")
    print(f"  sub_reg  = {img_params.sub_reg if img_params.sub_reg else 'none (full frame)'}")
    if is_sweep:
        print(f"  smoothing scales = {scale_vals}")
    else:
        print(f"  smoothing scale  = {args.scale}")
    print(f"  r = {r_vals}, n_re = {nre_vals}")
    print(f"  alpha = {args.alpha}, shuffles = {args.shuff}, test = {args.test}")
    print()

    if is_sweep:
        # ---- Scale sweep mode ----
        return _run_scale_sweep(
            args, BAT_DATA, img_params, params,
            r_vals, nre_vals, scale_vals, num_tests, resp_labels,
        )
    else:
        # ---- Single scale mode ----
        return _run_single_scale(
            args, BAT_DATA, img_params, params,
            r_vals, nre_vals, num_tests, resp_labels,
        )


def _choose_groups(unique_labels, requested):
    """Decide which two ensembles the two-sample test compares.

    Same rules as the engine and matlab/EBC/mmdG2Image.m: an explicit choice
    wins, and two groups are inferred only when exactly two subfolders exist.
    Taking the first two of three would quietly discard the rest, and because
    loose top-level images are labeled 'root', a single subfolder beside stray
    files would become a subfolder-vs-root test.  Either answers a question
    nobody asked, so neither is guessed -- the run stops and says why.
    """
    from evie.img_seg import ROOT_LABEL
    found = ", ".join(unique_labels)
    if requested:
        a, b = requested
        if a == b:
            raise SystemExit("Error: --groups must name two DIFFERENT ensembles.")
        for g in (a, b):
            if g not in unique_labels:
                raise SystemExit(f"Error: unknown ensemble {g!r}. "
                                 f"Ensembles with shapes: {found}.")
        return [a, b]
    if len(unique_labels) < 2:
        raise SystemExit(f"Error: a two-sample test needs 2 ensembles, "
                         f"found {len(unique_labels)}: {found}.")
    if len(unique_labels) > 2:
        raise SystemExit(f"Error: {len(unique_labels)} ensembles found ({found}), "
                         f"but a two-sample test compares exactly two. "
                         f"Choose them with --groups A B.")
    if ROOT_LABEL in unique_labels:
        other = [g for g in unique_labels if g != ROOT_LABEL][0]
        raise SystemExit(f"Error: found one subfolder ({other!r}) plus loose "
                         f"images in the dataset root. That comparison is rarely "
                         f"intended, so it is not assumed -- pass --groups "
                         f"explicitly, or move the loose images into their own "
                         f"subfolder.")
    return list(unique_labels)


def _segment_and_split(data_path, img_params, groups=None):
    """Segment images and split into two ensembles by subfolder label.

    Returns (X1, X2, lbl, bnd, labels, img_info), or None when nothing was
    extracted.  An ambiguous choice of ensembles raises SystemExit.
    """
    print(f"Scanning directory: {data_path}")
    bnd, labels, img_info = import_and_segment(data_path, img_params)

    if len(bnd) == 0:
        print("\nError: No boundaries extracted. Check data path and images.")
        return None

    unique_labels = list(dict.fromkeys(labels))
    lbl = _choose_groups(unique_labels, groups)
    X1 = [bnd[i] for i in range(len(bnd)) if labels[i] == lbl[0]]
    X2 = [bnd[i] for i in range(len(bnd)) if labels[i] == lbl[1]]

    if len(X1) == 0 or len(X2) == 0:
        print("\nError: One or both ensembles have no boundaries.")
        return None

    return X1, X2, lbl, bnd, labels, img_info


def _run_single_scale(args, BAT_DATA, img_params, params,
                      r_vals, nre_vals, num_tests, resp_labels):
    """Run MMD test at a single smoothing scale."""
    result = _segment_and_split(BAT_DATA, img_params, args.groups)
    if result is None:
        return 1
    X1, X2, lbl, bnd, labels, img_info = result

    print(f"\nTotal boundaries: {len(X1)} ({lbl[0]}), {len(X2)} ({lbl[1]})")

    # Visualize segmented images
    if HAS_MATPLOTLIB and not args.no_plot and img_info:
        plot_segimg(img_info, max_plot=6, cmap='gray',
                    sub_reg=img_params.sub_reg)

    # Run MMD hypothesis test
    print("\n" + "=" * 70)
    print("Running MMD Hypothesis Test")
    print("=" * 70)

    MMD, rslt, tThresh, SST1, SST2, X0, U_r, wit1, wit2 = shapemmd(
        r_vals, nre_vals, X1, X2, params, stype='periodic',
        ref_shape=chiral_reference,
    )

    # Print results table
    _print_results(r_vals, nre_vals, MMD, rslt, tThresh, params)

    # Visualization
    if HAS_MATPLOTLIB and not args.no_plot:
        if (SST1 is not None and SST2 is not None
                and X0 is not None and U_r is not None):
            # Scatter plot of distances
            plt.figure(figsize=(10, 8))

            dGr_max = max(np.max(SST1.dGr), np.max(SST2.dGr))
            dSPD_max = max(np.max(SST1.dSPD), np.max(SST2.dSPD))

            dGr1_nml = SST1.dGr / dGr_max if dGr_max > 0 else SST1.dGr
            dGr2_nml = SST2.dGr / dGr_max if dGr_max > 0 else SST2.dGr
            dSPD1_nml = SST1.dSPD / dSPD_max if dSPD_max > 0 else SST1.dSPD
            dSPD2_nml = SST2.dSPD / dSPD_max if dSPD_max > 0 else SST2.dSPD

            plt.scatter(dGr1_nml, dSPD1_nml, c=SST1.dProd, s=50, alpha=0.5,
                        edgecolors='k', label=lbl[0])
            plt.scatter(dGr2_nml, dSPD2_nml, c=SST2.dProd, s=75, alpha=0.7,
                        marker='o', edgecolors='none', linewidths=2, label=lbl[1])
            plt.colorbar(label='Product distance')
            plt.xlabel(r'$d_{Gr}([X_0], [X])$')
            plt.ylabel(r'$d_{SPD}(P_0, P)$')
            plt.legend()
            plt.grid(True)
            plt.axis('equal')
            plt.title('Grassmannian vs SPD Distances')

            # Histogram of product distances
            plt.figure(figsize=(10, 6))
            plt.hist(SST1.dProd, bins=20, alpha=0.5, label=lbl[0], color='blue')
            plt.hist(SST2.dProd, bins=20, alpha=0.5, label=lbl[1], color='red')
            plt.xlabel('Product Distance')
            plt.ylabel('Count')
            plt.legend()
            plt.title('Product Manifold Distance Distribution')

            # Approximate shapes
            print(f"\nComputing SST r = {max(r_vals)} dim. approximations...")
            SST1_approx = sst_approx(SST1, X0, U_r[:, :max(r_vals)])
            SST2_approx = sst_approx(SST2, X0, U_r[:, :max(r_vals)])
            print("Finished computing approximations")

            fig, ax = plt.subplots(figsize=(12, 8))
            plot_sst(SST1_approx, 'prod', ax)
            ax.invert_yaxis()
            ax.set_title(f'{lbl[0]} — ' + r'$d_{Gr \times P}(([X_0], P_0), \cdot)$')

            fig, ax = plt.subplots(figsize=(12, 8))
            plot_sst(SST2_approx, 'prod', ax)
            ax.invert_yaxis()
            ax.set_title(f'{lbl[1]} — ' + r'$d_{Gr \times P}(([X_0], P_0), \cdot)$')

            # Witness function visualization.  shapemmd returns the witness
            # of the last grid cell it tested; witness_cell names that cell.
            if wit1 is not None and wit2 is not None:
                from evie.plots import plot_witness_shapes, plot_witness_hist
                from evie.mmd import witness_cell
                r_w, nre_w = witness_cell(r_vals, nre_vals, rslt)
                cell = {"r": r_w, "n_re": nre_w, "scale": img_params.scale}
                plot_witness_shapes(SST1_approx, SST2_approx, wit1, wit2,
                                    test=args.test, lbl=lbl, cell=cell)
                plot_witness_hist(wit1, wit2, test=args.test, lbl=lbl,
                                  cell=cell)

        # Decision landscape (requires grid >= 2x2)
        has_grid = len(r_vals) >= 2 and len(nre_vals) >= 2
        if has_grid:
            print("\nGenerating decision landscape...")
            plot_decision(
                np.array(r_vals), np.array(nre_vals),
                MMD, rslt,
                version=f'scale={args.scale}',
                response_labels=resp_labels,
            )

        plt.show()

    # Save results
    if args.output:
        save_dict = {
            'r_vals': np.array(r_vals), 'nre_vals': np.array(nre_vals),
            'scale_vals': np.array([args.scale]),
            'alpha': args.alpha, 'shuff': args.shuff,
            'MMD': MMD, 'rslt': rslt, 'tThresh': tThresh,
            **_run_record(args, BAT_DATA, img_params, lbl),
        }
        np.savez_compressed(args.output, **save_dict)
        print(f"\nResults saved to {args.output}")

    return 0


def _run_scale_sweep(args, BAT_DATA, img_params, params,
                     r_vals, nre_vals, scale_vals, num_tests, resp_labels):
    """Run MMD test across multiple Gaussian smoothing scales."""
    n_scales = len(scale_vals)
    n_r = len(r_vals)
    n_nre = len(nre_vals)
    has_grid = n_r >= 2 and n_nre >= 2

    # Preallocate 4D arrays
    MMD_all = np.full((n_scales, n_r, n_nre, num_tests), np.nan)
    rslt_all = np.full_like(MMD_all, np.nan)
    tThresh_all = np.full_like(MMD_all, np.nan)
    Nshp = np.zeros((n_scales, 2), dtype=int)
    lbl = []                 # set by the first scale that segments

    print("=" * 70)
    print("MMD G2 Image - Scale Sweep Parameter Study")
    print("=" * 70)
    print(f"  Scales: {scale_vals}")
    print(f"  Grid: {n_r} r-values x {n_nre} n_re-values x {n_scales} scales")
    print()

    for i_s, scale in enumerate(scale_vals):
        print(f"\n{'='*70}")
        print(f"  Scale = {scale} ({i_s+1}/{n_scales})")
        print(f"{'='*70}")

        img_params.scale = scale
        result = _segment_and_split(BAT_DATA, img_params, args.groups)
        if result is None:
            print(f"  WARNING: Skipping scale={scale} (segmentation failed)")
            continue
        X1, X2, lbl, bnd, labels, img_info = result
        Nshp[i_s] = [len(X1), len(X2)]
        print(f"  Boundaries: {len(X1)} ({lbl[0]}), {len(X2)} ({lbl[1]})")

        # Run shapemmd over (r, n_re) grid
        MMD, rslt, tThresh, SST1, SST2, X0, U_r, wit1, wit2 = shapemmd(
            r_vals, nre_vals, X1, X2, params, stype='periodic',
            ref_shape=chiral_reference,
        )

        # Store into 4D arrays
        MMD_all[i_s] = MMD
        rslt_all[i_s] = rslt
        tThresh_all[i_s] = tThresh

    print(f"\n{'='*70}")
    print("Scale Sweep Complete!")
    print(f"{'='*70}")

    # Print per-scale summary
    for i_s, scale in enumerate(scale_vals):
        n1, n2 = Nshp[i_s]
        if n1 == 0 and n2 == 0:
            print(f"  scale={scale:5.1f}: SKIPPED")
            continue
        for t_idx, t_label in enumerate(resp_labels):
            if t_idx < num_tests:
                sl = rslt_all[i_s, :, :, t_idx]
                n_rej = int(np.nansum(sl == 0))
                n_tot = int(np.sum(~np.isnan(sl)))
                print(f"  scale={scale:5.1f}: {n1}+{n2} shapes, "
                      f"{t_label} {n_rej}/{n_tot} rejections")

    # Visualization
    if HAS_MATPLOTLIB and not args.no_plot and has_grid:
        for t_idx in range(num_tests):
            t_label = resp_labels[t_idx]
            figs = plot_scale_sweep(
                np.array(scale_vals), np.array(r_vals), np.array(nre_vals),
                MMD_all[:, :, :, t_idx], rslt_all[:, :, :, t_idx],
                test_type=t_label.split()[0].lower(),
                Nshp=Nshp,
            )
            if figs:
                figs[0].suptitle(f'{t_label} Contour Overview', fontsize=14)
                figs[-1].suptitle(f'{t_label} MMD Scale Sweep', fontsize=14)

        plt.show()

    # Save results.  Anchored off setup_paths() rather than counting .parent
    # hops from __file__: this module's depth in the package is not a fact the
    # output location should depend on, and setup_paths is already the single
    # place the repository root is resolved.
    _results = Path(setup_paths()).parent / "results"
    _results.mkdir(parents=True, exist_ok=True)
    save_path = args.output or str(_results / 'mmd_g2_image_scale_sweep.npz')
    save_dict = {
        'r_vals': np.array(r_vals), 'nre_vals': np.array(nre_vals),
        'scale_vals': np.array(scale_vals),
        'alpha': args.alpha, 'shuff': args.shuff,
        'MMD_all': MMD_all, 'rslt_all': rslt_all,
        'tThresh_all': tThresh_all, 'Nshp': Nshp,
        **_run_record(args, BAT_DATA, img_params, lbl),
    }
    np.savez_compressed(save_path, **save_dict)
    print(f"\nResults saved to {save_path}")

    return 0


def _run_record(args, data_path, img_params, lbl):
    """The inputs that, with the grid, reproduce a saved result."""
    return {
        'data_path': str(data_path),
        'groups': np.array([str(g) for g in lbl]),
        'seg_type': img_params.seg_type,
        'min_arc': img_params.min_arc,
        'keep_border': img_params.keep_border,
        'sub_reg': np.array(img_params.sub_reg if img_params.sub_reg else []),
        'test': args.test,
    }


def _print_results(r_vals, nre_vals, MMD, rslt, tThresh, params):
    """Print MMD test results as a formatted table.

    Parameters
    ----------
    r_vals, nre_vals : list of int
        Grid dimensions.
    MMD : ndarray, shape (n_r, n_nre, n_tests)
        MMD statistics.
    rslt : ndarray, same shape as MMD
        Decision outcomes (1 = fail to reject H0, 0 = reject H0).
    tThresh : ndarray, same shape as MMD
        p-values / thresholds.
    params : MMDParams
        Parameters (uses ``.test`` for label selection).
    """
    num_tests = 2 if params.test == 'both' else 1
    labels = {
        'gr': ['Grassmannian'], 'spd': ['SPD'],
        'both': ['Grassmannian', 'SPD'],
    }[params.test]

    for t_idx in range(num_tests):
        t_label = labels[t_idx]
        print(f"\n--- {t_label} ---")
        for i_r, r_val in enumerate(r_vals):
            for i_n, nre_val in enumerate(nre_vals):
                stat = MMD[i_r, i_n, t_idx]
                pval = tThresh[i_r, i_n, t_idx]
                r_val_rslt = rslt[i_r, i_n, t_idx]
                if np.isnan(stat):
                    print(f"  r={r_val:4d}, n_re={nre_val:5d}: n/a (infeasible)")
                else:
                    decision = 'Fail to reject H0' if r_val_rslt == 1 else 'REJECT H0'
                    print(f"  r={r_val:4d}, n_re={nre_val:5d}: "
                          f"MMD={stat:.6f}, p={pval:.4f} -> {decision}")


if __name__ == "__main__":
    sys.exit(main())
