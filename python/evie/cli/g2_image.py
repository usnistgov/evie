#!/usr/bin/env python3
"""
g2_image.py - Image-based shape analysis pipeline.

This script:
1. Reads grayscale or color images and segments shapes
2. Extracts boundaries via grey_seg or import_and_segment
3. Applies Square-Root Quadrature Decomposition (SRQD)
4. Performs Grassmannian and SPD Principal Geodesic Analyses (PGA)
5. Visualizes shape distances, clustering, and reconstruction errors

Mirrors the MATLAB implementation in matlab/G2Image.m

Author: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
Python port: Claude Code

Usage:
    python g2_image.py [--img-dir /path/to/images] [--r 40] [--n-re 500]
    python g2_image.py [--image /path/to/single.tif] [--r 40] [--n-re 500]
"""

import sys
import os
import argparse
import numpy as np

# Core SST modules
from evie.planar_curves import srqd, SSTResult, sst_approx, sst_rmse, chiral_reference
from evie.grassmannian import Gr_intrinsicmean, Gr_PGA
from evie.spd import SPD_intrinsicmean, SPD_PGA
from evie.img_seg import grey_seg, SegParams, load_image, import_and_segment
from evie.workflows import BATTERY_SUB_REG
from evie.plots import plot_sst, plot_segimg
from evie.utils import setup_paths
from evie.terminal import tolerate_unencodable_output

# Optional imports for visualization
try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

try:
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.stats import gaussian_kde
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


def main():
    # A file name outside the Windows code page must not crash the run when
    # its output goes to a file (evie.terminal explains).
    tolerate_unencodable_output()
    parser = argparse.ArgumentParser(
        description="Image-based shape analysis pipeline (G2Image)"
    )
    parser.add_argument(
        '--data-path', type=str, default=None,
        help="Path to data directory"
    )
    parser.add_argument(
        '--img-dir', type=str, default=None,
        help="Path to image directory (directory mode via import_and_segment)"
    )
    parser.add_argument(
        '--image', type=str, default=None,
        help="Path to specific image file (single-file mode)"
    )
    parser.add_argument(
        '--r', type=int, default=40,
        help="Reduced dimensionality for PGA (default: 40)"
    )
    parser.add_argument(
        '--n-re', type=int, default=500,
        help="Number of landmarks for reparameterization (default: 500)"
    )
    parser.add_argument(
        '--scale', type=float, default=SegParams.scale,
        help=f"Gaussian smoothing scale (default: {SegParams.scale})"
    )
    parser.add_argument(
        '--min-arc', type=float, default=SegParams.min_arc,
        help=f"Minimum arc length for filtering (default: {SegParams.min_arc})"
    )
    parser.add_argument(
        '--cut', action='store_true',
        help="Enable cut locus handling (remove outliers beyond pi/4)"
    )
    parser.add_argument(
        '--seg-type', type=str, default='morph',
        choices=['morph', 'watershed', 'adapt', 'edge', 'mask'],
        help="Segmentation method (default: morph)"
    )
    parser.add_argument(
        '--no-plot', action='store_true',
        help="Disable plotting"
    )
    parser.add_argument(
        '--save-results', type=str, default=None,
        help="Path to save SST results as .npz file"
    )

    args = parser.parse_args()

    # Setup paths
    if args.data_path:
        DATA_PATH = args.data_path
    else:
        DATA_PATH = setup_paths()

    print("=" * 70)
    print("G2Image - Image-based Shape Analysis Pipeline")
    print("=" * 70)

    # Parameters
    r = args.r
    n_re = args.n_re
    CUT = args.cut

    print(f"\nParameters:")
    print(f"  r = {r}, n_re = {n_re}")
    print(f"  scale = {args.scale}, min_arc = {args.min_arc}")
    print(f"  seg_type = {args.seg_type}")
    print(f"  cut_locus = {CUT}")

    # Image and spline parameters
    img_params = SegParams(
        seg_type=args.seg_type,
        scale=args.scale,
        min_arc=args.min_arc,
        tol_int=1e-8,
        check_criteria=True
    )
    stype = 'periodic'  # Spline type for reparameterization

    # Reference shape: a fixed template with no rotational or mirror symmetry.
    # Never a circle.  Shifting a circle's landmarks only rotates it, so every
    # seam ties and rounding picks one; and a circle is its own mirror image,
    # so the direction of traversal ties as well.
    ref_shp = chiral_reference(n_re)

    # ---- Load images ----
    img_info = None  # will be set if directory mode is used

    if args.img_dir:
        # Directory mode via import_and_segment
        img_dir = args.img_dir
        if not os.path.isdir(img_dir):
            print(f"\nError: Image directory not found: {img_dir}")
            return 1

        # Set sub-region for battery data
        if 'battery' in img_dir.lower():
            img_params.sub_reg = BATTERY_SUB_REG

        print(f"\nScanning directory: {img_dir}")
        bnd, labels, img_info = import_and_segment(img_dir, img_params)
        N = len(bnd)

        if N == 0:
            print("\nError: No shapes extracted.")
            return 1

        # Visualize segmented images
        if HAS_MATPLOTLIB and not args.no_plot and img_info:
            plot_segimg(img_info, max_plot=6, cmap='gray',
                        sub_reg=img_params.sub_reg)

    elif args.image:
        # Single-file mode (legacy)
        img_file = args.image
        if not os.path.exists(img_file):
            print(f"\nError: Image file not found: {img_file}")
            return 1

        print(f"\nLoading image: {img_file}")
        img = load_image(img_file)
        print(f"  Image shape: {img.shape}")

        if 'battery' in img_file.lower() or 'new_' in img_file.lower() or 'old_' in img_file.lower():
            img_params.sub_reg = BATTERY_SUB_REG

        print("\nSegmenting image...")
        bnd, dx, dy = grey_seg(img, img_params)
        labels = None
        N = len(bnd)
        print(f"Extracted {N} shapes")

        if N == 0:
            print("\nError: No shapes extracted. Try adjusting segmentation parameters.")
            return 1

        # Visualize image and extracted boundaries
        if HAS_MATPLOTLIB and not args.no_plot:
            fig, ax = plt.subplots(figsize=(12, 8))
            ax.imshow(img, cmap='gray')
            for i, b in enumerate(bnd):
                ax.plot(b[:, 0] - dx, b[:, 1] - dy, 'w-', linewidth=0.5)
            ax.set_aspect('equal')
            ax.axis('off')
            ax.set_title(f'Extracted {N} boundaries')
            plt.tight_layout()

    else:
        # Default: the solar image.  One file, hundreds of boundary curves at
        # the default scale -- a real ensemble from a single input, which makes it
        # the shortest path to a meaningful first run.  Matches G2Image.m.
        #
        # Battery imagery was the previous default. It ships again as of
        # 2026-09-13 (NLR cleared it; credit them -- see
        # data/battery_images/README.md), but data/sun stays the default: one
        # solar frame yields a whole ensemble, which is a shorter first run than
        # a two-group SEM set that wants a sub-region crop to be meaningful.
        img_dir = os.path.join(DATA_PATH, "sun")
        if not os.path.isdir(img_dir):
            # Fallback to legacy single-file. The subdirectory is "new", the
            # ensemble label -- "glaws" was a path from an older layout and had
            # not existed for some time, so this fallback could never fire.
            img_file = os.path.join(DATA_PATH, "battery_images", "new", "new_0.tif")
            if not os.path.exists(img_file):
                print(f"\nError: No images found. Specify --img-dir or --image")
                return 1

            print(f"\nLoading image: {img_file}")
            img = load_image(img_file)
            img_params.sub_reg = BATTERY_SUB_REG
            bnd, dx, dy = grey_seg(img, img_params)
            labels = None
            N = len(bnd)

            if HAS_MATPLOTLIB and not args.no_plot:
                fig, ax = plt.subplots(figsize=(12, 8))
                ax.imshow(img, cmap='gray')
                for b in bnd:
                    ax.plot(b[:, 0] - dx, b[:, 1] - dy, 'w-', linewidth=0.5)
                ax.set_aspect('equal')
                ax.axis('off')
                ax.set_title(f'Extracted {N} boundaries')
                plt.tight_layout()
        else:
            # No sub_reg: the solar frame is analyzed whole, as in G2Image.m.
            # The battery crop used to be applied here too, left over from when
            # battery imagery was the default, so the default run silently
            # analyzed a 700x1000 corner of the 2048x2048 frame.
            bnd, labels, img_info = import_and_segment(img_dir, img_params)
            N = len(bnd)

            if HAS_MATPLOTLIB and not args.no_plot and img_info:
                plot_segimg(img_info, max_plot=6, cmap='gray',
                            sub_reg=img_params.sub_reg)

    if N == 0:
        print("\nError: No shapes extracted.")
        return 1

    # Report what was actually used.  Some settings are decided above rather
    # than passed in (the sub-region crop for battery imagery), and a run you
    # cannot reproduce from its own log is not much of a result.
    _print_effective_seg(img_params, N)

    # Square-root Quadrature Decomposition
    print("\nComputing SRQD...")
    srqd_result = srqd(bnd, n_re, stype, ref_shp, n_jobs=-1, verbose=True)

    # Check dimensionality
    if r > N:
        print(f"WARNING: selected dimensionality exceeds number of samples... reducing to {int(0.9*N)}")
        r = int(0.9 * N)

    # Build SST structure
    SST = SSTResult(
        Xre=srqd_result.Xre,
        b=srqd_result.b,
        Xstnd=srqd_result.Xstnd,
        P=srqd_result.P,
        evals=srqd_result.evals,
        labels=labels,
    )

    # Plot eigenvalues
    if HAS_MATPLOTLIB and not args.no_plot:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.loglog(SST.evals[:, 0], SST.evals[:, 1], 'o', markersize=5)
        emin, emax = np.min(SST.evals[:, 0]), np.max(SST.evals[:, 0])
        ax.loglog([emin, emax], [emin, emax], 'k-', linewidth=2)
        ax.set_xlabel(r'$\lambda_1$')
        ax.set_ylabel(r'$\lambda_2$')
        ax.set_title('Shape Eigenvalues')
        ax.grid(True, which='both', linestyle='--', alpha=0.5)

    # Grassmannian statistics with optional cut-locus removal
    print("\nRunning Gr(n,2) Principal Geodesic Analysis...")
    X0 = Gr_intrinsicmean(SST.Xstnd, verbose=True)

    if CUT:
        # Use dual-mode Gr_PGA with SST + cut-locus removal
        gr_pga = Gr_PGA(X0, SST, r, verbose=True, cut=True)
        U_r = gr_pga.U_r
        T = gr_pga.gr_coords
        SST = gr_pga.SST   # pruned SST
        X0 = gr_pga.X0     # updated mean
        r = U_r.shape[1]
        N = SST.N
        print(f"Finished Grassmannian PGA with r={r} components (after cut-locus)")
    else:
        gr_pga = Gr_PGA(X0, SST.Xstnd, r, verbose=True)
        U_r = gr_pga.U_r
        T = gr_pga.gr_coords
        print(f"Finished Grassmannian PGA with r={r} components")

    # Assign Grassmannian coordinates
    SST.gr_coords = T[:r, :]
    N = SST.N

    # SPD statistics
    print("\nRunning SPD Principal Geodesic Analysis...")
    P0 = SPD_intrinsicmean(SST.P, verbose=True)
    spd_pga = SPD_PGA(P0, SST.P, 3, verbose=True)
    S = spd_pga.spd_coords
    print("Finished SPD PGA")

    # Assign SPD coordinates
    SST.spd_coords = S

    # Approximate shapes with r-dim
    print(f"\nComputing SST r = {r} dim. approximations...")
    SST = sst_approx(SST, X0, U_r, n_jobs=-1)
    print("Finished computing approximations")

    # Compute distances.  These are radii in the RETAINED PGA model, not full
    # manifold distances -- deliberately: selecting r is the claim that the
    # retained modes carry the structure, so the radius follows that selection
    # rather than the full ambient tangent.  The SPD factor runs at full
    # d(d+1)/2 (no nuisance modes to drop), so there the two coincide.  For the
    # full manifold distance -- e.g. the cut-locus test, whose pi/4 threshold
    # belongs to Gr(p,n) and must not depend on r -- use Gr_PGA(...).dist.
    dGr = np.sqrt(np.sum(T[:r, :]**2, axis=0))
    dSPD = np.sqrt(np.sum(S**2, axis=0))

    # Product metric
    dGr_max = np.max(dGr) if np.max(dGr) > 0 else 1
    dSPD_max = np.max(dSPD) if np.max(dSPD) > 0 else 1
    dProd = np.sqrt((dGr/dGr_max)**2 + (dSPD/dSPD_max)**2)

    # Assign distances
    SST.dGr = dGr
    SST.dSPD = dSPD
    SST.dProd = dProd

    # Visualization
    if HAS_MATPLOTLIB and not args.no_plot:
        # Product distance histogram
        fig, ax = plt.subplots(figsize=(10, 6))
        if HAS_SCIPY:
            n_bins = min(100, N // 2)
            ax.hist(dProd, bins=n_bins, density=True, alpha=0.5, color='blue')
            if N > 10:
                kde = gaussian_kde(dProd)
                x_kde = np.linspace(dProd.min(), dProd.max(), 200)
                ax.plot(x_kde, kde(x_kde), 'k-', linewidth=2)
        else:
            ax.hist(dProd, bins=min(100, N // 2), alpha=0.7)
        ax.set_xlabel(r'$d_{Gr \times S^2_{++}}(([X_0], P_0), \cdot)$')
        ax.set_ylabel('Density')
        ax.set_title('Product Manifold Distance Distribution')

        # Scatter plot: dGr vs dSPD
        fig, ax = plt.subplots(figsize=(10, 8))
        sc = ax.scatter(dGr/dGr_max, dSPD/dSPD_max, c=dProd, s=50, alpha=0.7, cmap='viridis')
        plt.colorbar(sc, label='Product distance')
        ax.set_xlabel(r'$d_{Gr}([X_0], [X])$')
        ax.set_ylabel(r'$d_{S^2_{++}}(P_0, P)$')
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_title('Grassmannian vs SPD Distances')

        # Plot matrices (first 10 modes)
        n_modes = min(10, r)
        fig, axes = plt.subplots(n_modes, n_modes, figsize=(12, 12))
        fig.suptitle('Grassmannian Coordinates')
        for i in range(n_modes):
            for j in range(n_modes):
                if i != j:
                    axes[i, j].scatter(SST.gr_coords[j, :], SST.gr_coords[i, :], s=2, alpha=0.5)
                else:
                    axes[i, j].hist(SST.gr_coords[i, :], bins=20, alpha=0.7)
                axes[i, j].set_xticks([])
                axes[i, j].set_yticks([])
        plt.tight_layout()

        # SPD coordinates
        fig, axes = plt.subplots(3, 3, figsize=(10, 10))
        fig.suptitle('SPD Coordinates')
        for i in range(3):
            for j in range(3):
                if i != j:
                    axes[i, j].scatter(SST.spd_coords[j, :], SST.spd_coords[i, :], s=5, alpha=0.5)
                else:
                    axes[i, j].hist(SST.spd_coords[i, :], bins=20, alpha=0.7)
                axes[i, j].set_xticks([])
                axes[i, j].set_yticks([])
        plt.tight_layout()

        # Visualize shape distances
        fig, ax = plt.subplots(figsize=(12, 8))
        plot_sst(SST, 'prod', ax)
        ax.invert_yaxis()
        ax.set_title(r'$d_{Gr \times P}(([X_0], P_0), \cdot)$')

    # Clustering
    print("\nPerforming hierarchical clustering...")
    if HAS_SCIPY:
        data2cluster = np.column_stack([SST.dGr, SST.dSPD])
        Z = linkage(data2cluster, method='average')
        L = fcluster(Z, t=2, criterion='maxclust')

        n_clusters = int(np.max(L))
        print(f"Identified {n_clusters} clusters")

        # Visualize clusters
        if HAS_MATPLOTLIB and not args.no_plot:
            for i in range(1, n_clusters + 1):
                indL = (L == i)
                SST_L = SST.subset(indL)

                fig, ax = plt.subplots(figsize=(10, 8))
                plot_sst(SST_L, 'prod', ax)
                ax.invert_yaxis()
                ax.set_title(f'Cluster {i} ({np.sum(indL)} shapes)')
    else:
        print("  scipy not available for clustering")

    # Reconstruction errors via sst_rmse
    print("\nComputing reconstruction errors...")
    rmse_result = sst_rmse(SST, X0, U_r, T)

    print(f"  Mean RMSE: {np.mean(rmse_result.err):.6f}")
    print(f"  Max RMSE:  {np.max(rmse_result.err):.6f}")
    print(f"  Min RMSE:  {np.min(rmse_result.err):.6f}")

    # Visualize errors
    if HAS_MATPLOTLIB and not args.no_plot:
        err = rmse_result.err

        # Error histogram
        fig, ax = plt.subplots(figsize=(10, 6))
        n_bins = min(int(0.25 * N), 50)
        if HAS_SCIPY and N > 10:
            ax.hist(err, bins=n_bins, density=True, alpha=0.5)
            kde = gaussian_kde(err)
            x_kde = np.linspace(err.min(), err.max(), 200)
            ax.plot(x_kde, kde(x_kde), 'k-', linewidth=2)
        else:
            ax.hist(err, bins=n_bins, alpha=0.7)
        ax.set_xlabel(f'$||X_r - X^*||_{{\\inf,2}}$, r = {r}')
        ax.set_ylabel('Density')
        ax.set_title('Reconstruction Error Distribution')

        # Error vs dimensionality
        fig, ax = plt.subplots(figsize=(10, 6))
        dims = np.arange(1, rmse_result.err_dim.shape[0] + 1)
        ax.loglog(dims, np.mean(rmse_result.err_dim, axis=1), 'k-', label='Mean')
        ax.loglog(dims, np.max(rmse_result.err_dim, axis=1), 'k--', label='Max')
        ax.loglog(dims, np.min(rmse_result.err_dim, axis=1), 'k--', label='Min')
        ax.set_xlabel('r')
        ax.set_ylabel('RMSE')
        ax.set_title('Reconstruction Error vs Dimensionality')
        ax.legend()
        ax.grid(True, which='both', linestyle='--', alpha=0.5)

        # Worst-case reconstruction with quiver field
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.plot(rmse_result.Xphys[:, 0], rmse_result.Xphys[:, 1], '-',
                linewidth=2, label='Original')
        ax.plot(rmse_result.Xhat[:, 0], rmse_result.Xhat[:, 1], '--',
                linewidth=2, label='Reconstructed')
        ax.scatter([rmse_result.Xphys[rmse_result.i_err, 0]],
                   [rmse_result.Xphys[rmse_result.i_err, 1]],
                   c='r', s=50, zorder=5)
        ax.scatter([rmse_result.Xhat[rmse_result.i_err, 0]],
                   [rmse_result.Xhat[rmse_result.i_err, 1]],
                   c='r', s=50, zorder=5)
        ax.quiver(rmse_result.Xphys[:, 0], rmse_result.Xphys[:, 1],
                  rmse_result.Diff[:, 0], rmse_result.Diff[:, 1],
                  angles='xy', scale_units='xy', scale=1, color='gray', alpha=0.5)
        ax.set_aspect('equal')
        ax.legend()
        ax.set_title(f'Example error $||X_r - X^*||_{{\\inf,2}}$ = '
                     f'{rmse_result.err_chk:.4f}, r = {r}')

        # Multi-resolution reconstruction
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.plot(rmse_result.Xphys[:, 0], rmse_result.Xphys[:, 1], 'o',
                color='0.5', markersize=4, label='Full dim.')
        colors = ['#DD5300', '#53B5E6', '#1070BD']
        for k, (dim, Xhat_k) in enumerate(
                reversed(list(zip(rmse_result.dims, rmse_result.Xhat_dims)))):
            ax.plot(Xhat_k[:, 0], Xhat_k[:, 1], '-', linewidth=2,
                    color=colors[len(rmse_result.dims) - 1 - k],
                    label=f'r = {dim}')
        ax.set_aspect('equal')
        ax.legend(loc='upper left')
        ax.axis('off')
        ax.set_title('Reconstruction at Different Dimensionalities')

    # Save results if requested
    if args.save_results:
        print(f"\nSaving results to {args.save_results}")
        np.savez(
            args.save_results,
            Xre=SST.Xre,
            b=SST.b,
            Xstnd=SST.Xstnd,
            P=SST.P,
            evals=SST.evals,
            gr_coords=SST.gr_coords,
            spd_coords=SST.spd_coords,
            dGr=SST.dGr,
            dSPD=SST.dSPD,
            dProd=SST.dProd,
            Xapprx=SST.Xapprx,
            X0=X0,
            U_r=U_r,
            r=r,
            n_re=n_re,
            cut=CUT,
            # the segmentation that produced these shapes, so the file is
            # reproducible on its own
            seg_type=img_params.seg_type,
            scale=img_params.scale,
            min_arc=img_params.min_arc,
            sub_reg=np.array(img_params.sub_reg if img_params.sub_reg else []),
        )

    # Print summary
    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print(f"  Shapes analyzed: {N}")
    print(f"  Landmarks per shape: {n_re}")
    print(f"  PGA dimensionality: {r}")
    print(f"  Mean Grassmannian distance: {np.mean(SST.dGr):.6f}")
    print(f"  Mean SPD distance: {np.mean(SST.dSPD):.6f}")
    print(f"  Mean product distance: {np.mean(SST.dProd):.6f}")
    print(f"  Mean reconstruction RMSE: {np.mean(rmse_result.err):.6f}")

    if HAS_MATPLOTLIB and not args.no_plot:
        plt.show()

    return 0


def _print_effective_seg(img_params, n_shapes):
    """Print the segmentation settings a run actually used."""
    crop = img_params.sub_reg if img_params.sub_reg else "none (full frame)"
    print("\nSegmentation used:")
    print(f"  seg_type = {img_params.seg_type}, scale = {img_params.scale}, "
          f"min_arc = {img_params.min_arc}")
    print(f"  sub_reg  = {crop}")
    print(f"  -> {n_shapes} shapes")


if __name__ == "__main__":
    sys.exit(main())
