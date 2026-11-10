"""
Decision landscape visualization for MMD parameter studies.

Ports the MATLAB Plots/plot_decision.m, plot_study1.m, plot_study2.m, and
plot_scale_sweep.m functions to Python.  The pure ``decision_land``
computation lives in ``MMD/decision_land.py`` (mirroring the MATLAB
reorganization that placed ``decision_land.m`` under ``MMD/``).

Functions:
    plot_study1       - 1D MMD values with decision scatter
    plot_study2       - 2D filled contour decision map
    plot_decision     - Full decision visualization suite
    plot_scale_sweep  - Visualize decisions across scale parameter sweep

Author: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
Python port: Claude Code
"""

import numpy as np
from typing import Optional, Tuple, Any, List

# decision_land lives in the MMD package (mirrors matlab/MMD/decision_land.m)
from evie.mmd.decision_land import decision_land

# Optional matplotlib import
try:
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure
    from matplotlib.axes import Axes
    from matplotlib.colors import Normalize
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    Figure = Any
    Axes = Any


def plot_study1(
    r_vals: np.ndarray,
    nre_vals: np.ndarray,
    MMD: np.ndarray,
    rslt: np.ndarray,
    ax: Optional[Axes] = None,
    case: Optional[Tuple[int, int]] = None,
    version: str = "",
    cmap: str = 'viridis',
    log_scale: bool = True
) -> Tuple[Optional[Axes], np.ndarray]:
    """
    Plot MMD values with decision scatter points along dimensionality.

    Parameters
    ----------
    r_vals : ndarray
        Vector of r-values (dimensionality parameter).
    nre_vals : ndarray
        Vector of n-values (quadrature points).
    MMD : ndarray, shape (len(r_vals), len(nre_vals))
        Matrix of MMD statistic values.
    rslt : ndarray, shape (len(r_vals), len(nre_vals))
        Logical matrix of decision outcomes (1 = fail to reject).
    ax : matplotlib Axes, optional
        Axes to plot on. Creates new figure if None.
    case : tuple of int, optional
        Case identifier (scale1, scale2) for title.
    version : str, optional
        Version string for title.
    cmap : str, optional
        Colormap name. Default 'viridis'.
    log_scale : bool, optional
        Use logarithmic x-axis. Default True.

    Returns
    -------
    ax : matplotlib Axes or None
        The axes object.
    MMDavg : ndarray
        Conditional average of MMD over non-NaN entries.

    Examples
    --------
    >>> fig, ax = plt.subplots()
    >>> plot_study1(r_vals, nre_vals, MMD, rslt, ax=ax)
    """
    if not HAS_MATPLOTLIB:
        print("Matplotlib not available for plotting")
        return None, np.full(len(r_vals), np.nan)

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))

    # Create meshgrid
    P1, P2 = np.meshgrid(r_vals, nre_vals, indexing='ij')

    # Plot all MMD curves in light gray
    for j in range(len(nre_vals)):
        ax.plot(r_vals, MMD[:, j], color=(0.75, 0.75, 0.75), linewidth=1)

    # Compute conditional average over n
    inotnan = ~np.isnan(MMD)
    MMDavg = np.full(len(r_vals), np.nan)
    for i in range(len(r_vals)):
        valid = inotnan[i, :]
        if np.any(valid):
            MMDavg[i] = np.nanmean(MMD[i, valid])

    # Boolean mask for accept (fail to reject)
    accept_mask = (rslt == 1)
    reject_mask = (rslt == 0) & ~np.isnan(rslt)

    # Flatten for scatter
    P1_flat = P1.flatten()
    P2_flat = P2.flatten()
    MMD_flat = MMD.flatten()
    accept_flat = accept_mask.flatten()
    reject_flat = reject_mask.flatten()

    # Accept points (circles)
    if np.any(accept_flat):
        ax.scatter(
            P1_flat[accept_flat],
            MMD_flat[accept_flat],
            c=P2_flat[accept_flat],
            s=100,
            marker='o',
            linewidth=2,
            edgecolors='none',
            cmap=cmap,
            label='Accept (fail to reject)'
        )

    # Reject points (x markers)
    if np.any(reject_flat):
        ax.scatter(
            P1_flat[reject_flat],
            MMD_flat[reject_flat],
            c=P2_flat[reject_flat],
            s=100,
            marker='x',
            linewidth=2,
            cmap=cmap,
            label='Reject'
        )

    # Plot conditional average
    ax.plot(r_vals, MMDavg, 'k-', linewidth=2, label='Conditional mean')

    # Formatting
    if log_scale:
        ax.set_xscale('log')
    ax.set_xlim([min(r_vals), max(r_vals)])
    ax.grid(True, alpha=0.3)

    # Colorbar
    sm = plt.cm.ScalarMappable(
        cmap=cmap,
        norm=Normalize(vmin=min(nre_vals), vmax=max(nre_vals))
    )
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label='n (landmarks)')

    # Labels
    ax.set_xlabel('r (dimensionality)')
    ax.set_ylabel(r'$MMD(\mathcal{F}, \rho_t, \hat{\rho}_t)$')

    # Title
    if case is not None:
        title = f'CASE: ({case[0]}, {case[1]}), Version: {version}'
    else:
        title = f'Version: {version}' if version else 'MMD Decision Landscape'
    ax.set_title(title)

    ax.legend(loc='upper right')

    return ax, MMDavg


def plot_study2(
    r_vals: np.ndarray,
    nre_vals: np.ndarray,
    MMD: np.ndarray,
    rslt: np.ndarray,
    ax: Optional[Axes] = None,
    case: Optional[Tuple[int, int]] = None,
    version: str = "",
    cmap: str = 'viridis',
    log_scale: bool = True,
    show_constraint: bool = True
) -> Optional[Axes]:
    """
    Create a filled contour plot of MMD values with decision overlays.

    Parameters
    ----------
    r_vals : ndarray
        Vector of r-values (dimensionality parameter).
    nre_vals : ndarray
        Vector of n-values (quadrature points).
    MMD : ndarray, shape (len(r_vals), len(nre_vals))
        Matrix of MMD statistic values.
    rslt : ndarray, shape (len(r_vals), len(nre_vals))
        Logical matrix of decision outcomes (1 = fail to reject).
    ax : matplotlib Axes, optional
        Axes to plot on. Creates new figure if None.
    case : tuple of int, optional
        Case identifier (scale1, scale2) for title.
    version : str, optional
        Version string for title.
    cmap : str, optional
        Colormap name. Default 'viridis'.
    log_scale : bool, optional
        Use logarithmic x-axis. Default True.
    show_constraint : bool, optional
        Show r = 2n - 4 constraint line. Default True.

    Returns
    -------
    ax : matplotlib Axes or None
        The axes object.

    Examples
    --------
    >>> fig, ax = plt.subplots()
    >>> plot_study2(r_vals, nre_vals, MMD, rslt, ax=ax)
    """
    if not HAS_MATPLOTLIB:
        print("Matplotlib not available for plotting")
        return None

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))

    # Create meshgrid
    P1, P2 = np.meshgrid(r_vals, nre_vals, indexing='ij')

    # Filled contour
    # Need to handle NaN values for contourf
    MMD_masked = np.ma.masked_invalid(MMD)

    cf = ax.contourf(
        P1, P2, MMD_masked,
        levels=50,
        cmap=cmap,
        alpha=0.5
    )
    ax.contour(P1, P2, MMD_masked, levels=10, colors='k', linewidths=0.5, alpha=0.3)

    plt.colorbar(cf, ax=ax, label='MMD')

    # Boolean mask
    accept_mask = (rslt == 1)
    reject_mask = (rslt == 0) & ~np.isnan(rslt)

    # Flatten for scatter
    P1_flat = P1.flatten()
    P2_flat = P2.flatten()
    MMD_flat = MMD.flatten()
    accept_flat = accept_mask.flatten()
    reject_flat = reject_mask.flatten()

    # Accept points (circles)
    if np.any(accept_flat):
        ax.scatter(
            P1_flat[accept_flat],
            P2_flat[accept_flat],
            c=MMD_flat[accept_flat],
            s=75,
            marker='o',
            linewidth=2,
            edgecolors='k',
            cmap=cmap,
            alpha=1.0,
            label='Accept'
        )

    # Reject points (x markers)
    if np.any(reject_flat):
        ax.scatter(
            P1_flat[reject_flat],
            P2_flat[reject_flat],
            c=MMD_flat[reject_flat],
            s=100,
            marker='x',
            linewidth=2,
            cmap=cmap,
            alpha=1.0,
            label='Reject'
        )

    # Show dimensionality constraint r = 2n - 4
    if show_constraint:
        r_line = np.linspace(2 * min(nre_vals), max(r_vals), 100)
        n_line = 0.5 * r_line + 2  # n = (r + 4) / 2, i.e., r = 2n - 4
        valid = (n_line >= min(nre_vals)) & (n_line <= max(nre_vals))
        ax.plot(r_line[valid], n_line[valid], 'k-', linewidth=2, label='r = 2n - 4')

    # Formatting
    if log_scale:
        ax.set_xscale('log')
    ax.grid(True, alpha=0.3)

    ax.set_xlabel('r (dimensionality)')
    ax.set_ylabel('n (landmarks)')

    # Title
    if case is not None:
        title = f'CASE: ({case[0]}, {case[1]}), Version: {version}'
    else:
        title = f'Version: {version}' if version else 'MMD Decision Map'
    ax.set_title(title)

    ax.legend(loc='upper left')

    return ax


def plot_decision(
    r_vals: np.ndarray,
    nre_vals: np.ndarray,
    MMD: np.ndarray,
    rslt: np.ndarray,
    case: Optional[Tuple[int, int]] = None,
    version: str = "",
    cmap: str = 'viridis',
    figsize: Tuple[int, int] = (12, 14),
    response_labels: Optional[List[str]] = None
) -> Optional[List[Figure]]:
    """
    Visualize MMD decision landscapes with ambiguity overlays.

    Creates a stacked figure with:
    1. 1D decision curves (plot_study1)
    2. 2D filled contour decision map (plot_study2)
    3. Ambiguity stem plot

    Parameters
    ----------
    r_vals : ndarray
        Vector of r-values (dimensionality parameter).
    nre_vals : ndarray
        Vector of n-values (quadrature points).
    MMD : ndarray, shape (len(r_vals), len(nre_vals), n_responses)
        3D array of MMD statistics.
    rslt : ndarray, shape (len(r_vals), len(nre_vals), n_responses)
        3D array of decision outcomes (1 = fail to reject).
    case : tuple of int, optional
        Case identifier for title.
    version : str, optional
        Version string for title.
    cmap : str, optional
        Colormap name. Default 'viridis'.
    figsize : tuple, optional
        Figure size. Default (12, 14).
    response_labels : list of str, optional
        Labels for each response slice (e.g., ['Grassmannian', 'SPD']).

    Returns
    -------
    figures : list of Figure or None
        List of figure objects, one per response.

    Examples
    --------
    >>> figs = plot_decision(r_vals, nre_vals, MMD, rslt)
    >>> plt.show()
    """
    if not HAS_MATPLOTLIB:
        print("Matplotlib not available for plotting")
        return None

    # Handle 2D input (single response)
    if MMD.ndim == 2:
        MMD = MMD[:, :, np.newaxis]
        rslt = rslt[:, :, np.newaxis]

    n_responses = MMD.shape[2]

    # Default response labels
    if response_labels is None:
        if n_responses == 2:
            response_labels = ['Grassmannian', 'SPD']
        else:
            response_labels = [f'Response {i+1}' for i in range(n_responses)]

    # Compute ambiguity
    land_result = decision_land(r_vals, nre_vals, MMD, rslt)

    figures = []
    for ii in range(n_responses):
        fig = plt.figure(figsize=figsize)

        # 1D decisions (top half)
        ax1 = fig.add_subplot(10, 1, (1, 5))
        plot_study1(
            r_vals, nre_vals,
            MMD[:, :, ii], rslt[:, :, ii],
            ax=ax1, case=case, version=version, cmap=cmap
        )
        ax1.set_xlabel('')
        ax1.set_xticklabels([])
        ax1.set_ylabel(f'MMD ({response_labels[ii]})')

        # 2D decision (middle)
        if len(nre_vals) >= 2:
            ax2 = fig.add_subplot(10, 1, (6, 8))
            plot_study2(
                r_vals, nre_vals,
                MMD[:, :, ii], rslt[:, :, ii],
                ax=ax2, case=case, version=version, cmap=cmap
            )
            ax2.set_xlabel('')
            ax2.set_xticklabels([])

        # Ambiguity (bottom)
        ax3 = fig.add_subplot(10, 1, (9, 10))
        ax3.plot(
            r_vals, land_result.pr_accept[:, ii],
            'ko-', linewidth=2, markersize=8, label='P(accept)'
        )
        ax3.plot(
            r_vals, land_result.pr_reject[:, ii],
            'kx-', linewidth=2, markersize=8, label='P(reject)'
        )

        # Stem plot for ambiguity
        markerline, stemlines, baseline = ax3.stem(
            r_vals, land_result.ambig[:, ii],
            linefmt='b-', markerfmt='bo', basefmt='k-',
            label='Ambiguity'
        )
        stemlines.set_linewidth(2)
        markerline.set_markersize(8)

        ax3.set_xscale('log')
        ax3.set_xlim([min(r_vals), max(r_vals)])
        ax3.set_ylim([0, 1.1])
        ax3.grid(True, alpha=0.3)
        ax3.set_xlabel('r (dimensionality)')
        ax3.set_ylabel('Ambiguity')
        ax3.legend(loc='upper right', fontsize=8)

        plt.tight_layout()
        figures.append(fig)

    return figures


def plot_scale_sweep(
    scale_vals: np.ndarray,
    r_vals: np.ndarray,
    nre_vals: np.ndarray,
    MMD_all: np.ndarray,
    rslt_all: np.ndarray,
    test_type: str = 'gr',
    Nshp: Optional[np.ndarray] = None,
    cmap: str = 'viridis',
    figsize: Tuple[int, int] = (12, 14)
) -> Optional[List[Figure]]:
    """
    Visualize MMD scale sweep results.

    Ports the MATLAB ``mmdG2Image.m`` smoothing-study visualizations
    (lines 172–262). Produces two figures:

    **Figure 1** — 2-D contour overview (r vs scale) via ``plot_study2``.

    **Figure 2** — 3-subplot vertical stack:
      1. MMD envelope: accept/reject scatter at each scale, mean line,
         and min/max shaded envelope.
      2. Ambiguity: ``pr_accept``, ``pr_reject``, mean ambiguity, and
         max-ambiguity fill across scales.
      3. Ensemble sample sizes per scale (when *Nshp* is provided).

    Parameters
    ----------
    scale_vals : ndarray
        Vector of Gaussian smoothing scale values.
    r_vals : ndarray
        Vector of r-values (dimensionality parameter).
    nre_vals : ndarray
        Vector of n-values (quadrature points).
    MMD_all : ndarray, shape (len(scale_vals), len(r_vals), len(nre_vals))
        3D array of MMD statistics across scales.
    rslt_all : ndarray, same shape as MMD_all
        Decision outcomes across scales (1 = accept, 0 = reject).
    test_type : str, optional
        Test type for labeling ('gr' or 'spd'). Default 'gr'.
    Nshp : ndarray, shape (len(scale_vals), 2), optional
        Per-scale sample sizes ``[N1, N2]`` for each ensemble. When
        provided, subplot 3 shows ensemble sizes.
    cmap : str, optional
        Colormap name for contour overview. Default 'viridis'.
    figsize : tuple, optional
        Figure size for the 3-subplot summary. Default (12, 14).

    Returns
    -------
    figs : list of Figure or None
        Two figures: [contour_overview, 3-subplot summary].
    """
    if not HAS_MATPLOTLIB:
        print("Matplotlib not available for plotting")
        return None

    scale_vals = np.asarray(scale_vals, dtype=float)
    r_vals = np.asarray(r_vals)
    nre_vals = np.asarray(nre_vals)
    n_scales = len(scale_vals)

    # Ensure boolean rslt
    rslt_bool = (rslt_all == 1)

    # Global conditional averages over (r, n) at each scale
    pr_accept_global = np.zeros(n_scales)
    pr_reject_global = np.zeros(n_scales)
    mean_ambig = np.zeros(n_scales)

    for i_s in range(n_scales):
        rslt_2d = rslt_all[i_s, :, :]
        valid = ~np.isnan(rslt_2d)
        n_valid = np.sum(valid)
        if n_valid > 0:
            pr_accept_global[i_s] = np.sum(rslt_2d[valid]) / n_valid
            pr_reject_global[i_s] = np.sum(1 - rslt_2d[valid]) / n_valid
            mean_ambig[i_s] = 4 * pr_accept_global[i_s] * pr_reject_global[i_s]

    figs = []

    # ---- Figure 1: 2-D contour overview (r vs scale) ----
    # Uses the first nre level, matching MATLAB: MMD(:,n_lvl,1,:)
    n_lvl = 0  # first nre level
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    MMD_2d = MMD_all[:, :, n_lvl].T   # shape (Nr, n_scales)
    rslt_2d = rslt_all[:, :, n_lvl].T
    plot_study2(r_vals, scale_vals, MMD_2d, rslt_2d,
                ax=ax1, cmap=cmap, log_scale=False, show_constraint=False)
    ax1.set_ylabel(r'$\sigma$ (Gaussian scale)', fontsize=14)
    ax1.set_xlabel('r (dimensionality)', fontsize=14)
    ax1.tick_params(labelsize=12)
    figs.append(fig1)

    # ---- Figure 2: 3-subplot summary ----
    n_subplots = 3 if Nshp is not None else 2
    fig2, axes = plt.subplots(n_subplots, 1, figsize=figsize, sharex=True)

    # Subplot 1: MMD envelope with accept/reject scatter
    ax = axes[0]
    MMD_mean = np.zeros(n_scales)
    MMD_min = np.zeros(n_scales)
    MMD_max = np.zeros(n_scales)

    for i_s in range(n_scales):
        Gr_MMD = MMD_all[i_s, :, :]
        MMD_mean[i_s] = np.nanmean(Gr_MMD)
        MMD_min[i_s] = np.nanmin(Gr_MMD)
        MMD_max[i_s] = np.nanmax(Gr_MMD)

        MMD_vec = Gr_MMD.flatten()
        rslt_vec = rslt_bool[i_s, :, :].flatten()

        n_accept = np.sum(rslt_vec)
        n_reject = np.sum(~rslt_vec)
        if n_accept > 0:
            ax.scatter(
                np.full(n_accept, scale_vals[i_s]),
                MMD_vec[rslt_vec],
                s=80, marker='o', facecolors='none', edgecolors='k',
                linewidth=1, alpha=0.5)
        if n_reject > 0:
            ax.scatter(
                np.full(n_reject, scale_vals[i_s]),
                MMD_vec[~rslt_vec],
                s=80, marker='x', color='k', linewidth=1, alpha=0.5)

    # Envelope fill
    ax.fill_between(
        np.concatenate([scale_vals, scale_vals[::-1]]),
        np.concatenate([MMD_min, MMD_max[::-1]]),
        color=(0.5, 0.5, 0.5), alpha=0.25, edgecolor='none')
    ax.plot(scale_vals, MMD_mean, '.-', linewidth=3, markersize=12, color='C0')
    ax.set_ylabel(r'$MMD(\mathcal{H}, \rho_t, \hat{\rho}_t)$', fontsize=14)
    ax.tick_params(labelsize=12)
    ax.grid(True, alpha=0.3)

    # Subplot 2: Ambiguity + pr_accept/pr_reject (global averages over r and n)
    # MATLAB mmdG2Image.m now produces both conventions side-by-side:
    #   - Per-r ambiguity (lines 233-249, via decision_land)
    #   - Global ambiguity (line 266, via plot_scale_sweep.m — matches this code)
    ax = axes[1]
    ax.plot(scale_vals, pr_accept_global, 'ko-', linewidth=2,
            markersize=10, label='P(accept)')
    ax.plot(scale_vals, pr_reject_global, 'kx-', linewidth=2,
            markersize=10, label='P(reject)')
    # Mean ambiguity from global conditional averages over (r, n)
    ax.plot(scale_vals, mean_ambig, '.-', linewidth=2, markersize=15,
            label='Mean ambiguity')
    ax.set_ylabel('Mean Ambiguity', fontsize=14)
    ax.set_ylim([-0.05, 1.1])
    ax.tick_params(labelsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # Subplot 3: Ensemble sizes (when available)
    if Nshp is not None:
        ax = axes[2]
        ax.plot(scale_vals, Nshp[:, 0], '.-', linewidth=2, markersize=12,
                label='Ensemble 1')
        ax.plot(scale_vals, Nshp[:, 1], '.-', linewidth=2, markersize=12,
                label='Ensemble 2')
        ax.set_ylabel('Ensemble Size', fontsize=14)
        ax.set_xlabel(r'$\sigma$ (smoothing length scale)', fontsize=14)
        ax.tick_params(labelsize=12)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
    else:
        axes[-1].set_xlabel(r'$\sigma$ (smoothing length scale)', fontsize=14)

    fig2.tight_layout()
    figs.append(fig2)

    return figs
