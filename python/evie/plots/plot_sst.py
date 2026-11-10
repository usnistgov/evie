"""
SST visualization functions for shape analysis.

Mirrors the MATLAB Plots/ module functionality.

Author: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
Python port: Claude Code
"""

import numpy as np
from typing import Optional, Union, Literal, Any, List

# Optional matplotlib import
try:
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    Axes = Any
    Figure = Any


def plot_sst(
    SST: Any,
    color_by: Literal['gr', 'spd', 'prod'] = 'prod',
    ax: Optional[Axes] = None,
    cmap: str = 'viridis',
    linewidth: float = 0.5,
    alpha: float = 0.75,
    fill: bool = True,
    colorbar: bool = True,
    colorbar_orientation: Literal['horizontal', 'vertical'] = 'horizontal',
    show_original: bool = True,
    original_color: str = 'k',
    original_linewidth: float = 0.5
) -> Optional[Axes]:
    """
    Plot shapes colored by manifold distance.

    Mirrors the MATLAB plot_sst.m functionality: plots original shapes (Xre)
    in black and approximations (Xapprx) colored by distance metric. Shapes
    are drawn largest-to-smallest (by eigenvalue product) to avoid occlusion.

    Parameters
    ----------
    SST : SSTResult or dict
        SST structure with shapes and distances. Must have fields:
        - Xre: (n_re, 2, N) reparameterized shapes
        - Xapprx: (n_re, 2, N) reconstructed approximations (optional)
        - evals: (N, 2) eigenvalues per shape
        - dGr, dSPD, dProd: distance arrays
    color_by : {'gr', 'spd', 'prod'}, optional
        Which distance metric to use for coloring. Default 'prod'.
        - 'gr': Grassmannian distance
        - 'spd': SPD distance
        - 'prod': Product manifold distance
    ax : matplotlib Axes, optional
        Axes to plot on. Creates new figure if None.
    cmap : str, optional
        Colormap name. Default 'viridis'.
    linewidth : float, optional
        Line width for approximation curves (outline mode). Default 0.5.
    alpha : float, optional
        Face transparency for filled shapes. Default 0.75.
    fill : bool, optional
        If True (default), render approximations as filled polygons.
        If False, render as colored outlines.
    colorbar : bool, optional
        Whether to add colorbar. Default True.
    colorbar_orientation : {'horizontal', 'vertical'}, optional
        Colorbar orientation. Default 'horizontal'.
    show_original : bool, optional
        If True (default), plot original Xre shapes in black outline.
    original_color : str, optional
        Color for original shape outlines. Default 'k' (black).
    original_linewidth : float, optional
        Line width for original shape outlines. Default 0.5.

    Returns
    -------
    ax : matplotlib Axes or None
        The axes object, or None if matplotlib unavailable.

    Examples
    --------
    >>> fig, ax = plt.subplots(figsize=(10, 8))
    >>> plot_sst(SST, 'prod', ax)
    >>> ax.invert_yaxis()  # Match image coordinates
    >>> plt.show()
    """
    if not HAS_MATPLOTLIB:
        print("Matplotlib not available for plotting")
        return None

    # Handle both dict and dataclass inputs
    if isinstance(SST, dict):
        Xre = SST['Xre']
        Xapprx = SST.get('Xapprx')
        evals = SST.get('evals')
        dGr = SST.get('dGr')
        dSPD = SST.get('dSPD')
        dProd = SST.get('dProd')
    else:
        Xre = SST.Xre
        Xapprx = getattr(SST, 'Xapprx', None)
        evals = getattr(SST, 'evals', None)
        dGr = SST.dGr
        dSPD = SST.dSPD
        dProd = SST.dProd

    N = Xre.shape[2]

    # Select distance metric
    if color_by == 'gr':
        distances = dGr
    elif color_by == 'spd':
        distances = dSPD
    else:
        distances = dProd

    if distances is None:
        raise ValueError(f"Distance metric '{color_by}' not available in SST")

    # Normalize distances for colormap
    d_max = np.max(distances)
    d_norm = distances / d_max if d_max > 0 else distances

    # Create axes if needed
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 8))

    # Get colormap (plt.cm.get_cmap was removed in matplotlib 3.9)
    colormap = plt.colormaps.get_cmap(cmap)

    # Sort shapes by eigenvalue product (largest to smallest) to avoid occlusion
    if evals is not None:
        eval_prod = np.prod(evals, axis=1)
        ind_sort = np.argsort(eval_prod)[::-1]  # descending order
    else:
        ind_sort = np.arange(N)

    # Determine which shapes to plot for coloring
    # Use Xapprx if available, otherwise fall back to Xre
    X_color = Xapprx if Xapprx is not None else Xre

    # Plot each shape (largest to smallest)
    for k in range(N):
        i = ind_sort[k]

        # Plot original shape in black (if requested and Xapprx is available)
        if show_original and Xapprx is not None:
            X_orig = Xre[:, :, i]
            X_orig_closed = np.vstack([X_orig, X_orig[0:1, :]])
            ax.plot(X_orig_closed[:, 0], X_orig_closed[:, 1], '-',
                    color=original_color, linewidth=original_linewidth)

        # Get the shape for color visualization
        X = X_color[:, :, i]
        X_closed = np.vstack([X, X[0:1, :]])
        color = colormap(d_norm[i])

        if fill:
            # Filled polygon with face color based on distance
            ax.fill(X_closed[:, 0], X_closed[:, 1],
                    facecolor=color, alpha=alpha, edgecolor='none')
        else:
            # Outline only with color based on distance
            ax.plot(X_closed[:, 0], X_closed[:, 1], '-',
                    color=color, linewidth=linewidth)

    ax.set_aspect('equal')
    ax.axis('off')

    # Add colorbar
    if colorbar:
        sm = plt.cm.ScalarMappable(cmap=colormap, norm=Normalize(vmin=0, vmax=d_max))
        sm.set_array([])
        plt.colorbar(sm, ax=ax, orientation=colorbar_orientation, pad=0.05)

    return ax


def plot_shapes_overlay(
    SST: Any,
    img: Optional[np.ndarray] = None,
    ax: Optional[Axes] = None,
    dx: float = 0.0,
    dy: float = 0.0,
    color: str = 'white',
    linewidth: float = 0.5
) -> Optional[Axes]:
    """
    Plot shape boundaries overlaid on an image.

    Parameters
    ----------
    SST : SSTResult or dict
        SST structure with Xre field.
    img : ndarray, optional
        Background image. If None, plots shapes only.
    ax : matplotlib Axes, optional
        Axes to plot on. Creates new figure if None.
    dx, dy : float, optional
        Offset for boundary positions.
    color : str, optional
        Boundary color. Default 'white'.
    linewidth : float, optional
        Line width. Default 0.5.

    Returns
    -------
    ax : matplotlib Axes or None
    """
    if not HAS_MATPLOTLIB:
        print("Matplotlib not available for plotting")
        return None

    # Handle both dict and dataclass inputs
    Xre = SST['Xre'] if isinstance(SST, dict) else SST.Xre
    N = Xre.shape[2]

    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 8))

    if img is not None:
        ax.imshow(img, cmap='gray')

    for i in range(N):
        X = Xre[:, :, i]
        X_closed = np.vstack([X, X[0:1, :]])
        ax.plot(X_closed[:, 0] - dx, X_closed[:, 1] - dy,
                '-', color=color, linewidth=linewidth)

    ax.set_aspect('equal')
    ax.axis('off')

    return ax


def plot_reconstruction_comparison(
    X_original: np.ndarray,
    X_reconstructed: np.ndarray,
    ax: Optional[Axes] = None,
    show_error_vectors: bool = True
) -> Optional[Axes]:
    """
    Plot original vs reconstructed shape with error visualization.

    Parameters
    ----------
    X_original : ndarray, shape (n_re, 2)
        Original shape landmarks.
    X_reconstructed : ndarray, shape (n_re, 2)
        Reconstructed shape landmarks.
    ax : matplotlib Axes, optional
        Axes to plot on. Creates new figure if None.
    show_error_vectors : bool, optional
        If True, show error as quiver arrows. Default True.

    Returns
    -------
    ax : matplotlib Axes or None
    """
    if not HAS_MATPLOTLIB:
        print("Matplotlib not available for plotting")
        return None

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 8))

    # Plot shapes
    ax.plot(X_original[:, 0], X_original[:, 1], '-', linewidth=2, label='Original')
    ax.plot(X_reconstructed[:, 0], X_reconstructed[:, 1], '--', linewidth=2, label='Reconstructed')

    # Compute and visualize errors
    Diff = X_reconstructed - X_original
    errors = np.sqrt(np.sum(Diff**2, axis=1))
    i_max_err = np.argmax(errors)

    # Highlight max error points
    ax.scatter([X_original[i_max_err, 0]], [X_original[i_max_err, 1]],
               c='r', s=50, zorder=5, label=f'Max error: {errors[i_max_err]:.4f}')
    ax.scatter([X_reconstructed[i_max_err, 0]], [X_reconstructed[i_max_err, 1]],
               c='r', s=50, zorder=5)

    # Error vectors
    if show_error_vectors:
        ax.quiver(X_original[:, 0], X_original[:, 1], Diff[:, 0], Diff[:, 1],
                  angles='xy', scale_units='xy', scale=1, color='gray', alpha=0.5)

    ax.set_aspect('equal')
    ax.legend()

    return ax


def plot_pga_coordinates(
    T: np.ndarray,
    n_modes: int = 10,
    figsize: tuple = (12, 12),
    title: str = 'PGA Coordinates'
) -> Optional[Figure]:
    """
    Plot PGA coordinate scatter matrix.

    Parameters
    ----------
    T : ndarray, shape (r, N)
        PGA coordinates.
    n_modes : int, optional
        Number of modes to plot. Default 10.
    figsize : tuple, optional
        Figure size. Default (12, 12).
    title : str, optional
        Figure title.

    Returns
    -------
    fig : matplotlib Figure or None
    """
    if not HAS_MATPLOTLIB:
        print("Matplotlib not available for plotting")
        return None

    n_modes = min(n_modes, T.shape[0])

    fig, axes = plt.subplots(n_modes, n_modes, figsize=figsize)
    fig.suptitle(title)

    for i in range(n_modes):
        for j in range(n_modes):
            if i != j:
                axes[i, j].scatter(T[j, :], T[i, :], s=2, alpha=0.5)
            else:
                axes[i, j].hist(T[i, :], bins=20, alpha=0.7)
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])

    plt.tight_layout()
    return fig


def plot_distance_scatter(
    dGr: np.ndarray,
    dSPD: np.ndarray,
    dProd: Optional[np.ndarray] = None,
    ax: Optional[Axes] = None,
    cmap: str = 'viridis'
) -> Optional[Axes]:
    """
    Scatter plot of Grassmannian vs SPD distances.

    Parameters
    ----------
    dGr : ndarray, shape (N,)
        Grassmannian distances.
    dSPD : ndarray, shape (N,)
        SPD distances.
    dProd : ndarray, optional
        Product distances for coloring. If None, computed from dGr and dSPD.
    ax : matplotlib Axes, optional
        Axes to plot on. Creates new figure if None.
    cmap : str, optional
        Colormap. Default 'viridis'.

    Returns
    -------
    ax : matplotlib Axes or None
    """
    if not HAS_MATPLOTLIB:
        print("Matplotlib not available for plotting")
        return None

    # Normalize
    dGr_max = np.max(dGr) if np.max(dGr) > 0 else 1
    dSPD_max = np.max(dSPD) if np.max(dSPD) > 0 else 1

    dGr_norm = dGr / dGr_max
    dSPD_norm = dSPD / dSPD_max

    if dProd is None:
        dProd = np.sqrt(dGr_norm**2 + dSPD_norm**2)

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 8))

    sc = ax.scatter(dGr_norm, dSPD_norm, c=dProd, s=50, alpha=0.7, cmap=cmap)
    plt.colorbar(sc, ax=ax, label='Product distance')
    ax.set_xlabel(r'$d_{Gr}([X_0], [X])$ (normalized)')
    ax.set_ylabel(r'$d_{S^2_{++}}(P_0, P)$ (normalized)')
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_title('Grassmannian vs SPD Distances')

    return ax


def plot_segimg(
    img_info: List[Any],
    max_plot: Union[int, str] = 6,
    cmap: str = 'gray',
    boundary_color: str = '#6ea262',
    linewidth: float = 2.0,
    figsize_per: tuple = (6, 5),
    sub_reg: Optional[Any] = None,
) -> Optional[List[Figure]]:
    """
    Plot source images with segmented boundaries overlaid.

    Mirrors the MATLAB ``plot_segimg.m`` function.  Opens one figure per
    source image (up to *max_plot*), displaying the grayscale image with
    extracted boundaries drawn in *boundary_color*.

    Parameters
    ----------
    img_info : list of ImageInfo
        Per-source-image structs as returned by ``import_and_segment``.
        Each must have ``.img``, ``.boundaries``, ``.dx``, ``.dy``,
        ``.label``, ``.name``.
    max_plot : int or 'all', optional
        Maximum number of images to display.  Use ``'all'`` to show
        every image (prompts for confirmation when count > 20).
        Default 6.
    cmap : str, optional
        Colormap for the background image.  Default ``'gray'``.
    boundary_color : str, optional
        Colour for overlaid boundaries.  Default ``'#6ea262'`` (accent green,
        ``ACCENT_BRIGHT`` from ``evie.theme``).
    linewidth : float, optional
        Line width for boundaries.  Default 2.0.
    figsize_per : tuple, optional
        ``(width, height)`` per image subplot.  Default ``(6, 5)``.
    sub_reg : tuple of tuples, optional
        Axis limits ``((row_start, row_end), (col_start, col_end))``
        to apply to each subplot (mirrors ``img_params.sub_reg``).

    Returns
    -------
    figs : list of Figure or None
        List of created matplotlib figures, or None if matplotlib is
        unavailable.
    """
    if not HAS_MATPLOTLIB:
        print("Matplotlib not available for plotting")
        return None

    n_total = len(img_info)
    if n_total == 0:
        return []

    # Resolve max_plot
    if isinstance(max_plot, str) and max_plot.lower() == 'all':
        n_show = n_total
        if n_show > 20:
            print(f"plot_segimg: about to create {n_show} figures. "
                  "Pass max_plot=<int> to limit.")
    else:
        n_show = min(int(max_plot), n_total)

    figs = []
    for k in range(n_show):
        info = img_info[k]
        fig, ax = plt.subplots(figsize=figsize_per)
        ax.imshow(info.img, cmap=cmap)

        for b in info.boundaries:
            ax.plot(b[:, 0] - info.dx, b[:, 1] - info.dy,
                    '-', color=boundary_color, linewidth=linewidth)

        if sub_reg is not None:
            ax.set_ylim(sub_reg[0][1], sub_reg[0][0])
            ax.set_xlim(sub_reg[1][0], sub_reg[1][1])

        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_title(f'{info.label}/{info.name} '
                     f'({len(info.boundaries)} boundaries)')
        fig.tight_layout()
        figs.append(fig)

    return figs
