"""
Witness function visualization for MMD two-sample hypothesis tests.

Provides a 2x2 panel layout splitting each ensemble's shapes by the sign
of their witness function value, plus witness distribution histograms.
Witness functions quantify each shape's contribution to the MMD statistic
— shapes with large absolute witness values contribute most to the
discrepancy between ensembles.

Author: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
Python port: Claude Code
"""

from typing import Any, List, Literal, Optional, Tuple, Union

import numpy as np

try:
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.figure import Figure
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

# Test column labels keyed by test parameter
_TEST_LABELS = {
    'gr': ['Grassmannian'],
    'spd': ['SPD'],
    'both': ['Grassmannian', 'SPD'],
}


def _fmt_scale(scale) -> str:
    """'2', or 'new 2, old 3' for per-label scales."""
    if isinstance(scale, dict):
        return ", ".join(f"{k} {float(v):g}" for k, v in scale.items()
                         if v is not None)
    return f"{float(scale):g}"


def witness_cell_text(col_label: str, cell) -> Optional[str]:
    """The test cell a witness column came from, as the dashboard writes it.

    ``cell`` is ``(r, n_re)`` or a mapping with ``r``, ``n_re`` and optionally
    ``scale``.  The SPD witness uses every SPD coordinate, so it does not
    depend on ``r`` and its text leaves ``r`` out.  ``None`` without a cell.
    """
    if cell is None:
        return None
    if isinstance(cell, dict):
        r, n_re, scale = cell.get("r"), cell.get("n_re"), cell.get("scale")
    else:
        r, n_re = cell[0], cell[1]
        scale = cell[2] if len(cell) > 2 else None
    parts = [] if col_label == 'SPD' else [f"r {int(r)}"]
    parts.append(f"n_re {int(n_re)}")
    if scale is not None and _fmt_scale(scale):
        parts.append(f"scale {_fmt_scale(scale)}")
    return " · ".join(parts)


def _extract_fields(SST):
    """Extract Xre, Xapprx, evals from an SST object (dict or dataclass)."""
    if isinstance(SST, dict):
        Xre = SST['Xre']
        Xapprx = SST.get('Xapprx')
        evals = SST.get('evals')
    else:
        Xre = SST.Xre
        Xapprx = getattr(SST, 'Xapprx', None)
        evals = getattr(SST, 'evals', None)
    return Xre, Xapprx, evals


def _bare_axes(ax):
    """Strip ticks and spines but leave title/ylabel intact."""
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _plot_subset(ax, Xre, Xapprx, evals, w, mask,
                 colormap, norm, fill, alpha, original_color):
    """Render shapes selected by mask, sorted largest-to-smallest."""
    indices = np.where(mask)[0]
    if indices.size == 0:
        return

    if evals is not None:
        order = indices[np.argsort(np.prod(evals[indices], axis=1))[::-1]]
    else:
        order = indices

    for i in order:
        # Original shape outline (light gray)
        X_orig = np.vstack([Xre[:, :, i], Xre[0:1, :, i]])
        ax.plot(X_orig[:, 0], X_orig[:, 1], '-',
                color=original_color, linewidth=0.5)

        # Approximation colored by witness value
        X = np.vstack([Xapprx[:, :, i], Xapprx[0:1, :, i]])
        color = colormap(norm(w[i]))

        if fill:
            ax.fill(X[:, 0], X[:, 1],
                    facecolor=color, alpha=alpha, edgecolor='none')
        else:
            ax.plot(X[:, 0], X[:, 1], '-', color=color, linewidth=1.5)


def plot_witness_shapes(
    SST1: Any,
    SST2: Any,
    wit1: Optional[np.ndarray],
    wit2: Optional[np.ndarray],
    test: Literal['gr', 'spd', 'both'] = 'both',
    lbl: Optional[Tuple[str, str]] = None,
    cmap: str = 'RdBu_r',
    alpha: float = 0.85,
    fill: bool = True,
    original_color: Union[str, Tuple] = (0.75, 0.75, 0.75),
    figsize: Tuple[float, float] = (9, 9),
    cell=None,
) -> Optional[List['Figure']]:
    """Four-panel shape overlays split by witness sign and ensemble.

    Each figure is a 2x2 grid:

        +-------------------------+-------------------------+
        | (0,0) SST1 with w > 0   | (0,1) SST2 with w > 0   |
        +-------------------------+-------------------------+
        | (1,0) SST1 with w < 0   | (1,1) SST2 with w < 0   |
        +-------------------------+-------------------------+

    Witness values are normalized globally to ``[-1, 1]`` by dividing by
    the maximum absolute witness across both ensembles, so the diverging
    colormap covers the full symmetric range and a single shared vertical
    colorbar describes every panel.

    Parameters
    ----------
    SST1, SST2 : SSTResult or dict
        SST structures with ``Xre``, ``Xapprx``, and ``evals`` fields.
        ``Xapprx`` must be populated (call ``sst_approx`` first).
    wit1 : ndarray, shape (N1, n_tests), or None
        Witness values for ensemble 1. None returns None.
    wit2 : ndarray, shape (N2, n_tests), or None
        Witness values for ensemble 2. None returns None.
    test : {'gr', 'spd', 'both'}
        Which test type(s) to visualize.
    lbl : tuple of str, optional
        Ensemble labels. Defaults to ``('Ensemble 1', 'Ensemble 2')``.
    cmap : str
        Diverging colormap name. Default ``'RdBu_r'``.
    alpha : float
        Face transparency for filled shapes. Default 0.85.
    fill : bool
        Filled polygons (True) or colored outlines (False). Default True.
    original_color : color-like
        Color for original shape outlines. Default light gray.
    figsize : tuple
        Figure size per figure. Default (9, 9).
    cell : tuple or dict, optional
        The test cell the witness came from, ``(r, n_re)`` or
        ``{"r", "n_re", "scale"}`` (``evie.mmd.witness_cell`` names the one
        ``shapemmd`` returns).  Named in each title; without it the title says
        "last feasible grid point".

    Returns
    -------
    figs : list of Figure, or None
        One figure per test type, or None if witnesses unavailable.

    Raises
    ------
    ValueError
        If SST1 or SST2 lacks Xapprx (need ``sst_approx`` first).
    """
    if not HAS_MATPLOTLIB:
        print("Matplotlib not available for plotting")
        return None

    if wit1 is None or wit2 is None:
        return None

    Xre1, Xapprx1, evals1 = _extract_fields(SST1)
    Xre2, Xapprx2, evals2 = _extract_fields(SST2)

    if Xapprx1 is None or Xapprx2 is None:
        raise ValueError(
            "SST Xapprx is None — call sst_approx() before plot_witness_shapes()"
        )

    if lbl is None:
        lbl = ('Ensemble 1', 'Ensemble 2')

    # Ensure 2-d witness arrays
    wit1 = np.atleast_2d(wit1) if wit1.ndim == 1 else wit1
    wit2 = np.atleast_2d(wit2) if wit2.ndim == 1 else wit2

    labels = _TEST_LABELS.get(test, ['Grassmannian', 'SPD'])
    colormap = plt.colormaps.get_cmap(cmap)
    norm = Normalize(vmin=-1.0, vmax=1.0)

    # Shared bounding box across all approximations and originals so every
    # panel uses the same axis limits and shapes look comparable in scale.
    all_pts = np.concatenate([
        Xapprx1.reshape(-1, 2),
        Xapprx2.reshape(-1, 2),
        Xre1.reshape(-1, 2),
        Xre2.reshape(-1, 2),
    ], axis=0)
    pad_x = 0.02 * (all_pts[:, 0].max() - all_pts[:, 0].min() + 1e-12)
    pad_y = 0.02 * (all_pts[:, 1].max() - all_pts[:, 1].min() + 1e-12)
    xlim = (all_pts[:, 0].min() - pad_x, all_pts[:, 0].max() + pad_x)
    ylim = (all_pts[:, 1].min() - pad_y, all_pts[:, 1].max() + pad_y)

    figs = []
    for col_idx, col_label in enumerate(labels):
        if col_idx >= wit1.shape[1] or col_idx >= wit2.shape[1]:
            break

        w1 = wit1[:, col_idx].astype(float)
        w2 = wit2[:, col_idx].astype(float)

        # Global normalization to [-1, 1]
        w_scale = max(np.max(np.abs(w1)),
                      np.max(np.abs(w2)),
                      1e-12)
        w1n = w1 / w_scale
        w2n = w2 / w_scale

        pos1 = w1n >= 0
        pos2 = w2n >= 0
        neg1 = ~pos1
        neg2 = ~pos2

        fig, axes = plt.subplots(2, 2, figsize=figsize,
                                 constrained_layout=True,
                                 sharex=True, sharey=True)

        # Top row: positive witness
        _plot_subset(axes[0, 0], Xre1, Xapprx1, evals1, w1n, pos1,
                     colormap, norm, fill, alpha, original_color)
        _plot_subset(axes[0, 1], Xre2, Xapprx2, evals2, w2n, pos2,
                     colormap, norm, fill, alpha, original_color)
        # Bottom row: negative witness
        _plot_subset(axes[1, 0], Xre1, Xapprx1, evals1, w1n, neg1,
                     colormap, norm, fill, alpha, original_color)
        _plot_subset(axes[1, 1], Xre2, Xapprx2, evals2, w2n, neg2,
                     colormap, norm, fill, alpha, original_color)

        for ax in axes.flat:
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
            ax.set_aspect('equal')
            _bare_axes(ax)

        # Column titles (ensemble labels)
        axes[0, 0].set_title(lbl[0], fontsize=12)
        axes[0, 1].set_title(lbl[1], fontsize=12)
        # Row labels (witness sign) — kept on the left column
        axes[0, 0].set_ylabel('w > 0', fontsize=12, labelpad=6)
        axes[1, 0].set_ylabel('w < 0', fontsize=12, labelpad=6)

        # Single shared vertical colorbar spanning all panels
        sm = plt.cm.ScalarMappable(cmap=colormap, norm=norm)
        sm.set_array([])
        fig.colorbar(sm, ax=axes.ravel().tolist(),
                     orientation='vertical',
                     label='Normalized witness value',
                     shrink=0.9, pad=0.02)

        where = witness_cell_text(col_label, cell) or 'last feasible grid point'
        fig.suptitle(f'{col_label} witness — {where}', fontsize=13)
        figs.append(fig)

    return figs


def plot_witness_hist(
    wit1: Optional[np.ndarray],
    wit2: Optional[np.ndarray],
    test: Literal['gr', 'spd', 'both'] = 'both',
    lbl: Optional[Tuple[str, str]] = None,
    bins: int = 20,
    figsize: Tuple[float, float] = (10, 6),
    cell=None,
) -> Optional[List['Figure']]:
    """Overlaid histograms of witness function values.

    Parameters
    ----------
    wit1 : ndarray, shape (N1, n_tests), or None
        Witness values for ensemble 1.
    wit2 : ndarray, shape (N2, n_tests), or None
        Witness values for ensemble 2.
    test : {'gr', 'spd', 'both'}
        Which test type(s) to visualize.
    lbl : tuple of str, optional
        Ensemble labels. Defaults to ('Ensemble 1', 'Ensemble 2').
    bins : int
        Number of histogram bins. Default 20.
    figsize : tuple
        Figure size per figure. Default (10, 6).
    cell : tuple or dict, optional
        The test cell the witness came from; see :func:`plot_witness_shapes`.

    Returns
    -------
    figs : list of Figure, or None
        One figure per test type, or None if witnesses unavailable.
    """
    if not HAS_MATPLOTLIB:
        print("Matplotlib not available for plotting")
        return None

    if wit1 is None or wit2 is None:
        return None

    if lbl is None:
        lbl = ('Ensemble 1', 'Ensemble 2')

    # Ensure 2-d
    wit1 = np.atleast_2d(wit1) if wit1.ndim == 1 else wit1
    wit2 = np.atleast_2d(wit2) if wit2.ndim == 1 else wit2

    labels = _TEST_LABELS.get(test, ['Grassmannian', 'SPD'])

    figs = []
    for col_idx, col_label in enumerate(labels):
        if col_idx >= wit1.shape[1] or col_idx >= wit2.shape[1]:
            break

        w1 = wit1[:, col_idx]
        w2 = wit2[:, col_idx]

        fig, ax = plt.subplots(figsize=figsize)
        ax.hist(w1, bins=bins, alpha=0.5, label=lbl[0], color='steelblue')
        ax.hist(w2, bins=bins, alpha=0.5, label=lbl[1], color='indianred')
        ax.axvline(0, color='k', linestyle='--', linewidth=1.0, alpha=0.7)
        ax.set_xlabel('Witness function value')
        ax.set_ylabel('Count')
        where = witness_cell_text(col_label, cell)
        ax.set_title(f'{col_label} Witness Distribution'
                     + (f' — {where}' if where else ''))
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        figs.append(fig)

    return figs
