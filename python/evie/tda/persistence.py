"""
Persistence computation: Vietoris-Rips and cubical complexes.

Uses ``gudhi`` as the primary backend.  ``ripser`` is supported as a
faster alternative for Rips persistence when available.

Both backends are lazy-imported; importing this module with neither
installed is safe — errors are raised only when a function is called.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np


def _require_gudhi():
    try:
        import gudhi
        return gudhi
    except ImportError:
        raise ImportError(
            "gudhi is required for persistence computation.\n"
            "Install with: pip install -e \"python/[tda]\""
        )


def _require_ripser():
    try:
        import ripser
        return ripser
    except ImportError:
        raise ImportError(
            "ripser is required for ripser-backend persistence.\n"
            "Install with: pip install -e \"python/[tda]\""
        )


def rips_persistence(
    points: np.ndarray,
    max_dim: int = 2,
    backend: str = "gudhi",
) -> Any:
    """Compute Vietoris-Rips persistence on a point cloud.

    Args:
        points:   (N, d) array of point coordinates.
        max_dim:  Maximum homology dimension to compute.
        backend:  ``"gudhi"`` returns a ``gudhi.SimplexTree`` with persistence
                  already computed.  ``"ripser"`` returns a dict with a
                  ``"dgms"`` key (list of (K, 2) diagram arrays per dimension).

    Returns:
        ``gudhi.SimplexTree`` for ``backend="gudhi"``, or a ``ripser`` result
        dict for ``backend="ripser"``.
    """
    if backend == "ripser":
        rp = _require_ripser()
        return rp.ripser(points, maxdim=max_dim)

    gd = _require_gudhi()
    rc = gd.RipsComplex(points=points)
    st = rc.create_simplex_tree(max_dimension=max_dim)
    st.compute_persistence()
    return st


def cubical_persistence(scalar_field: np.ndarray) -> object:
    """Compute cubical persistence on a 2-D scalar field.

    Args:
        scalar_field: 2-D array of function values.  A shape ``(H, W, 1)``
                      singleton is squeezed automatically.

    Returns:
        ``gudhi.CubicalComplex`` with persistence already computed.
    """
    gd = _require_gudhi()
    field = scalar_field
    if field.ndim == 3 and field.shape[2] == 1:
        field = np.squeeze(field, axis=2)
    if field.ndim != 2:
        raise ValueError(f"Expected a 2-D scalar field, got shape {field.shape}")
    cc = gd.CubicalComplex(top_dimensional_cells=field)
    cc.compute_persistence()
    return cc


def persistence_pairs(simplex_tree) -> list[tuple[float, float]]:
    """Extract ``(birth, death)`` pairs from a gudhi SimplexTree."""
    return [(b, d) for (_, (b, d)) in simplex_tree.persistence()]


def plot_persistence_diagram(
    simplex_tree,
    dimension: Optional[int] = None,
    ax=None,
    title: str = "",
):
    """Plot a persistence diagram from a gudhi SimplexTree.

    Args:
        simplex_tree: Computed gudhi SimplexTree.
        dimension:    If given, restrict to this homology dimension.
        ax:           Existing matplotlib axes; created if ``None``.
        title:        Optional axes title.
    """
    gd = _require_gudhi()
    import matplotlib.pyplot as plt

    diag = simplex_tree.persistence()
    if dimension is not None:
        diag = [pt for pt in diag if pt[0] == dimension]
    if ax is None:
        ax = plt.gca()
    gd.plot_persistence_diagram(diag, axes=ax)
    ax.set_title(title)
    return ax


def plot_barcode(simplex_tree, ax=None):
    """Plot a persistence barcode from a gudhi SimplexTree."""
    gd = _require_gudhi()
    import matplotlib.pyplot as plt

    diag = simplex_tree.persistence()
    if ax is None:
        ax = plt.gca()
    gd.plot_persistence_barcode(diag, axes=ax)
    return ax
