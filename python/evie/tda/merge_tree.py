"""
Merge-tree topological profile using gudhi extended persistence.

Replaces the ``topopy``/``nglpy`` merge tree from the original
``tda_modular.py`` with ``gudhi`` extended persistence — actively
maintained, no C++ region-graph binaries required.

Output format matches the original ``generate_profile`` convention:
a list of basin segments, each a list of ``[x, y]`` pairs.

``gudhi`` and ``networkx`` are lazy-imported.

Note on dimensionality: ``persistence_profile`` accepts 1-D or 2-D arrays
but always flattens to 1-D before computing extended persistence.  The
profile is therefore a 1-D topological summary of the scalar field values
regardless of input shape.  2-D grid topology is not captured; for
2-D persistent topology use ``evie.tda.cubical_persistence`` instead.
"""

from __future__ import annotations

from typing import List

import numpy as np


def _require_gudhi():
    try:
        import gudhi
        return gudhi
    except ImportError:
        raise ImportError(
            "gudhi is required for merge-tree profiles.\n"
            "Install with: pip install -e \"python/[tda]\""
        )


def _require_nx():
    try:
        import networkx as nx
        return nx
    except ImportError:
        raise ImportError(
            "networkx is required for merge-tree profiles.\n"
            "Install with: pip install -e \"python/[tda]\""
        )


def _build_simplex_tree_1d(values: np.ndarray, direction: int = 1):
    gd = _require_gudhi()
    st = gd.SimplexTree()
    f = direction * values
    for i, v in enumerate(f):
        st.insert([i], filtration=float(v))
    for i in range(len(f) - 1):
        st.insert([i, i + 1], filtration=float(max(f[i], f[i + 1])))
    st.make_filtration_non_decreasing()
    return st


def _extended_pairs(values_flat: np.ndarray, direction: int = 1) -> list[tuple[float, float]]:
    """Return H_0 extended persistence pairs (birth, death) for a 1-D array."""
    _require_gudhi()                    # a clear install message if it is missing
    st = _build_simplex_tree_1d(values_flat, direction)
    st.extend_filtration()
    dgms = st.extended_persistence()
    pairs = []
    for pt in dgms[0]:   # Ord_0
        pairs.append((pt[1][0], pt[1][1]))
    for pt in dgms[2]:   # Ext_0
        pairs.append((pt[1][0], pt[1][1]))
    return pairs


def _pairs_to_tree(pairs: list[tuple[float, float]]):
    """Convert H_0 extended pairs to a minimal NetworkX DiGraph merge tree."""
    nx = _require_nx()
    pairs_sorted = sorted(pairs, key=lambda p: p[1] - p[0], reverse=True)
    g = nx.DiGraph()
    for i, (b, d) in enumerate(pairs_sorted):
        g.add_node(i, birth=b, death=d, value=d)
    for i in range(1, len(pairs_sorted)):
        g.add_edge(0, i)
    return g, pairs_sorted


def persistence_profile(
    scalar_field: np.ndarray,
    direction: int = 1,
) -> List[List[List[float]]]:
    """Compute a topological profile from extended persistence.

    Replaces the original ``topopy``-based ``generate_profile``.  The output
    format is identical: a list of basin segments, each a list of
    ``[x, y]`` coordinate pairs suitable for line-plot visualisation.

    The input is always ravelled to 1-D before processing — the profile
    captures the 1-D topology of the value distribution, not 2-D grid
    connectivity.  For 2-D persistent topology use
    :func:`evie.tda.cubical_persistence`.

    Args:
        scalar_field: 1-D or 2-D numpy array of function values.
        direction:    ``1`` for sublevel (minima-first) trees,
                      ``-1`` for superlevel (maxima-first) trees.

    Returns:
        List of ``[[x1, y1], [x2, y2], ...]`` basin segments, one per
        H₀ extended persistence pair.  Each segment is a closed "teardrop"
        shaped profile suitable for ``matplotlib.plot``.
    """
    values = np.asarray(scalar_field, dtype=float)
    flat = values.ravel()
    pairs = _extended_pairs(flat, direction=direction)
    if not pairs:
        return []

    g, pairs_sorted = _pairs_to_tree(pairs)
    root = 0
    total_width = len(pairs_sorted)
    segments: List[List[List[float]]] = []

    def _build_segment(node_id: int, x_start: float, x_end: float):
        b, d = pairs_sorted[node_id][0], pairs_sorted[node_id][1]
        center = (x_start + x_end) / 2.0
        half = (x_end - x_start) / 2.0
        n_pts = max(4, int(half * 4))
        ys = np.linspace(b, d, n_pts)
        xs_r = [center + i * half / n_pts for i in range(n_pts)]
        xs_l = [-1 * (n_pts - i) * half / n_pts + center for i in range(n_pts)]
        pts = [[x, float(y)] for x, y in zip(xs_l, reversed(ys))] + \
              [[x, float(y)] for x, y in zip(xs_r, ys)]
        segments.append(pts)
        children = list(g.successors(node_id))
        if children:
            width_each = (x_end - x_start) / len(children)
            for k, child in enumerate(children):
                _build_segment(child, x_start + k * width_each,
                                x_start + (k + 1) * width_each)

    _build_segment(root, 0.0, float(total_width))
    return segments
