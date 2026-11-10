"""
Mapper: topological summary graph for high-dimensional point clouds.

Wraps ``kmapper`` (KeplerMapper).  Lazy-imported.
"""

from __future__ import annotations

import numpy as np


def _require_kmapper():
    try:
        import kmapper as km
        return km
    except ImportError:
        raise ImportError(
            "kmapper is required for Mapper graphs.\n"
            "Install with: pip install -e \"python/[tda]\""
        )


def run_mapper(
    points: np.ndarray,
    n_cubes: int = 10,
    overlap: float = 0.1,
    filter_func=None,
) -> tuple[dict, object]:
    """Compute a Mapper graph on a point cloud.

    Args:
        points:      ``(N, d)`` array of point coordinates.
        n_cubes:     Number of hypercube intervals in the cover.
        overlap:     Percent overlap between adjacent intervals.
        filter_func: Optional callable ``(points) -> lens`` that maps points
                     to a 1-D filter value.  Defaults to the first coordinate.

    Returns:
        ``(graph, mapper)`` — the Mapper graph dict and the KeplerMapper
        instance (useful for ``mapper.visualize``).
    """
    km = _require_kmapper()
    mapper = km.KeplerMapper(verbose=0)
    if filter_func is not None:
        lens = filter_func(points)
    else:
        lens = points[:, :1]
    graph = mapper.map(lens, points, cover=km.Cover(n_cubes=n_cubes, perc_overlap=overlap))
    return graph, mapper
