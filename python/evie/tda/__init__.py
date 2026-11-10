"""
TDA modality — topological data analysis on point clouds and scalar fields.

Provides Vietoris-Rips and cubical persistence, persistence diagram
distances (Wasserstein, bottleneck), Mapper graphs, a merge-tree profiler,
and the two-parameter bifiltration (Betti₁ count surface) for grain
microstructures.

Requires the optional extra::

    pip install -e "python/[tda]"      # from the repo root
    pip install -e ".[tda]"            # from python/

``gudhi``, ``ripser``, ``persim``, and ``kmapper`` are lazy-imported so the
core pipeline imports and tests clean without them.  Importing this module
with none of the extras installed is always safe — errors are raised only
when a function is called.

Core functions:
    rips_persistence         - point cloud -> SimplexTree (gudhi) or diagram (ripser)
    cubical_persistence      - 2-D scalar field -> CubicalComplex (gudhi)
    wasserstein              - W₁ Wasserstein distance between two diagrams
    bottleneck               - bottleneck distance between two diagrams
    distance_matrix          - pairwise diagram distances for a list of diagrams
    run_mapper               - Mapper graph on a point cloud
    persistence_profile      - merge-tree topological profile (1-D scalar fields)
    betti_count_surface      - two-parameter Betti₁ count surface (grain bifiltration)
    betti_surface_from_intervals - recompute surface at a new ε grid without rerunning
    betti_integral_score     - reduce a surface to one scalar per sample (ranking),
                               optionally also per unit area
    persistent_intervals     - keep bars with lifetime >= median + k*scale*MAD
    filter_persistent        - apply that rule per sublevel; recount the surface
    plot_betti_surface       - filled contour plot of a BifiltrationResult

Author: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
"""

from .persistence import (
    rips_persistence,
    cubical_persistence,
    persistence_pairs,
    plot_persistence_diagram,
    plot_barcode,
)
from .distances import (
    wasserstein,
    bottleneck,
    distance_matrix,
    cluster_diagrams,
)
from .mapper import run_mapper
from .merge_tree import persistence_profile
from .bifiltration import (
    BifiltrationResult,
    BettiScore,
    betti_count_surface,
    betti_surface_from_intervals,
    betti_integral_score,
    persistent_intervals,
    filter_persistent,
    plot_betti_surface,
)

__all__ = [
    # persistence
    'rips_persistence',
    'cubical_persistence',
    'persistence_pairs',
    'plot_persistence_diagram',
    'plot_barcode',
    # distances
    'wasserstein',
    'bottleneck',
    'distance_matrix',
    'cluster_diagrams',
    # mapper
    'run_mapper',
    # merge tree
    'persistence_profile',
    # bifiltration
    'BifiltrationResult',
    'BettiScore',
    'betti_count_surface',
    'betti_surface_from_intervals',
    'betti_integral_score',
    'persistent_intervals',
    'filter_persistent',
    'plot_betti_surface',
]
