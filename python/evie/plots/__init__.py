"""
Plots - Visualization functions for TDA-SST shape analysis.

This module provides plotting utilities for visualizing SST results,
PGA coordinates, reconstruction errors, and manifold distances.

Core Functions:
    plot_sst                    - Plot shapes colored by manifold distance
    plot_shapes_overlay         - Overlay shape boundaries on image
    plot_reconstruction_comparison - Compare original vs reconstructed shapes
    plot_pga_coordinates        - Scatter matrix of PGA coordinates
    plot_distance_scatter       - Scatter plot of Gr vs SPD distances

Decision Landscape:
    plot_study1                 - 1D MMD values with decision scatter
    plot_study2                 - 2D filled contour decision map
    plot_decision               - Full decision visualization suite
    plot_scale_sweep            - Visualize decisions across scale parameter sweep
    (decision_land lives in the MMD package — see MMD/decision_land.py)

Witness Functions:
    plot_witness_shapes         - Shape overlays colored by signed witness value
    plot_witness_hist           - Witness value distribution histograms

Author: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
Python port: Claude Code
"""

from .plot_sst import (
    plot_sst,
    plot_shapes_overlay,
    plot_reconstruction_comparison,
    plot_pga_coordinates,
    plot_distance_scatter,
    plot_segimg
)

from .decision_landscape import (
    plot_study1,
    plot_study2,
    plot_decision,
    plot_scale_sweep,
)

from .plot_witness import (
    plot_witness_shapes,
    plot_witness_hist,
)

__all__ = [
    'plot_sst',
    'plot_shapes_overlay',
    'plot_reconstruction_comparison',
    'plot_pga_coordinates',
    'plot_distance_scatter',
    'plot_segimg',
    # Decision landscape (decision_land + DecisionLandResult moved to MMD/)
    'plot_study1',
    'plot_study2',
    'plot_decision',
    'plot_scale_sweep',
    # Witness functions
    'plot_witness_shapes',
    'plot_witness_hist',
]
