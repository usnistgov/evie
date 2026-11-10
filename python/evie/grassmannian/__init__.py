"""
Grassmannian - Manifold operations on the Grassmannian Gr(p, n).

This module provides intrinsic mean computation, Principal Geodesic Analysis,
and geodesic operations (log/exp maps) on the Grassmannian manifold.  The
operations are generic in the representative dimension p: Gr(2, n) for planar
shapes (the canonical case) and Gr(3, n) for space curves.

Core Functions:
    Gr_intrinsicmean   - Karcher mean on the Grassmannian
    Gr_PGA             - Principal Geodesic Analysis
    Gr_log             - Logarithm map (with Procrustes alignment)
    Gr_exp             - Exponential map
    Gr_parallel_trans  - Parallel transport along a geodesic (Edelman Thm. 2.4)
    dGr_np             - Geodesic distance between two points (principal angles)

Author: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
Python port: Claude Code
"""

from .grassmannian import (
    Gr_intrinsicmean,
    Gr_PGA,
    Gr_log,
    Gr_exp,
    Gr_parallel_trans,
    dGr_np,
    procrustes_match
)

__all__ = [
    'Gr_intrinsicmean',
    'Gr_PGA',
    'Gr_log',
    'Gr_exp',
    'Gr_parallel_trans',
    'dGr_np',
    'procrustes_match',
]
