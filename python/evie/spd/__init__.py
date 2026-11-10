"""
SPD - Manifold operations on Symmetric Positive Definite matrices.

This module provides intrinsic mean computation, Principal Geodesic Analysis,
and geodesic operations (log/exp maps) on the SPD manifold.

Core Functions:
    SPD_intrinsicmean - Karcher mean on the SPD manifold
    SPD_PGA           - Principal Geodesic Analysis
    SPD_log           - Logarithm map
    SPD_exp           - Exponential map
    dist_SPD          - Affine-invariant distance from one matrix to many
    spd_vec           - Vectorize symmetric matrix
    spd_svec          - Isometric vectorization (off-diagonals x sqrt 2)

Author: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
Python port: Claude Code
"""

from .spd import (
    SPD_intrinsicmean,
    SPD_PGA,
    SPD_log,
    SPD_exp,
    dist_SPD,
    spd_vec,
    spd_svec,
    spd_unvec
)

__all__ = [
    'SPD_intrinsicmean',
    'SPD_PGA',
    'SPD_log',
    'SPD_exp',
    'dist_SPD',
    'spd_vec',
    'spd_svec',
    'spd_unvec',
]
