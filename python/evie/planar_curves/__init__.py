"""
Planar_Curves - Shape standardization and reparameterization for curve ensembles.

This module provides the Square-Root Quadrature Decomposition (SRQD) and
supporting functions for processing ensembles of curves into standardized
representations suitable for statistical shape analysis.  Although named for
the canonical planar (2D) case, SRQD, reparameterization, and reconstruction
are generic in the ambient embedding dimension d (d=2 planar, d=3 space
curves); only closed/periodic alignment is planar-specific.

Core Functions:
    srqd            - Compute SRQD of a shape ensemble
    arc_length_reparam - Arc-length reparameterization via cubic splines
    affine_trans    - Affine standardization (polar decomposition)
    cycl_procrustes_fft - Fast cyclic Procrustes alignment
    unique_points   - Remove duplicate landmarks (all-pairs)
    unique_arc      - Remove arc-length-close landmarks (consecutive)
    unique_lndmk    - Unified landmark deduplication dispatcher
    gauss_legendre  - Gauss-Legendre quadrature nodes and weights
    sst_pdist       - Chart-free pairwise distances (dGr, dSPD, dProd) between SST points
    pooled_sst      - Several ensembles in one shared chart: one reference shape,
                      one pair of Karcher means and PGA bases, one dProd scale
    chiral_reference - A closed reference with no rotational or mirror symmetry,
                      so neither the seam nor the traversal can tie

Parallel Computing:
    get_available_backends - Report parallel-backend availability
    select_backend         - Pick the SRQD dispatch backend (sequential vs multiprocess)

Author: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
Python port: Claude Code
"""

from .srqd import srqd, SRQDResult
from .arc_length_reparam import arc_length_reparam, ReparamResult
from .affine_trans import affine_trans
from .cycl_procrustes import cycl_procrustes_fft
from .utils import (
    unique_points, unique_arc, unique_lndmk, gauss_legendre, polygon_centroid,
)
from .sst_approx import sst_approx, compute_reconstruction_errors, sst_rmse, RMSEResult
from .sst_result import SSTResult
from .sst_pdist import sst_pdist, SSTPdist
from .pooled_sst import pooled_sst, PooledSST
from .reference_shapes import chiral_reference
from .minimin_dist import minimin_dist
from .knn_minimin import knn_minimin
from .parallel import get_available_backends, select_backend, HAS_NUMBA

__all__ = [
    'srqd',
    'SRQDResult',
    'SSTResult',
    'arc_length_reparam',
    'ReparamResult',
    'affine_trans',
    'cycl_procrustes_fft',
    'unique_points',
    'unique_arc',
    'unique_lndmk',
    'gauss_legendre',
    'polygon_centroid',
    'sst_approx',
    'compute_reconstruction_errors',
    'sst_rmse',
    'RMSEResult',
    # Distance and KNN
    'sst_pdist',
    'SSTPdist',
    'pooled_sst',
    'PooledSST',
    'chiral_reference',
    'minimin_dist',
    'knn_minimin',
    # Parallel computing
    'get_available_backends',
    'select_backend',
    'HAS_NUMBA',
]
