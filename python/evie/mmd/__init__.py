"""
MMD - Maximum Mean Discrepancy hypothesis testing on product manifolds.

This module provides two-sample hypothesis testing using MMD statistics
for comparing shape ensembles represented in Grassmannian and SPD coordinates.

Core Functions:
    mmd_test_boot   - Bootstrap-based MMD test
    mmd_from_gram   - MMD test read off a precomputed Gram matrix
    compute_witness - Witness-only subset of mmd_test_boot (no bootstrap)
    cell_witness    - The witness pmmd returns at one (r, n_re) cell
    witness_cell    - The grid cell whose witness shapemmd returns
    r_tested_at     - The r values tested at one n_re of the grid
    pmmd            - Product metric MMD: the two marginal tests
    gmmd            - Gated MMD: the gated explainable decision tree
    hsic_test       - Within-ensemble HSIC independence audit
    shapemmd        - Full pipeline: curves → SRQD → PGA → MMD
    shape_gmmd      - Full pipeline with the gated tree over an (r, n_re) grid
    sst_tPCA        - Tangent-space PCA for shape ensembles
    decision_land   - Compute accept/reject probabilities and ambiguity

Author: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
Python port: Claude Code
"""

from .mmd import (
    mmd_test_boot, mmd_from_gram, compute_witness, pmmd, gmmd, hsic_test,
    MMDResult, MMDParams, cell_witness, channel_witness, witness_channels,
    CHANNEL_SEED_OFFSET, draw_permutations_matlab, PERMUTATION_STREAMS,
)
from .shapemmd import (
    shapemmd, sst_tPCA, shape_gmmd, GatedGridResult, gated_phase_total,
    witness_cell, r_tested_at, tested_cells,
    attribution_code, ATTRIBUTION_LABELS,
    ATTR_NO_DISCREPANCY, ATTR_EXPLAINED_T, ATTR_EXPLAINED_L,
    ATTR_EXPLAINED_BOTH, ATTR_FTE, CH_GATE, CH_T, CH_L,
)
from .decision_land import decision_land, DecisionLandResult
from evie.planar_curves.sst_result import SSTResult

__all__ = [
    'mmd_test_boot',
    'mmd_from_gram',
    'compute_witness',
    'cell_witness',
    'channel_witness',
    'witness_channels',
    'CHANNEL_SEED_OFFSET',
    'draw_permutations_matlab',
    'PERMUTATION_STREAMS',
    'witness_cell',
    'r_tested_at',
    'tested_cells',
    'pmmd',
    'gmmd',
    'hsic_test',
    'MMDResult',
    'MMDParams',
    'shapemmd',
    'sst_tPCA',
    'shape_gmmd',
    'GatedGridResult',
    'gated_phase_total',
    'attribution_code',
    'ATTRIBUTION_LABELS',
    'ATTR_NO_DISCREPANCY',
    'ATTR_EXPLAINED_T',
    'ATTR_EXPLAINED_L',
    'ATTR_EXPLAINED_BOTH',
    'ATTR_FTE',
    'CH_GATE',
    'CH_T',
    'CH_L',
    'decision_land',
    'DecisionLandResult',
    'SSTResult',
]
