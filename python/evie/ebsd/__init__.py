"""
EBSD modality - grain boundaries from indexed orientation maps.

Reads ``.ctf`` / ``.ang`` orientation maps, reconstructs grains by
misorientation-threshold connected components, and emits closed boundary curves
in exactly the form ``SRQD`` already consumes.  This removes MTEX -- and
therefore MATLAB -- from the critical path for grain shape analysis.

Requires the optional extra::

    pip install -e "python/[ebsd]"      # from the repo root
    pip install -e ".[ebsd]"            # from python/

``orix`` supplies the crystal-symmetry algebra and file parsing.  It is
lazy-imported throughout, so the core pipeline imports and tests clean without
it.  Several defaults are still open questions pending confirmation with the
EBSD collaborators; each is marked COLLABORATOR DECISION where it appears.

Core functions:
    load_ebsd           - .ctf / .ang -> OrientationMap
    reconstruct_grains  - OrientationMap -> GrainMap
    grain_boundaries    - GrainMap -> closed curves

Author: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
"""

from .boundaries import grain_boundaries
from .segments import (
    boundary_segments,
    triple_points,
    fill_background,
    SegmentSet,
    TriplePoints,
)
from .grains import (
    EBSDParams,
    GrainMap,
    below_threshold,
    laue_max_angle,
    misorientation_angles,
    raw_misorientation_angles,
    reconstruct_grains,
)
from .io import (
    EBSD_EXTS,
    GRID_HEX,
    GRID_SQUARE,
    EBSDImportError,
    HexGridWarning,
    OrientationMap,
    load_ebsd,
)

__all__ = [
    'load_ebsd',
    'reconstruct_grains',
    'grain_boundaries',
    'boundary_segments',
    'triple_points',
    'fill_background',
    'SegmentSet',
    'TriplePoints',
    'OrientationMap',
    'GrainMap',
    'EBSDParams',
    'misorientation_angles',
    'raw_misorientation_angles',
    'below_threshold',
    'laue_max_angle',
    'EBSD_EXTS',
    'GRID_SQUARE',
    'GRID_HEX',
    'EBSDImportError',
    'HexGridWarning',
]
