"""The normal coordinates are named gr_coords and spd_coords, never T and S.

A field called ``T`` reads as a matrix transpose, and in Python it would sit
beside NumPy's ``.T``, which is one.  No result class may keep a ``T`` or ``S``
field alongside the new ones: code still writing ``res.T`` would then succeed
and leave ``gr_coords`` at its default of ``None``, a silent split instead of
an ``AttributeError``.
"""
import dataclasses

import pytest

from evie.grassmannian.grassmannian import PGAResult
from evie.planar_curves import SSTResult
from evie.planar_curves.pooled_sst import PooledSST
from evie.spd.spd import SPD_PGAResult


@pytest.mark.parametrize("cls, want", [
    (SSTResult, {"gr_coords", "spd_coords"}),
    (PooledSST, {"gr_coords", "spd_coords"}),
    (PGAResult, {"gr_coords"}),
    (SPD_PGAResult, {"spd_coords"}),
])
def test_result_classes_use_the_new_names(cls, want):
    names = {f.name for f in dataclasses.fields(cls)}
    assert want <= names
    assert not {"T", "S"} & names
