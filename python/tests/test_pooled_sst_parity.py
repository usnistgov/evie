"""The literals in check_pooled_sst_parity.m still come out of Python's pooled_sst.

``matlab/Planar_Curves/check_pooled_sst_parity.m`` holds MATLAB's pooled_sst.m
to values that ``python/scripts/gen_pooled_sst_parity_fixture.py`` printed
from Python. This test reads those literals back out of the .m file and
recomputes them, so if Python's pooled_sst drifts, the gate notices here
instead of on the next MATLAB run. Ported to MATLAB before launch (the owner's
launch decision PAR-4, 2026-11-18).
"""

import importlib.util
import re
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
CHECK = REPO / "matlab" / "Planar_Curves" / "check_pooled_sst_parity.m"
GENERATOR = REPO / "python" / "scripts" / "gen_pooled_sst_parity_fixture.py"


def _literals():
    text = CHECK.read_text(encoding="utf-8")
    found = re.findall(r"^exp\.(\w+) = \[(.*?)\];", text, re.S | re.M)
    return {name: np.array([float(v) for v in body.split()]) for name, body in found}


def _generator():
    spec = importlib.util.spec_from_file_location("gen_pooled_sst_parity_fixture", GENERATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_matlab_check_literals_still_come_out_of_python():
    expected = _literals()
    got = _generator().expected()
    assert set(expected) == set(got) and expected, sorted(expected)
    for name, values in expected.items():
        err = np.max(np.abs(got[name] - values)) / np.max(np.abs(values))
        assert err <= 1e-10, f"{name}: {err:.3g}"
