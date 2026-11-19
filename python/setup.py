"""Refuse an unsupported Python before any dependency is downloaded.

pip checks ``requires-python`` in pyproject.toml before resolving evie's
dependencies only from pip 25.1.  An older pip, including the one Python 3.10
bundles, resolves first: on Python 3.10 it downloads numpy, scipy,
scikit-image and more, then fails on Pillow with a message that never names
the Python version.  setuptools runs this file while pip prepares evie's
metadata, before that resolution, so the check below stops the install early
with any pip.

The floor is read from pyproject.toml, which stays its single source, and the
check runs before setuptools is imported.  Everything else about the build is
configured in pyproject.toml.
"""
import re
import sys
from pathlib import Path

_TEXT = (Path(__file__).resolve().parent / "pyproject.toml").read_text(encoding="utf-8")
_FLOOR = re.search(r'^requires-python\s*=\s*">=\s*(\d+)\.(\d+)"', _TEXT, re.M)
if _FLOOR is None:
    sys.exit("setup.py: could not read requires-python from pyproject.toml")
_NEED = (int(_FLOOR[1]), int(_FLOOR[2]))
if tuple(sys.version_info[:2]) < _NEED:
    sys.exit(f"evie needs Python {_NEED[0]}.{_NEED[1]} or newer; this is Python "
             f"{sys.version_info[0]}.{sys.version_info[1]}. Create the virtual "
             f"environment with a newer Python, for example "
             f"'python{_NEED[0]}.{_NEED[1]} -m venv .venv'.")

from setuptools import setup  # noqa: E402  (after the check, on purpose)

setup()
