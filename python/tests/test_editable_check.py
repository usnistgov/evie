"""The editable-install check in ``evie/__init__.py``.

evie 1.0.0 counted EVERY install as editable: it compared
``dist.locate_file("..")`` (the folder above site-packages) with the package
folder, which never match. Outside a virtual environment, in conda for
example, ``import evie`` then raised. The suite never saw it, because the
check is skipped under pytest and in CI. These tests import evie in a child
interpreter that is outside any environment, with neither skip in force.

The child is given an install record (a ``.dist-info`` folder) made here, for
a regular install and for an editable one, ahead of the source tree on its
path. That is what ``importlib.metadata`` reads, so it exercises the check
exactly as a real install would.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import evie

PYTHON_DIR = Path(evie.__file__).resolve().parent.parent

CHILD = (
    "import sys, warnings\n"
    "sys.path[:0] = [sys.argv[1], sys.argv[2]]\n"
    "with warnings.catch_warnings(record=True) as w:\n"
    "    warnings.simplefilter('always')\n"
    "    import evie\n"
    "print(evie.IS_EDITABLE, any('editable mode' in str(x.message) for x in w))\n"
)


def _plain_interpreter():
    """An interpreter outside any virtual or conda environment, or None."""
    exe = getattr(sys, "_base_executable", None) or sys.executable
    probe = subprocess.run(
        [exe, "-I", "-c",
         "import sys, os; print(sys.prefix != sys.base_prefix or "
         "os.path.isdir(os.path.join(sys.prefix, 'conda-meta')))"],
        capture_output=True, text=True)
    if probe.returncode != 0 or probe.stdout.strip() != "False":
        return None
    return exe


def _record(tmp_path, editable):
    site = tmp_path / "site"
    info = site / "evie-1.0.0.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: evie\nVersion: 1.0.0\n")
    if editable:
        (info / "direct_url.json").write_text(json.dumps(
            {"url": PYTHON_DIR.as_uri(), "dir_info": {"editable": True}}))
    return site


def _import_in_child(exe, site):
    env = {k: v for k, v in os.environ.items()
           if k not in ("CI", "PYTEST_CURRENT_TEST", "PYTHONPATH")}
    out = subprocess.run(
        [exe, "-I", "-c", CHILD, str(site), str(PYTHON_DIR)],
        capture_output=True, text=True, env=env)
    assert out.returncode == 0, out.stderr
    return out.stdout.split()


@pytest.fixture
def plain():
    exe = _plain_interpreter()
    if exe is None:
        pytest.skip("no interpreter outside a virtual or conda environment")
    return exe


def test_regular_install_imports_outside_a_venv(plain, tmp_path):
    """The 1.0.0 failure: a regular install, outside any environment."""
    assert _import_in_child(plain, _record(tmp_path, editable=False)) == \
        ["False", "False"]


def test_editable_install_outside_a_venv_warns_and_imports(plain, tmp_path):
    assert _import_in_child(plain, _record(tmp_path, editable=True)) == \
        ["True", "True"]


@pytest.mark.parametrize("text, expected", [
    (None, False),
    ('{"url": "https://pypi.org", "archive_info": {}}', False),
    ('{"url": "file:///x", "dir_info": {}}', False),
    ('{"url": "file:///x", "dir_info": {"editable": false}}', False),
    ('{"url": "file:///x", "dir_info": {"editable": true}}', True),
    ('not json', False),
    ('[1, 2]', False),
    ('{"dir_info": "editable"}', False),
])
def test_is_editable_reads_pep_610(text, expected):
    class Dist:
        def read_text(self, name):
            assert name == "direct_url.json"
            return text
    assert evie._is_editable(Dist()) is expected
