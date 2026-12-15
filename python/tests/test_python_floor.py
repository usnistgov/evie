"""setup.py stops an install on a too-old Python before anything is downloaded.

pip before 25.1 checks ``requires-python`` only after resolving every
dependency, so on Python 3.10 it fetched numpy, scipy and more and then failed
on Pillow without naming the Python version.  setup.py runs while pip prepares
evie's metadata, before that resolution.  These tests run it with a faked
interpreter version and a stand-in ``setuptools``, so they need neither an old
Python nor setuptools installed.
"""
import subprocess
import sys
import tomllib
from pathlib import Path

PY = Path(__file__).resolve().parents[1]
SETUP = PY / "setup.py"


def _floor():
    spec = tomllib.loads((PY / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"]["requires-python"]
    assert spec.startswith(">="), f"setup.py reads only '>=X.Y'; got {spec!r}"
    major, minor = spec[2:].strip().split(".")[:2]
    return int(major), int(minor)


def _run_setup_as(version):
    code = (
        "import sys, types\n"
        f"sys.version_info = {tuple(version) + (0, 'final', 0)!r}\n"
        "sys.modules['setuptools'] = types.SimpleNamespace(\n"
        "    setup=lambda: print('SETUP RAN'))\n"
        f"path = {str(SETUP)!r}\n"
        "exec(compile(open(path, encoding='utf-8').read(), path, 'exec'),\n"
        "     {'__file__': path, '__name__': '__main__'})\n")
    return subprocess.run([sys.executable, "-c", code], capture_output=True,
                          text=True, cwd=PY, timeout=60)


def test_requires_python_is_the_form_setup_py_reads():
    assert _floor() >= (3, 11)


def test_an_older_python_is_refused_before_setuptools_runs():
    major, minor = _floor()
    r = _run_setup_as((major, minor - 1))
    assert r.returncode != 0
    assert f"evie needs Python {major}.{minor} or newer" in r.stderr
    assert "SETUP RAN" not in r.stdout


def test_the_floor_itself_is_accepted():
    r = _run_setup_as(_floor())
    assert r.returncode == 0, r.stderr
    assert "SETUP RAN" in r.stdout


def test_soupsieve_floor_is_set_for_notebook_and_docs_extras():
    pyproject = tomllib.loads((PY / "pyproject.toml").read_text(encoding="utf-8"))
    extras = pyproject["project"]["optional-dependencies"]
    for name in ("notebooks", "docs"):
        assert "soupsieve>=4.0.0" in extras[name], (
            f"[{name}] must close soupsieve CVE-2026-126190, "
            "CVE-2026-126191 and CVE-2026-126193"
        )


def test_transitive_advisory_floors_are_set():
    # Floors on packages an extra reaches only indirectly.  A fresh resolve
    # picks fixed releases anyway; the floors stop an existing environment, or
    # a constrained install, from keeping a vulnerable one.
    pyproject = tomllib.loads((PY / "pyproject.toml").read_text(encoding="utf-8"))
    extras = pyproject["project"]["optional-dependencies"]
    expected = {
        "notebooks": ("jupyter-server>=2.21.0", "tornado>=6.6.1",
                      "urllib3>=2.8.0", "certifi>=2026.10.18"),
        "docs": ("jinja2>=3.1.6", "pygments>=2.20.0", "requests>=2.33.0",
                 "urllib3>=2.8.0", "certifi>=2026.10.18", "idna>=3.15",
                 "ipython>=8.10.0", "jupyter-core>=5.8.1", "tornado>=6.6.1"),
        "ebsd": ("urllib3>=2.8.0", "certifi>=2026.10.18"),
    }
    for name, floors in expected.items():
        for floor in floors:
            assert floor in extras[name], f"[{name}] must keep {floor}"
