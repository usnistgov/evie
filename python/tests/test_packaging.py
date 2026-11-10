"""
Packaging invariants — what an installed wheel actually contains.

**Why this file exists.** `session_schema.json` was absent from the wheel for
its whole life. `package-data` declared only `"evie.gui"`, so
`session.py` found no schema file, fell through to `SESSION_SCHEMA = {}`, and
`_validate_session()` became a silent no-op for every `pip install` user --
validation that looks present and does nothing.

Neither existing gate could see it. The test suite runs from the repo, where
the file is on disk regardless of packaging. The release smoke test does
`import evie` and `evie --help`, neither of which touches the schema. A
packaging defect needs a packaging test.

These tests read the declared configuration rather than building a wheel:
building is slow, needs network on a cold cache, and would make the suite
depend on `build`/`setuptools` internals. The declaration is the thing that was
wrong, so the declaration is the thing pinned. `pyproject.toml:12-15` and the
release workflow's install-and-import step cover the built artefact.

Author: Claude Code
"""

import sys
import tomllib
from pathlib import Path

REPO_PY = Path(__file__).resolve().parents[1]
if str(REPO_PY) not in sys.path:
    sys.path.insert(0, str(REPO_PY))


def _pyproject():
    with open(REPO_PY / "pyproject.toml", "rb") as f:
        return tomllib.load(f)


def _package_data():
    return _pyproject()["tool"]["setuptools"]["package-data"]


class TestPackageData:
    def test_every_non_python_file_in_the_package_is_declared(self):
        """The general form of the bug, not just the one instance.

        Walks `evie/` for non-.py files and asserts each is covered by a
        `package-data` glob. Catches the *next* data file someone adds to a
        subpackage without declaring it, which is how this happened the
        first time.
        """
        from fnmatch import fnmatch

        declared = _package_data()
        pkg_root = REPO_PY / "evie"
        undeclared = []

        for path in sorted(pkg_root.rglob("*")):
            if not path.is_file() or path.suffix == ".py":
                continue
            if "__pycache__" in path.parts or path.suffix in {".pyc", ".md"}:
                continue
            rel = path.relative_to(pkg_root)
            # "evie.gui" + "static/*"  covers  evie/gui/static/app.js
            covered = any(
                fnmatch(
                    str(rel).replace("\\", "/"),
                    (key.replace("evie.", "").replace(".", "/") + "/" + pat).lstrip("/"),
                )
                for key, pats in declared.items()
                for pat in pats
            )
            if not covered:
                undeclared.append(str(rel).replace("\\", "/"))

        assert not undeclared, (
            "non-.py files inside evie/ that package-data does not cover, so "
            "they will be MISSING from the wheel:\n  " + "\n  ".join(undeclared)
        )

    def test_session_schema_is_declared(self):
        """The specific regression: the schema must be packaged."""
        assert "evie.schemas" in _package_data(), (
            "evie.schemas dropped from package-data -- session validation "
            "will silently no-op in an installed wheel"
        )

    def test_schema_file_actually_exists_where_session_looks_for_it(self):
        """Declaration and reality must agree."""
        from evie import session
        assert session.SESSION_SCHEMA, (
            "SESSION_SCHEMA is empty -- session.py could not find its schema, "
            "so _validate_session() is a no-op"
        )
        assert "properties" in session.SESSION_SCHEMA


class TestProjectMetadata:
    def test_readme_is_declared_and_present(self):
        proj = _pyproject()["project"]
        assert "readme" in proj, "no readme -- PyPI would show no description"
        assert (REPO_PY / proj["readme"]).is_file()

    def test_license_is_the_nist_software_statement(self):
        """Fails the day the declared licence drifts from the LICENSE text.

        LICENSE carries the NIST Software Licensing Statement (owner,
        2026-11-02), whose SPDX identifier is `NIST-Software`. A change to
        either is a decision for the owner, and the two must move together.
        """
        assert _pyproject()["project"].get("license") == "NIST-Software"


class TestResultsDir:
    """`results_dir()` must not write inside site-packages."""

    def test_repo_layout_resolves_to_repo_results(self):
        from evie.save import results_dir
        assert results_dir() == REPO_PY.parent / "results"

    def test_env_override_wins(self, tmp_path, monkeypatch):
        monkeypatch.setenv("EVIE_RESULTS_DIR", str(tmp_path / "elsewhere"))
        from evie.save import results_dir
        assert results_dir() == tmp_path / "elsewhere"

    def test_falls_back_to_home_outside_a_repo(self, tmp_path, monkeypatch):
        """Simulate an installed wheel: no python/pyproject.toml above evie/.

        The old `parents[2]` hop landed inside site-packages here -- somewhere
        the user never looks and that vanishes on reinstall.
        """
        monkeypatch.delenv("EVIE_RESULTS_DIR", raising=False)
        fake_pkg = tmp_path / "site-packages" / "evie"
        fake_pkg.mkdir(parents=True)
        (fake_pkg / "save.py").write_text("")

        import evie.save as save_mod
        monkeypatch.setattr(save_mod, "__file__", str(fake_pkg / "save.py"))
        assert save_mod.results_dir() == Path.home() / ".evie" / "results"

    def test_all_three_callers_agree(self):
        """load, save and session used to hold three copies of this path."""
        from evie.save import results_dir
        from evie.load import _results_dir
        from evie.session import _default_path
        assert _results_dir() == results_dir()
        assert _default_path() == results_dir() / "evie_sessions.json"
