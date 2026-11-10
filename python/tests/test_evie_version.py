"""Single-source-of-truth check for the package version.

`pyproject.toml` reads the version dynamically from `evie.__version__`
(see `[tool.setuptools.dynamic]`).  These two values should never disagree
at runtime, but they can drift when someone edits `python/evie/__init__.py`
without re-running `pip install -e python/` to regenerate the editable
install's package metadata.  This test fails loudly in that case rather than
letting a stale wheel ship with a misleading version string.

The release workflow performs an analogous check at tag time
(`.github/workflows/release.yml` -> "Verify tag matches evie/__version__"),
which guards the published artifact.  This test guards local development.
"""

import importlib.metadata

import pytest

import evie


def test_init_version_matches_installed_metadata():
    try:
        installed = importlib.metadata.version("evie")
    except importlib.metadata.PackageNotFoundError:
        pytest.skip(
            "evie is not installed; run `pip install -e python/` to enable "
            "this drift check."
        )

    assert evie.__version__ == installed, (
        f"Version drift detected:\n"
        f"  evie.__version__         = {evie.__version__!r}\n"
        f"  installed package version = {installed!r}\n"
        f"Re-run `pip install -e python/` to refresh the editable-install "
        f"metadata after editing python/evie/__init__.py."
    )


def test_cli_version_flag(capsys):
    """`python -m evie --version` must print `evie <version>` and exit 0.

    Uses argparse's built-in ``action='version'`` which calls ``sys.exit(0)``
    after printing.  Catches the SystemExit so pytest can inspect stdout.
    """
    import sys
    from evie.__main__ import cli

    saved_argv = sys.argv
    sys.argv = ["evie", "--version"]
    try:
        with pytest.raises(SystemExit) as exc_info:
            cli()
        assert exc_info.value.code == 0
    finally:
        sys.argv = saved_argv

    out = capsys.readouterr().out
    assert out.strip() == f"evie {evie.__version__}"
