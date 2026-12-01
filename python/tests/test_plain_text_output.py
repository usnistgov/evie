"""What evie prints to a terminal is plain text, and the commands survive the rest.

The owner's rule for release candidate 5 (2026-11-30): special characters are
worth keeping for things like help-page math, but glyphs in terminal output,
which can crash an otherwise simple script, are unnecessary.  On Windows,
output sent to a file or a pipe is encoded with the system code page (cp1252
in the US) unless UTF-8 mode is on, and a character outside it raises
``UnicodeEncodeError``.  A console never shows it, which is how it went
unseen; ``PYTHONIOENCODING=cp1252`` reproduces that pipe on any system.

Two guards:

- every string the library and the examples can print is ASCII, except text
  drawn in figures and help-page math, which are pinned below;
- the commands write what their output cannot encode (a help page's math, a
  user's folder name) as escape codes instead of crashing, so nothing is
  lost (the owner, 2026-11-30: better than ``?`` for debugging).
"""

import ast
import io
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from evie.terminal import AI_NOTICE, ai_notice, tolerate_unencodable_output

PYTHON_DIR = Path(__file__).resolve().parent.parent
REPO = PYTHON_DIR.parent
ROOTS = (PYTHON_DIR / "evie", REPO / "examples" / "python")

# Non-ASCII characters a non-docstring string may hold, per file, with their
# counts.  Only text a figure or the help corpus shows: matplotlib draws a
# figure, and help pages are printed by the commands, which tolerate it.
# Anything printed to a terminal from the library or an example is ASCII.
KEPT = {
    # figure titles: "<ensemble> -- d_GrxP" for the two ensembles
    "evie/cli/mmd_g2_image.py": {"\u2014": 2},
    # witness figure titles and their " . "-separated cell label
    "evie/plots/plot_witness.py": {"\u2014": 2, "\u00b7": 1},
    # the musketeer preview figure's title
    "evie/preview.py": {"\u2014": 1},
    # the bifiltration figure's axis labels: beta_1 and epsilon
    "evie/tda/bifiltration.py": {"\u03b2": 2, "\u2081": 2, "\u03b5": 1},
    # help-page math: a lower bound in a page's table of values
    "evie/help/corpus.py": {"\u2265": 1},
}


def _docstring_ids(tree):
    ids = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef,
                             ast.AsyncFunctionDef)):
            body = node.body
            if (body and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                ids.add(id(body[0].value))
    return ids


def _non_ascii_in_strings(path):
    """Counter of the non-ASCII characters in a file's non-docstring strings.

    Read through the syntax tree, so comments and docstrings are left out
    (docstrings keep their math: they are documentation, like help pages)
    and an f-string counts the same on every Python version.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docs = _docstring_ids(tree)
    found = Counter()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                and id(node) not in docs):
            found.update(c for c in node.value if ord(c) > 127)
    return found


def test_printed_strings_are_plain_ascii():
    seen = {}
    for root in ROOTS:
        for path in sorted(root.rglob("*.py")):
            found = _non_ascii_in_strings(path)
            if found:
                rel = path.relative_to(
                    PYTHON_DIR if root.name == "evie" else REPO).as_posix()
                seen[rel] = dict(found)
    unexpected = {k: v for k, v in seen.items() if KEPT.get(k) != v}
    missing = sorted(set(KEPT) - set(seen))
    assert not unexpected and not missing, (
        "a printed string gained a character outside ASCII, which crashes the "
        "program when its output goes to a file or pipe on Windows.  Write it "
        "in plain text ('->', '-', ':', '<=', 'beta_1').  Text drawn only in "
        "a figure, or help-page math, may be added to KEPT instead.\n"
        f"unexpected: {unexpected}\nno longer present: {missing}")


def test_the_ai_notice_is_plain_text_and_says_what_it_must():
    assert AI_NOTICE.isascii()
    flat = " ".join(ai_notice().split())
    assert flat == AI_NOTICE
    for phrase in ("python -m evie", "python -m evie.gui", "agentic AI models",
                   "Verify their results independently"):
        assert phrase in AI_NOTICE


def _root_readme():
    # In the development tree the published root README is kept as an
    # overlay; in the published tree it is the root README itself.
    overlay = REPO / "export" / "overlay" / "README.md"
    return overlay if overlay.is_file() else REPO / "README.md"


@pytest.mark.parametrize("which", ["package", "root"])
def test_the_readmes_carry_the_same_notice(which):
    """The package README and the root README quote the notice the two tools
    print, word for word."""
    path = PYTHON_DIR / "evie" / "README.md" if which == "package" else _root_readme()
    text = " ".join(path.read_text(encoding="utf-8")
                    .replace("`", "").replace(">", " ").split())
    assert AI_NOTICE in text


def _cp1252_stream():
    raw = io.BytesIO()
    return raw, io.TextIOWrapper(raw, encoding="cp1252", errors="strict")


def test_a_code_page_stream_escapes_what_it_cannot_encode():
    raw, out = _cp1252_stream()
    with pytest.raises(UnicodeEncodeError):
        out.write("r \u2265 0 in C:\\Users\\\u0141ukasz")
        out.flush()
    raw, out = _cp1252_stream()
    tolerate_unencodable_output(out)
    out.write("r \u2265 0 in C:\\Users\\\u0141ukasz")
    out.flush()
    # Escape codes, not "?": the character can still be read back.
    assert raw.getvalue().decode("cp1252") == "r \\u2265 0 in C:\\Users\\\\u0141ukasz"


def test_a_utf8_stream_is_left_alone():
    out = io.TextIOWrapper(io.BytesIO(), encoding="utf-8", errors="strict")
    tolerate_unencodable_output(out)
    assert out.errors == "strict"


def _run_cp1252(*args):
    env = dict(os.environ)
    env.pop("PYTHONUTF8", None)
    env["PYTHONIOENCODING"] = "cp1252"
    return subprocess.run([sys.executable, *args], capture_output=True,
                          env=env, cwd=str(REPO), timeout=120)


def test_a_help_page_with_math_prints_through_a_code_page_pipe():
    """`--help-topic` prints help-page math, which cp1252 cannot encode."""
    proc = _run_cp1252("-m", "evie", "--help-topic", "shuff")
    out = proc.stdout.decode("cp1252")
    assert proc.returncode == 0, proc.stderr.decode("cp1252", "replace")
    # The page's lower bound, "≥ 1", arrives as its escape code.
    assert "shuff" in out and "\\u2265 1" in out and "?" not in out


@pytest.mark.parametrize("module", ["evie.cli.g2_image", "evie.cli.mmd_g2_image"])
def test_the_recipes_start_through_a_code_page_pipe(module):
    proc = _run_cp1252("-m", module, "--help")
    assert proc.returncode == 0, proc.stderr.decode("cp1252", "replace")
