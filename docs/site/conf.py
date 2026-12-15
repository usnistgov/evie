"""Sphinx configuration for evie's documentation site.

The site documents the Python and MATLAB engines (not the terminal UI or the
dashboard). It is built from the repository it sits in:

- the Python reference from the docstrings of ``python/evie`` in THIS tree
  (``sys.path`` below), never from whatever evie happens to be installed;
- the MATLAB reference from the help text of ``matlab/``;
- the glossary, parameter and routine pages from ``python/evie/help/topics``,
  the same pages the dashboard's ``help`` and the terminal UI read;
- the how-to pages from ``examples/``, and the other pages from the
  repository's own Markdown (README, SECURITY.md, ...), included with their
  links rewritten (``_ext/evie_docs.py``);
- the tutorials from ``tutorials/*.ipynb``: copies of the notebooks that keep
  their stored outputs, written there when the release is made. They are NEVER
  executed.

Build: ``pip install -e "python/[docs]"``, then
``python -m sphinx -W -b html docs/site <out>``.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

# The tree being documented, ahead of any installed copy.
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(HERE / "_ext"))

import evie  # noqa: E402

# -- Project ------------------------------------------------------------------

project = "evie"
author = "Zach Grey"
release = evie.__version__
version = release
# Works of NIST employees are not subject to copyright in the United States
# (LICENSE); the NIST footer carries the agency's notices.
html_show_copyright = False

# -- Extensions ---------------------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "myst_nb",
    "evie_docs",
]

# Notebooks are rendered from their stored outputs, never run: the figures
# are curated, and several came from data that is not redistributed.
nb_execution_mode = "off"

# dollarmath: notebook 06 writes its mathematics as $...$. Nothing else on
# the site uses a dollar sign.
myst_enable_extensions = ["colon_fence", "deflist", "dollarmath"]
myst_heading_anchors = 3

autodoc_member_order = "bysource"
# Each function already has its own heading; autodoc's own entries would list
# every name twice in "On this page".
toc_object_entries = False
autodoc_typehints = "description"
napoleon_numpy_docstring = True
napoleon_google_docstring = True
# A class's "Attributes" become fields of that class, not separate targets:
# SRQDResult and SSTResult both have a field b, which would be ambiguous.
napoleon_use_ivar = True

# MATLAB entries: each function's own help text, read by evie_docs, which
# also reads examples/ and the Markdown files it includes from the repository.
evie_matlab_dir = str(REPO / "matlab")
evie_repo_dir = str(REPO)

# Pinned, never the floating default (a CDN URL naming only the major version
# would run whatever release is newest, chosen after publication).
mathjax_path = "https://cdn.jsdelivr.net/npm/mathjax@4.1.3/tex-mml-chtml.js"

exclude_patterns = ["_build", "**.ipynb_checkpoints"]
templates_path = ["_templates"]

# -- HTML ---------------------------------------------------------------------

html_theme = "pydata_sphinx_theme"
html_title = f"evie {release}"
html_static_path = ["_static"]
html_css_files = ["evie.css"]
html_js_files = ["evie-toc.js"]
html_theme_options = {
    "github_url": "https://github.com/usnistgov/evie",
    "navbar_align": "left",
    # "On this page" opens at its top level; evie-toc.js adds expand buttons.
    "show_toc_level": 1,
    "navigation_with_keys": False,
    "footer_start": [],
    "footer_end": [],
}
html_sidebars = {"index": []}
# Several pages are generated from a stub at build time, so their "source"
# would be a marker comment. Each MATLAB entry links its .m file instead.
html_show_sourcelink = False
html_copy_source = False
