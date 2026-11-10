"""EVIE help: one corpus of pages -- glossary, parameters, routines.

The same pages are read by ``help`` in the dashboard terminal, the terminal
UI's [?] menu, and ``python -m evie --help-glossary`` / ``--help-topic``.
Pages live in ``topics/`` as Markdown with a TOML header; see
:mod:`evie.help.corpus` for the format and the rule that values are read from
the code rather than typed into a page.
"""

from .corpus import (CATEGORIES, SECTIONS, CorpusError, Page, get, index,
                     pages, search, values, view)
from .tui import help_menu, print_index, print_page, print_topic

__all__ = [
    "CATEGORIES", "SECTIONS", "CorpusError", "Page", "get", "index", "pages",
    "search", "values", "view", "help_menu", "print_index", "print_page",
    "print_topic",
]
