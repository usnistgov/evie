"""The terminal UI's [?] help menu, driven with scripted input.

The corpus itself -- pages, links, coverage, values from code -- is tested in
test_help_corpus.py.  This file covers the TUI reader: that each section lists,
a typed topic opens, search works, and the menu exits cleanly.
"""

from io import StringIO
from unittest.mock import patch

from rich.console import Console

from evie.help import help_menu, print_index, print_topic
from evie.theme import EVIE_THEME


def _console():
    out = StringIO()
    return Console(file=out, width=110, theme=EVIE_THEME), out


def _run_menu(menu_choices, prompts):
    """Drive help_menu: *menu_choices* feed prompt_menu, *prompts* feed
    Prompt.ask (topic-to-open and search queries)."""
    console, out = _console()
    with patch("evie.prompts.prompt_menu", side_effect=menu_choices), \
         patch("rich.prompt.Prompt.ask", side_effect=prompts):
        help_menu(console)
    return out.getvalue()


def test_sections_list_and_a_topic_opens():
    text = _run_menu(["2", "q"], ["scale", ""])
    assert "Parameters" in text and "min_arc" in text        # the listing
    assert "scale: boundary smoothing" in text               # the page
    assert "[0, 20]" in text                                 # range from code


def test_routines_section_names_the_matlab_twin():
    text = _run_menu(["3", "q"], ["srqd", ""])
    assert "MATLAB: SRQD" in text


def test_search_then_open():
    text = _run_menu(["s", "q"], ["convexity radius", "cut_locus", ""])
    assert "cut_locus" in text and "π/4" in text


def test_tda_terms_are_reachable():
    """The old menu had no entry for the TDA category."""
    text = _run_menu(["1", "q"], [""])
    assert "persistence_diagram" in text


def test_unknown_topic_suggests():
    console, out = _console()
    assert print_topic(console, "smooth") is False
    assert "scale" in out.getvalue()


def test_index_never_truncates_ids():
    console, out = _console()
    print_index(console, "term")
    assert "reference_shape" in out.getvalue()
