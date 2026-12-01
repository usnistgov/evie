"""Tests for evie.banner — ASCII art rendering."""

from pathlib import Path
from io import StringIO

import pytest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evie.banner import render_banner, LOGO
from evie.theme import make_console


class TestBanner:
    def _capture(self, **kwargs):
        buf = StringIO()
        console = make_console(file=buf, force_terminal=True, width=80)
        render_banner(console, **kwargs)
        return buf.getvalue()

    def test_includes_version(self):
        output = self._capture(version="1.0.0", cwd="/tmp")
        assert "1.0.0" in output

    def test_includes_cwd(self):
        output = self._capture(version="1.0", cwd="/my/project")
        assert "/my/project" in output

    def test_includes_last_session_when_provided(self):
        output = self._capture(
            version="1.0", cwd="/tmp",
            last_session="Last session: 2026-03-06 -- 42 shapes"
        )
        assert "42 shapes" in output

    def test_no_last_session_by_default(self):
        output = self._capture(version="1.0", cwd="/tmp")
        assert "Last session" not in output

    def test_greeting(self):
        output = self._capture(version="1.0", cwd="/tmp")
        assert "Evie" in output

    def test_ai_notice(self):
        """The owner, 2026-11-30: the notice is shown in the terminal when
        the terminal interface is launched."""
        from evie.terminal import AI_NOTICE
        buf = StringIO()
        console = make_console(file=buf, width=80, color_system=None)
        render_banner(console, version="1.0", cwd="/tmp")
        assert AI_NOTICE in " ".join(buf.getvalue().split())
