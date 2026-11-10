"""Tests for evie.workflows.collect_frame_warnings (frame-fraction warning UX).

keep_border segmentation emits a FrameFractionWarning per image whose kept shapes
hug the image frame. The TUI wraps segmentation in ``collect_frame_warnings`` so
those don't dump as raw per-image Python warnings but render as one aggregated,
styled Rich notice. Non-frame warnings must still pass through untouched.
"""

import io
import warnings
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rich.console import Console

from evie.img_seg import FrameFractionWarning
from evie.workflows import collect_frame_warnings


def _console():
    """Plain-text (non-terminal) console + its output buffer."""
    buf = io.StringIO()
    # force_terminal=False -> no ANSI; wide -> no wrapping, so substrings are contiguous
    return Console(file=buf, force_terminal=False, width=200), buf


class TestFrameFractionWarning:
    def test_is_user_warning_subclass(self):
        # library callers (non-EVIE) still see ordinary UserWarning behavior
        assert issubclass(FrameFractionWarning, UserWarning)

    def test_carries_structured_attrs(self):
        w = FrameFractionWarning("msg", n_shapes=3, threshold=0.15)
        assert w.n_shapes == 3
        assert w.threshold == 0.15
        assert "msg" in str(w)


class TestCollectFrameWarnings:
    def test_aggregates_counts_into_one_message(self):
        console, buf = _console()
        with collect_frame_warnings(console):
            for n in (1, 2, 1):  # three "images", 4 shapes total
                warnings.warn(FrameFractionWarning(
                    f"{n} shape(s)", n_shapes=n, threshold=0.01))
        out = buf.getvalue()
        assert "keep_border" in out
        assert "4 kept shapes" in out      # 1 + 2 + 1
        assert "3 images" in out
        assert "1%" in out                 # threshold formatted

    def test_singular_grammar(self):
        console, buf = _console()
        with collect_frame_warnings(console):
            warnings.warn(FrameFractionWarning("1", n_shapes=1, threshold=0.2))
        out = buf.getvalue()
        assert "1 kept shape " in out      # singular "shape"
        assert "1 image" in out            # singular "image"

    def test_no_warning_no_output(self):
        console, buf = _console()
        with collect_frame_warnings(console):
            pass
        assert buf.getvalue().strip() == ""

    def test_non_frame_warnings_pass_through(self):
        console, buf = _console()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with collect_frame_warnings(console):
                warnings.warn("unrelated deprecation", UserWarning)
                warnings.warn("another", FutureWarning)
        # the non-frame warnings reached the previous handler (the outer catcher)
        msgs = [str(w.message) for w in caught]
        assert "unrelated deprecation" in msgs
        assert "another" in msgs
        # and the aggregated frame notice did NOT fire
        assert "keep_border" not in buf.getvalue()

    def test_restores_showwarning_and_filters(self):
        console, _ = _console()
        before_show = warnings.showwarning
        before_filters = warnings.filters[:]
        with collect_frame_warnings(console):
            warnings.warn(FrameFractionWarning("x", n_shapes=1, threshold=0.1))
        assert warnings.showwarning is before_show
        assert warnings.filters == before_filters

    def test_restores_even_on_exception(self):
        console, _ = _console()
        before_show = warnings.showwarning
        try:
            with collect_frame_warnings(console):
                raise RuntimeError("boom")
        except RuntimeError:
            pass
        assert warnings.showwarning is before_show
