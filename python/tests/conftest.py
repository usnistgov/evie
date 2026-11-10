"""Shared pytest configuration for the EVIE test suite."""

import os

# Non-interactive plotting for the whole suite.  This has to happen here,
# before any test module is imported: MPLBACKEND only takes effect if it is set
# before matplotlib is first imported, so a per-module setdefault works only
# while that module happens to be collected first.  When it is not, a test
# calling plt.show() opens a window and blocks until someone closes it -- the
# suite simply hangs.
os.environ.setdefault("MPLBACKEND", "Agg")


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "slow: slower integration tests (e.g. process-mode engine runs)",
    )
    # srqd warns when its reference fits its own reversal (a circle, an
    # ellipse, a straight segment), because the traversal of every curve is
    # then left to rounding.  No test may do that silently: one about the
    # warning itself asserts it with pytest.warns, which overrides this.
    config.addinivalue_line(
        "filterwarnings",
        "error:srqd. the reference shape fits its own reversal:UserWarning",
    )
