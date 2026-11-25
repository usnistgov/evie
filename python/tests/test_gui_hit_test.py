"""The dashboard's image hit test picks the innermost shape.

A shape inside another (a hole, a grain inside a grain) lies inside the
enclosing outline too. Taking the first outline that contains the cursor made
the inner shape impossible to hover or pin, so ``hitAt`` takes the smallest
containing outline, by the area recorded when each outline is drawn.

Driving the dashboard checks the behavior; these tests keep the structure in
``app.js`` from regressing.
"""
import re

from evie.gui import STATIC_DIR

JS = (STATIC_DIR / "app.js").read_text(encoding="utf-8")


def _body(name: str) -> str:
    """The text of ``function name(...) { ... }``, braces matched."""
    m = re.search(r"\bfunction " + re.escape(name) + r"\s*\(", JS)
    assert m, f"function {name} not found in app.js"
    i = JS.index("{", m.end())
    depth = 0
    for j in range(i, len(JS)):
        if JS[j] == "{":
            depth += 1
        elif JS[j] == "}":
            depth -= 1
            if depth == 0:
                return JS[m.start():j + 1]
    raise AssertionError(f"unbalanced braces in {name}")


def test_hit_test_takes_the_smallest_containing_outline():
    body = _body("hitAt").replace(" ", "")
    assert "inPoly(h.pts,mx,my)" in body
    assert "h.area<best.area" in body


def test_every_outline_records_its_area():
    pushes = re.findall(r"imgHit\[\w+\]\.push\(\{[^}]*\}\)", JS)
    assert pushes, "no outline is recorded for hit testing"
    for push in pushes:
        assert "area:polyArea(" in push.replace(" ", ""), push


def test_no_hit_test_takes_the_first_outline():
    rest = JS.replace(_body("hitAt"), "")
    loops = re.findall(r"for\s*\(\s*const\s+\w+\s+of\s+imgHit\[", rest)
    assert not loops, "a hit test reads imgHit directly instead of hitAt()"
