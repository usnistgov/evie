"""The help corpus stays complete, consistent, and true to the code.

`help` is documentation users act on, so these tests pin what would otherwise
drift silently:

- every setting the run form offers, and every routine the engine calls, has a
  page -- a new one cannot land undocumented;
- every cross-link resolves;
- no page types a default the code already supplies (the README once said
  scale 5.0 while the code said 2.0);
- the declared ranges agree with what the validators actually enforce.

Each gate is also checked against a deliberately broken input, so a gate that
stopped biting would be noticed.
"""

import ast
import re
import sys
from dataclasses import fields
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

from evie.help import corpus

EVIE = Path(corpus.__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Loading and integrity
# ---------------------------------------------------------------------------

def test_corpus_loads_with_all_three_sections():
    by_kind = {k: [p for p in corpus.pages() if p.kind == k] for k in corpus.SECTIONS}
    assert len(by_kind["term"]) >= 40
    assert len(by_kind["param"]) >= 20
    assert len(by_kind["routine"]) >= 15


def test_every_link_and_see_also_resolves():
    broken = [(p.id, t) for p in corpus.pages()
              for t in (*corpus.links(p), *p.see_also) if corpus.get(t) is None]
    assert not broken, f"links to pages that do not exist: {broken}"


def test_lookup_ignores_case_hyphens_and_spaces():
    assert corpus.get("GR_PGA").id == "Gr_PGA"
    assert corpus.get("gMMD").id == "gmmd"                  # alias
    assert corpus.get("cut locus").id == "cut_locus"
    assert corpus.get("no-such-topic") is None


def test_search_ranks_names_above_body_mentions():
    assert corpus.search("smoothing")[0].id == "scale"      # alias of scale
    assert corpus.search("")== []
    assert all("permutation" in (p.title + p.short + p.body).lower()
               for p in corpus.search("permutation"))


def _write(tmp_path, name, header, body="Body."):
    f = tmp_path / name
    f.write_text(f"+++\n{header}\n+++\n{body}\n", encoding="utf-8")
    return f


@pytest.mark.parametrize("header, fragment", [
    ('id = "x"\nkind = "term"\ntitle = "t"\nshort = "s"', "missing"),
    ('id = "x"\nkind = "term"\ntitle = "t"\nshort = "s"\ncategory = "shape"\nbogus = 1',
     "unknown"),
    ('id = "x"\nkind = "term"\ntitle = "t"\nshort = "s"\ncategory = "segmentation"',
     "category"),
    ('id = "x"\nkind = "essay"\ntitle = "t"\nshort = "s"\ncategory = "shape"', "kind"),
])
def test_malformed_pages_are_refused(tmp_path, header, fragment):
    with pytest.raises(corpus.CorpusError, match=fragment):
        corpus._parse(_write(tmp_path, "bad.md", header))


def test_alias_collisions_are_refused(tmp_path, monkeypatch):
    base = 'kind = "term"\ntitle = "t"\nshort = "s"\ncategory = "shape"'
    _write(tmp_path, "a.md", f'id = "alpha_page"\n{base}\naliases = ["shared"]')
    _write(tmp_path, "b.md", f'id = "beta_page"\n{base}\naliases = ["Shared"]')
    monkeypatch.setattr(corpus, "TOPICS", tmp_path)
    corpus._load.cache_clear()
    try:
        with pytest.raises(corpus.CorpusError, match="collides"):
            corpus._load()
    finally:
        corpus._load.cache_clear()


# ---------------------------------------------------------------------------
# Coverage: nothing the user can set, and nothing the engine runs, is undocumented
# ---------------------------------------------------------------------------

#: Every setting the dashboard run form offers (and `.evierc` / headless carry).
FORM_SETTINGS = [
    "seg_type", "scale", "min_arc", "tol_int", "sub_reg", "keep_border",
    "frame_frac_warn", "seg_kw_per_label",
    "misorientation_threshold", "min_pixels", "ci_floor", "phase", "two_pass",
    "drop_irregular",
    "r", "n_re", "cut", "stype", "seed",
    "r_vals", "nre_vals", "alpha", "shuff", "test", "scales", "group_a",
    "group_b",
]


def _method_fields_in_app_js():
    """The per-method settings the dashboard form actually renders."""
    src = (EVIE / "gui" / "static" / "app.js").read_text(encoding="utf-8")
    block = src[src.index("const METHOD_FIELDS={"):]
    block = block[:block.index("};")]
    return sorted(set(re.findall(r"\['([a-z_]+)',", block)))


@pytest.mark.parametrize("name", FORM_SETTINGS + _method_fields_in_app_js())
def test_every_form_setting_has_a_page_showing_its_values(name):
    page = corpus.get(name)
    assert page is not None, f"no help page for form setting {name!r}"
    documented = [s.partition(".")[2] for s in page.sources]
    assert name in documented, (
        f"{name!r} resolves to page {page.id!r}, which does not list it in "
        f"`sources`, so its default and range would not be shown")


def test_the_form_method_list_is_what_the_test_reads():
    """Guard the guard: if the app.js parse ever finds nothing, the coverage
    test above would pass vacuously."""
    assert "morph_radius" in _method_fields_in_app_js()
    assert len(_method_fields_in_app_js()) >= 10


#: Imported by the runner but plumbing, not a pipeline routine a user reads about.
_RUNNER_PLUMBING = {
    "SegParams", "SSTResult", "ROOT_LABEL", "MMDParams",
    "discover_and_validate_images", "merge_preview_with_remainder",
    "compute_border_tags", "is_ensemble_dir", "label_indices",
    "srqd_phase_total", "mmd_phase_total",
}


def _routines_the_runner_imports():
    tree = ast.parse((EVIE / "engine" / "runner.py").read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("evie."):
            names.update(a.name for a in node.names)
    return sorted(names - _RUNNER_PLUMBING)


def test_every_routine_the_engine_calls_has_a_routine_page():
    routines = _routines_the_runner_imports()
    assert "srqd" in routines and "shapemmd" in routines     # the parse works
    missing = [n for n in routines
               if corpus.get(n) is None or corpus.get(n).kind != "routine"]
    assert not missing, f"engine routines with no routine page: {missing}"


def test_every_routine_page_points_at_real_code():
    for page in corpus.pages():
        if page.kind == "routine" and page.python:
            assert corpus.docstring(page), f"{page.id}: {page.python} not importable"


# ---------------------------------------------------------------------------
# Values come from code, never from the page
# ---------------------------------------------------------------------------

def test_values_are_read_from_the_code():
    from evie.img_seg.segmentation import SegParams
    row = {r["name"]: r for r in corpus.values(corpus.get("scale"))}["scale"]
    assert row["default"] == corpus._fmt_value(SegParams.scale)
    assert row["valid"] == "[0, 20]"
    alpha = corpus.values(corpus.get("alpha"))[0]
    assert alpha["valid"] == "(0, 1)"


def test_no_page_types_a_default_the_code_supplies():
    offenders = []
    for page in corpus.pages():
        body = page.body.lower()
        for source in page.sources:
            value = corpus._fmt_value(corpus._default(source)).lower()
            if value in ("none", "[]"):
                continue
            for phrase in (f"default {value}", f"default is {value}",
                           f"defaults to {value}", f"default: {value}",
                           f"(default {value})", f"default of {value}"):
                if phrase in body:
                    offenders.append((page.id, phrase))
    assert not offenders, (
        f"pages typing a default the code supplies (it will drift): {offenders}")


def test_the_typed_default_check_bites(monkeypatch):
    page = corpus.get("scale")
    fake = corpus.Page(**{**page.__dict__,
                          "body": page.body + "\nThe default is 2."})
    monkeypatch.setattr(corpus, "pages", lambda: [fake])
    with pytest.raises(AssertionError, match="typing a default"):
        test_no_page_types_a_default_the_code_supplies()


# ---------------------------------------------------------------------------
# The declared ranges agree with what is enforced
# ---------------------------------------------------------------------------

def _accepts(name, value, tmp_path):
    from evie.validation import validate_pipeline_params, validate_seg_params
    try:
        if name in ("r", "n_re"):
            kw = {"r": 10, "n_re": 100, "cut": False}
            kw[name] = value
            validate_pipeline_params(**kw)
        elif name in ("alpha", "shuff"):
            from evie.engine import RunSpec
            (tmp_path / "a").mkdir(exist_ok=True)
            (tmp_path / "b").mkdir(exist_ok=True)
            RunSpec.create("mmdg2image", str(tmp_path), {}, r_vals=[2],
                           nre_vals=[50], allow_external=True, **{name: value})
        else:
            validate_seg_params({name: value})
    except ValueError:
        return False
    return True


def test_declared_ranges_match_the_validators(tmp_path):
    from evie.validation import PARAM_RANGES
    for name, (lo, hi, lo_open, hi_open) in PARAM_RANGES.items():
        step = 1 if isinstance(lo, int) and not isinstance(lo, bool) else 1e-6
        assert _accepts(name, lo, tmp_path) is (not lo_open), f"{name} at {lo}"
        assert not _accepts(name, lo - step, tmp_path), f"{name} below {lo}"
        if hi is not None:
            assert _accepts(name, hi, tmp_path) is (not hi_open), f"{name} at {hi}"
            assert not _accepts(name, hi + step, tmp_path), f"{name} above {hi}"


def test_declared_choices_match_segparams_methods():
    from evie.img_seg.segmentation import SEG_METHODS
    from evie.validation import PARAM_CHOICES
    assert set(PARAM_CHOICES["seg_type"]) == set(SEG_METHODS)


# ---------------------------------------------------------------------------
# Rendering, in both readers
# ---------------------------------------------------------------------------

_BLOCK_TYPES = {"heading", "para", "list", "code", "table", "values"}


@pytest.mark.parametrize("page", corpus.pages(), ids=lambda p: p.id)
def test_every_page_renders_in_both_readers(page):
    view = corpus.view(page)
    assert {b["type"] for b in view["blocks"]} <= _BLOCK_TYPES
    from evie.help import print_page
    from evie.theme import EVIE_THEME          # every real caller passes it
    out = StringIO()
    print_page(Console(file=out, width=100, theme=EVIE_THEME), page)
    assert page.title in out.getvalue()


def test_full_appends_the_live_docstring():
    view = corpus.view(corpus.get("srqd"), full=True)
    assert any(b["type"] == "code" and "Parameters" in b["text"]
               for b in view["blocks"])


# ---------------------------------------------------------------------------
# The terminal UI and the command line
# ---------------------------------------------------------------------------

def _cli(monkeypatch, capsys, *argv):
    from evie.__main__ import cli
    monkeypatch.setattr(sys, "argv", ["evie", *argv])
    code = 0
    try:
        cli()
    except SystemExit as exc:
        code = exc.code or 0
    return code, capsys.readouterr().out


def test_help_topic_flag(monkeypatch, capsys):
    code, out = _cli(monkeypatch, capsys, "--help-topic", "cut_locus")
    assert code == 0 and "convexity radius" in out.lower()


def test_help_topic_unknown_suggests_and_fails(monkeypatch, capsys):
    code, out = _cli(monkeypatch, capsys, "--help-topic", "smooth")
    assert code == 1 and "scale" in out


def test_help_glossary_flag_lists_every_section(monkeypatch, capsys):
    code, out = _cli(monkeypatch, capsys, "--help-glossary")
    assert code == 0
    for section in corpus.SECTIONS.values():
        assert section in out
    assert "reference_shape" in out            # ids are never truncated


# ---------------------------------------------------------------------------
# The dashboard routes
# ---------------------------------------------------------------------------

@pytest.fixture
def client():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from evie.gui import create_app
    return TestClient(create_app(token="t"), base_url="http://localhost")


HDR = {"x-evie-token": "t"}


def test_help_routes_need_the_token(client):
    for path in ("/api/help", "/api/help/page/srqd", "/api/help/search?q=mmd"):
        assert client.get(path).status_code == 401


def test_help_index_page_and_search(client):
    idx = client.get("/api/help", headers=HDR).json()
    assert [s["kind"] for s in idx["sections"]] == ["term", "param", "routine"]
    page = client.get("/api/help/page/gMMD", headers=HDR).json()
    assert page["id"] == "gmmd" and page["matlab"] == "gMMD"
    hits = client.get("/api/help/search", params={"q": "permutation"},
                      headers=HDR).json()["results"]
    assert hits and all("id" in h for h in hits)


def test_help_page_404_carries_suggestions(client):
    r = client.get("/api/help/page/smooth", headers=HDR)
    assert r.status_code == 404
    assert "scale" in r.json()["detail"]["suggestions"]


def test_help_pages_are_blocks_not_html(client):
    """The frontend renders with textContent; the API must never hand it markup."""
    page = client.get("/api/help/page/gated_tree", headers=HDR).json()
    text = repr(page["blocks"])
    assert "<" not in text.replace("<-", "")
