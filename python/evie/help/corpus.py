"""The help corpus: one set of pages, read by the dashboard and the TUI.

Every page is a Markdown file under ``topics/<section>/`` with a TOML header
between ``+++`` lines::

    +++
    id = "srqd"
    kind = "routine"                 # term | param | routine
    title = "srqd — standardized shapes"
    short = "One line, shown in listings."
    category = "sst"
    aliases = ["SRQD"]
    see_also = ["n_re", "stype"]
    python = "evie.planar_curves.srqd"   # routines: for `help srqd --full`
    matlab = "SRQD"                      # the twin in the other language
    sources = ["SegParams.scale"]        # params: where default + range live
    +++

    Body in a deliberately small Markdown subset: paragraphs, "- " bullets,
    "## " subheadings, ```fenced``` code, `code`, **bold**, and [[id]] or
    [[id|label]] links to other pages.

**Values are never typed into a page.**  A page names the fields it
documents in ``sources`` and the renderer reads each field's default from
the code (``SegParams`` / ``RunSpec.create``) and its valid range from
``evie.validation`` -- so ``help scale`` cannot drift from what runs.

Both readers consume :func:`render_blocks`: typed blocks rather than HTML,
which the dashboard renders with ``textContent`` and the TUI with Rich, so
no page content is ever interpreted as markup.
"""

from __future__ import annotations

import inspect
import re
import tomllib
from dataclasses import MISSING, dataclass, fields
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

TOPICS = Path(__file__).resolve().parent / "topics"

#: kind -> the section a reader lists it under
SECTIONS = {"term": "Glossary", "param": "Parameters", "routine": "Routines"}

#: kind -> {category key -> title}, in display order
CATEGORIES = {
    "term": {
        "shape": "Shapes and their representation",
        "manifold": "Manifolds",
        "output": "Results",
        "mmd": "Comparing two ensembles",
        "method": "Segmentation methods",
        "tda": "Topological data analysis",
    },
    "param": {
        "segmentation": "Segmentation",
        "ebsd": "EBSD orientation maps",
        "pipeline": "Shape pipeline",
        "mmd": "Two-sample test",
    },
    "routine": {
        "segmentation": "Getting curves",
        "sst": "Separable shape tensors",
        "manifold": "Manifold statistics",
        "mmd": "Two-sample tests",
    },
}

_REQUIRED = ("id", "kind", "title", "short", "category")
_OPTIONAL = ("aliases", "see_also", "sources", "python", "matlab")


@dataclass(frozen=True)
class Page:
    id: str
    kind: str
    title: str
    short: str
    category: str
    body: str
    path: str
    aliases: Tuple[str, ...] = ()
    see_also: Tuple[str, ...] = ()
    sources: Tuple[str, ...] = ()
    python: Optional[str] = None
    matlab: Optional[str] = None

    @property
    def section(self) -> str:
        return SECTIONS[self.kind]


class CorpusError(ValueError):
    """A page is malformed.  Raised at load, so a bad page fails loudly."""


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _parse(path: Path) -> Page:
    text = path.read_text(encoding="utf-8")
    if not text.startswith("+++"):
        raise CorpusError(f"{path.name}: must start with a +++ TOML header")
    try:
        _, header, body = text.split("+++", 2)
        meta = tomllib.loads(header)
    except ValueError as exc:
        raise CorpusError(f"{path.name}: bad header: {exc}") from exc
    missing = [k for k in _REQUIRED if not meta.get(k)]
    unknown = sorted(set(meta) - set(_REQUIRED) - set(_OPTIONAL))
    if missing or unknown:
        raise CorpusError(f"{path.name}: missing {missing}, unknown {unknown}")
    if meta["kind"] not in SECTIONS:
        raise CorpusError(f"{path.name}: kind must be one of {list(SECTIONS)}")
    if meta["category"] not in CATEGORIES[meta["kind"]]:
        raise CorpusError(
            f"{path.name}: category {meta['category']!r} is not one of "
            f"{list(CATEGORIES[meta['kind']])} for kind {meta['kind']!r}")
    return Page(
        id=meta["id"], kind=meta["kind"], title=meta["title"],
        short=meta["short"], category=meta["category"],
        body=body.strip(), path=str(path),
        aliases=tuple(meta.get("aliases", ())),
        see_also=tuple(meta.get("see_also", ())),
        sources=tuple(meta.get("sources", ())),
        python=meta.get("python"), matlab=meta.get("matlab"),
    )


def _key(s: str) -> str:
    return re.sub(r"[\s\-]+", "_", s.strip().lower())


@lru_cache(maxsize=1)
def _load() -> Tuple[Dict[str, Page], Dict[str, str]]:
    pages: Dict[str, Page] = {}
    lookup: Dict[str, str] = {}
    for path in sorted(TOPICS.rglob("*.md")):
        page = _parse(path)
        if page.id in pages:
            raise CorpusError(f"duplicate id {page.id!r} ({path.name})")
        pages[page.id] = page
    # ids first, so an alias can never shadow another page's id
    for page in pages.values():
        lookup[_key(page.id)] = page.id
    for page in pages.values():
        for alias in page.aliases:
            k = _key(alias)
            if lookup.get(k, page.id) != page.id:
                raise CorpusError(
                    f"alias {alias!r} of {page.id!r} collides with "
                    f"{lookup[k]!r}")
            lookup[k] = page.id
    return pages, lookup


def pages() -> List[Page]:
    """Every page, in id order."""
    return sorted(_load()[0].values(), key=lambda p: p.id.lower())


def get(key: str) -> Optional[Page]:
    """The page with this id or alias (case and -/_/space insensitive)."""
    all_pages, lookup = _load()
    pid = lookup.get(_key(key))
    return all_pages.get(pid) if pid else None


def search(text: str, limit: int = 12) -> List[Page]:
    """Pages matching *text*, best first: id/alias, then title, then the
    one-line summary, then the body."""
    words = [w for w in text.lower().split() if w]
    if not words:
        return []
    scored = []
    for page in pages():
        names = " ".join((page.id, *page.aliases)).lower()
        score = 0
        for w in words:
            if w in (page.id.lower(), *[a.lower() for a in page.aliases]):
                score += 100
            elif w in names:
                score += 40
            elif w in page.title.lower():
                score += 20
            elif w in page.short.lower():
                score += 8
            elif w in page.body.lower():
                score += 2
            else:
                score = 0
                break                  # every word must appear somewhere
        if score:
            scored.append((-score, page.id.lower(), page))
    return [p for *_, p in sorted(scored)[:limit]]


def index(kind: Optional[str] = None) -> List[dict]:
    """Sections -> categories -> page summaries, in display order."""
    out = []
    for k, section in SECTIONS.items():
        if kind is not None and k != kind:
            continue
        cats = []
        for cat, cat_title in CATEGORIES[k].items():
            members = [p for p in pages() if p.kind == k and p.category == cat]
            if members:
                cats.append({"key": cat, "title": cat_title, "pages": [
                    {"id": p.id, "title": p.title, "short": p.short}
                    for p in members]})
        out.append({"kind": k, "title": section, "categories": cats})
    return out


# ---------------------------------------------------------------------------
# Values from code
# ---------------------------------------------------------------------------

def _default(source: str) -> Any:
    owner, _, name = source.partition(".")
    if owner == "SegParams":
        from evie.img_seg.segmentation import SegParams
        for f in fields(SegParams):
            if f.name == name:
                if f.default is not MISSING:
                    return f.default
                if f.default_factory is not MISSING:     # type: ignore[misc]
                    return f.default_factory()           # type: ignore[misc]
        raise CorpusError(f"no SegParams field {name!r}")
    if owner == "RunSpec":
        from evie.engine.spec import RunSpec
        params = inspect.signature(RunSpec.create).parameters
        if name not in params:
            raise CorpusError(f"no RunSpec.create argument {name!r}")
        default = params[name].default
        return None if default is inspect.Parameter.empty else default
    raise CorpusError(f"unknown source owner in {source!r}")


def _fmt_value(v: Any) -> str:
    if v is None:
        return "none"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (tuple, list)):
        return "[" + ", ".join(_fmt_value(x) for x in v) + "]" if v else "none"
    if isinstance(v, float):
        return f"{v:g}"          # 2.0 -> 2, 0.15 -> 0.15, 1e-08 -> 1e-08
    return str(v)


def _fmt_range(name: str) -> str:
    from evie.validation import PARAM_CHOICES, PARAM_RANGES, _METHOD_PARAM_RULES
    if name in PARAM_CHOICES:
        return " | ".join(PARAM_CHOICES[name])
    if name in PARAM_RANGES:
        lo, hi, lo_open, hi_open = PARAM_RANGES[name]
    elif name in _METHOD_PARAM_RULES:
        _, lo, hi = _METHOD_PARAM_RULES[name]
        lo_open = hi_open = False
    else:
        return ""
    if hi is None:
        return f"{'>' if lo_open else '≥'} {_fmt_value(lo)}"
    return (f"{'(' if lo_open else '['}{_fmt_value(lo)}, {_fmt_value(hi)}"
            f"{')' if hi_open else ']'}")


def values(page: Page) -> List[dict]:
    """``[{name, default, valid}]`` for each field the page documents."""
    rows = []
    for source in page.sources:
        name = source.partition(".")[2]
        rows.append({"name": name, "default": _fmt_value(_default(source)),
                     "valid": _fmt_range(name)})
    return rows


# ---------------------------------------------------------------------------
# Rendering to blocks
# ---------------------------------------------------------------------------

_INLINE = re.compile(r"`([^`]+)`|\*\*([^*]+)\*\*|\[\[([^\]|]+)(?:\|([^\]]+))?\]\]")


def spans(text: str) -> List[dict]:
    """Inline markup -> ``[{t: text|code|bold|link, v, id?}]``."""
    out, pos = [], 0
    for m in _INLINE.finditer(text):
        if m.start() > pos:
            out.append({"t": "text", "v": text[pos:m.start()]})
        code, bold, link, label = m.groups()
        if code is not None:
            out.append({"t": "code", "v": code})
        elif bold is not None:
            out.append({"t": "bold", "v": bold})
        else:
            target = get(link)
            out.append({"t": "link", "id": target.id if target else link,
                        "v": label or link, "ok": target is not None})
        pos = m.end()
    if pos < len(text):
        out.append({"t": "text", "v": text[pos:]})
    return out


def links(page: Page) -> List[str]:
    """Every [[link]] target in the body, as written."""
    return [m.group(3) for m in _INLINE.finditer(page.body) if m.group(3)]


_TABLE_RULE = re.compile(r"^\|?[\s:\-|]+\|?$")


def _cells(line: str) -> List[List[dict]]:
    return [spans(c.strip()) for c in line.strip().strip("|").split("|")]


def _body_blocks(body: str) -> List[dict]:
    blocks: List[dict] = []
    para: List[str] = []
    items: List[str] = []
    rows: List[str] = []
    lines = body.splitlines()
    i = 0

    def flush():
        if para:
            blocks.append({"type": "para", "spans": spans(" ".join(para))})
            para.clear()
        if items:
            blocks.append({"type": "list", "items": [spans(x) for x in items]})
            items.clear()
        if rows:
            # a |---| rule after the first row marks it as the header
            header = len(rows) > 1 and bool(_TABLE_RULE.match(rows[1]))
            body_rows = [r for j, r in enumerate(rows)
                         if not (header and j == 1)]
            blocks.append({"type": "table", "header": header,
                           "rows": [_cells(r) for r in body_rows]})
            rows.clear()

    while i < len(lines):
        line = lines[i].rstrip()
        if line.startswith("|"):
            if para or items:
                flush()
            rows.append(line)
        elif rows:
            flush()
            continue                                  # re-read this line
        elif line.startswith("```"):
            flush()
            code = []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                code.append(lines[i])
                i += 1
            blocks.append({"type": "code", "text": "\n".join(code)})
        elif line.startswith("## "):
            flush()
            blocks.append({"type": "heading", "text": line[3:].strip()})
        elif line.startswith("- "):
            if para:
                flush()
            items.append(line[2:].strip())
        elif line.startswith("  ") and items:
            items[-1] += " " + line.strip()          # continuation of a bullet
        elif not line.strip():
            flush()
        else:
            if items:
                flush()
            para.append(line.strip())
        i += 1
    flush()
    return blocks


def docstring(page: Page) -> Optional[str]:
    """The live docstring of a routine page's function, if it has one."""
    if not page.python:
        return None
    import importlib
    mod, _, name = page.python.rpartition(".")
    try:
        obj = getattr(importlib.import_module(mod), name)
    except (ImportError, AttributeError):
        return None
    return inspect.getdoc(obj)


def view(page: Page, full: bool = False) -> dict:
    """Everything a reader needs to show one page."""
    blocks = _body_blocks(page.body)
    rows = values(page)
    if rows:
        blocks.append({"type": "values", "rows": rows})
    if full:
        doc = docstring(page)
        if doc:
            blocks.append({"type": "heading", "text": f"Full reference: {page.python}"})
            blocks.append({"type": "code", "text": doc})
    see = []
    for sid in page.see_also:
        target = get(sid)
        see.append({"id": target.id if target else sid,
                    "title": target.title if target else sid,
                    "ok": target is not None})
    return {
        "id": page.id, "kind": page.kind, "section": page.section,
        "category": CATEGORIES[page.kind][page.category],
        "title": page.title, "short": page.short,
        "python": page.python, "matlab": page.matlab,
        "aliases": list(page.aliases), "blocks": blocks, "see_also": see,
        "has_full": bool(page.python),
    }
