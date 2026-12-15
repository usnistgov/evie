"""Pages generated at build time from their single sources.

Nothing generated is written to disk. A stub page holds one marker comment,
``<!-- evie:generate WHAT -->``, and the ``source-read`` event replaces it with
Markdown built from:

- ``python/evie/help/topics``, through :mod:`evie.help.corpus` (the reader the
  dashboard and the terminal UI use): ``help:term:<category>`` and
  ``help:param:<category>``, one page per category;
- ``reference/api.toml``: ``api:<id>``, one page per evie package in the style
  of scikit-image's API reference (a summary table, then every public function
  and class), each with its MATLAB twin beneath; and ``api-index``;
- ``examples/``: ``howto:<track>/<step>``, one page per worked example, the
  Python script and its MATLAB twin, named and titled by the tables in
  ``examples/README.md``;
- any Markdown file of the repository: ``include:<path>`` (the whole file) or
  ``include:<path>#<heading-slug>`` (one section). Its relative links are
  rewritten: to the page of this site that includes the target, otherwise to
  the file on GitHub, since the site holds no copy of the repository.

Python entries come from autodoc. MATLAB entries come from each file's own help
text, shown as MATLAB's ``help`` prints it (sphinxcontrib-matlabdomain read that
text as reStructuredText, which it is not: DOC-4).

``[[id]]`` / ``[[id|label]]`` links become cross-references to ``help-<id>``.
Coverage is checked when the build starts: a help category, a reference page,
an evie package, a MATLAB folder or a worked example that no page shows is a
warning, so a ``-W`` build fails rather than leaving something out.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import pkgutil
import posixpath
import re
import tomllib
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from sphinx.util import logging

logger = logging.getLogger(__name__)

MARKER = re.compile(r"<!--\s*evie:generate\s+(\S+)\s*-->")
#: corpus.py's inline grammar: code spans first, so a link inside one is text
INLINE = re.compile(r"`[^`]+`|\*\*[^*]+\*\*|\[\[([^\]|]+)(?:\|([^\]]+))?\]\]")
GITHUB = "https://github.com/usnistgov/evie"
REPO_URL = f"{GITHUB}/blob/main"
#: evie packages that are the terminal UI, the dashboard or their plumbing
NOT_LIBRARY = {"gui", "engine", "workflows", "cli", "help", "schemas"}


def warn(msg: str, *args) -> None:
    logger.warning("evie_docs: " + msg, *args)


def _corpus():
    from evie.help import corpus  # the tree's own copy (conf.py's sys.path)
    return corpus


# -- the help corpus ----------------------------------------------------------

def label(page_id: str) -> str:
    return "help-" + page_id.lower()


def short_name(title: str) -> str:
    """What the page's heading, and so "On this page", shows.

    "FTE: failed to explain" -> "FTE"; "Kernel bandwidth (sig, median
    heuristic)" -> "Kernel bandwidth"; "Grassmannian Gr(d, n)" is kept whole.
    """
    if ":" in title:
        return title.split(":", 1)[0].strip()
    return re.sub(r"\s+\([^()]*\)$", "", title).strip()


def links(text: str, where: str) -> str:
    """``[[id]]`` -> ``{ref}`text <help-id>```, leaving code spans alone."""
    corpus = _corpus()

    def sub(m: re.Match) -> str:
        if m.group(1) is None:
            return m.group(0)
        written, given = m.group(1).strip(), m.group(2)
        page = corpus.get(written)
        if page is None:
            warn("%s links to [[%s]], which is no help page", where, written)
            return given or written
        text = given or (written.replace("_", " ") if page.kind == "term" else written)
        return "{ref}`%s <%s>`" % (text, label(page.id))

    return INLINE.sub(sub, text)


def _demote(body: str, levels: int) -> str:
    """Push the body's own ``#`` headings ``levels`` deeper (outside fences)."""
    out, fenced = [], False
    for line in body.splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
        if not fenced and levels and re.match(r"#{1,6} ", line):
            line = "#" * levels + line
        out.append(line)
    return "\n".join(out)


def page_body(page, heading_level: int) -> str:
    """One help page's body as MyST, its subheadings under ``heading_level``."""
    corpus = _corpus()
    parts = [_demote(links(page.body.strip(), page.path), heading_level - 1)]
    rows = corpus.values(page)
    if rows:
        parts.append("| Field | Default | Valid values |\n|---|---|---|" + "".join(
            f"\n| `{r['name']}` | {r['default']} | {r['valid']} |" for r in rows))
    if page.see_also:
        parts.append("See also: " + ", ".join(
            links(f"[[{s}]]", page.path) for s in page.see_also) + ".")
    return "\n\n".join(parts)


def help_section(page, level: int) -> str:
    heading = short_name(page.title)
    lead = f"*{page.title}*\n\n" if heading != page.title else ""
    return (f"({label(page.id)})=\n{'#' * level} {heading}\n\n{lead}"
            f"{page.short}\n\n{page_body(page, level + 1)}\n")


def help_category(kind: str, category: str) -> str:
    corpus = _corpus()
    title = corpus.CATEGORIES[kind].get(category)
    if title is None:
        warn("help category %r is not in corpus.CATEGORIES[%r]", category, kind)
        return ""
    pages = sorted((p for p in corpus.pages() if p.kind == kind and p.category == category),
                   key=lambda p: short_name(p.title).lower())
    return f"# {title}\n\n" + "\n".join(help_section(p, 2) for p in pages)


# -- the API reference --------------------------------------------------------

@dataclass
class Entry:
    """One section of a reference page: a Python object and/or MATLAB functions."""
    name: str
    python: str | None = None          # dotted path, as documented
    kind: str = "function"             # function | class
    matlab: list[str] = field(default_factory=list)
    help: object | None = None         # a routine page of the help corpus


@lru_cache(maxsize=None)
def api(srcdir: str) -> dict:
    with open(Path(srcdir) / "reference" / "api.toml", "rb") as f:
        return tomllib.load(f)


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


@lru_cache(maxsize=None)
def matlab_files(matlab_dir: str, skip_folders: tuple, skip_prefixes: tuple) -> dict:
    """``name -> path`` for every MATLAB file that is API."""
    out = {}
    root = Path(matlab_dir)
    for f in sorted(root.rglob("*.m")):
        rel = f.relative_to(root)
        if rel.parts[0] in skip_folders or f.name.startswith(skip_prefixes):
            continue
        if f.stem in out:
            warn("MATLAB name %r is in two folders: %s, %s", f.stem, out[f.stem], f)
        out[f.stem] = f
    return out


def _folder(path: Path, matlab_dir: Path) -> str:
    rel = path.parent.relative_to(matlab_dir).as_posix()
    return "." if rel in ("", ".") else rel


def public(package: str) -> list[tuple[str, object]]:
    """``(name, object)`` for the package's ``__all__``, defined in the package."""
    mod = importlib.import_module(f"evie.{package}")
    out = []
    for name in getattr(mod, "__all__", []):
        obj = getattr(mod, name)
        defined_here = getattr(obj, "__module__", "").startswith(mod.__name__)
        if (inspect.isfunction(obj) or inspect.isclass(obj)) and defined_here:
            out.append((name, obj))
    return out


def constants(package: str) -> list[tuple[str, object]]:
    mod = importlib.import_module(f"evie.{package}")
    return [(n, getattr(mod, n)) for n in getattr(mod, "__all__", [])
            if not (inspect.isfunction(getattr(mod, n)) or inspect.isclass(getattr(mod, n))
                    or inspect.ismodule(getattr(mod, n)))]


@lru_cache(maxsize=None)
def plan(srcdir: str, matlab_dir: str) -> dict:
    """Every reference page's entries, with twins and help pages assigned once."""
    cfg = api(srcdir)
    skip = cfg.get("skip", {})
    mfiles = matlab_files(matlab_dir, tuple(skip.get("matlab_folders", [])),
                          tuple(skip.get("matlab_prefixes", [])))
    twins = cfg.get("twins", {})
    unclaimed = dict(mfiles)
    by_norm: dict[str, list[str]] = {}
    for m in mfiles:
        by_norm.setdefault(_norm(m), []).append(m)

    pages: dict[str, list[Entry]] = {}
    for page in cfg["page"]:
        entries = []
        if page["package"]:
            for name, obj in public(page["package"]):
                path = f"evie.{page['package']}.{name}"
                e = Entry(name, path, "class" if inspect.isclass(obj) else "function")
                if path in twins:
                    e.matlab = list(twins[path])
                elif e.kind == "function":
                    e.matlab = [m for m in by_norm.get(_norm(name), []) if m in unclaimed][:1]
                for m in e.matlab:
                    if m not in mfiles:
                        warn("api.toml pairs %s with MATLAB %r, which is not shipped", path, m)
                    unclaimed.pop(m, None)
                entries.append(e)
        pages[page["id"]] = entries
    # MATLAB functions nobody claimed go on the page that shows their folder.
    folder_page = {f: p["id"] for p in cfg["page"] for f in p["matlab"]}
    for m, path in unclaimed.items():
        pid = folder_page.get(_folder(path, Path(matlab_dir)))
        if pid is None:
            warn("MATLAB folder %r is on no reference page (api.toml)",
                 _folder(path, Path(matlab_dir)))
            continue
        pages[pid].append(Entry(m, None, "matlab", [m]))

    # Routine help pages open the section of the function they document.
    corpus = _corpus()
    index = {e.python: e for es in pages.values() for e in es if e.python}
    by_matlab = {m: e for es in pages.values() for e in es for m in e.matlab}
    for p in corpus.pages():
        if p.kind != "routine":
            continue
        e = None
        if p.python:
            obj = _resolve(p.python)
            e = next((x for x in index.values() if obj is not None
                      and _resolve(x.python) is obj), None)
        if e is None and p.matlab:
            e = by_matlab.get(p.matlab)
        if e is None:
            warn("help page %r (%s / %s) documents nothing the reference shows",
                 p.id, p.python, p.matlab)
            continue
        e.help = p
    return {"pages": pages, "mfiles": mfiles}


def _resolve(dotted: str):
    parts = dotted.split(".")
    for i in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:i]))
        except ImportError:
            continue
        try:
            for attr in parts[i:]:
                obj = getattr(obj, attr)
        except AttributeError:
            return None
        return obj
    return None


_FUNCTION = re.compile(r"^\s*function\b(.*)$")


def matlab_help(path: Path) -> tuple[str, list[str]]:
    """``(signature, help lines)`` as MATLAB's ``help`` shows them.

    The signature is the ``function`` line, continuations joined (empty for a
    script). The help is the first comment block after it, or failing that the
    file's first comment block, with ``%`` and common indentation removed.
    """
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    start = next((i for i, ln in enumerate(lines) if _FUNCTION.match(ln)), None)
    sig, after = "", 0
    if start is not None:
        i = start
        while True:
            part = lines[i].split("%", 1)[0].rstrip()
            more = part.endswith("...")
            sig += part[:-3] if more else part
            i += 1
            if not more or i >= len(lines):
                break
        sig = re.sub(r"\s+", " ", _FUNCTION.match(sig).group(1)).strip()
        after = i

    def block(j: int) -> list[str]:
        out = []
        while j < len(lines) and lines[j].lstrip().startswith("%"):
            out.append(lines[j].lstrip()[1:])
            j += 1
        return out

    text = block(after) if start is not None else []
    if not text:
        j = 0
        while j < len(lines) and not lines[j].lstrip().startswith("%"):
            j += 1
        text = block(j)
    while text and not text[-1].strip():
        text.pop()
    pad = min((len(t) - len(t.lstrip()) for t in text if t.strip()), default=0)
    return sig, [t[pad:].rstrip() for t in text]


def _h1(name: str, text: list[str]) -> tuple[str, list[str]]:
    """Split MATLAB's H1 line (the name in capitals, then a summary) off."""
    first = text[0].split(None, 1) if text else []
    if first and first[0].upper().rstrip(":") == name.upper():
        rest = text[1:]
        while rest and not rest[0].strip():
            rest = rest[1:]
        return (first[1].strip() if len(first) > 1 else ""), rest
    return "", text


def matlab_summary(name: str, mfiles: dict) -> str:
    path = mfiles.get(name)
    if path is None:
        return ""
    return _h1(name, matlab_help(path)[1])[0]


def matlab_entry(name: str, mfiles: dict, matlab_dir: Path) -> str:
    path = mfiles.get(name)
    if path is None:
        return f"`{name}`: not shipped.\n"
    sig, text = matlab_help(path)
    if not text:
        warn("%s has no help text", path.name)
    summary, rest = _h1(name, text)
    rel = path.relative_to(matlab_dir.parent).as_posix()
    shown = sig or f"{name}  % script"
    out = [f"(matlab-{name.lower()})=",
           f":::{{rubric}} `{shown}`\n:class: evie-matsig\n:::",
           (summary + " " if summary else "") + f"[`{rel}`]({REPO_URL}/{rel})"]
    if rest:
        out.append("```text\n" + "\n".join(rest) + "\n```")
    return "\n\n".join(out) + "\n"


def _cell(text: str) -> str:
    return text.replace("|", "\\|").strip()


def _first_line(obj) -> str:
    doc = inspect.getdoc(obj) or ""
    return doc.strip().split("\n\n")[0].replace("\n", " ")


def api_page(pid: str, srcdir: Path, matlab_dir: Path) -> str:
    cfg = api(str(srcdir))
    page = next((p for p in cfg["page"] if p["id"] == pid), None)
    if page is None:
        warn("reference page %r is not in api.toml", pid)
        return ""
    p = plan(str(srcdir), str(matlab_dir))
    entries, mfiles = p["pages"][pid], p["mfiles"]
    notes = cfg.get("notes", {})
    pkg = page["package"]

    where = []
    if pkg:
        where.append(f"`evie.{pkg}`")
    where += [f"MATLAB `matlab/{f}`" if f != "." else "MATLAB `matlab/`" for f in page["matlab"]]
    out = [f"# {page['title']}\n", " · ".join(where) + "\n"]
    if page.get("only"):
        out.append(":::{note}\n" + page["only"].strip() + "\n:::\n")
    if pkg:
        # The package docstring's first paragraph only: the rest lists the
        # package's functions, which the summary table below does better.
        intro = _first_line(importlib.import_module(f"evie.{pkg}"))
        if intro:
            out.append(intro + "\n")

    # The summary table, as scikit-image's API pages open.
    rows = []
    for e in entries:
        if e.python:
            role = "py:class" if e.kind == "class" else "py:func"
            py = "{%s}`~%s`" % (role, e.python)
            summary = _first_line(_resolve(e.python))
        else:
            py, summary = "", matlab_summary(e.name, mfiles)
        mat = ", ".join("{ref}`%s <matlab-%s>`" % (m, m.lower()) for m in e.matlab)
        rows.append(f"| {py} | {mat} | {_cell(summary)} |")
    if rows:
        out.append(":::{container} evie-summary\n| Python | MATLAB | |\n|---|---|---|\n"
                   + "\n".join(rows) + "\n:::\n")

    for e in entries:
        heading = e.name if e.python else f"{e.name}.m"
        if e.help is not None:
            out.append(f"({label(e.help.id)})=")
        out.append(f"## {heading}\n")
        if e.help is not None:
            out.append(page_body(e.help, 3) + "\n")
        note = notes.get(e.python or f"matlab:{e.name}")
        if note:
            out.append(":::{note}\n" + links(note.strip(), f"api.toml:{e.name}") + "\n:::\n")
        if e.python:
            directive = "autoclass" if e.kind == "class" else "autofunction"
            opts = "\n   :members:" if e.kind == "class" else ""
            out.append(f"```{{eval-rst}}\n.. {directive}:: {e.python}{opts}\n```\n")
        if e.matlab:
            if e.python:
                out.append(":::{rubric} MATLAB\n:class: evie-lang\n:::\n")
            out.extend(matlab_entry(m, mfiles, matlab_dir) for m in e.matlab)

    consts = constants(pkg) if pkg else []
    if consts:
        out.append("## Constants\n\n| Name | Value |\n|---|---|\n" + "\n".join(
            f"| `{n}` | `{_cell(repr(v))[:120]}` |" for n, v in consts) + "\n")
    return "\n".join(out)


def api_index(srcdir: Path, matlab_dir: Path) -> str:
    cfg = api(str(srcdir))
    p = plan(str(srcdir), str(matlab_dir))
    rows = []
    for page in cfg["page"]:
        es = p["pages"][page["id"]]
        n_py = sum(1 for e in es if e.python)
        n_m = sum(len(e.matlab) for e in es)
        pkg = f"`evie.{page['package']}`" if page["package"] else ""
        mat = ", ".join(f"`{f}`" if f != "." else "`matlab/`" for f in page["matlab"])
        rows.append(f"| {{doc}}`{page['id']}` | {pkg} | {mat} | {n_py} | {n_m} |")
    toc = "\n".join(page["id"] for page in cfg["page"])
    return ("| Page | Python | MATLAB | Python entries | MATLAB entries |\n"
            "|---|---|---|---|---|\n" + "\n".join(rows) +
            f"\n\n```{{toctree}}\n:hidden:\n\n{toc}\n```\n")


# -- which page generates what ---------------------------------------------------

@lru_cache(maxsize=None)
def markers(srcdir: str) -> dict:
    """``marker -> docname`` for every marker in the site's pages."""
    out = {}
    root = Path(srcdir)
    for f in sorted(root.rglob("*.md")):
        doc = f.relative_to(root).with_suffix("").as_posix()
        for m in MARKER.finditer(f.read_text(encoding="utf-8")):
            out[m.group(1)] = doc
    return out


def site_docs(srcdir: str) -> dict:
    """``repository path -> docname`` for every file a page includes whole."""
    return {what[len("include:"):]: doc for what, doc in markers(srcdir).items()
            if what.startswith("include:") and "#" not in what}


# -- repository files, included with their links rewritten -----------------------

HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
#: a Markdown link or image; its text may hold one level of brackets
MD_LINK = re.compile(r"(!?)\[((?:[^\[\]]|\[[^\[\]]*\])*)\]\(([^()\s]+)\)")
#: a code span that is not a link's whole text
CODE_SPAN = re.compile(r"(?<!\[)`([^`\n]+)`(?!\])")


def slug(text: str) -> str:
    """A heading's anchor as GitHub and MyST write it."""
    text = re.sub(r"[`*]", "", text).strip().lower()
    return re.sub(r"[^\w\- ]", "", text).replace(" ", "-")


def _headings(lines: list[str]) -> list[tuple[int, int, str]]:
    """``(index, level, slug)`` of every heading outside a code fence."""
    out, fenced = [], False
    for i, ln in enumerate(lines):
        if ln.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
            continue
        m = None if fenced else HEADING.match(ln)
        if m:
            out.append((i, len(m.group(1)), slug(m.group(2))))
    return out


def _shift(lines: list[str], by: int) -> list[str]:
    out, fenced = [], False
    for ln in lines:
        if ln.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
        m = None if fenced or not by else HEADING.match(ln)
        if m:
            ln = "#" * max(1, min(6, len(m.group(1)) + by)) + " " + m.group(2)
        out.append(ln)
    return out


def _href(target_doc: str, docname: str, frag: str) -> str:
    rel = posixpath.relpath(target_doc + ".md", posixpath.dirname(docname) or ".")
    return rel + (f"#{frag}" if frag else "")


def rewrite_links(text: str, src: str, docname: str, repo: Path, whole: bool,
                  srcdir: str) -> str:
    """Point the relative links of repository file ``src`` at the site or GitHub.

    A target this site includes whole links to its page; anything else in the
    repository links to GitHub (``tree`` for a folder). A target that does not
    exist is a warning: the link is already broken in the repository.
    """
    docs = site_docs(srcdir)
    base = posixpath.dirname(src)

    def sub(m: re.Match) -> str:
        bang, label, target = m.groups()
        if target.startswith(("http://", "https://", "mailto:")):
            return m.group(0)
        path, _, frag = target.partition("#")
        if not path:
            if whole:
                return m.group(0)
            return f"{bang}[{label}]({REPO_URL}/{src}#{frag})"
        rel = posixpath.normpath(posixpath.join(base, path))
        if rel in docs:
            if docs[rel] == docname:
                return f"[{label}](#{frag})" if frag else label
            return f"{bang}[{label}]({_href(docs[rel], docname, frag)})"
        if not (repo / rel).exists():
            warn("%s links to %s, which is not in the repository", src, rel)
        kind = "tree" if (repo / rel).is_dir() else "blob"
        return f"{bang}[{label}]({GITHUB}/{kind}/main/{rel}" + (
            f"#{frag})" if frag else ")")

    out, fenced = [], False
    for ln in text.splitlines():
        if ln.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
        out.append(ln if fenced else MD_LINK.sub(sub, ln))
    return "\n".join(out)


def link_examples(text: str, docname: str, srcdir: str, repo: Path) -> str:
    """A code span naming a worked example becomes a link to its page."""
    pages = {}
    found = markers(srcdir)
    for (track, step), (_, py, ml) in examples(str(repo)).items():
        doc = found.get(f"howto:{track}/{step}")
        if doc:
            pages[py.name] = pages[ml.name] = doc

    def sub(m: re.Match) -> str:
        doc = pages.get(m.group(1))
        if doc is None or doc == docname:
            return m.group(0)
        return f"[{m.group(0)}]({_href(doc, docname, '')})"

    out, fenced = [], False
    for ln in text.splitlines():
        if ln.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
        out.append(ln if fenced else CODE_SPAN.sub(sub, ln))
    return "\n".join(out)


def include(what: str, docname: str, before: str, srcdir: str, repo: Path) -> str:
    """``include:<path>[#<slug>]``, nested under the stub's preceding heading.

    With a heading of its own before the marker, the stub keeps it and the
    included heading is dropped, its subheadings nested beneath. Without one,
    the included heading becomes the page's title.
    """
    src, _, wanted = what.partition("#")
    path = repo / src
    if not path.is_file():
        warn("%s includes %s, which is not in the repository", docname, src)
        return ""
    lines = path.read_text(encoding="utf-8").splitlines()
    heads = _headings(lines)
    if wanted:
        at = next((k for k, h in enumerate(heads) if h[2] == wanted), None)
        if at is None:
            warn("%s includes %s#%s: no such heading", docname, src, wanted)
            return ""
        start, level = heads[at][0], heads[at][1]
        end = next((h[0] for h in heads[at + 1:] if h[1] <= level), len(lines))
        lines = lines[start:end]
    elif heads:
        level = heads[0][1]
    else:
        level = 1
    stub_heads = _headings(before.splitlines())
    if stub_heads:
        if lines and HEADING.match(lines[0]):
            lines = lines[1:]
        lines = _shift(lines, stub_heads[-1][1] - level)
    else:
        lines = _shift(lines, 1 - level)
    text = rewrite_links("\n".join(lines).strip("\n"), src, docname, repo,
                         not wanted, srcdir)
    return link_examples(text, docname, srcdir, repo) + "\n"


# -- the worked examples ---------------------------------------------------------

TRACKS = {"g2image": "G2Image", "mmdg2image": "mmdG2Image"}
#: a row of the step tables in examples/README.md
ROW = re.compile(r"^\|\s*([^|]+?)\s*\|\s*`(\d\d)_(\w+)\.py`\s*\|\s*`e(\d\d)_(\w+)\.m`\s*\|")


@lru_cache(maxsize=None)
def examples(repo: str) -> dict:
    """``(track, step) -> (title, Python file, MATLAB file)``, as the README pairs them."""
    root = Path(repo) / "examples"
    out = {}
    for ln in (root / "README.md").read_text(encoding="utf-8").splitlines():
        m = ROW.match(ln)
        if not m:
            continue
        title, step, name, mstep, mname = m.groups()
        py = sorted((root / "python").glob(f"*/{step}_{name}.py"))
        ml = sorted((root / "matlab").glob(f"*/e{mstep}_{mname}.m"))
        if len(py) != 1 or len(ml) != 1 or py[0].parent.name != ml[0].parent.name:
            warn("examples/README.md pairs %s_%s.py with e%s_%s.m, which are not "
                 "one file each in one track", step, name, mstep, mname)
            continue
        out[(py[0].parent.name, step)] = (title, py[0], ml[0])
    return out


def howto_page(what: str, docname: str, srcdir: str, repo: Path) -> str:
    track, _, step = what.partition("/")
    ex = examples(str(repo)).get((track, step))
    if ex is None:
        warn("%s: no worked example %s in examples/README.md", docname, what)
        return ""
    title, py, ml = ex
    rel_py, rel_ml = (p.relative_to(repo).as_posix() for p in (py, ml))
    here = Path(srcdir) / posixpath.dirname(docname)
    inc_py, inc_ml = (Path(posixpath.relpath(p.as_posix(), here.as_posix())).as_posix()
                      for p in (py, ml))

    source = py.read_text(encoding="utf-8")
    tree = ast.parse(source)
    doc = ast.get_docstring(tree) or ""
    code_from = 1
    if doc:
        lines = source.splitlines()
        code_from = tree.body[0].end_lineno + 1
        while code_from <= len(lines) and not lines[code_from - 1].strip():
            code_from += 1
    else:
        warn("%s has no docstring to introduce it", rel_py)
    prose = [ln for ln in doc.splitlines() if not ln.strip().startswith("Run:")]
    lead = prose[0].strip() if prose else ""
    body = "\n".join(prose[1:]).strip()

    out = [f"# {title}\n",
           f"{TRACKS.get(track, track)}, step {int(step)} · Python "
           f"[`{rel_py}`]({REPO_URL}/{rel_py}) · MATLAB [`{rel_ml}`]({REPO_URL}/{rel_ml})\n"]
    if lead:
        out.append(f"*{lead}*\n")
    if body:
        out.append(body + "\n")
    out.append(f"## Python\n\n```{{literalinclude}} {inc_py}\n:language: python\n"
               f":lines: {code_from}-\n```\n")
    out.append(f"## MATLAB\n\n```{{literalinclude}} {inc_ml}\n:language: matlab\n```\n")
    return "\n".join(out)


# -- coverage, checked once per build ------------------------------------------

def _check(app) -> None:
    srcdir = Path(app.srcdir)
    matlab_dir = Path(app.config.evie_matlab_dir)
    repo = Path(app.config.evie_repo_dir)
    if not (repo / "PROVENANCE").is_file():
        warn("%s is not an export (no PROVENANCE): the README, SECURITY.md and "
             "other public files this site includes come from the export's "
             "overlay, so build the site from an export", repo)
    found = markers(str(srcdir))
    for what in found:
        if what.startswith("include:") and not (repo / what[8:].partition("#")[0]).is_file():
            warn("%s includes %s, which is not in the repository", found[what], what[8:])
    for (track, step) in examples(str(repo)):
        if f"howto:{track}/{step}" not in found:
            warn("worked example %s/%s has no page (a stub with "
                 "<!-- evie:generate howto:%s/%s -->)", track, step, track, step)
    paired = {p for _, py, ml in examples(str(repo)).values() for p in (py, ml)}
    for f in [*(repo / "examples" / "python").glob("*/[0-9][0-9]_*.py"),
              *(repo / "examples" / "matlab").glob("*/e[0-9][0-9]_*.m")]:
        if f not in paired:
            warn("%s is in no table of examples/README.md, so on no page",
                 f.relative_to(repo).as_posix())
    corpus = _corpus()
    for kind in ("term", "param"):
        for cat in corpus.CATEGORIES[kind]:
            if f"help:{kind}:{cat}" not in found:
                warn("help category %s:%s has no page (a stub with "
                     "<!-- evie:generate help:%s:%s -->)", kind, cat, kind, cat)
    cfg = api(str(srcdir))
    for page in cfg["page"]:
        if f"api:{page['id']}" not in found:
            warn("reference page %r has no stub (reference/%s.md)", page["id"], page["id"])
    import evie
    documented = {p["package"] for p in cfg["page"] if p["package"]}
    for m in pkgutil.iter_modules(evie.__path__):
        if m.ispkg and m.name not in NOT_LIBRARY and m.name not in documented:
            warn("evie.%s is on no reference page (api.toml)", m.name)
    plan(str(srcdir), str(matlab_dir))  # warns on unplaced MATLAB and help pages


def _fill(app, docname: str, source: list[str]) -> None:
    text = source[0]
    if not MARKER.search(text):
        return
    srcdir = Path(app.srcdir)
    matlab_dir = Path(app.config.evie_matlab_dir)
    repo = Path(app.config.evie_repo_dir)

    def generate(m: re.Match) -> str:
        what = m.group(1)
        if what.startswith("help:"):
            _, kind, category = what.split(":", 2)
            return help_category(kind, category)
        if what.startswith("api:"):
            return api_page(what.partition(":")[2], srcdir, matlab_dir)
        if what == "api-index":
            return api_index(srcdir, matlab_dir)
        if what.startswith("howto:"):
            return howto_page(what.partition(":")[2], docname, str(srcdir), repo)
        if what.startswith("include:"):
            return include(what.partition(":")[2], docname, text[:m.start()],
                           str(srcdir), repo)
        warn("%s has an unknown marker %r", docname, what)
        return ""

    source[0] = MARKER.sub(generate, text)


def setup(app):
    app.add_config_value("evie_matlab_dir", "", "env")
    app.add_config_value("evie_repo_dir", "", "env")
    app.connect("builder-inited", _check)
    app.connect("source-read", _fill)
    return {"version": "3", "parallel_read_safe": True, "parallel_write_safe": True}
