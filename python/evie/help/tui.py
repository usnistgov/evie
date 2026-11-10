"""Rich rendering of the help corpus for the terminal UI and the CLI flags."""

from typing import List, Optional

from rich.console import Console
from rich.padding import Padding
from rich.table import Table
from rich.text import Text

from . import corpus

_SPAN_STYLE = {"text": "", "code": "accent", "bold": "bold", "link": "accent.bold"}


def _text(spans: List[dict]) -> Text:
    out = Text()
    for s in spans:
        style = _SPAN_STYLE.get(s["t"], "")
        if s["t"] == "link" and not s.get("ok", True):
            style = "error"
        out.append(s["v"], style=style)
    return out


def _indent(renderable, left: int = 2) -> Padding:
    """Indent every wrapped line, not just the first."""
    return Padding(renderable, (0, 0, 0, left))


def print_page(console: Console, page: "corpus.Page", full: bool = False) -> None:
    """One page: title, what it is, body, values from code, see-also."""
    v = corpus.view(page, full=full)
    console.print()
    console.print(f"  [heading]{v['title']}[/]")
    where = [f"{v['section']} · {v['category']}"]
    if v["matlab"]:
        where.append(f"MATLAB: {v['matlab']}")
    if v["python"]:
        where.append(f"Python: {v['python']}")
    console.print(_indent(Text("   ".join(where), style="muted")))
    console.print(_indent(Text(v["short"], style="italic")))
    for block in v["blocks"]:
        console.print()
        kind = block["type"]
        if kind == "heading":
            console.print(f"  [table.header]{block['text']}[/]")
        elif kind == "para":
            console.print(_indent(_text(block["spans"])))
        elif kind == "list":
            for item in block["items"]:
                console.print(_indent(Text("• ") + _text(item), 3))
        elif kind == "code":
            console.print(_indent(Text(block["text"], style="muted"), 4))
        elif kind == "table":
            table = Table(show_header=block["header"], header_style="table.header",
                          box=None, padding=(0, 2), pad_edge=False)
            first, *rest = block["rows"]
            if block["header"]:
                for cell in first:
                    table.add_column(_text(cell))
            else:
                for _ in first:
                    table.add_column()
                rest = block["rows"]
            for row in rest:
                table.add_row(*[_text(c) for c in row])
            console.print(_indent(table))
        elif kind == "values":
            table = Table(show_header=True, header_style="table.header",
                          box=None, padding=(0, 2), pad_edge=False)
            table.add_column("Setting", style="accent.bold", no_wrap=True)
            table.add_column("Default")
            table.add_column("Valid values")
            for row in block["rows"]:
                table.add_row(row["name"], row["default"], row["valid"] or "—")
            console.print(_indent(table))
    if v["see_also"]:
        console.print()
        see = Text("  See also: ", style="muted")
        for i, s in enumerate(v["see_also"]):
            if i:
                see.append(", ", style="muted")
            see.append(s["id"], style="accent.bold" if s["ok"] else "error")
        console.print(see)
    if v["has_full"] and not full:
        console.print(f"  [muted]Full reference: help {page.id} --full[/]")
    console.print()


def print_index(console: Console, kind: Optional[str] = None) -> None:
    """Listings grouped by section and category."""
    for section in corpus.index(kind):
        console.print()
        console.print(f"  [heading]{section['title']}[/]")
        for cat in section["categories"]:
            table = Table(title=cat["title"], title_style="table.header",
                          title_justify="left", show_header=False,
                          box=None, padding=(0, 2), pad_edge=False)
            # the id is what you type next, so it is never truncated
            width = max(len(p["id"]) for p in cat["pages"])
            table.add_column("Topic", style="accent.bold", no_wrap=True,
                             min_width=width)
            table.add_column("What it is")
            for p in cat["pages"]:
                table.add_row(p["id"], p["short"])
            console.print()
            console.print(_indent(table))
    console.print("  [muted]Open a page: python -m evie --help-topic <topic>   "
                  "(or `help <topic>` in the dashboard terminal)[/]")
    console.print()


def print_topic(console: Console, key: str, full: bool = False) -> bool:
    """Print the page for *key*, or suggestions.  Returns True if found."""
    page = corpus.get(key)
    if page is not None:
        print_page(console, page, full=full)
        return True
    hits = corpus.search(key)
    if hits:
        console.print(f"\n  [muted]No topic {key!r}. Did you mean:[/] "
                      + ", ".join(f"[accent.bold]{p.id}[/]" for p in hits[:8]))
    else:
        console.print(f"\n  [muted]No topic {key!r}, and nothing mentions it.[/]")
    console.print()
    return False


def help_menu(console: Console) -> None:
    """The TUI's [?] menu: browse the three sections, open a page, search."""
    from rich.prompt import Prompt
    from evie.prompts import prompt_menu

    kinds = {"1": "term", "2": "param", "3": "routine"}
    while True:
        console.print()
        console.print("  [heading]Help[/]  [muted]— the same pages as "
                      "`help` in the dashboard[/]")
        choice = prompt_menu(console, [
            "[1] Glossary",
            "[2] Parameters",
            "[3] Routines",
            "[s] Search",
            "[q] Back",
        ], title="Choose a section")
        if choice == "q":
            return
        if choice == "s":
            query = Prompt.ask("  Search", console=console)
            hits = corpus.search(query)
            if not hits:
                console.print("  [muted]No matches.[/]")
                continue
            for p in hits:
                console.print(f"  [accent.bold]{p.id:<22}[/] {p.short}")
        else:
            print_index(console, kinds[choice])
        while True:
            key = Prompt.ask("  Topic to open (Enter to go back)", default="",
                             console=console)
            if not key.strip():
                break
            print_topic(console, key.strip())
