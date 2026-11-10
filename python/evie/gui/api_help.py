"""Help routes: the help corpus, read-only, for `help` in the terminal pane.

The same pages the terminal UI reads (evie.help).  Responses are typed blocks,
never HTML: the frontend renders them with textContent, so no page content is
ever interpreted as markup.  Documentation, not a pipeline capability -- these
routes read package files and nothing else.
"""

from typing import Any, Dict

from fastapi import APIRouter, HTTPException, Request

from .api_common import _auth

router = APIRouter()


@router.get("/help")
def help_index(request: Request) -> Dict[str, Any]:
    """Every section, category and page summary."""
    _auth(request)
    from evie.help import corpus
    return {"sections": corpus.index()}


@router.get("/help/search")
def help_search(request: Request, q: str = "") -> Dict[str, Any]:
    """Pages matching *q*, best first."""
    _auth(request)
    from evie.help import corpus
    return {"query": q, "results": [
        {"id": p.id, "title": p.title, "short": p.short, "section": p.section}
        for p in corpus.search(q)]}


@router.get("/help/page/{key}")
def help_page(request: Request, key: str, full: bool = False) -> Dict[str, Any]:
    """One page by id or alias; 404 carries suggestions from the search."""
    _auth(request)
    from evie.help import corpus
    page = corpus.get(key)
    if page is None:
        raise HTTPException(status_code=404, detail={
            "message": f"no help topic {key!r}",
            "suggestions": [p.id for p in corpus.search(key)[:8]]})
    return corpus.view(page, full=full)
