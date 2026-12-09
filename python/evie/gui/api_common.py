"""Shared helpers for the /api routers (auth, manager/store access).

Split out of the monolithic api.py 2026-07-16 — a pure file move, with
identical routes and behavior.
"""

from pathlib import Path

from fastapi import HTTPException, Request

from .server import (NO_TOKEN, WRONG_TOKEN, report_refusal, request_token,
                     token_ok)

# Imported, not re-declared.  This module carried its own hand-written copy of
# the image-extension set until 2026-08-13, which made three copies in the tree
# and no way to notice when they drifted.  The gui layer sits above img_seg, so
# there is no cycle to avoid here — only image_io's duplicate is unavoidable.
from evie.img_seg.image_io import _ALL_EXTS, _EBSD_EXTS, _IMG_EXTS  # noqa: F401


def _auth(request: Request) -> None:
    supplied = request_token(request)
    if not token_ok(request.app, supplied):
        # The path from the scope, as the host guard takes it.
        report_refusal(request.app, request.method, request.scope["path"],
                       WRONG_TOKEN if supplied else NO_TOKEN,
                       origin=request.headers.get("origin"))
        raise HTTPException(status_code=401, detail="missing or bad token")


def _manager(request: Request):
    return request.app.state.manager


def _store(request: Request):
    mgr = _manager(request)
    if mgr.handle is None:
        raise HTTPException(status_code=409, detail="no run yet")
    return mgr.handle.store


def _count_images(d: Path) -> int:
    """Count analysable files of **either** modality.

    Counting only ``_IMG_EXTS`` would report 0 for a directory of ``.ctf``/``.ang``
    orientation maps, and ``_describe_dataset`` drops zero-image directories — so
    an EBSD dataset would vanish from the picker entirely rather than fail
    visibly.  Same failure mode saved ensemble sets hit.
    """
    return sum(1 for p in d.rglob("*")
              if p.is_file() and p.suffix.lower() in _ALL_EXTS)


def _dataset_modality(d: Path) -> str:
    """``'grayscale'``, ``'ebsd'``, or ``'mixed'`` for a directory.

    ``'mixed'`` is reported rather than raised so the picker can *show* the
    dataset and explain why it is unusable; a run against it still refuses via
    ``MixedModalityError``.
    """
    suffixes = {p.suffix.lower() for p in d.rglob("*") if p.is_file()}
    has_ebsd = bool(suffixes & _EBSD_EXTS)
    has_img = bool(suffixes & _IMG_EXTS)
    if has_ebsd and has_img:
        return "mixed"
    return "ebsd" if has_ebsd else "grayscale"


def spec_from_body(request: Request, body: dict):
    """Validate a run request body into a ``RunSpec``, or answer 422.

    /run and /export_config both come through here, and headless runs use the
    same ``RunSpec.from_mapping`` underneath, so a config exported from the
    dashboard is validated exactly as the run it describes -- including the
    grid string forms ("10,50,100" or ``start:step:stop``), which the frontend
    once parsed itself and silently turned range notation into ``[NaN]``.
    """
    from evie.engine import RunSpec
    try:
        return RunSpec.from_mapping(
            body, allow_external=bool(getattr(request.app.state,
                                              "allow_external", False)))
    except (ValueError, KeyError, TypeError, FileNotFoundError) as exc:
        raise HTTPException(status_code=422, detail=str(exc))
