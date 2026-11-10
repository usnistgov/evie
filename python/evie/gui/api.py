"""REST routes over the engine + ResultStore (token-gated).

Aggregator: the routes live in api_run / api_session / api_store / api_help
(split 2026-07-16 — a pure file move, with identical paths and behavior).  server.py keeps importing
``from .api import router``.
"""

from fastapi import APIRouter

from .api_help import router as _help_router
from .api_run import router as _run_router
from .api_session import router as _session_router
from .api_store import router as _store_router

router = APIRouter(prefix="/api")
router.include_router(_run_router)
router.include_router(_session_router)
router.include_router(_store_router)
router.include_router(_help_router)
