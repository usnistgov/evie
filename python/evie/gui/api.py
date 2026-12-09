"""REST routes over the engine + ResultStore (token-gated).

Aggregator: the routes live in api_run / api_session / api_store / api_help
(split 2026-07-16 — a pure file move, with identical paths and behavior).  server.py keeps importing
``from .api import router``.
"""

from fastapi import APIRouter, Depends

from .api_common import _auth
from .api_help import router as _help_router
from .api_run import router as _run_router
from .api_session import router as _session_router
from .api_store import router as _store_router

# Deny by default: the token is checked for every route under /api before
# anything else, request validation included.  Each route also calls _auth
# itself; this makes a route that forgets to still refuse, and stops a request
# without the token from learning which parameters a route expects (FastAPI
# validates those before a route's body runs).
router = APIRouter(prefix="/api", dependencies=[Depends(_auth)])
router.include_router(_run_router)
router.include_router(_session_router)
router.include_router(_store_router)
router.include_router(_help_router)
