"""EVIE dashboard server — FastAPI app factory + run manager.

Security posture:
- bind 127.0.0.1 only (enforced by the launcher, defended here by a Host
  header guard against DNS-rebinding);
- mutating/reading endpoints (/api/*, /ws) require the per-session token the
  launcher prints; the static shell itself is inert without it;
- every refused request is reported in the terminal that started the
  dashboard (``RefusalLog``), never with the token;
- image directories are validated through ``RunSpec.create`` (the same
  ``evie.validation`` path checks the CLI uses).
"""

import asyncio
import hashlib
import logging
import secrets
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

STATIC_DIR = Path(__file__).parent / "static"
_PACKAGE_DIR = Path(__file__).resolve().parent.parent      # evie/
_ALLOWED_HOSTS = {"127.0.0.1", "localhost"}


def code_digest(root: Path = _PACKAGE_DIR) -> str:
    """Digest of the evie package as it sits on disk now.

    A running server keeps the Python it imported at launch, but serves the
    frontend files straight from disk.  In an editable install a ``git pull``
    therefore hands the browser the NEW page while the server still runs the
    OLD code, and nothing on screen says so.  The launcher records this digest
    at start; ``/api/build`` compares it with the disk so the page can say
    "restart me".  Content, not mtimes: switching branches and back touches
    files without changing them, and that must not read as stale.
    """
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if not p.is_file() or "__pycache__" in p.relative_to(root).parts:
            continue
        h.update(p.relative_to(root).as_posix().encode() + b"\0")
        try:
            h.update(hashlib.sha256(p.read_bytes()).digest())
        except OSError:          # unreadable: count it, never fail a launch
            h.update(b"unreadable")
    return h.hexdigest()


#: the page's asset references, each rewritten to carry its content hash
_ASSET_REFS = ('src="app.js"', 'href="tokens.css"')


def index_html(static_dir: Path = STATIC_DIR) -> str:
    """``index.html`` with every asset URL versioned by the asset's content.

    The page itself is never served from a cache (each launch's token makes
    its URL new), but ``app.js`` always had the same URL.  A browser that
    cached it from an earlier install may consider that copy fresh for days
    and never ask the server -- no response header can reach it.  A URL that
    changes with the file's content cannot match any older copy.
    """
    html = (static_dir / "index.html").read_text(encoding="utf-8")
    for ref in _ASSET_REFS:
        attr, name = ref.split("=", 1)
        name = name.strip('"')
        if ref not in html:
            raise RuntimeError(f"index.html no longer contains {ref}")
        version = hashlib.sha256((static_dir / name).read_bytes()).hexdigest()[:12]
        html = html.replace(ref, f'{attr}="{name}?v={version}"')
    return html


class _RevalidatingStaticFiles(StaticFiles):
    """Static files the browser must re-check before every use.

    The launcher serves at the same address every time (127.0.0.1:8765), so
    without this a browser may reuse a cached ``app.js`` from an older install
    without asking — the page then lacks whatever changed.  ``no-cache`` still
    allows caching; it only forces a revalidation, which the ETag turns into a
    304 when nothing changed.  On loopback that costs nothing measurable.
    """

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["cache-control"] = "no-cache"
        return response


class _LoadedHandle:
    """Stand-in run handle for a session loaded from .npz: exposes the store
    (so every /store/* endpoint serves it) and a terminal marker (so
    ``running()`` is False and save/clear behave)."""

    def __init__(self, store):
        self.store = store
        self.terminal = "loaded"

    def cancel(self, hard: bool = False) -> None:   # nothing to cancel
        pass

    def respond(self, *a, **k) -> None:
        raise RuntimeError("no active run to respond to")


class RunManager:
    """One active engine run per server; event history for reconnect-replay."""

    def __init__(self):
        self.handle = None
        self.spec = None
        self.history: List[Dict[str, Any]] = []
        self.subs: set = set()
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self._lock = threading.Lock()

    def running(self) -> bool:
        return self.handle is not None and self.handle.terminal is None

    def start(self, spec, execution: str = "process") -> str:
        from evie.engine import Engine
        with self._lock:
            if self.running():
                raise RuntimeError("a run is already active")
            self.history = []
            self.spec = spec
            self.handle = Engine().start_run(spec, execution=execution)
            threading.Thread(target=self._consume, daemon=True).start()
            return self.handle.run_id

    def clear(self) -> None:
        """Drop the finished run's results and event history."""
        with self._lock:
            if self.running():
                raise RuntimeError("cannot clear while a run is active")
            self.handle = None
            self.spec = None
            self.history = []

    def load(self, store, spec) -> None:
        """Adopt a rehydrated session store as the served results."""
        with self._lock:
            if self.running():
                raise RuntimeError("cannot load a session while a run is active")
            self.handle = _LoadedHandle(store)
            self.spec = spec
            self.history = []

    def _consume(self) -> None:
        from evie.engine import to_wire
        handle = self.handle
        for ev in handle.events():
            wire = to_wire(ev)
            # append + broadcast atomically w.r.t. subscribe(): an event is
            # either in a subscriber's backlog or delivered live, never both
            # or neither.
            with self._lock:
                self.history.append(wire)
                self._broadcast(wire)

    def _broadcast(self, wire: Dict[str, Any]) -> None:
        loop = self.loop
        if loop is None:
            return
        for q in list(self.subs):
            loop.call_soon_threadsafe(q.put_nowait, wire)

    async def subscribe(self):
        """Register a subscriber; returns (queue, backlog snapshot)."""
        q: asyncio.Queue = asyncio.Queue()
        with self._lock:
            backlog = list(self.history)
            self.subs.add(q)
        return q, backlog

    def unsubscribe(self, q) -> None:
        self.subs.discard(q)


def security_headers(host: str) -> Dict[str, str]:
    """Headers that stop injected markup from doing anything.

    The page holds this session's token, so a script injected into it would
    hold the whole API.  The frontend escapes what it interpolates; this
    policy is the second line: only the dashboard's own ``app.js`` may run (no
    inline scripts, no injected ``onerror=`` handlers), the page may talk only
    to this server, and no other site may frame it.  ``style-src`` allows
    inline styles because the frontend sets ``style=`` attributes; styles
    cannot execute code.  The WebSocket origin is named explicitly because
    older browsers do not let ``'self'`` cover ``ws:``; it is only ever a
    well-formed ``host[:port]`` (refusals from the host guard carry headers
    too, so *host* may be anything).
    """
    import re
    ws = f" ws://{host}" if re.fullmatch(r"[A-Za-z0-9.\-]+(:\d{1,5})?", host) else ""
    csp = "; ".join([
        "default-src 'none'",
        "script-src 'self'",
        "style-src 'self' 'unsafe-inline'",
        "img-src 'self' data: blob:",
        f"connect-src 'self'{ws}",
        "font-src 'self'",
        "base-uri 'none'",
        "form-action 'self'",
        "frame-ancestors 'none'",
    ])
    return {
        "content-security-policy": csp,
        "x-content-type-options": "nosniff",
        "referrer-policy": "no-referrer",
        "x-frame-options": "DENY",
        # No other site may hold a window reference to this page, or embed its
        # responses (images included) in its own.
        "cross-origin-opener-policy": "same-origin",
        "cross-origin-resource-policy": "same-origin",
        # The dashboard needs none of these; say so, so nothing can ask.
        "permissions-policy": ("camera=(), microphone=(), geolocation=(), "
                               "payment=(), usb=()"),
    }


def token_ok(app: FastAPI, supplied: Optional[str]) -> bool:
    # Compared as bytes: compare_digest refuses a str holding non-ASCII
    # characters with a TypeError, which turned a wrong token into a 500 (and an
    # unhandled error on the WebSocket) instead of a refusal.
    if not supplied:
        return False
    return secrets.compare_digest(supplied.encode("utf-8"),
                                  app.state.token.encode("utf-8"))


def host_ok(host_header: Optional[str]) -> bool:
    """Is this Host header one the loopback dashboard answers to?

    The HTTP middleware applies it to every request.  A WebSocket handshake
    does not pass through HTTP middleware, so ``/ws`` calls it directly.
    """
    return (host_header or "").split(":")[0].lower() in _ALLOWED_HOSTS


def origin_ok(origin_header: Optional[str],
              host_header: Optional[str]) -> bool:
    """Is this Origin header absent, or exactly the dashboard's own page?

    A browser sends ``Origin`` on every WebSocket handshake and on every
    state-changing request, so a page from another site announces itself here.
    "Another site" includes another PORT on this machine (a development
    server, a notebook): the page must come from this very server, scheme, host
    and port, which is what the request's own ``Host`` names.  Clients that are
    not browsers send no Origin, and are held to the token alone.
    """
    if not origin_header:
        return True
    from urllib.parse import urlsplit
    try:
        parts = urlsplit(origin_header)
    except ValueError:
        return False
    return (parts.scheme == "http"
            and (parts.hostname or "").lower() in _ALLOWED_HOSTS
            and host_header is not None
            and parts.netloc.lower() == host_header.lower())


def request_token(request: Request) -> Optional[str]:
    return (request.headers.get("x-evie-token")
            or request.query_params.get("t"))


#: the logger the dashboard reports refused requests to; the launcher sends it
#: to the terminal the dashboard was started from
REFUSALS_LOGGER = "evie.gui.refusals"
#: seconds between two reports of refused requests; those in between are counted
REPORT_INTERVAL = 10.0

# Why a request was refused, as the report says it.
NO_TOKEN = "no token"
WRONG_TOKEN = "wrong token"
NOT_LOCALHOST = "not addressed to localhost"
OTHER_SITE = "from a page of another site"

_FIRST_REPORT_NOTE = (
    "  The dashboard reports refused requests here, at most one report every\n"
    "  {interval:g} seconds, with a count of the others.  Usually the cause is a tab left\n"
    "  open from an earlier session, or the dashboard's address opened without\n"
    "  its token.  Otherwise a web page in your browser, or another program on\n"
    "  this machine, tried to use the dashboard and was refused.")


def _shown(text: str, limit: int = 100) -> str:
    """*text*, taken from a request, as plain ASCII a terminal shows but never obeys.

    Control characters (the escape character that starts every terminal color
    and cursor code, a line break) and everything outside ASCII become Python
    escape sequences such as ``\\x1b`` and ``\\n``, and a backslash is
    doubled.  So the text cannot recolor the terminal, move its cursor, or
    start a line that looks like another report, and plain ASCII cannot fail
    to encode on a Windows code page.  Long text is cut: a request's address
    is as long as its sender likes.
    """
    s = str(text)
    shown = s[:limit].encode("unicode_escape").decode("ascii")
    if len(s) > limit or len(shown) > limit:
        shown = shown[:limit] + "..."
    return shown


class RefusalLog:
    """Reports the requests the dashboard refuses, in the terminal that started it.

    The OWASP Top 10 asks for access-control failures to be logged (A01, A09).
    Each report says what was asked for and why it was refused: no token, a
    wrong token, a page from another site, or a request not addressed to
    localhost.  It never holds the token: not the one sent, since a near miss
    would give most of the real one away, and not the query string, which
    carries it.  Everything a request supplies goes through :func:`_shown`.

    A refused request costs its sender nothing, so a hostile page could send
    thousands.  Reports are therefore limited to one per *interval*, and each
    counts the refusals held back since the one before.  The launcher reports
    what is still held back when the server stops (:meth:`flush`).

    The host guard and ``/ws`` call this from the event loop, and the token
    check from FastAPI's thread pool, hence the lock.
    """

    def __init__(self, interval: float = REPORT_INTERVAL, clock=time.monotonic):
        self.interval = interval
        self._clock = clock
        self._lock = threading.Lock()
        self._quiet_until: Optional[float] = None   # no report before this time
        self._held = 0          # refusals counted but not reported since the last report
        self._explained = False

    def refused(self, method: str, path: str, reason: str, *,
                origin: Optional[str] = None, host: Optional[str] = None) -> None:
        with self._lock:
            now = self._clock()
            if self._quiet_until is not None and now < self._quiet_until:
                self._held += 1
                return
            held, self._held = self._held, 0
            self._quiet_until = now + self.interval
            explain, self._explained = not self._explained, True
        line = f"evie dashboard: refused {_shown(method, 12)} {_shown(path)}: {reason}"
        if host is not None:
            line += f" (Host: {_shown(host)})"
        if origin is not None:
            line += f" (Origin: {_shown(origin)})"
        if held:
            line += f"; {held} more refused since the last report"
        if explain:
            line += "\n" + _FIRST_REPORT_NOTE.format(interval=self.interval)
        logging.getLogger(REFUSALS_LOGGER).warning(line)

    def flush(self) -> None:
        """Report the refusals held back since the last report, if any."""
        with self._lock:
            held, self._held = self._held, 0
        if held:
            logging.getLogger(REFUSALS_LOGGER).warning(
                f"evie dashboard: {held} more refused since the last report")


def report_refusal(app: FastAPI, method: str, path: str, reason: str, *,
                   origin: Optional[str] = None,
                   host: Optional[str] = None) -> None:
    """Report a refused request through *app*'s :class:`RefusalLog`."""
    log = getattr(app.state, "refusals", None)
    if log is not None:
        log.refused(method, path, reason, origin=origin, host=host)


def create_app(token: Optional[str] = None,
               allow_external: bool = False,
               config_path: Optional[str] = None,
               started_digest: Optional[str] = None) -> FastAPI:
    app = FastAPI(title="EVIE Dashboard", docs_url=None, redoc_url=None,
                  openapi_url=None)
    app.state.token = token or secrets.token_urlsafe(16)
    app.state.allow_external = allow_external
    app.state.config_path = config_path   # explicit .evierc for form pre-fill
    # code_digest() at launch; None = not tracked (tests, embedded apps).
    # Computed by the launcher rather than here because it reads the whole
    # package (~60 ms), and the test suite builds hundreds of apps.
    app.state.started_digest = started_digest
    app.state.manager = RunManager()
    app.state.refusals = RefusalLog()

    # The reports take the path from the scope, not from ``request.url``,
    # which rebuilds the address from the Host header: the sender's choice.
    @app.middleware("http")
    async def _host_guard(request: Request, call_next):
        host = request.headers.get("host")
        if not host_ok(host):
            report_refusal(app, request.method, request.scope["path"],
                           NOT_LOCALHOST, host=host or "(none)")
            return JSONResponse({"error": "forbidden host"}, status_code=403)
        # A request that changes state must come from the dashboard's own page
        # (or from a client that is not a browser).  The token already stops a
        # foreign page; this refuses it before any route runs.
        origin = request.headers.get("origin")
        if (request.method not in ("GET", "HEAD", "OPTIONS")
                and not origin_ok(origin, host)):
            report_refusal(app, request.method, request.scope["path"],
                           OTHER_SITE, origin=origin)
            return JSONResponse({"error": "forbidden origin"}, status_code=403)
        return await call_next(request)

    # Registered after the host guard, so it wraps it: every response,
    # refusals included, carries the headers.
    @app.middleware("http")
    async def _security_headers(request: Request, call_next):
        response = await call_next(request)
        for name, value in security_headers(request.headers.get("host", "")).items():
            response.headers.setdefault(name, value)
        return response

    from .api import router as api_router
    from .ws import router as ws_router
    app.include_router(api_router)
    app.include_router(ws_router)

    # The page goes through index_html() so its asset URLs carry versions.
    @app.get("/", include_in_schema=False)
    @app.get("/index.html", include_in_schema=False)
    def _index() -> HTMLResponse:
        return HTMLResponse(index_html(), headers={"cache-control": "no-cache"})

    # Static shell last so /api and /ws take precedence.
    app.mount("/", _RevalidatingStaticFiles(directory=STATIC_DIR, html=True),
              name="static")
    return app
