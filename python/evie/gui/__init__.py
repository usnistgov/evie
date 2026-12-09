"""
evie.gui — local web dashboard (Phase 1).

Launch::

    python -m evie.gui [--port 8765] [--no-browser] [--demo]
                       [--allow-external]

Serves the vanilla-JS frontend from ``evie/gui/static/`` over a FastAPI
server bound to 127.0.0.1, with the engine event stream on ``/ws`` and the
ResultStore read model under ``/api/store/*``.  A per-session token is
required on every API/WS call; the launcher prints the tokenized URL.
"""

from .server import create_app, RunManager, STATIC_DIR

__all__ = ["create_app", "RunManager", "STATIC_DIR", "main"]

#: seconds to wait for whatever holds a busy port to answer as a dashboard
_PROBE_TIMEOUT = 1.5


def _bind_loopback(port: int):
    """Take the port BEFORE anything is printed or opened.

    Binding first makes "the browser opens" mean "this server is listening".
    Were the browser scheduled before the bind, a launch onto a busy port would
    print an address, fail, and still open the browser -- onto whatever holds
    the port, typically an older dashboard showing older code.

    Socket options match what asyncio would have set (SO_REUSEADDR on POSIX
    only).  On Windows SO_REUSEADDR would let a second process bind a port
    that is in use, which is exactly the double dashboard to prevent.
    """
    import os
    import socket
    import sys
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if os.name == "posix" and sys.platform != "cygwin":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
        # Listen now so the browser's first request waits in the backlog
        # instead of being refused while uvicorn starts up.
        sock.listen(128)
    except OSError:
        sock.close()
        raise
    return sock


def _holder_is_evie(port: int) -> bool:
    """Does the process holding ``port`` answer as an EVIE dashboard?

    Asks for the page title only.  The static shell needs no token, so this
    reads nothing a browser could not.  http.client, not urllib: urllib honors
    proxy settings, and a corporate proxy must never see a loopback request.
    """
    import http.client
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=_PROBE_TIMEOUT)
    try:
        conn.request("GET", "/")
        head = conn.getresponse().read(4096).decode("utf-8", "replace")
    except (OSError, http.client.HTTPException):
        return False
    finally:
        conn.close()
    return "<title>EVIE Dashboard</title>" in head


def _port_busy_message(port: int) -> str:
    find = ("    Windows:      Get-NetTCPConnection -LocalPort {p} -State Listen"
            " | % {{ Get-Process -Id $_.OwningProcess }}\n"
            "    macOS/Linux:  lsof -nP -iTCP:{p} -sTCP:LISTEN").format(p=port)
    if _holder_is_evie(port):
        return (
            f"\n  An EVIE dashboard is already running at http://127.0.0.1:{port}/\n"
            f"  so this one was NOT started.\n\n"
            f"  The running one keeps the code it started with.  If it predates\n"
            f"  your last pull or reinstall, it is showing the OLD version.\n"
            f"  Quit it with its quit button (or Ctrl-C in its terminal), then\n"
            f"  launch again.  If its tab is gone, find and stop the process:\n"
            f"{find}\n")
    return (
        f"\n  Port {port} is in use by another program, so the dashboard was\n"
        f"  NOT started.  Free the port, or choose another with --port.\n"
        f"  To see what holds it:\n"
        f"{find}\n")


def _launch_mode(os_name=None, platform=None, environ=None, release=None) -> str:
    """How this launch hands its address, token included, to a browser.

    ``"file"``: through a private file, on Linux, BSD and macOS desktops.  A
    browser started with the address as an argument keeps it in its argument
    list, which every account on the machine can read (``ps``, ``/proc``).
    The file's path carries no token, and only this account can read the
    file.  Jupyter opens its browser the same way, for the same reason.

    ``"direct"``: the address itself, on Windows, where other accounts cannot
    read a process's command line, and under WSL, where the browser runs on
    Windows and could not open a Linux file.

    ``"none"``: no browser, on a Linux or BSD host with no display (an SSH
    session, an HPC login node).  There Python falls back to a console
    browser, which would take over this terminal and carry the token on its
    command line.  The banner says how to reach the dashboard instead.

    Arguments default to this machine's; they are for tests.
    """
    import os
    import platform as _platform
    import sys
    os_name = os_name or os.name
    platform = platform or sys.platform
    environ = os.environ if environ is None else environ
    release = (_platform.uname().release if release is None else release).lower()
    if os_name == "nt" or "microsoft" in release:
        return "direct"
    if platform != "darwin" and not (environ.get("DISPLAY")
                                     or environ.get("WAYLAND_DISPLAY")):
        return "none"
    return "file"


_REDIRECT_PAGE = """<!doctype html>
<meta charset="utf-8">
<meta http-equiv="refresh" content="0; url={url}">
<title>Opening EVIE</title>
<p>Opening the EVIE dashboard. If nothing happens, <a href="{url}">open it here</a>.</p>
"""


def _private_redirect(url: str):
    """Write a page that forwards the browser to *url*; return its folder.

    ``mkdtemp`` makes the folder readable by this account only (0700 on
    POSIX) and the page is created 0600, so the token in it is as private as
    the running process.  The caller removes the folder when the server stops.
    """
    import html
    import os
    import tempfile
    from pathlib import Path
    folder = Path(tempfile.mkdtemp(prefix="evie-open-"))
    page = folder / "open.html"
    fd = os.open(page, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(_REDIRECT_PAGE.format(url=html.escape(url, quote=True)))
    return folder


def _report_refusals_here():
    """Send the dashboard's reports of refused requests to this terminal.

    They go to standard error, beside uvicorn's own warnings, as bare lines.
    Returns the handler, for the caller to remove when the server stops.
    """
    import logging
    import sys
    from .server import REFUSALS_LOGGER
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger = logging.getLogger(REFUSALS_LOGGER)
    logger.addHandler(handler)
    logger.setLevel(logging.WARNING)
    return handler


def main(argv=None) -> int:
    import argparse
    import logging
    import secrets
    import shutil
    import threading
    import webbrowser

    from evie.terminal import ai_notice, tolerate_unencodable_output
    # Before anything prints: the banner names the install folder, and a
    # user's folder name must not crash the launch when output goes to a
    # file on Windows.
    tolerate_unencodable_output()
    parser = argparse.ArgumentParser(prog="python -m evie.gui",
                                     description="EVIE dashboard server")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true",
                        help="run the server only (scripted screenshots, CI)")
    parser.add_argument("--demo", action="store_true",
                        help="open the frontend in demo mode (mock data)")
    parser.add_argument("--allow-external", action="store_true",
                        help="permit reading outside evie's own folders: "
                             "image directories outside the data root, and "
                             "sessions loaded from elsewhere.  Saving and "
                             "exporting always stay in the results and data "
                             "folders")
    parser.add_argument("--config", type=str, default=None, metavar="PATH",
                        help=".evierc used to pre-fill the run form "
                             "(default: results/evie_config_<ds>.evierc, "
                             "then ./.evierc, then ~/.evierc)")
    args = parser.parse_args(argv)

    try:
        import uvicorn
    except ImportError:
        # Quote the brackets: unquoted .[gui] is a glob pattern in zsh (the
        # macOS default shell) and fails with "no matches found" before pip
        # runs -- an error message that does not work is worse than none.
        print("The dashboard requires the [gui] extra:\n"
              '    pip install -e "python/[gui]"      # from the repo root\n'
              '    pip install -e ".[gui]"            # from python/')
        return 1

    try:
        sock = _bind_loopback(args.port)
    except OSError:
        print(_port_busy_message(args.port))
        return 1

    from .server import REFUSALS_LOGGER, code_digest
    token = secrets.token_urlsafe(16)
    app = create_app(token=token, allow_external=args.allow_external,
                     config_path=args.config, started_digest=code_digest())
    url = f"http://127.0.0.1:{args.port}/?t={token}"
    if args.demo:
        url += "&demo=1"

    # Name the code being served.  With more than one evie on a machine (an
    # older venv, a second clone, a non-editable copy), this line is how to
    # tell which one a launch actually picked up.
    import evie
    from pathlib import Path
    print(f"\n  EVIE dashboard:  {url}\n"
          f"  serving evie {evie.__version__} from {Path(evie.__file__).parent}\n"
          f"  (localhost only; the token in the URL is this session's key:\n"
          f"  keep this terminal's output to yourself)\n"
          f"  Quit from the dashboard's quit button, or press Ctrl-C here.\n\n"
          f"{ai_notice()}\n")

    # The token must never sit on a command line other accounts can list
    # (see _launch_mode).
    redirect = None
    target = None
    mode = None if args.no_browser else _launch_mode()
    if mode == "direct":
        target = url
    elif mode == "file":
        redirect = _private_redirect(url)
        target = (redirect / "open.html").as_uri()
        print("  Your browser opens through a private file, so the key never\n"
              "  sits on a command line that other accounts can list.  If it\n"
              "  shows 'file not found' (a snap-packaged browser, say), paste\n"
              "  the address above instead.\n")
    elif mode == "none":
        print(f"  No display here, so no browser was started.  From your own\n"
              f"  machine:  ssh -N -L {args.port}:127.0.0.1:{args.port} <this host>\n"
              f"  then open the address above there.\n")
    if target is not None:
        threading.Timer(0.8, webbrowser.open, args=(target,)).start()

    # Hold the Server so the /api/shutdown endpoint (the dashboard's clean-exit
    # button) can ask uvicorn to stop gracefully instead of the user Ctrl-C'ing.
    config = uvicorn.Config(app, host="127.0.0.1", port=args.port,
                            log_level="warning")
    server = uvicorn.Server(config)
    app.state.server = server
    reports = _report_refusals_here()
    try:
        server.run(sockets=[sock])
    finally:
        # What the last report held back is still worth knowing.
        app.state.refusals.flush()
        logging.getLogger(REFUSALS_LOGGER).removeHandler(reports)
        if redirect is not None:
            shutil.rmtree(redirect, ignore_errors=True)
    return 0
