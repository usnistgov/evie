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
    reads nothing a browser could not.  http.client, not urllib: urllib honours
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
            f"  Quit it with its ⏻ button (or Ctrl-C in its terminal), then\n"
            f"  launch again.  If its tab is gone, find and stop the process:\n"
            f"{find}\n")
    return (
        f"\n  Port {port} is in use by another program, so the dashboard was\n"
        f"  NOT started.  Free the port, or choose another with --port.\n"
        f"  To see what holds it:\n"
        f"{find}\n")


def main(argv=None) -> int:
    import argparse
    import secrets
    import threading
    import webbrowser

    parser = argparse.ArgumentParser(prog="python -m evie.gui",
                                     description="EVIE dashboard server")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true",
                        help="run the server only (scripted screenshots, CI)")
    parser.add_argument("--demo", action="store_true",
                        help="open the frontend in demo mode (mock data)")
    parser.add_argument("--allow-external", action="store_true",
                        help="permit image directories outside the data root")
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

    from .server import code_digest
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
          f"  (localhost only; the token in the URL is this session's key)\n"
          f"  Quit from the dashboard's ⏻ button, or press Ctrl-C here.\n")
    if not args.no_browser:
        threading.Timer(0.8, webbrowser.open, args=(url,)).start()

    # Hold the Server so the /api/shutdown endpoint (the dashboard's clean-exit
    # button) can ask uvicorn to stop gracefully instead of the user Ctrl-C'ing.
    config = uvicorn.Config(app, host="127.0.0.1", port=args.port,
                            log_level="warning")
    server = uvicorn.Server(config)
    app.state.server = server
    server.run(sockets=[sock])
    return 0
