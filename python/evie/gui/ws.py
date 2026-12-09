"""WebSocket: engine event stream out, InputRequest responses in.

On connect: token check, replay the current run's full event backlog, then
stream live events.  A browser refresh therefore reconstructs the pipeline
log and stage state completely (server holds the state; the browser is a
view).  Client messages: {"type": "respond", "request_id", "kind",
"response": {...}|null} — null means "use the request's default".
"""

import asyncio

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from .server import (NO_TOKEN, NOT_LOCALHOST, OTHER_SITE, WRONG_TOKEN,
                     host_ok, origin_ok, report_refusal, token_ok)

router = APIRouter()


@router.websocket("/ws")
async def ws_events(websocket: WebSocket):
    app = websocket.app
    # The HTTP middleware never sees a WebSocket handshake, so the Host check
    # it applies to every other route is repeated here, with the page's Origin.
    # Each refusal is reported, as the middleware and the token check report
    # theirs.
    host = websocket.headers.get("host")
    origin = websocket.headers.get("origin")
    if not host_ok(host):
        report_refusal(app, "WEBSOCKET", "/ws", NOT_LOCALHOST,
                       host=host or "(none)")
        await websocket.close(code=4403)
        return
    if not origin_ok(origin, host):
        report_refusal(app, "WEBSOCKET", "/ws", OTHER_SITE, origin=origin)
        await websocket.close(code=4403)
        return
    supplied = websocket.query_params.get("t")
    if not token_ok(app, supplied):
        report_refusal(app, "WEBSOCKET", "/ws",
                       WRONG_TOKEN if supplied else NO_TOKEN, origin=origin)
        await websocket.close(code=4401)
        return
    await websocket.accept()

    mgr = app.state.manager
    mgr.loop = asyncio.get_running_loop()
    q, backlog = await mgr.subscribe()
    # Created inside the try; a client that leaves during the backlog replay
    # reaches `finally` before either exists.
    recv_task = queue_task = None
    try:
        for wire in backlog:
            await websocket.send_json(wire)

        recv_task = asyncio.create_task(websocket.receive_json())
        queue_task = asyncio.create_task(q.get())
        while True:
            done, _ = await asyncio.wait(
                {recv_task, queue_task},
                return_when=asyncio.FIRST_COMPLETED)
            if queue_task in done:
                await websocket.send_json(queue_task.result())
                queue_task = asyncio.create_task(q.get())
            if recv_task in done:
                try:
                    msg = recv_task.result()      # raises on disconnect
                except ValueError:                # not JSON: ignore it
                    msg = None
                _answer(mgr, msg)
                recv_task = asyncio.create_task(websocket.receive_json())
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        mgr.unsubscribe(q)
        for task in (recv_task, queue_task):
            if task is not None:
                task.cancel()


def _answer(mgr, msg) -> None:
    """Pass a well-formed answer to the waiting run; ignore anything else.

    Only an authenticated page can send here, but a malformed message (not an
    object, no request id, an answer of the wrong shape) used to raise out of
    the handler and drop the connection.  It is now ignored, and the
    connection, and the run waiting on a real answer, carry on.
    """
    if not (isinstance(msg, dict) and msg.get("type") == "respond"
            and "request_id" in msg and mgr.handle is not None):
        return
    from evie.engine import coerce_response, default_response
    kind = str(msg.get("kind", ""))
    try:
        resp = (coerce_response(kind, msg["response"])
                if msg.get("response") is not None else default_response(kind))
        mgr.handle.respond(msg["request_id"], resp)
    except (KeyError, TypeError, ValueError):
        pass
