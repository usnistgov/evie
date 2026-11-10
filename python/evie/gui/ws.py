"""WebSocket: engine event stream out, InputRequest responses in.

On connect: token check, replay the current run's full event backlog, then
stream live events.  A browser refresh therefore reconstructs the pipeline
log and stage state completely (server holds the state; the browser is a
view).  Client messages: {"type": "respond", "request_id", "kind",
"response": {...}|null} — null means "use the request's default".
"""

import asyncio

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from .server import host_ok, origin_ok, token_ok

router = APIRouter()


@router.websocket("/ws")
async def ws_events(websocket: WebSocket):
    app = websocket.app
    # The HTTP middleware never sees a WebSocket handshake, so the Host check
    # it applies to every other route is repeated here, with the page's Origin.
    if not (host_ok(websocket.headers.get("host"))
            and origin_ok(websocket.headers.get("origin"))):
        await websocket.close(code=4403)
        return
    if not token_ok(app, websocket.query_params.get("t")):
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
                msg = recv_task.result()          # raises on disconnect
                if msg.get("type") == "respond" and mgr.handle is not None:
                    from evie.engine import coerce_response, default_response
                    kind = msg.get("kind", "")
                    resp = (coerce_response(kind, msg["response"])
                            if msg.get("response") is not None
                            else default_response(kind))
                    mgr.handle.respond(msg["request_id"], resp)
                recv_task = asyncio.create_task(websocket.receive_json())
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        mgr.unsubscribe(q)
        for task in (recv_task, queue_task):
            if task is not None:
                task.cancel()
