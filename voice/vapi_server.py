"""FastAPI webhook server for Vapi tool calls.

Implements the documented Vapi synchronous ``tool-calls`` message format
(https://docs.vapi.ai/tools/custom-tools) and response envelope::

    {"results": [{"toolCallId": "...", "result": "<serialized JSON string>"}]}

The server is designed to run in a background thread inside the existing
chess application process. It never touches the board directly: all game
commands go through :class:`voice.chess_adapter.ChessAdapter`.
"""

import json
import logging
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

logger = logging.getLogger("voice.vapi_server")

SUPPORTED_TOOLS = ("play_move", "analyze_position", "get_opening_info", "get_game_state")

_DEDUPE_CACHE_SIZE = 256
_WEB_INDEX = Path(__file__).resolve().parent / "web" / "index.html"


class NewGameRequest(BaseModel):
    color: str = "random"


def _extract_tool_calls(message):
    """Normalize Vapi's toolCallList / toolCalls shapes into (id, name, args)."""
    calls = message.get("toolCallList") or message.get("toolCalls") or []
    extracted = []
    for call in calls:
        call_id = call.get("id")
        function = call.get("function") or {}
        name = function.get("name") or call.get("name")
        arguments = function.get("arguments", call.get("arguments", {}))
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments else {}
            except json.JSONDecodeError:
                arguments = {"_raw": arguments}
        if not isinstance(arguments, dict):
            arguments = {}
        extracted.append((call_id, name, arguments))
    return extracted


def create_app(adapter):
    app = FastAPI(title="Chess Voice Coach Webhook", docs_url=None, redoc_url=None)
    processed_calls = OrderedDict()  # toolCallId -> response entry (webhook dedupe)
    dedupe_lock = threading.Lock()

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "game_attached": adapter.board is not None,
            "supported_tools": list(SUPPORTED_TOOLS),
        }

    @app.get("/")
    def web_view():
        """Browser view: board with coordinates and the Vapi microphone widget."""
        return FileResponse(_WEB_INDEX, media_type="text/html")

    @app.get("/config")
    def web_config():
        """Browser-safe configuration for the Vapi Web SDK (publishable key only)."""
        return {
            "vapi_public_key": os.environ.get("VAPI_PUBLIC_KEY", ""),
            "vapi_assistant_id": os.environ.get("VAPI_ASSISTANT_ID", ""),
        }

    @app.get("/state")
    def game_state():
        """Read-only game snapshot for the web board (same thread-safe path as tools)."""
        if adapter.board is None:
            return {"success": False, "error": "No game attached yet."}
        return adapter.submit("get_game_state", {})

    @app.get("/call-context")
    def call_context():
        """First message and game snapshot passed to vapi.start() as assistant overrides."""
        if adapter.board is None:
            return {"success": False, "error": "No game attached yet."}
        return adapter.submit("call_context", {})

    @app.post("/game/new")
    def new_game(request: NewGameRequest):
        """Restart through the main loop and return the new game's state once it is attached."""
        if adapter.board is None:
            return {"success": False, "error": "No game attached yet."}
        previous_generation = adapter.generation
        outcome = adapter.submit("new_game", {"color": request.color})
        if not outcome.get("success"):
            return outcome
        if not adapter.wait_for_new_game(previous_generation, timeout=30):
            return {"success": False, "error": "Timed out waiting for the new game to start."}
        return adapter.submit("get_game_state", {})

    @app.post("/vapi/webhook")
    async def vapi_webhook(request: Request):
        secret = os.environ.get("VAPI_WEBHOOK_SECRET")
        if secret:
            provided = request.headers.get("x-vapi-secret")
            if provided != secret:
                logger.warning("Rejected webhook request with invalid secret")
                return JSONResponse({"error": "unauthorized"}, status_code=401)
        else:
            logger.warning("VAPI_WEBHOOK_SECRET is not set; webhook is unauthenticated")

        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "invalid JSON body"}, status_code=400)

        message = body.get("message") or {}
        if message.get("type") != "tool-calls":
            # Acknowledge non-tool server events without acting on them.
            return {"results": []}

        results = []
        for call_id, name, arguments in _extract_tool_calls(message):
            if not call_id:
                continue

            with dedupe_lock:
                cached = processed_calls.get(call_id)
            if cached is not None:
                logger.info("tool=%s toolCallId=%s status=duplicate(cached)", name, call_id)
                results.append(cached)
                continue

            started = time.perf_counter()
            if name not in SUPPORTED_TOOLS:
                entry = {"toolCallId": call_id, "error": f"Unsupported tool: {name}"}
                status = "unsupported"
            else:
                # submit() blocks until the game loop answers; keep the event loop free meanwhile.
                outcome = await run_in_threadpool(adapter.submit, name, arguments)
                entry = {"toolCallId": call_id, "result": json.dumps(outcome)}
                status = "ok" if outcome.get("success") else "tool_reported_error"
            duration_ms = (time.perf_counter() - started) * 1000

            ply = None
            if adapter.board is not None:
                try:
                    ply = adapter.board.ply()
                except Exception:
                    ply = None
            logger.info(
                "tool=%s toolCallId=%s duration_ms=%.1f ply=%s status=%s",
                name, call_id, duration_ms, ply, status,
            )

            with dedupe_lock:
                processed_calls[call_id] = entry
                while len(processed_calls) > _DEDUPE_CACHE_SIZE:
                    processed_calls.popitem(last=False)
            results.append(entry)

        return {"results": results}

    return app


def start_server_in_thread(adapter, host="127.0.0.1", port=8000):
    """Run uvicorn in a daemon thread inside the existing application process."""
    import uvicorn

    app = create_app(adapter)
    config = uvicorn.Config(app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, name="vapi-webhook", daemon=True)
    thread.start()
    logger.info("Vapi webhook server listening on http://%s:%s", host, port)
    return server, thread
