"""Local prediction API. No endpoint executes actions or loads caller-supplied weights."""

from __future__ import annotations

import json
import logging
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import __version__
from .types import DOMSnapshot
from .weights import FORMAT, FORMAT_V2

MAX_BODY = 8 * 1024 * 1024
FIELDS = {"goal", "snapshot", "cdp_url", "top_k", "action_history"}
ROUTES = {"/v1/shortlist": "shortlist", "/v1/step": "step"}
logger = logging.getLogger(__name__)


class InputError(ValueError):
    """A client-facing error that can be returned without exposing model internals."""


def decode_json(payload: bytes):
    def reject_constant(token):
        raise ValueError(f"Invalid JSON number {token}")

    return json.loads(payload.decode("utf-8"), parse_constant=reject_constant)


def predict(engine, operation: str, body: dict) -> dict:
    """Validate a JSON request for the CLI, HTTP or MCP front end."""
    if operation not in ROUTES.values():
        raise InputError("Unknown operation")
    if operation == "step" and engine.mode != "hybrid":
        raise InputError("Step requires hybrid mode")
    if not isinstance(body, dict) or body.keys() - FIELDS:
        raise InputError("Expected an object with only supported fields")
    goal = body.get("goal")
    if not isinstance(goal, str) or not goal.strip():
        raise InputError("goal must be a nonempty string")
    tiled = getattr(engine, "format", FORMAT) == FORMAT_V2
    k = body.get("top_k", 10 if operation == "step" else (20 if tiled else 15))
    if type(k) is not int or not 1 <= k <= 256:
        raise InputError("top_k must be an integer from 1 to 256")
    history = body.get("action_history", [])
    if not isinstance(history, list) or not all(isinstance(x, str) for x in history):
        raise InputError("action_history must be an array of strings")
    if ("snapshot" in body) == ("cdp_url" in body):
        raise InputError("Provide exactly one of snapshot or cdp_url")
    if "snapshot" in body:
        if not isinstance(body["snapshot"], dict):
            raise InputError("snapshot must be an object")
        try:
            snapshot = DOMSnapshot.from_dict(body["snapshot"])
        except (TypeError, ValueError, KeyError, IndexError, OverflowError) as exc:
            raise InputError("Invalid DOM snapshot") from exc
    else:
        from .cdp import connect_and_extract

        url = body["cdp_url"]
        if not isinstance(url, str) or not url:
            raise InputError("cdp_url must be a nonempty string")
        try:
            snapshot = connect_and_extract(url, tiled=True) if tiled else connect_and_extract(url)
        except ImportError as exc:
            raise InputError("Install dom-scout[browser] for live extraction") from exc
        except ValueError as exc:
            raise InputError("Invalid CDP URL or page") from exc

    method = engine.shortlist if operation == "shortlist" else engine.step
    try:
        return method(snapshot, goal, top_k=k, action_history=history).to_dict()
    except ValueError as exc:
        raise InputError("Check the goal, history length and actionable nodes") from exc


class _Handler(BaseHTTPRequestHandler):
    timeout = 30

    def log_request(self, *args):
        # Keep request paths and query strings out of logs.
        pass

    def _reply(self, status: int, data: dict) -> None:
        payload = json.dumps(data, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path != "/health":
            return self._reply(404, {"error": "Unknown endpoint"})
        engine = self.server.engine
        self._reply(200, {
            "status": "ok", "mode": engine.mode, "device": str(engine.device),
            "format": engine.format, "union": engine.use_union,
            "weights_sha256": engine.weights_sha256, "version": __version__,
        })

    def do_POST(self):
        if self.path not in ROUTES:
            return self._reply(404, {"error": "Unknown endpoint"})
        if "Origin" in self.headers:
            return self._reply(403, {"error": "Browser origins are not supported"})
        if self.headers.get_content_type() != "application/json":
            return self._reply(415, {"error": "Expected application/json"})
        sizes = self.headers.get_all("Content-Length", [])
        if ("Transfer-Encoding" in self.headers or len(sizes) != 1
                or not sizes[0].isascii() or not sizes[0].isdigit()):
            return self._reply(400, {"error": "Expected a single Content-Length"})
        if len(sizes[0]) > 10 or int(sizes[0]) > MAX_BODY:
            return self._reply(413, {"error": "Request exceeds 8 MiB"})
        try:
            payload = self.rfile.read(int(sizes[0]))
            if len(payload) != int(sizes[0]):
                return self._reply(400, {"error": "Incomplete request"})
            body = decode_json(payload)
        except (ValueError, RecursionError):
            return self._reply(400, {"error": "Invalid JSON"})
        try:
            self._reply(200, predict(self.server.engine, ROUTES[self.path], body))
        except InputError as exc:
            self._reply(400, {"error": str(exc)})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            logger.exception("Prediction failed")
            self._reply(500, {"error": "Prediction failed"})


def serve(engine, host: str = "127.0.0.1", port: int = 8765) -> None:
    """Serve until interrupted. Keep the unauthenticated service on a trusted network."""
    with ThreadingHTTPServer((host, port), _Handler) as server:
        server.engine = engine
        print(f"LISTENING http://{host}:{server.server_port}", file=sys.stderr, flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
