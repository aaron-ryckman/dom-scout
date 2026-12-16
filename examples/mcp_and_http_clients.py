"""Rank the same snapshot through a private MCP process or a shared HTTP sidecar."""

import argparse
import json
import subprocess
from contextlib import closing
from http.client import HTTPConnection
from urllib.parse import urlsplit

if __package__:
    from ._cookbook import DemoScout, html_tiles
else:
    from _cookbook import DemoScout, html_tiles

from dom_scout import ShortlistResult


def shortlist_request() -> dict:
    # Both transports accept one serialized snapshot, even with a v2 engine.
    snapshot, = html_tiles(
        '<button bounding_box_rect="0,0,100,30">Update card</button>'
        '<button bounding_box_rect="0,40,150,30">Download invoice</button>'
    )
    return {"goal": "Download invoice", "snapshot": snapshot.to_dict(),
            "action_history": ["Open billing"], "top_k": 2}


def mcp_shortlist(exchange, body) -> ShortlistResult:
    def call(request_id, method, params):
        reply = exchange({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
        if reply.get("jsonrpc") != "2.0" or reply.get("id") != request_id or "error" in reply:
            raise RuntimeError(f"MCP request failed: {method}")
        return reply["result"]

    version = "2025-03-26"
    hello = call(1, "initialize", {"protocolVersion": version, "capabilities": {},
                                   "clientInfo": {"name": "billing-demo", "version": "1"}})
    if hello["protocolVersion"] != version:
        raise RuntimeError("Unexpected protocol version")
    exchange({"jsonrpc": "2.0", "method": "notifications/initialized"})
    name = "dom_scout_shortlist"
    if name not in {tool["name"] for tool in call(2, "tools/list", {})["tools"]}:
        raise RuntimeError("Shortlist tool unavailable")
    result = call(3, "tools/call", {"name": name, "arguments": body})
    if result.get("isError"):
        raise RuntimeError("MCP prediction failed")
    return ShortlistResult.from_json(result["content"][0]["text"])


def stdio_client(weights_dir, body):
    with subprocess.Popen(["dom-scout-mcp", "--weights-dir", weights_dir],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        def exchange(message):
            proc.stdin.write(json.dumps(message).encode() + b"\n")
            proc.stdin.flush()
            if "id" in message:  # Notifications have no response line.
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError("MCP server closed the stream")
                return json.loads(line)

        return mcp_shortlist(exchange, body)


def http_shortlist(request, body) -> ShortlistResult:
    if request("GET", "/health").get("status") != "ok":
        raise RuntimeError("Sidecar is unavailable")
    return ShortlistResult.from_dict(request("POST", "/v1/shortlist", body))


def http_client(url, body):
    # Snapshots can include form values. Stay on loopback and never follow redirects.
    origin = urlsplit(url)
    if (origin.scheme != "http" or origin.hostname not in {"127.0.0.1", "localhost", "::1"}
            or origin.username is not None or origin.path not in {"", "/"} or origin.query or origin.fragment):
        raise ValueError("Expected a loopback HTTP origin")

    def request(method, path, payload=None):
        with closing(HTTPConnection(origin.hostname, origin.port, timeout=60)) as conn:
            data = json.dumps(payload).encode() if payload is not None else None
            conn.request(method, path, data, {"Content-Type": "application/json"})
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(f"Sidecar returned HTTP {response.status}")
            return json.load(response)

    return http_shortlist(request, body)


def demo(body):
    from dom_scout.mcp_server import Session
    from dom_scout.server import predict

    engine = DemoScout()
    session = Session("zoom", lambda: engine)

    def exchange(message):
        return session.receive(json.dumps(message).encode() + b"\n")

    def request(method, path, payload=None):
        if (method, path) == ("GET", "/health"):
            return {"status": "ok"}
        if (method, path) == ("POST", "/v1/shortlist"):
            return predict(engine, "shortlist", payload)
        raise ValueError("Unexpected request")

    return {"mcp": mcp_shortlist(exchange, body), "http": http_shortlist(request, body)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true")
    mode.add_argument("--mcp", action="store_true")
    mode.add_argument("--http-url", help="origin of a running dom-scout serve process")
    parser.add_argument("--weights-dir", help="bundle for the MCP child process")
    args = parser.parse_args()
    if args.mcp != bool(args.weights_dir):
        parser.error("use --mcp and --weights-dir together")

    body = shortlist_request()
    if args.demo:
        results = demo(body)
    elif args.mcp:
        results = {"mcp": stdio_client(args.weights_dir, body)}
    else:
        results = {"http": http_client(args.http_url, body)}
    report = {"mode": "demo" if args.demo else "live"}
    for transport, result in results.items():
        top = result.candidates[0]
        report[transport] = {"control": top.text, "act_idx": top.act_idx, "confidence": result.confidence,
                             "suggest_full_dom": result.suggest_full_dom}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
