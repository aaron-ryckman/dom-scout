"""Exercise both transports as separate processes using the shipped entry points."""

import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

import pytest

from dom_scout import __version__
from dom_scout.graph import extract_dom_graph
from dom_scout.mcp_server import Session
from dom_scout.server import _Handler
from dom_scout.types import ShortlistResult, StepResult
from dom_scout.weights import read_manifest


# Exercise both releases when both sets of fixtures are configured.
MODEL_PREFIXES = [p for p in ("DOM_SCOUT_TEST_", "DOM_SCOUT_TEST_V2_")
                  if os.getenv(p + "WEIGHTS_DIR")] or ["DOM_SCOUT_TEST_"]


def model_config(prefix):
    backbone = os.getenv(prefix + "BACKBONE")
    weights = os.getenv(prefix + "WEIGHTS_DIR")
    if not backbone or not weights:
        pytest.skip(f"Set {prefix}BACKBONE and {prefix}WEIGHTS_DIR")
    manifest = read_manifest(weights)
    mode = "zoom" if manifest["format"] == "dom_scout_v2" else "hybrid"
    args = ["--weights-dir", weights, "--backbone", backbone, "--device", "cpu"]
    return args, manifest, mode


@contextmanager
def sidecar(python_executable, args):
    """Launch a CPU-only server on a kernel-selected loopback port."""
    command = [python_executable, "-m", "dom_scout.cli", "serve", "--port", "0", *args]
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "startup.log"
        with path.open("w") as log, subprocess.Popen(command, stderr=log) as proc:
            try:
                deadline = time.monotonic() + 180
                while proc.poll() is None and time.monotonic() < deadline:
                    for line in path.read_text(errors="replace").splitlines():
                        if line.startswith("LISTENING http://127.0.0.1:"):
                            yield line.split()[1]
                            return
                    time.sleep(0.1)
                pytest.fail(f"Server failed to start: {path.read_text(errors='replace')[-2000:]}")
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()


def _body():
    snapshot = extract_dom_graph(
        '<button backend_node_id="20" bounding_box_rect="2,3,90,24">Cancel</button>'
        '<button backend_node_id="21" bounding_box_rect="2,30,90,24">Continue</button>'
    )
    return {"snapshot": snapshot, "goal": "Click Continue", "action_history": ["Open form"], "top_k": 2}


def _check_predictions(shortlist, step=None):
    ranked = ShortlistResult.from_dict(shortlist)
    assert 0.0 <= shortlist["confidence"] <= 1.0
    assert shortlist["suggest_full_dom"] is (step is None and ranked.confidence < 0.50)
    assert ranked.n_act_slots == len(ranked.candidates) == 2
    assert {c.backend_node_id for c in ranked.candidates} == {"20", "21"}
    assert sum(c.prob for c in ranked.candidates) == pytest.approx(1.0)
    assert ranked.shortlist_tokens > 0 and ranked.matched_full_text_tokens > 0
    assert "Continue" in ranked.shortlist_text and ranked.timing_ms
    if step is None:
        assert {"scout_ms", "zoom_ms", "total_ms"} <= ranked.timing_ms.keys()
        return
    prediction = StepResult.from_dict(step)
    assert prediction.stage1_topk == [0, 1]
    assert prediction.candidates_top10 == ranked.candidates
    assert prediction.prompt_tokens > 0 and prediction.raw_output and prediction.timing_ms
    assert prediction.action_type in {"CLICK", "TYPE", "SELECT"}
    assert prediction.act_idx in prediction.stage1_topk
    assert prediction.element.act_idx == prediction.act_idx
    assert prediction.backend_node_id == prediction.element.backend_node_id


def _request(url, body=None):
    payload = json.dumps(body).encode() if body is not None else None
    req = Request(url, payload, {"Content-Type": "application/json"})
    with build_opener(ProxyHandler({})).open(req, timeout=180) as response:
        return json.load(response)


def _handle(engine, path, body=None, extra_headers=""):
    """Run the HTTP parser, route and response serializer without binding a port."""
    data = json.dumps(body).encode() if body is not None else b""
    method = "POST" if body is not None else "GET"
    headers = (f"{method} {path} HTTP/1.0\r\nContent-Type: application/json\r\n"
               f"Content-Length: {len(data)}\r\n{extra_headers}\r\n")
    stream = Mock()
    stream.makefile.return_value = BytesIO(headers.encode() + data)
    response = BytesIO()
    stream.sendall.side_effect = response.write
    _Handler(stream, ("127.0.0.1", 0), SimpleNamespace(engine=engine))
    head, content = response.getvalue().split(b"\r\n\r\n", 1)
    return int(head.split()[1]), json.loads(content)


@pytest.mark.parametrize("mode,fmt,union", [
    ("hybrid", "dom_scout_v1", False), ("zoom", "dom_scout_v2", True), ("scout", "dom_scout_v2", False)
])
def test_http_handler(mode, fmt, union):
    engine = Mock(mode=mode, format=fmt, use_union=union, device="cpu", weights_sha256={})
    engine.shortlist.return_value.to_dict.return_value = {"candidates": []}
    engine.step.return_value.to_dict.return_value = {"action_type": "STOP"}
    assert _handle(engine, "/health") == (200, dict(
        status="ok", mode=mode, format=fmt, union=union, device="cpu", version=__version__, weights_sha256={}
    ))
    body = _body()
    del body["top_k"]
    assert _handle(engine, "/v1/shortlist", body) == (200, {"candidates": []})
    assert engine.shortlist.call_args.kwargs["top_k"] == (15 if mode == "hybrid" else 20)
    assert _handle(engine, "/v1/step", body)[0] == (200 if mode == "hybrid" else 400)
    assert _handle(engine, "/v1/shortlist", body, "Origin: null\r\n")[0] == 403
    assert _handle(engine, "/v1/shortlist", body, "Transfer-Encoding: chunked\r\n")[0] == 400
    assert _handle(engine, "/v1/shortlist", body, "Content-Length: 0\r\n")[0] == 400
    assert _handle(engine, "/v1/shortlist", dict(body, top_k=True))[0] == 400
    assert _handle(engine, "/v1/shortlist", dict(body, mode="scout"))[0] == 400
    engine.shortlist.assert_called_once()


@pytest.mark.parametrize("prefix", MODEL_PREFIXES)
def test_http(prefix):
    args, manifest, mode = model_config(prefix)
    with sidecar(sys.executable, args) as url:
        health = _request(url + "/health")
        assert health["status"] == "ok" and health["version"] == __version__
        assert health["mode"] == mode and health["device"] == "cpu"
        assert health["format"] == manifest["format"] and health["union"] is False
        assert health["weights_sha256"] == {
            k: v["sha256"] for k, v in manifest["files"].items() if k != "cross.pt"
        }
        for invalid in ({"top_k": True}, {"cdp_url": "invalid"}, {"snapshot": {}}, {"action_history": ""}):
            with pytest.raises(HTTPError) as exc:
                _request(url + "/v1/shortlist", {**_body(), **invalid})
            assert exc.value.code == 400
        shortlist = _request(url + "/v1/shortlist", _body())
        step = _request(url + "/v1/step", _body()) if mode == "hybrid" else None
        _check_predictions(shortlist, step)


def _rpc(request_id, method, **params):
    message = {"jsonrpc": "2.0", "method": method, "params": params}
    if request_id is not None:
        message["id"] = request_id
    return message


def _initialize(version):
    return _rpc(0, "initialize", protocolVersion=version, capabilities={},
                clientInfo={"name": "test", "version": "1"})


@pytest.mark.parametrize("version", ["2024-11-05", "2025-03-26", "unknown"])
@pytest.mark.parametrize("mode", ["scout", "zoom"])
def test_mcp_negotiation(version, mode):
    session = Session(mode, lambda: pytest.fail("Unexpected model load"))
    assert session.receive(b"bad json")["error"]["code"] == -32700
    msg = _initialize(version)
    assert session.dispatch(msg)["result"]["protocolVersion"] == (
        version if version != "unknown" else "2025-03-26"
    )
    assert session.dispatch(_rpc(None, "notifications/initialized")) is None
    tools = session.dispatch(_rpc(1, "tools/list"))["result"]["tools"]
    assert [tool["name"] for tool in tools] == ["dom_scout_shortlist"]
    assert all(field in tools[0]["description"] for field in ("confidence", "suggest_full_dom"))
    assert session.dispatch(_rpc(2, "tools/call", name="dom_scout_step"))["error"]["code"] == -32602
    assert session.dispatch(_rpc(3, "unsupported"))["error"]["code"] == -32601


@pytest.mark.parametrize("prefix", MODEL_PREFIXES)
def test_mcp_stdio(prefix):
    args, _, mode = model_config(prefix)
    messages = [
        _initialize("2025-03-26"),
        _rpc(None, "notifications/initialized"),
        [_rpc("ping", "ping"), _rpc(None, "notifications/cancelled"), _rpc(1, "tools/list")],
        _rpc(2, "tools/call", name="dom_scout_shortlist", arguments=_body()),
    ]
    expected_tools = {"dom_scout_shortlist"}
    if mode == "hybrid":
        messages.append(_rpc(3, "tools/call", name="dom_scout_step", arguments=_body()))
        expected_tools.add("dom_scout_step")
    result = subprocess.run(
        [sys.executable, "-m", "dom_scout.mcp_server", *args],
        input="".join(json.dumps(msg) + "\n" for msg in messages),
        text=True, capture_output=True, timeout=240, check=True,
    )
    # Parse every stdout line. Notifications and library diagnostics must never appear.
    hello, (ping, listing), *predictions = map(json.loads, result.stdout.splitlines())
    replies = [hello, ping, listing, *predictions]
    assert all(r["jsonrpc"] == "2.0" and "error" not in r for r in replies)
    assert [r["id"] for r in replies] == [0, "ping", 1] + [m["id"] for m in messages[3:]]
    assert hello["result"]["protocolVersion"] == "2025-03-26"
    assert "tools" in hello["result"]["capabilities"]
    assert ping["result"] == {}
    tools = listing["result"]["tools"]
    assert {t["name"] for t in tools} == expected_tools
    assert all("goal" in t["inputSchema"]["required"] for t in tools)
    assert all(not r["result"]["isError"] for r in predictions)
    _check_predictions(*(json.loads(r["result"]["content"][0]["text"]) for r in predictions))
