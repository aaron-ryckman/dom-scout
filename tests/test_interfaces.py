"""Exercise both transports as separate processes using the shipped entry points."""

import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

import pytest

from dom_scout import __version__
from dom_scout.graph import extract_dom_graph
from dom_scout.mcp_server import Session
from dom_scout.types import ShortlistResult, StepResult


def _model_args():
    backbone = os.getenv("DOM_SCOUT_TEST_BACKBONE")
    weights = os.getenv("DOM_SCOUT_TEST_WEIGHTS_DIR")
    if not backbone or not weights:
        pytest.skip("Set DOM_SCOUT_TEST_BACKBONE and DOM_SCOUT_TEST_WEIGHTS_DIR")
    return ["--weights-dir", weights, "--backbone", backbone, "--device", "cpu", "--mode", "hybrid"]


@contextmanager
def sidecar(python_executable):
    """Launch a CPU-only server on a kernel-selected loopback port."""
    command = [python_executable, "-m", "dom_scout.cli", "serve", "--port", "0", *_model_args()]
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


def _check_predictions(shortlist, step):
    ranked = ShortlistResult.from_dict(shortlist)
    assert ranked.n_act_slots == len(ranked.candidates) == 2
    assert {c.backend_node_id for c in ranked.candidates} == {"20", "21"}
    assert sum(c.prob for c in ranked.candidates) == pytest.approx(1.0)
    assert ranked.shortlist_tokens > 0 and ranked.matched_full_text_tokens > 0
    assert "Continue" in ranked.shortlist_text and ranked.timing_ms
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


def test_http():
    with sidecar(sys.executable) as url:
        health = _request(url + "/health")
        assert health["status"] == "ok" and health["version"] == __version__
        assert health["mode"] == "hybrid" and health["device"] == "cpu"
        manifest = Path(os.environ["DOM_SCOUT_TEST_WEIGHTS_DIR"]) / "manifest.json"
        files = json.loads(manifest.read_text())["files"]
        assert health["weights_sha256"] == {k: v["sha256"] for k, v in files.items()}
        for invalid in ({"top_k": True}, {"cdp_url": "invalid"}, {"snapshot": {}}, {"action_history": ""}):
            with pytest.raises(HTTPError) as exc:
                _request(url + "/v1/shortlist", {**_body(), **invalid})
            assert exc.value.code == 400
        shortlist = _request(url + "/v1/shortlist", _body())
        step = _request(url + "/v1/step", _body())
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
def test_mcp_negotiation(version):
    session = Session("scout", lambda: pytest.fail("Unexpected model load"))
    assert session.receive(b"bad json")["error"]["code"] == -32700
    msg = _initialize(version)
    assert session.dispatch(msg)["result"]["protocolVersion"] == (
        version if version != "unknown" else "2025-03-26"
    )
    assert session.dispatch(_rpc(None, "notifications/initialized")) is None
    tools = session.dispatch(_rpc(1, "tools/list"))["result"]["tools"]
    assert [tool["name"] for tool in tools] == ["dom_scout_shortlist"]
    assert session.dispatch(_rpc(2, "tools/call", name="dom_scout_step"))["error"]["code"] == -32602
    assert session.dispatch(_rpc(3, "unsupported"))["error"]["code"] == -32601


def test_mcp_stdio():
    messages = [
        _initialize("2025-03-26"),
        _rpc(None, "notifications/initialized"),
        [_rpc("ping", "ping"), _rpc(None, "notifications/cancelled"), _rpc(1, "tools/list")],
        _rpc(2, "tools/call", name="dom_scout_shortlist", arguments=_body()),
        _rpc(3, "tools/call", name="dom_scout_step", arguments=_body()),
    ]
    result = subprocess.run(
        [sys.executable, "-m", "dom_scout.mcp_server", *_model_args()],
        input="".join(json.dumps(msg) + "\n" for msg in messages),
        text=True, capture_output=True, timeout=240, check=True,
    )
    # Parse every stdout line. Notifications and library diagnostics must never appear.
    hello, (ping, listing), shortlist, step = map(json.loads, result.stdout.splitlines())
    replies = [hello, ping, listing, shortlist, step]
    assert all(r["jsonrpc"] == "2.0" and "error" not in r for r in replies)
    assert [r["id"] for r in replies] == [0, "ping", 1, 2, 3]
    assert hello["result"]["protocolVersion"] == "2025-03-26"
    assert "tools" in hello["result"]["capabilities"]
    assert ping["result"] == {}
    tools = listing["result"]["tools"]
    assert {t["name"] for t in tools} == {"dom_scout_shortlist", "dom_scout_step"}
    assert all("goal" in t["inputSchema"]["required"] for t in tools)
    assert not shortlist["result"]["isError"] and not step["result"]["isError"]
    _check_predictions(*(json.loads(r["result"]["content"][0]["text"]) for r in (shortlist, step)))
