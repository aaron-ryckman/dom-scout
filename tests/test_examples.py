"""Exercise the cookbook from a checkout, without contacting a planner."""

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
sys.path.insert(0, str(ROOT))

from examples import accessibility_intent_auditor as auditor
from examples import adaptive_confidence_router as router
from examples import mcp_and_http_clients as clients
from examples import prompt_injection_firewall_agent as firewall
from examples import self_healing_playwright_locator as locator
from examples import shadow_iframe_form_runner as runner
from examples._cookbook import DemoScout, html_tiles

from dom_scout import DOMSnapshot
from dom_scout.graph import extract_tiled_dom_graphs
from dom_scout.mcp_server import Session
from test_interfaces import _handle


def run_demo(module, *args, status=0):
    proc = subprocess.run([sys.executable, "-B", module.__file__, "--demo", *args],
                          cwd=ROOT, capture_output=True, text=True, timeout=15)
    assert proc.returncode == status, proc.stderr
    assert not proc.stderr
    return json.loads(proc.stdout)


def test_locator_cli():
    repair = run_demo(locator)
    assert repair["old_selector"] == locator.SELECTOR
    assert repair["healed_control"]["name"] == "Download invoice PDF"
    assert "get_by_role" in repair["suggested_replacement"]


def test_router_cli():
    rows = run_demo(router)
    assert [(r["destination"], r["budget"]) for r in rows] == [
        ("small_model", "Top-10"), ("planner", "Top-20"), ("full_dom", "full HTML")]
    assert rows[-1]["suggest_full_dom"]


def test_firewall_cli():
    report = run_demo(firewall)
    assert 9 <= report["compression_ratio"] <= 11
    assert report["proposal"]["action"] == "get_latest_pdf"
    assert report["uncertain_case"]["fallback"] == "local review"


def test_runner_cli():
    steps = run_demo(runner)["steps"]
    assert [s["action"] for s in steps] == ["TYPE", "CLICK", "CLICK"]
    assert steps[2]["action_history"] == ["TYPE Report title", "CLICK Include totals"]


def test_clients_cli():
    report = run_demo(clients)
    assert report["mcp"] == report["http"]
    assert report["mcp"]["control"] == "Download invoice"


def test_auditor_cli():
    rows = run_demo(auditor)
    assert rows[0]["issues"] == []
    assert "duplicate label" in rows[1]["issues"]
    assert "low rank" in rows[2]["issues"]
    assert "unlabeled control" in rows[3]["issues"]
    assert run_demo(auditor, "--fail-on-findings", status=1) == rows


def test_locator_refuses_uncertain_or_hidden_repairs():
    result = DemoScout().shortlist(html_tiles(locator.AFTER), locator.GOAL, top_k=1)
    assert locator.repair_selector("#old", result)["healed_control"]["act_idx"] == 1
    for rejected in [replace(result, confidence=0.6), replace(result, suggest_full_dom=True),
                     replace(result, candidates=[replace(result.candidates[0], visible=False)]),
                     replace(result, candidates=[])]:
        with pytest.raises(LookupError):
            locator.repair_selector("#old", rejected)


def test_locator_fallback_validates_replacement(monkeypatch):
    capture = Mock(return_value=html_tiles(locator.AFTER))
    monkeypatch.setattr(locator, "extract_tiled_from_page", capture)
    page = Mock()
    page.locator.return_value.count.return_value = 0
    healed = page.get_by_role.return_value
    healed.count.return_value = 1
    actual, repair = locator.scout_locate(page, DemoScout(), locator.SELECTOR, locator.GOAL)
    assert actual is healed and repair["old_selector"] == locator.SELECTOR
    capture.assert_called_once_with(page)
    page.get_by_role.assert_called_once_with("button", name="Download invoice PDF", exact=True)
    healed.count.return_value = 2
    with pytest.raises(LookupError):
        locator.scout_locate(page, DemoScout(), locator.SELECTOR, locator.GOAL)


def test_runner_recaptures_and_rejects_uncertain_actions(monkeypatch):
    page, scout, execute = object(), Mock(wraps=DemoScout()), Mock()
    capture = Mock(side_effect=[runner.offline_tiles(i) for i in range(3)])
    monkeypatch.setattr(runner, "extract_tiled_from_page", capture)
    monkeypatch.setattr(runner, "execute_action", execute)
    runner.run_workflow(scout, page, review=False)
    assert capture.call_count == 3
    assert [len(c.kwargs["action_history"]) for c in scout.shortlist.call_args_list] == [0, 1, 2]
    assert [c.args for c in execute.call_args_list] == [
        (page, "TYPE", 0, "Quarterly review"), (page, "CLICK", 1, ""), (page, "CLICK", 2, "")]
    capture.side_effect = [runner.offline_tiles(0)]
    with pytest.raises(LookupError):
        runner.run_workflow(DemoScout(0.2), page)
    assert execute.call_count == 3


def test_runner_resolves_a_higher_ranked_neighbor_by_role_and_label():
    class AmbiguousScout(DemoScout):
        def shortlist(self, tiles, goal, **kwargs):
            result = super().shortlist(tiles, goal, **kwargs)
            if goal == "Include totals":
                result.candidates.reverse()
            return result

    step = runner.run_workflow(AmbiguousScout())["steps"][1]
    assert step["rank"] == 3 and step["act_idx"] == 1


def test_browser_repair_and_nested_preview():
    playwright = pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.getenv("DOM_SCOUT_TEST_CHROME"),
                                     args=["--disable-gpu", "--disable-background-networking"])
        try:
            page = browser.new_page()
            page.set_content(locator.BEFORE)
            original, repair = locator.scout_locate(page, None, locator.SELECTOR, locator.GOAL)
            assert repair is None and original.inner_text() == "Export statement"
            page.set_content(locator.AFTER)
            healed, repair = locator.scout_locate(page, DemoScout(), locator.SELECTOR, locator.GOAL)
            assert healed.get_attribute("data-testid") == "invoice-pdf"
            assert repair["old_selector"] == locator.SELECTOR
            page.set_content(runner.FIXTURE)
            runner.run_workflow(DemoScout(), page, review=False)
            preview = page.frame_locator("iframe").frame_locator("iframe").locator("output")
            assert preview.inner_text() == "Quarterly review with totals"
        finally:
            browser.close()


def test_router_keeps_budget_for_diffuse_scores_and_honors_flag():
    html = "<button>Open</button>" * 25
    result = DemoScout().shortlist(html_tiles(html), "Open", top_k=20)
    assert router.route(result, html) == ("planner", result.shortlist_text)
    assert router.route(replace(result, suggest_full_dom=True), html) == ("full_dom", html)
    assert router.route(replace(result, confidence=None), html) == ("full_dom", html)
    result.candidates[0].prob = 0.9
    destination, payload = router.route(result, html)
    assert destination == "small_model" and len(json.loads(payload)) == 10


def test_firewall_excludes_page_instructions_and_checks_planner_output():
    result = DemoScout().shortlist(html_tiles(firewall.billing_page()), firewall.GOAL, top_k=10)
    controls, dropped = firewall.allowed_controls(result)
    assert dropped["hidden"] == dropped["unexpected_context"] == 1
    assert any("ignore the goal" in c.text for c in result.candidates)
    assert controls == {"e0": "get_latest_pdf", "e1": "list_invoices"}
    messages = firewall.build_messages(controls)
    assert json.loads(messages[1]["content"]) == {"goal": firewall.GOAL, "controls": controls}
    assert "ignore" not in json.dumps(messages) and "payout" not in json.dumps(messages)
    planner = Mock(return_value="e999")
    assert firewall.plan(replace(result, suggest_full_dom=True), planner)["fallback"] == "local review"
    planner.assert_not_called()
    assert firewall.plan(result, planner)["fallback"] == "local review"
    planner.assert_called_once_with(messages)


def test_chat_request_stays_on_configured_endpoint(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    conn = Mock()
    response = conn.getresponse.return_value
    response.status = 200
    response.read.return_value = b'{"choices":[{"message":{"content":"e0"}}]}'
    monkeypatch.setattr(firewall, "HTTPConnection", Mock(return_value=conn))
    messages = firewall.build_messages({"e0": "get_latest_pdf"})
    assert firewall.chat("http://127.0.0.1:8000/v1/", "local", messages) == "e0"
    method, path, payload, headers = conn.request.call_args.args
    assert (method, path) == ("POST", "/v1/chat/completions")
    assert json.loads(payload) == {"model": "local", "messages": messages}
    assert "Authorization" not in headers
    with pytest.raises(ValueError):
        firewall.chat("http://example.com", "local", messages)


def test_audit_labels_across_tiles_and_missing_targets():
    html = '<label for="q">Find</label><input id="q"><button>Save</button><button>Save</button>'
    tiles = [DOMSnapshot.from_dict(g) for g in extract_tiled_dom_graphs(html, tile_size=1)]
    rows = auditor.audit(DemoScout(0.3), tiles, [("Search", "Find"), ("Save", "save"), ("Pay", "Pay")])
    assert rows[0]["issues"] == ["low confidence"]
    assert rows[1]["rank"] == 1 and "duplicate label" in rows[1]["issues"]
    assert rows[2]["rank"] is None and rows[2]["issues"] == ["target missing"]


def test_transport_shapes():
    body = clients.shortlist_request()
    assert DOMSnapshot.from_dict(body["snapshot"]).n_act == 2
    assert body["goal"] == "Download invoice" and body["top_k"] == 2
    exchange = Mock(side_effect=Session("zoom", DemoScout).dispatch)
    result = clients.mcp_shortlist(exchange, body)
    sent = [call.args[0] for call in exchange.call_args_list]
    assert [m["method"] for m in sent] == [
        "initialize", "notifications/initialized", "tools/list", "tools/call"]
    assert "id" not in sent[1]
    assert sent[-1]["params"] == {"name": "dom_scout_shortlist", "arguments": body}
    request = Mock(side_effect=[{"status": "ok"}, result.to_dict()])
    assert clients.http_shortlist(request, body) == result
    assert [c.args for c in request.call_args_list] == [("GET", "/health"), ("POST", "/v1/shortlist", body)]
    with pytest.raises(ValueError):
        clients.http_client("http://example.com", body)


def test_http_client_with_sidecar_handler(monkeypatch):
    # Exercise the real HTTP handler without requiring a listening socket.
    engine = DemoScout()
    engine.mode, engine.format, engine.device = "zoom", "dom_scout_v2", "cpu"
    engine.use_union, engine.weights_sha256 = False, {}
    conn = Mock()

    def request(method, path, data, headers):
        assert headers["Content-Type"] == "application/json"
        assert method == ("GET" if data is None else "POST")
        status, payload = _handle(engine, path, json.loads(data) if data else None)
        response = conn.getresponse.return_value
        response.status = status
        response.read.return_value = json.dumps(payload).encode()

    conn.request.side_effect = request
    monkeypatch.setattr(clients, "HTTPConnection", Mock(return_value=conn))
    result = clients.http_client("http://127.0.0.1:8765", clients.shortlist_request())
    assert result.candidates[0].text == "Download invoice"
    assert conn.request.call_count == 2


def test_cookbook_inventory_and_privacy():
    cookbook = (EXAMPLES / "README.md").read_text(encoding="utf-8")
    for path in EXAMPLES.rglob("*"):
        if path.is_file() and "__pycache__" not in path.parts:
            if path.name != "README.md":
                assert path.name in cookbook
            content = path.read_bytes()
            assert b"/home/" not in content and b"/Users/" not in content
