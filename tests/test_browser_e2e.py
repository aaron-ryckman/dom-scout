"""Loopback-only E2E with a disposable Chromium profile and a separate model process."""

import os
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest

from dom_scout.cdp import connect_and_extract, execute_action, extract_from_page
from dom_scout.types import ShortlistResult, StepResult
from test_interfaces import _request, sidecar


class Form(BaseHTTPRequestHandler):
    def do_GET(self):
        page = b"""<!doctype html><title>Catalog</title><h1>Catalog</h1>
        <label for="query">Keyword</label><input id="query" placeholder="Search items">
        <select><option>All</option><option>Books</option></select>
        <button onclick="document.title='Done'">Search</button>"""
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(page)))
        self.end_headers()
        self.wfile.write(page)


def test_browser_to_prediction():
    binary = os.getenv("DOM_SCOUT_TEST_CHROME")
    if not binary:
        pytest.skip("Set DOM_SCOUT_TEST_CHROME to a dedicated test executable")
    from playwright.sync_api import sync_playwright

    python = os.getenv("DOM_SCOUT_TEST_MODEL_PYTHON", sys.executable)
    with sidecar(python) as api, ThreadingHTTPServer(("127.0.0.1", 0), Form) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        profile = tempfile.mkdtemp(prefix="dom-scout-")
        origin = f"http://127.0.0.1:{server.server_port}"
        try:
            with sync_playwright() as pw:
                context = pw.chromium.launch_persistent_context(
                    profile, executable_path=binary, headless=True, service_workers="block",
                    args=["--disable-gpu", "--disable-background-networking", "--no-first-run",
                          "--remote-debugging-address=127.0.0.1", "--remote-debugging-port=0",
                          "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1"],
                )
                try:
                    context.route("**/*", lambda route: route.continue_()
                                  if route.request.url.startswith(origin + "/") else route.abort())
                    page = context.pages[0] if context.pages else context.new_page()
                    page.goto(origin)
                    snap = extract_from_page(page)
                    port = int((Path(profile) / "DevToolsActivePort").read_text().splitlines()[0])
                    assert 1024 <= port <= 65535
                    # A separate thread gives the second sync driver its own event loop.
                    with ThreadPoolExecutor(max_workers=1) as worker:
                        remote = worker.submit(connect_and_extract, f"http://127.0.0.1:{port}").result(30)
                    assert remote == snap
                    assert snap.title == "Catalog" and snap.n_act >= 3
                    targets = {n.tag: n for n in snap.nodes if n.is_act}
                    assert targets["button"].bbox and targets["button"].visible
                    body = {"snapshot": snap.to_dict(), "goal": "Click Search"}
                    shortlist = ShortlistResult.from_dict(_request(api + "/v1/shortlist", body))
                    step = StepResult.from_dict(_request(api + "/v1/step", body))
                    assert shortlist.n_act_slots == len(shortlist.candidates) == snap.n_act
                    assert "Search" in shortlist.shortlist_text
                    assert step.stage1_topk == list(range(snap.n_act))
                    assert step.raw_output and step.prompt_tokens > 0
                    assert step.element in shortlist.candidates
                    assert step.action_type in {"CLICK", "SELECT", "TYPE"}
                    # Exercise known fixture targets independently of the prediction.
                    execute_action(page, "TYPE", targets["input"].act_idx, "atlas")
                    execute_action(page, "SELECT", targets["select"].act_idx, "Books")
                    execute_action(page, "CLICK", targets["button"].act_idx)
                    assert page.locator("input").input_value() == "atlas"
                    assert page.locator("select").input_value() == "Books"
                    assert page.title() == "Done"
                finally:
                    context.close()
        finally:
            server.shutdown()
            thread.join()
            shutil.rmtree(profile)
