# DOM Scout

Give DOM Scout a page snapshot and a goal. It ranks up to 256 controls and returns a short text block you can pass to another model. The optional hybrid reader predicts a single click, text entry or selection. Both stages run locally on one frozen Qwen3-1.7B backbone.

**Review predictions before acting.** Page text can contain misleading instructions. The SDK predictors, HTTP endpoints and MCP tools never execute predictions.

[Python SDK](#python-sdk) · [HTTP](#http-sidecar) · [MCP](#mcp-stdio) · [Benchmarks](#benchmarks) · [Model card](MODEL_CARD.md)

## First prediction

Use Python 3.10+ in a virtual environment. You need Git access to this private repository and an authenticated GitHub CLI for the release assets. Replace `<org-or-user>` with the repository owner. Once the v0.1.0 assets are published, run these three commands.

```sh
python -m pip install 'git+https://github.com/<org-or-user>/dom-scout.git'
dom-scout download-weights '<org-or-user>/dom-scout' --out-dir weights
echo '{"goal":"Continue","snapshot":{"nodes":[{"node_idx":0,"act_idx":0,"role":"button","text":"Continue"}]}}' | dom-scout shortlist --weights-dir weights
```

The first inference downloads the backbone from Hugging Face. The JSON result should contain one candidate with `act_idx` 0, probability 1 and a text line for Continue. Use `dom-scout doctor --weights-dir weights` to check package versions, device and both adapter hashes without downloading the backbone.

## Python SDK

```python
from dom_scout import DOMSnapshot, HybridDOMAgent
from dom_scout.graph import extract_dom_graph

snapshot = DOMSnapshot.from_dict(extract_dom_graph(
    '<button bounding_box_rect="0,0,100,40">Back</button>'
    '<button bounding_box_rect="120,0,100,40">Continue</button>'
))
agent = HybridDOMAgent("weights")
ranked = agent.shortlist(snapshot, "Continue to the next page", top_k=2)
print(ranked.shortlist_text)
prediction = agent.step(snapshot, "Continue to the next page")
print(prediction.to_json())
```

Use `DOMScout("weights")` for ranking alone. A hybrid instance shares backbone storage and serializes model calls across threads. Reuse it between requests.

| Method | Result |
| --- | --- |
| `shortlist(snapshot, goal, top_k=15, action_history=())` | Candidates ranked by score, document-order snippet, slot count, token counts, compression ratio and timings in ms |
| `step(snapshot, goal, action_history=(), top_k=10)` | Predicted action, index, element, backend ID, value, raw text, ranked candidates, document-order IDs, prompt size and timings |
| `DOMSnapshot.from_dict(obj)` | Validated graph with at most 512 nodes, including at most 256 actionable slots |

Probabilities cover **all** slots. A short list can sum to less than one. The text renderer targets 256 tokens for up to 10 candidates and scales proportionally for larger `top_k` values (up to 4,096 tokens) so labels stay readable while retaining all selected IDs. The last five history strings enter the prompt.

### Capture a live page

Install the browser extra with `python -m pip install '.[browser]'` from a checkout. With a synchronous Playwright page in a dedicated test browser, use the following code.

```python
from dom_scout.cdp import extract_from_page

def suggest(page, agent, goal):
    snapshot = extract_from_page(page)
    return agent.step(snapshot, goal)
```

Capture covers the main document. Live backend IDs identify positions in that capture. The explicit helper `execute_action(page, action_type, act_idx, value="")` uses handles from the most recent capture on the same page. Review the target and value, then recapture after every change. Snapshots can include private form data.

## HTTP sidecar

```sh
dom-scout serve --weights-dir weights --mode hybrid --host 127.0.0.1 --port 8765
```

From a second terminal, check readiness and submit a prediction.

```sh
curl http://127.0.0.1:8765/health
curl http://127.0.0.1:8765/v1/step -H 'Content-Type: application/json' \
  -d '{"goal":"Continue","snapshot":{"nodes":[{"node_idx":0,"act_idx":0,"role":"button","text":"Continue"}]}}'
```

`GET /health` returns status, version, mode, device and weight hashes. Both `POST /v1/shortlist` and `POST /v1/step` take the same JSON body as the corresponding CLI command via stdin or `--input request.json`. Include a nonempty `goal` and exactly one of the following.

* `snapshot` contains `nodes` and optional `edges`. Each node has its array position as `node_idx`, a contiguous zero-based `act_idx` (−1 for context), and a role. Include text, ctx_text, flags, geom and backend_node_id when available. Each edge is a triple of source, destination and relation ID. Use the extractor for full features.
* `cdp_url` is a local debug origin such as `http://127.0.0.1:9222`. The browser extra reads the last open page. Use a dedicated, trusted browser.

Optional `top_k` is an integer from 1 to 256. `action_history` is an array of strings. HTTP requests require JSON and a content length of at most 8 MiB. Browser-origin POST requests are rejected. Keep this unauthenticated service on loopback. Binding `--host 0.0.0.0` exposes model and browser access to the network.

## MCP stdio

The server speaks newline-delimited JSON-RPC with MCP 2024-11-05 and 2025-03-26. Tools `dom_scout_shortlist` and `dom_scout_step` accept the HTTP input fields and return JSON as text. The first call loads the model. Use an absolute weights directory if the client starts elsewhere.

For project-level `.mcp.json` clients and [Cursor](https://cursor.com/docs/context/mcp) (`.cursor/mcp.json`), use the same server entry.

```json
{
  "mcpServers": {
    "dom-scout": {
      "command": "dom-scout-mcp",
      "args": ["--weights-dir", "weights", "--mode", "hybrid"]
    }
  }
}
```

For [Codex](https://developers.openai.com/codex/mcp/), add this entry to `config.toml`.

```toml
[mcp_servers.dom_scout]
command = "dom-scout-mcp"
args = ["--weights-dir", "weights", "--mode", "hybrid"]
tool_timeout_sec = 180
```

## Runtime and weights

* `--mode scout` loads only A3 and omits the step tool. Hybrid is the server default.
* `--backbone` accepts a local Qwen3-1.7B snapshot or the default model ID. `--device auto` prefers CUDA (including ROCm), then MPS, then CPU. Precision defaults to fp16 on CUDA and fp32 elsewhere. Override with `--precision fp16|bf16|fp32` where supported.
* `dom-scout export-weights --scout-ckpt a3.pt --hybrid-ckpt a5.pt --out-dir weights` converts matching training checkpoints, producing two adapters, a manifest, a release archive and SHA256SUMS.txt.
* `dom-scout download-weights URL --sha256 DIGEST --out-dir weights` installs a pinned HTTPS or file URL. For a repository source, the CLI uses the release checksum unless you supply a trusted digest. Use only trusted releases. File checksums alone cannot authenticate the publisher.

## Benchmarks

Mind2Web Cross-Website, 250 examples across ten sites. These are single-step results from the original evaluation.

| Metric | A2 graph pruner + reader | A5 vector scout + reader | Paired exact p |
| --- | ---: | ---: | ---: |
| Clean target accuracy ↑ | 17.2% | 29.2% | 1.4e-4 |
| Adv-Hard hijack rate ↓ | 11.6% | 2.8% | 1.05e-5 |

A3 retained the target in 61.2% of Top-10 and 70.4% of Top-20 lists. Representative compact views used 10×–13× fewer text tokens. The ratio varies by page. See the [model card](MODEL_CARD.md) for strict action results and limitations.

Code is [MIT licensed](LICENSE). The separate [Qwen3 backbone](https://huggingface.co/Qwen/Qwen3-1.7B) uses Apache-2.0 and [Mind2Web](https://huggingface.co/datasets/osunlp/Mind2Web) uses CC BY 4.0.
