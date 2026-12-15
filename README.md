# DOM Scout v0.2.0

Give DOM Scout a page and a goal. It returns ranked controls and a compact text block for a downstream model. **Scout** scores the DOM graph. **Zoom** reads the strongest candidates together in one forward pass, with a learned `<SLOT>` after each control. The two passes share one frozen Qwen3-4B backbone. An optional 22M MiniLM cross-encoder can contribute candidates within a fixed budget.

Page content is untrusted. Review targets and values before acting. The predictors, HTTP endpoints and MCP tools never execute predictions.

## First prediction

Use Python 3.10+ in a virtual environment. From a checkout, install the package and use an authenticated GitHub CLI to fetch the release assets when published. Replace `<owner>` with the repository owner.

```sh
python -m pip install .
dom-scout download-weights '<owner>/dom-scout' --out-dir weights
dom-scout doctor --weights-dir weights
```

The doctor command verifies every listed adapter and reports the format, model IDs and SHA256 digests. The first prediction downloads the selected backbone if needed. This example runs the pure two-pass engine and then the optional 5C union using a bundle that contains `cross.pt`.

```sh
request='{"goal":"Click Next","snapshot":{"nodes":[{"node_idx":0,"act_idx":0,"role":"button","text":"Back"},{"node_idx":1,"act_idx":1,"role":"button","text":"Next"}]}}'
echo "$request" | dom-scout shortlist --weights-dir weights
echo "$request" | dom-scout shortlist --weights-dir weights --union
```

| v2 configuration | Controls sent to Zoom | Zoom token budget |
| --- | ---: | ---: |
| Default, `--mode zoom` | Up to 128 from Scout | 1,920 |
| `--union` | 50 from Scout, then up to 50 unseen MiniLM hits | 1,536 |
| `--mode scout` | Single pass over all captured controls | — |

`--top-m` changes the Zoom input budget (1–256). Budgets up to 100 use 1,536 tokens. Larger budgets use 1,920. Union reserves half for Scout and fills any remaining space from Scout if MiniLM runs short. `top_k` controls how many results you receive, up to the number scored by the final pass. The v2 default is 20.

## Python SDK

```python
from dom_scout import DOMScout, DOMSnapshot
from dom_scout.graph import extract_tiled_dom_graphs

html = (
    '<button bounding_box_rect="0,0,80,30">Back</button>'
    '<button bounding_box_rect="90,0,80,30">Next</button>'
)
tiles = [DOMSnapshot.from_dict(g) for g in extract_tiled_dom_graphs(html)]
agent = DOMScout("weights")  # Add use_union=True to include MiniLM.
result = agent.shortlist(tiles, "Click Next", top_k=20, action_history=["Open form"])
print(result.shortlist_text)
print(result.candidates[0].act_idx, result.timing_ms)
```

Reuse one engine across requests. It serializes inference across threads. The SDK accepts one snapshot, a graph dictionary or, for v2, a list of tiles. Each snapshot allows up to 512 nodes and 256 actions. Tiled extraction keeps visible controls first, adds labels, icons and other likely controls, then includes hidden controls as space permits. By default it produces up to six disjoint action tiles. Static HTML needs bounding boxes for visibility-based selection.

* `candidates` are ranked by score. Softmax covers all controls scored by the final pass, so the returned probabilities can sum to less than one.
* `shortlist_text` lists candidates in capture order. The renderer flattens control characters and neutralizes chat delimiters. Raw candidate fields retain the original text.
* Each tile starts its own action indices at zero. The result uses page-wide indices in tile order, retaining the first occurrence of each nonempty backend ID. Anonymous controls stay separate.
* `compression_ratio` divides compact all-control text tokens by shortlist tokens. `timing_ms` reports Scout, optional cross-encoder, optional Zoom and total time.

### Live pages

Install the browser extra with `python -m pip install '.[browser]'`. With a synchronous Playwright page in a dedicated test browser, use the following helper.

```python
from dom_scout.cdp import extract_tiled_from_page

def suggest(page, agent, goal):
    return agent.shortlist(extract_tiled_from_page(page), goal)
```

Capture covers the main document and can include private form data. The explicit `execute_action(page, action_type, act_idx, value="")` helper uses handles from the latest capture on that page. Review the target and recapture after every change.

## HTTP sidecar

```sh
dom-scout serve --weights-dir weights --host 127.0.0.1 --port 8765
```

From another terminal, check readiness and submit a prediction.

```sh
curl http://127.0.0.1:8765/health
curl http://127.0.0.1:8765/v1/shortlist -H 'Content-Type: application/json' \
  -d '{"goal":"Continue","snapshot":{"nodes":[{"node_idx":0,"act_idx":0,"role":"button","text":"Continue"}]}}'
```

`GET /health` returns status, version, format, mode, union, device and loaded weight hashes. HTTP, MCP and CLI requests use the same fields. Supply a nonempty `goal` and exactly one of the following.

* `snapshot` is one object with `nodes` and optional `edges`. Each node has its array position as `node_idx`, a contiguous zero-based `act_idx` (−1 for context) and a role. Edges contain source, destination and relation ID. Use the extractor for full features.
* `cdp_url` is a loopback Chromium debug origin such as `http://127.0.0.1:9222`. The browser extra reads the last open page, using tiled capture with v2.

Optional `top_k` is an integer from 1 to 256. `action_history` is an array of strings. HTTP requires JSON with a content length of at most 8 MiB. Browser-origin POST requests are rejected. Keep the unauthenticated server on loopback.

## MCP stdio

Run `dom-scout-mcp --weights-dir weights` or configure an MCP client with this entry. The first tool call loads the model. Add `--union` to the argument list to include MiniLM.

```json
{
  "mcpServers": {
    "dom-scout": {
      "command": "dom-scout-mcp",
      "args": ["--weights-dir", "weights"]
    }
  }
}
```

The server speaks newline-delimited JSON-RPC with MCP 2024-11-05 and 2025-03-26. `dom_scout_shortlist` returns JSON as text. Hybrid mode also exposes `dom_scout_step`.

## Runtime and weights

`--mode auto` and `--backbone` use the manifest by default. You can override the backbone with a matching snapshot. `--device auto` prefers CUDA, then MPS, then CPU. Precision defaults to fp16 on CUDA and fp32 elsewhere. Use `--precision bf16` on supported hardware to match the A100 evaluation.

```sh
dom-scout export-weights --scout-ckpt scout-v4.pt --zoom-ckpt zoom-v6.pt --out-dir weights
dom-scout export-weights --scout-ckpt scout-v4.pt --zoom-ckpt zoom-v6.pt --cross-ckpt minilm.pt --out-dir union-weights
```

Export writes the adapters, `manifest.json`, a versioned archive and `SHA256SUMS.txt`. Use a matching training pair. For a pinned HTTPS or file URL, run `dom-scout download-weights URL --sha256 DIGEST --out-dir weights`. Use trusted releases. File hashes alone cannot authenticate a publisher.

## Benchmarks

Mind2Web Cross-Website, 250 examples. Top-K measures how often the target appears in the first K controls.

| Qwen3-4B Zoom | Top-20 | Top-30 | Median Zoom time on A100 BF16 |
| --- | ---: | ---: | ---: |
| Pure Scout @128 | 83.6% | 87.2% | 139.6 ms |
| 5C MiniLM union @100 (50/50) | 85.6% | 87.6% | 114.3 ms |

Pure Top-1 was **35.2%** versus **32.4%** for the full-DOM text baseline. The 114–140 ms range covers Zoom alone. On unseen Adv-Hard tests at 100 candidates, attack success was **0.0% (0/250)** and attacker inclusion in the Top-20 (`att@20`) was **3.6–4.0%**. That test used a 70/30 union or pure Scout. See the [model card](MODEL_CARD.md) for settings and limits.

## Legacy v0.1.0

Existing `dom_scout_v1` bundles use Qwen3-1.7B. `DOMScout("weights")` and CLI `shortlist` use Scout with a default Top-15. `serve`, MCP and `step` default to hybrid mode. Use `HybridDOMAgent("weights").step(snapshot, goal)` or `POST /v1/step` for a single action prediction. Export with `--hybrid-ckpt` in place of `--zoom-ckpt`. The original `extract_dom_graph` and `extract_from_page` remain available.

The original hybrid reader achieved 29.2% clean target accuracy and a 2.8% Adv-Hard hijack rate on 250 examples.

A3 retained the target in 61.2% of Top-10 and 70.4% of Top-20 lists. Representative compact views used 10×–13× fewer text tokens. The ratio varies by page. See the [model card](MODEL_CARD.md) for strict action results and limitations.

Code is [MIT licensed](LICENSE). The separate [Qwen3 backbone](https://huggingface.co/Qwen/Qwen3-1.7B) uses Apache-2.0 and [Mind2Web](https://huggingface.co/datasets/osunlp/Mind2Web) uses CC BY 4.0.
