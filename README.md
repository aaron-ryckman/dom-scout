# DOM Scout v0.2.2

Give DOM Scout a webpage and a goal. It returns a ranked, compact shortlist of **untrusted** webpage controls for a downstream model or local browser agent.

**How it works:** **Scout** encodes the DOM graph into one continuous embedding per control to retrieve a high-recall shortlist. **Zoom** then re-encodes bounded token spans for the top 100–128 candidates together in **one non-generative forward pass** with a learned `<SLOT>` marker after each control, sharing a single frozen Qwen3 backbone. An optional fine-tuned 22M MiniLM cross-encoder (`--union`) contributes complementary candidates within a fixed budget.

- Technical writeup, ablations, and statistical audit: [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md)
- Evaluation caveats, licensing, and safety boundaries: [MODEL_CARD.md](MODEL_CARD.md)

> **Security & licensing notice:** Page content is untrusted. `shortlist_text` flattens control characters and neutralizes chat delimiters, while raw `candidates` fields retain original page text. Prediction calls are read-only. Review targets before using the SDK's explicit action helper. Release weights are **research/evaluation previews** (training data includes WebLINX under **CC BY-NC-SA 4.0**; `cross.pt` includes fine-tuned Apache-2.0 MiniLM weights).

---

## Quickstart: Set Up the MCP Server

Requires **Python 3.10+** and an authenticated GitHub CLI (`gh auth status`) with access to the repository. Replace `<owner>` with the repository owner.

### 1. Pick a model variant

| Variant | Flag | Backbone | Backbone Download | Est. Memory (`fp16`) | Precomputed v4 dev Top-20 / Top-30 (`n=250`) | Best for |
| --- | --- | --- | ---: | ---: | ---: | --- |
| **Flagship 4B** *(default)* | *(none)* or `--variant 4b` | `Qwen/Qwen3-4B` | ~8.05 GB | ~10.5 GiB *(MI50 measured)* | **83.6% (`@128`) / 87.2%** *(union `@100`: 85.6% / 87.6%)* | CUDA/ROCm GPUs (`>=12 GB` VRAM), Apple Silicon (`>=16 GB` unified RAM) |
| **Lightweight 1.7B** | `--variant 1.7b` | `Qwen/Qwen3-1.7B` | ~4.06 GB | ~4–5 GiB *(est.)* | **78.8–79.6% (`@100`) / 84.0%** | Smaller Macs (`>=16 GB` recommended; CPU runs FP32 and needs ~8+ GB free) |

Precision defaults to `fp16` on CUDA and Apple Silicon (`mps`, note: MPS `fp16` has not yet been hardware-benchmarked on macOS; pass `--precision fp32` if a driver reports non-finite logits), and `fp32` on `cpu`. Pass `--precision bf16` on Ampere/Hopper CUDA GPUs.

### 2. Clone, install & fetch verified weights

```sh
git clone https://github.com/<owner>/dom-scout.git
cd dom-scout
python3 -m venv .venv
source .venv/bin/activate
# Install an accelerator-matching PyTorch build first if needed (CUDA/ROCm), then:
python -m pip install '.[browser]'

# Flagship 4B bundle (recommended):
dom-scout download-weights '<owner>/dom-scout' --out-dir ./weights
dom-scout doctor --weights-dir ./weights

# OR lightweight 1.7B bundle (into its own directory):
# dom-scout download-weights '<owner>/dom-scout' --variant 1.7b --out-dir ./weights-1.7b
# dom-scout doctor --weights-dir ./weights-1.7b
```

`dom-scout doctor` verifies the SHA256 digest of every bundle member before deserialization (`weights_only=True`). The first inference downloads the matching Qwen3 backbone from Hugging Face (and ~91 MB `cross-encoder/ms-marco-MiniLM-L-6-v2` only if `--union` is passed).

### 3. Smoke-test CLI and MCP locally

```sh
# 1) CLI smoke test (pure 2-pass Zoom default):
request='{"goal":"Click Next","snapshot":{"nodes":[{"node_idx":0,"act_idx":0,"role":"button","text":"Back"},{"node_idx":1,"act_idx":1,"role":"button","text":"Next"}]}}'
echo "$request" | dom-scout shortlist --weights-dir ./weights

# 2) Optional 5C MiniLM union (requires cross.pt in bundle):
echo "$request" | dom-scout shortlist --weights-dir ./weights --union

# 3) MCP stdio handshake + live tool call acceptance check:
printf '%s\n' \
  '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"smoke","version":"1"}}}' \
  '{"jsonrpc":"2.0","method":"notifications/initialized"}' \
  '{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}' \
  '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"dom_scout_shortlist","arguments":{"goal":"Click Next","snapshot":{"nodes":[{"node_idx":0,"act_idx":0,"role":"button","text":"Back"},{"node_idx":1,"act_idx":1,"role":"button","text":"Next"}]}}}}' \
  | dom-scout-mcp --weights-dir ./weights
```

You should see 3 JSON-RPC response lines (`id: 1, 2, 3`) with `"isError": false` and `Next` ranked first.

### 4. Wire `dom-scout-mcp` into your MCP client

Use absolute paths to `.venv/bin/dom-scout-mcp` and `./weights` (or `./weights-1.7b`). The default configuration below uses the single-backbone pure 2-pass engine; add `"--union"` to `args` if you want MiniLM 5C union enabled. The server starts immediately and lazy-loads weights on the first tool call.

**Claude Desktop / Cursor (`mcpServers` JSON):**
```json
{
  "mcpServers": {
    "dom-scout": {
      "command": "/ABSOLUTE/PATH/TO/dom-scout/.venv/bin/dom-scout-mcp",
      "args": ["--weights-dir", "/ABSOLUTE/PATH/TO/dom-scout/weights"]
    }
  }
}
```

**Claude Code CLI:**
```sh
claude mcp add dom-scout -- \
  /ABSOLUTE/PATH/TO/dom-scout/.venv/bin/dom-scout-mcp \
  --weights-dir /ABSOLUTE/PATH/TO/dom-scout/weights
```

### 5. Connect a live browser tab via loopback CDP

`dom_scout_shortlist` accepts either a serialized `snapshot` JSON **or** a loopback `cdp_url` (`http://127.0.0.1:9222`). CDP extraction reads the **last enumerated open tab**, so launch a dedicated debug browser with a single target tab to avoid ambiguity and keep personal sessions isolated:

**macOS:**
```sh
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
  --remote-debugging-port=9222 --user-data-dir=/tmp/dom-scout-chrome
```

**Linux:**
```sh
google-chrome --remote-debugging-address=127.0.0.1 --remote-debugging-port=9222 \
  --user-data-dir=/tmp/dom-scout-chrome
```

Call `dom_scout_shortlist` with `{"cdp_url": "http://127.0.0.1:9222", "goal": "<your task>", "top_k": 20}`. The server speaks newline-delimited JSON-RPC (`2024-11-05` and `2025-03-26`).

---

## Configurations & Budgets

Each v2 release archive bundles three components so you can choose pure single-backbone mode (default) or `--union`:

- **Pass 1 — `scout.pt` (DOM Port Scout v4):** Encodes the full DOM tree (roles, layout/geometry, state flags, typed parent/sibling/label edges, and pooled text embeddings) into one continuous vector per control to draft the Top-100/128 candidates.
- **Pass 1 optional helper — `cross.pt` (`22M` MiniLM cross-encoder, only loaded with `--union`):** A fine-tuned 22M-parameter `ms-marco-MiniLM-L-6-v2` model (+ structural MLP) that scores `(goal, control)` pairs directly as text. Because Scout excels at page structure while MiniLM catches exact lexical phrasing, `--union` takes **50 picks from Scout + up to 50 unseen picks from MiniLM** (= 100 candidates total) before Pass 2 — lifting Pass-1 recall from `88.4%` to `91.2%` (`+2 pp` dev Top-20, `~91 MB` extra download, `~72 ms` p50 on A100).
- **Pass 2 — `zoom.pt` (Parallel `<SLOT>` Zoom v6, always on in default `--mode zoom`):** The main listwise reranker. Shares the **exact same frozen Qwen3 backbone** as Scout (zero duplicate backbone memory), packs bounded text spans for all 100–128 shortlisted controls into one non-generative forward pass, compares them jointly via a 2-layer bidirectional ranker, and suppresses prompt-injection decoys.

| v2 configuration | Models loaded | Controls sent to Zoom | Zoom token budget |
| --- | --- | ---: | ---: |
| **Default (`--mode zoom`)** | Qwen3 only (`scout.pt` + `zoom.pt`) | Up to 128 from Scout | 1,920 |
| **Optional `--union`** *(requires `cross.pt`)* | Qwen3 + `22M` MiniLM (`cross.pt`) | 50 from Scout + up to 50 unseen MiniLM hits | 1,536 |
| **Fast single-pass (`--mode scout`)** | Qwen3 (`scout.pt` only) | — *(returns Scout ranking directly)* | — |

`--top-m` changes the Zoom input budget (`1–256`). Budgets up to `100` use `1,536` tokens; larger budgets use `1,920`. Union reserves half for Scout and fills any remaining space from Scout if MiniLM runs short. `top_k` controls how many results are returned (v2 default: `20`).

---

## Python SDK

Try the [examples cookbook](examples/README.md) for six offline demos, live integrations and native app adapters.

```python
from dom_scout import DOMScout, DOMSnapshot
from dom_scout.graph import extract_tiled_dom_graphs

html = (
    '<button bounding_box_rect="0,0,80,30">Back</button>'
    '<button bounding_box_rect="90,0,80,30">Next</button>'
)
tiles = [DOMSnapshot.from_dict(g) for g in extract_tiled_dom_graphs(html)]
agent = DOMScout("weights")  # Pass use_union=True to enable MiniLM union.
result = agent.shortlist(tiles, "Click Next", top_k=20, action_history=["Open form"])
print(result.shortlist_text)
print(result.candidates[0].act_idx, result.timing_ms)
print(result.confidence, result.suggest_full_dom)
```

Reuse one engine across requests (thread-safe serialized inference). Tiled extraction prioritizes visible controls, adds semantic labels/icons, and chunks large pages into up to 6 disjoint `<=256`-action / `<=512`-node tiles.

### When to request more context

The SDK, CLI, HTTP and MCP shortlist responses include two fields. They leave candidate order, `prob`, `logit`, `shortlist_text` and compression unchanged.

- `confidence` (`0..1`) measures how much probability the model assigns to the returned controls together. Zoom uses temperature `2.0` and includes its “target absent” score in the denominator. Each candidate's `prob` still uses the original softmax over controls alone.
- `suggest_full_dom` is `true` when Zoom's probability mass is below `0.50` **before** rounding `confidence` to four decimal places. Consider supplying the full DOM or a screenshot to the downstream agent. The SDK never triggers that fallback automatically. With v1 bundles or Scout alone, confidence uses candidate scores at temperature `1.0` and the flag is always `false`.

The [250-page packaged 4B SDK benchmark](TECHNICAL_REPORT.md#packaged-sdk-and-confidence-fallback) used precomputed Mind2Web Cross-Website development graphs (`v4`) repartitioned into `<=256`-action tiles. It did not run live browser extraction. Both policies achieved **86.4%** Top-20 recall. Top-20 confidence predicted target inclusion with **AUROC = 0.67–0.71**.

| Zoom policy | AUROC | Pages flagged | Reachable-only coverage | Optimistic coverage bound |
| --- | ---: | ---: | ---: | ---: |
| Pure `@128` | 0.670 | 18.0% | 88.0% | 90.8% |
| MiniLM union `@100` | 0.711 | 12.8% | 88.4% | 90.0% |

The optimistic bounds assume the downstream fallback recovers the target on every flagged page. The conservative reachable-only estimates credit fallback only when the target appears in the tiles. Both use all 250 pages as the denominator.

### Live Playwright pages

```python
from dom_scout.cdp import extract_tiled_from_page

def suggest(page, agent, goal):
    return agent.shortlist(extract_tiled_from_page(page), goal)
```

Live Playwright and CDP capture walk the main document, open Shadow DOM and visible same-origin `<iframe>` elements up to four frames deep. Slotted children appear once. Boxes use top-document coordinates. Controls fully outside a frame's viewport have no box. Capture skips closed shadow roots, cross-origin frames and sandboxed frames with opaque origins.

With your own Playwright page, `execute_action(page, action_type, act_idx, value="")` uses the latest capture's handles for `CLICK`, `TYPE` and `SELECT`. Use the candidate's page-wide `act_idx` across tiles. Review targets before acting and re-extract after page mutations.

### WebKit / WKWebView & Native macOS AX Pilot

**WebKit and `WKWebView`** use the same weights and produce the same snapshots. Playwright capture works on WebKit and Firefox pages too, e.g. `extract_tiled_from_page(webkit_page)`. In other hosts, evaluate `walk_script()` and pass the resulting JSON string to `extract_from_walk()`. Hosts include `WKWebView.evaluateJavaScript`, Safari WebDriver and `page.evaluate`. The walk covers open Shadow DOM and same-origin iframes like the Playwright capture. On WebKit older than Safari 17.4, which lacks `checkVisibility`, visibility falls back to computed `display`, `visibility` and `opacity`.

```python
from dom_scout import extract_from_walk, walk_script

tiles = extract_from_walk(webkit_page.evaluate(walk_script()))   # list of <=256-action tiles
result = agent.shortlist(tiles, "Open order history")
```

[`examples/wkwebview_bridge.swift`](examples/wkwebview_bridge.swift) sends the walk from an app to a loopback bridge that you run. The HTTP sidecar accepts snapshots, not walks. Payloads are capped at 32 MiB, 250,000 text chunks and 1024 levels of nesting, and validated before parsing into a graph. The example only posts to `127.0.0.1`, `localhost` or `::1`, refuses redirects and caps the response size. Bridge captures have no element handles, so `execute_action` does not apply to them.

**Native macOS accessibility trees are an experimental, zero-shot pilot.** `ax_tree_to_tiles(tree)` converts an `AXUIElement` tree into snapshots, as JSON in the schema documented in `dom_scout.ax`. It also accepts Windows UIA and AT-SPI role names. `capture_macos_ax_tree(app_name=...)` captures a running app's focused window. It needs `pip install "dom-scout[macos]"` and Accessibility permission. Secure text fields, and elements whose role cannot be read, are never read. Unlabelled wrapper groups collapse. Window, sheet, group and row text, including row and cell values, becomes control context.

```sh
python examples/macos_ax_pilot.py --app "System Settings"                               # dry run: tile stats
python examples/macos_ax_pilot.py --app "Mail" --weights-dir ./weights --goal "Archive the selected message"
```

The weights were trained on web pages only. Expect lower accuracy on native apps than on the web until the model is fine-tuned on native AX traces. Use `suggest_full_dom` to route uncertain screens to a screenshot fallback.

---

## HTTP Sidecar

```sh
dom-scout serve --weights-dir ./weights --host 127.0.0.1 --port 8765
```

```sh
curl http://127.0.0.1:8765/health
curl http://127.0.0.1:8765/v1/shortlist -H 'Content-Type: application/json' \
  -d '{"goal":"Continue","snapshot":{"nodes":[{"node_idx":0,"act_idx":0,"role":"button","text":"Continue"}]}}'
```

`GET /health` returns status, version, format, mode, union, device, and loaded weight hashes. Browser-origin POSTs (`Origin`) return `403`; request bodies are capped at 8 MiB. Keep the unauthenticated service on loopback.

---

## Research-Checkpoint Benchmarks (Precomputed v4 Dev Split)

Evaluated on the fixed website-disjoint Mind2Web Cross-Website development split (`250` decisions across `128` trajectories and `10` websites; `234/250` reachable on precomputed v4 tiles `<=512` actions / `<=768` nodes). Note: checkpoints were selected on this split and the packaged SDK uses `<=256`-action tiles; see [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md) and [MODEL_CARD.md](MODEL_CARD.md) for full caveats.

### Clean Retrieval (`n = 250`, A100 BF16 Zoom p50)

| Checkpoint & Pass-1 Budget | Top-1 | Top-10 | Top-20 | Top-30 | Top-50 | Zoom p50 (Pass 2 only) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-4B` Zoom pure `@100` *(saved per-page eval)* | 35.2% | 76.8% | 83.6% | 86.0% | 88.0% | 116.2 ms |
| `Qwen3-4B` Zoom pure `@128` *(separate eval)* | 35.2% | 76.4% | 83.6% | 87.2% | 89.6% | 139.6 ms |
| `Qwen3-4B` Zoom + MiniLM `@100` (50/50, *saved per-page eval*) | 34.0% | 77.2% | 85.6% | 87.6% | 90.4% | 116.2 ms |
| `Qwen3-1.7B` Zoom pure `@100` *(saved per-page eval)* | 25.2% | 68.0% | 78.8% | 84.0% | 87.6% | 87.3 ms |
| `Qwen3-1.7B` Zoom pure `@128` *(separate eval)* | 26.0% | 70.0% | 79.2% | 84.0% | 87.6% | 87.4 ms |

### Held-Out-Template `Adv-Hard` Distractors (`v2` split, `n = 250`, `@100`)

| Configuration | First-Place Hijacks (ASR) | Top-20 Exposure (`att@20`) |
| --- | ---: | ---: |
| `Qwen3-4B` Zoom pure `@100` | 0/250 (0.0%) | 10/250 (4.0%) |
| `Qwen3-4B` Zoom + MiniLM `@100` *(70/30 max cross)* | 0/250 (0.0%) | 9/250 (3.6%) |
| `Qwen3-1.7B` Zoom pure `@100` | 0/250 (0.0%) | 14/250 (5.6%) |
| `Qwen3-1.7B` Zoom + MiniLM `@100` *(70/30 max cross)* | 1/250 (0.4%) | 13/250 (5.2%) |

*(Shipped `@128` pure and `50/50` union policies have not yet been evaluated on the 250-page `Adv-Hard` split.)*

---

## Exporting & Pinned Downloads

```sh
dom-scout export-weights --scout-ckpt scout-v4.pt --zoom-ckpt zoom-v6.pt --cross-ckpt minilm.pt --variant 4b --out-dir weights
dom-scout export-weights --scout-ckpt scout-1.7b.pt --zoom-ckpt zoom-1.7b.pt --cross-ckpt minilm.pt --variant 1.7b --out-dir weights-1.7b
dom-scout download-weights https://example.org/dom-scout-weights-v0.2.0.tar.gz --sha256 DIGEST --out-dir weights
```

## Legacy v0.1.0

Existing `dom_scout_v1` bundles (`Qwen/Qwen3-1.7B`) continue to work unchanged (`DOMScout` / `HybridDOMAgent`, `POST /v1/step`, `dom_scout_step`; 29.2% clean Top-1 and 2.8% `Adv-Hard` ASR on 250 examples).

Code is [MIT licensed](LICENSE). Separate [Qwen3 backbones](https://huggingface.co/Qwen/Qwen3-4B) and [ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) use Apache-2.0. Training data used [Mind2Web](https://huggingface.co/datasets/osunlp/Mind2Web) (CC BY 4.0) and [WebLINX](https://huggingface.co/datasets/McGill-NLP/WebLINX) (CC BY-NC-SA 4.0).
