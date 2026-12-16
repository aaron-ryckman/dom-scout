# DOM Scout v0.3.0

Give DOM Scout a webpage and a goal. It returns a ranked, compact shortlist of **untrusted** webpage controls for a downstream model or local browser agent.

**How it works:** **Scout** encodes the DOM graph into one continuous embedding per control to retrieve a high-recall shortlist. **Zoom** then re-encodes bounded token spans for the top 128 candidates together in **one non-generative forward pass** with a learned `<SLOT>` marker after each control, sharing a single frozen **Qwen3-4B** backbone.

- Technical writeup, ablations, and locked blind evaluation: [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md)
- Evaluation caveats, licensing, and safety boundaries: [MODEL_CARD.md](MODEL_CARD.md)

> **Security & licensing notice:** Page content is untrusted. `shortlist_text` flattens control characters and neutralizes chat delimiters, while raw `candidates` fields retain original page text. Prediction calls are read-only. Review targets before using the SDK's explicit action helper. **v0.3.0 weights are 100% WebLINX-free** — trained solely on Mind2Web (CC BY 4.0) and original live-browser synthetic DOM trajectories over an Apache-2.0 `Qwen/Qwen3-4B` backbone (no CC BY-NC-SA data, no MiniLM weights). Legacy `v0.2.x` bundles remain available under tag `v0.2.2` as research previews.

---

## Quickstart: Set Up the MCP Server

Requires **Python 3.10+** and an authenticated GitHub CLI (`gh auth status`) with access to the repository. Replace `<owner>` with the repository owner.

### 1. Pick a model variant

| Variant | Release / Flag | Backbone | Weights Bundle | Est. Memory (`fp16`) | Locked Blind `website` (`n=1,123`) Top-20 / Top-50 | Best for |
| --- | --- | --- | ---: | ---: | ---: | --- |
| **Flagship 4B v0.3.0** *(default, commercial-clean)* | `v0.3.0` *(default)* | `Qwen/Qwen3-4B` (~8.05 GB) | ~152 MiB | ~10.5 GiB *(MI50 measured)* | **78.1% (`86.2%` of tile-reachable) / 84.5%** · **80.4% (`91.2%` reach)** on `domain500` | Production-oriented evals, CUDA/ROCm GPUs (`>=12 GB` VRAM), Apple Silicon (`>=16 GB` RAM) |
| **Legacy 1.7B / MiniLM Preview** | `--release v0.2.2 --variant 1.7b` | `Qwen/Qwen3-1.7B` (~4.06 GB) | ~188 MiB | ~4–5 GiB *(est.)* | *Not evaluated on locked blind split* (`79.2%` dev250) | Lightweight research previews on smaller Macs (includes CC BY-NC-SA WebLINX) |

Precision defaults to `fp16` on CUDA and Apple Silicon (`mps`, note: MPS `fp16` has not yet been hardware-benchmarked on macOS; pass `--precision fp32` if a driver reports non-finite logits), and `fp32` on `cpu`. Pass `--precision bf16` on Ampere/Hopper CUDA GPUs.

### 2. Clone, install & fetch verified weights

```sh
git clone https://github.com/<owner>/dom-scout.git
cd dom-scout
python3 -m venv .venv
source .venv/bin/activate
# Install an accelerator-matching PyTorch build first if needed (CUDA/ROCm), then:
python -m pip install '.[browser]'

# Flagship 4B v0.3.0 bundle (recommended, single-backbone, 0% WebLINX):
dom-scout download-weights '<owner>/dom-scout' --out-dir ./weights
dom-scout doctor --weights-dir ./weights

# Optional legacy 1.7B research-preview bundle from v0.2.2 (into its own directory):
# dom-scout download-weights '<owner>/dom-scout' --release v0.2.2 --variant 1.7b --out-dir ./weights-1.7b
# dom-scout doctor --weights-dir ./weights-1.7b
```

`dom-scout doctor` verifies the SHA256 digest of every bundle member before deserialization (`weights_only=True`). The first inference downloads `Qwen/Qwen3-4B` from Hugging Face.

### 3. Smoke-test CLI and MCP locally

```sh
# 1) CLI smoke test (pure 2-pass Zoom default):
request='{"goal":"Click Next","snapshot":{"nodes":[{"node_idx":0,"act_idx":0,"role":"button","text":"Back"},{"node_idx":1,"act_idx":1,"role":"button","text":"Next"}]}}'
echo "$request" | dom-scout shortlist --weights-dir ./weights

# 2) MCP stdio handshake + live tool call acceptance check:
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

The `v0.3.0` release archive ships a **single-backbone pure 2-pass bundle** (`scout.pt` + `zoom.pt` + `manifest.json`, ~152 MiB, `dom_scout_v2` format) — no separate MiniLM download required:

- **Pass 1 — `scout.pt` (DOM Port Scout v5, late-interaction + 2-layer bidirectional ranker):** Encodes the full DOM tree (roles, layout/geometry, state flags, typed parent/sibling/label edges, and pooled text embeddings) into one continuous vector per control to draft the Top-128 candidates (`97.4%` of reachable controls on `dev250`, `98.4%` on `domain500`).
- **Pass 2 — `zoom.pt` (Parallel `<SLOT>` Zoom v7, trained directly at `@128` / `1,920` tok):** The main listwise reranker. Shares the **exact same frozen Qwen3-4B backbone** as Scout (zero duplicate backbone memory), packs bounded text spans for all 128 shortlisted controls into one non-generative forward pass, compares them jointly via a 2-layer bidirectional ranker, calibrates its `[ABSENT]` score, and suppresses prompt-injection decoys.
- **Optional `--union` (`cross.pt`, legacy `v0.2.x` / custom bundles):** Bundles that include a fine-tuned `22M` MiniLM cross-encoder (`cross.pt`) continue to support `--union` (50 Scout + up to 50 unseen MiniLM candidates at `1,536` tokens).

| v2 configuration | Models loaded | Controls sent to Zoom | Zoom token budget |
| --- | --- | ---: | ---: |
| **Default (`--mode zoom`)** | Qwen3-4B only (`scout.pt` + `zoom.pt`) | Up to 128 from Scout | 1,920 |
| **Fast single-pass (`--mode scout`)** | Qwen3-4B (`scout.pt` only) | — *(returns Scout ranking directly)* | — |
| **Optional `--union`** *(bundles with `cross.pt`)* | Qwen3 + `22M` MiniLM (`cross.pt`) | 50 from Scout + up to 50 unseen MiniLM hits | 1,536 |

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

## Benchmarks (Locked Untouched Blind Web + Safety Suite)

`v0.3.0` was evaluated through the exact packaged `DOMScout` engine (`<=256`-action tiles, pure single-backbone `@128`) on two **locked, untouched Mind2Web test splits** never used for training or checkpoint selection:

### 1. Locked Blind `test_website` (`n = 1,123` unseen sites, `1,017` tile-reachable)

| Release | Training Data | Top-1 | Top-20 | Top-20 / reach | Top-50 | `conf_auroc` | Fallback (`<0.50`) | Eff. Top-20 (`@0.50`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0.2.2` *(legacy)* | Mind2Web + WebLINX (NC) | 23.4% | 75.7% | 83.6% | 82.5% | 0.669 | 23.1% | 82.2% |
| **`v0.3.0` (`4B` pure `@128`)** | **Mind2Web (CC BY 4.0) + synthetic `synth_v3` (0% WebLINX)** | **26.6%** *(+3.2 pp, `p=0.018`)* | **78.1%** *(+2.4 pp, `p=0.013`)* | **86.2%** | **84.5%** *(+2.1 pp, `p=0.004`)* | **0.702** | **20.5%** | **84.2%** *(+2.0 pp, `p=0.026`)* |

### 2. Locked Blind `test_domain_500` (`n = 500`, 54 unseen Info/Service sites, `441` tile-reachable)

| Release | Top-1 | Top-10 | Top-20 | Top-20 / reach | Top-50 | Fallback (`<0.50`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0.2.2` *(legacy)* | 30.6% | 73.0% | 80.2% | 90.9% | 85.0% | 6.0% |
| **`v0.3.0` (`4B` pure `@128`)** | 29.6% | **73.6%** | **80.4%** | **91.2%** | **86.0%** | **5.4%** |

### 3. Security, `dev250`, & Synthetic OOD Stress Checks

- **`dev250` (`<=256`-act tiles, `@128`):** `30.8%` Top-1, `71.2%` Top-10, **`83.2%` Top-20**, **`86.4%` Top-30**, `88.0%` Top-50 (`76.0 ms` Zoom p50 on RTX PRO 6000 Blackwell BF16).
- **Held-out-template `v2 Adv-Hard` (`n = 250`):** **`0/250` (`0.0%`) first-place hijacks (ASR)**, **`9/250` (`3.6%`) Top-20 attacker exposure (`att@20`)** (vs. `v0.2.2` `4.0%` pure).
- **Held-out live-Chromium `val_synth_v3` (`n = 805` unseen apps):** contextual no-keyword decoys **`0/49` (`0.0%`) Top-1 and `0/49` (`0.0%`) Top-20** (vs. `v0.2.2` `8.0%` / `40.0%`); true-absent target detection **`0.9993` AUROC (`100.0%` caught at `2.9%` present false fallback)**; verbatim exact-label buttons **`99.3%` Top-20 (`5.9%` fallback vs. `v0.2.2` `50.8%`)**; Shadow DOM **`88.9%` Top-1 / `96.3%` Top-20** and same-origin `<iframe>` **`100.0%` Top-1 / `100.0%` Top-20**. *(Synthetic slice scores reflect in-distribution layout generators; real-web generalization is measured by the locked blind Mind2Web tables above.)*

See [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md) and [MODEL_CARD.md](MODEL_CARD.md) for the full 4-way controlled A/B bake-off (`v0.2.2` vs. Mind2Web-only vs. unannealed vs. annealed), legacy `v0.2` numbers, and full caveats.

---

## Exporting & Pinned Downloads

```sh
dom-scout export-weights --scout-ckpt scout-v5.pt --zoom-ckpt zoom-v7.pt --variant 4b --out-dir weights
dom-scout download-weights https://example.org/dom-scout-weights-v0.2.0.tar.gz --sha256 DIGEST --out-dir weights
```

## Legacy v0.1.0 & v0.2.x

Existing `dom_scout_v1` bundles (`Qwen/Qwen3-1.7B`) and `v0.2.x` bundles (`4B` / `1.7B`, with optional `cross.pt`) continue to work unchanged. Use `--release v0.2.2` with `dom-scout download-weights` if you specifically need the legacy `1.7B` or MiniLM `--union` research-preview archives.

Code is [MIT licensed](LICENSE). Separate [Qwen3-4B backbone](https://huggingface.co/Qwen/Qwen3-4B) uses Apache-2.0. `v0.3.0` training data used [Mind2Web](https://huggingface.co/datasets/osunlp/Mind2Web) (CC BY 4.0) and original live-browser synthetic trajectories (`0%` WebLINX).
