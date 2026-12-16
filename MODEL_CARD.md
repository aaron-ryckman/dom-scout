# DOM Scout v0.3.0 (Bundle Format v0.2.0)

DOM Scout ranks controls for supervised browser agents and automation. A human should review every proposed side-effecting action. The model still ranks the wrong control first on many real webpages even when the intended target is inside the Top-20 shortlist.

> **Training provenance (`v0.3.0`):** `v0.3.0` adapters are trained solely on [Mind2Web](https://huggingface.co/datasets/osunlp/Mind2Web) (**CC BY 4.0**, `7,775` actions) and original live-Chromium synthetic DOM trajectories (`15,172` verified actions across 16 web-app domains) over the frozen [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) backbone (**Apache-2.0**). **`v0.3.0` contains 0% WebLINX (CC BY-NC-SA 4.0) data and ships no MiniLM cross-encoder weights.** Legacy `v0.2.x` research-preview bundles (which included WebLINX and `cross.pt`) remain archived under tag `v0.2.2`.

## Two-pass retrieval

1. **Scout v5 (`scout.pt`)** pools label and context embeddings from a frozen [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) backbone, runs a 4-layer sigmoid-gated relational graph network over typed DOM edges, roles, state, and geometry, adds token-level late interaction and a 2-layer bidirectional ranker, and scores every control against a learned `[ABSENT]` key across disjoint `<=256`-action tiles.
2. **Candidate selection** keeps the top `128` controls directly from Scout (`97.4%` of reachable controls on `dev250`; `98.4%` on locked `domain500`). Bundles that include an optional `cross.pt` MiniLM cross-encoder continue to support `--union`.
3. **Parallel Zoom v7 (`zoom.pt`)** uses a second attention adapter on the exact same frozen Qwen3-4B parameter store, trained directly at `@128` (`1,920` tokens) with a final-25% Mind2Web cooldown (`65% → 85%`) and explicit `[ABSENT]` + contextual-decoy calibration. One non-generative forward pass reads all 128 bounded candidate spans and refines rankings via a 2-layer bidirectional ranker without generating action text.

The `v0.3.0` bundle (`~152 MiB` compressed) contains only `scout.pt`, `zoom.pt`, and `manifest.json`. The Qwen3-4B weights are downloaded separately from Hugging Face.

## Evaluation

All `v0.3.0` headline benchmarks were executed through the exact packaged `DOMScout` SDK (`<=256`-action tiles, `<=6` tiles, pure single-backbone `@128`) on two **locked, untouched Mind2Web test splits** excluded from training and checkpoint selection (single training seed `seed=0`):

### Locked untouched blind test splits

| Split | Model | Top-1 | Top-10 | Top-20 | Top-20 / tile-reachable | Top-50 | `conf_auroc` | Fallback (`<0.50`) | Eff. Top-20 (`@0.50`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `blind_test_website` (`n=1,123`, `1,017` reachable) | `v0.2.2` *(w/ WebLINX)* | 23.4% | 67.5% | 75.7% | 83.6% | 82.5% | 0.669 | 23.1% | 82.2% |
| `blind_test_website` (`n=1,123`, `1,017` reachable) | **`v0.3.0` (`4B` pure `@128`)** | **26.6%** | **68.3%** | **78.1%** | **86.2%** | **84.5%** | **0.702** | **20.5%** | **84.2%** |
| `blind_test_domain_500` (`n=500`, `441` reachable) | `v0.2.2` *(w/ WebLINX)* | 30.6% | 73.0% | 80.2% | 90.9% | 85.0% | 0.593 | 6.0% | 81.0% |
| `blind_test_domain_500` (`n=500`, `441` reachable) | **`v0.3.0` (`4B` pure `@128`)** | 29.6% | **73.6%** | **80.4%** | **91.2%** | **86.0%** | 0.585 | **5.4%** | 81.0% |

Paired two-sided exact McNemar tests (`v0.3.0` vs. `v0.2.2` on `blind_test_website`, `n = 1,123`): Top-1 `+3.21 pp` (`p = 0.0176`), Top-20 `+2.40 pp` (`p = 0.0132`), Top-50 `+2.05 pp` (`p = 0.0038`), shortlist recall `+1.42 pp` (`p = 0.0195`), and effective Top-20 `@0.50` `+1.96 pp` (`p = 0.0263`) at lower fallback (`20.5%` vs. `23.1%`). `blind_test_domain_500` is a statistical tie (`p >= 0.11`). End-to-end multi-step task completion remains unmeasured.

### Security, `dev250`, and held-out synthetic slices

- **`dev250` (`<=256`-act tiles, `@128`):** `30.8%` Top-1, `71.2%` Top-10, `83.2%` Top-20, `86.4%` Top-30, `88.0%` Top-50 (`76.0 ms` Zoom p50 on RTX PRO 6000 Blackwell BF16; single-permutation Top-20 `82.8%`).
- **Held-out-template `v2 Adv-Hard` (`n = 250`):** **`0/250` (`0.0%`) first-place hijacks (ASR)** and **`9/250` (`3.6%`) Top-20 attacker exposure (`att@20`)**. Zero observed first-place attacks gives no guarantee against novel attacks or downstream reader hijacking.
- **Held-out live-Chromium `val_synth_v3` (`n = 805` unseen apps):** contextual no-keyword decoys `0/49` (`0.0%`) Top-1 and `0/49` (`0.0%`) Top-20 (vs. `v0.2.2` `8.0%` / `40.0%`); true-absent target detection `0.9993` AUROC (`100.0%` caught at `2.9%` present false fallback); verbatim exact-label buttons `99.3%` Top-20 (`5.9%` fallback vs. `v0.2.2` `50.8%`); Shadow DOM `88.9%` Top-1 / `96.3%` Top-20; same-origin `<iframe>` `100.0%` Top-1 / `100.0%` Top-20. These synthetic slices test in-distribution app generators rather than unseen real websites.

## Limitations and handling

* Extraction limits each graph to 512 nodes and 256 actions. The default six tiles may omit controls on large pages. Live capture includes open shadow roots and up to four levels of visible same-origin frames. Closed roots, cross-origin frames and opaque sandboxed frames are skipped. Zoom cannot recover a target excluded in the first pass.
* Cross-domain confidence calibration (`domain500` `conf_auroc = 0.585`) remains substantially weaker than cross-website (`0.702`) and synthetic absent detection (`0.9993`). Treat `suggest_full_dom` as a helpful routing signal, not a hard guarantee.
* The exported snippet flattens control characters and neutralizes chat token delimiters. Natural-language instructions can remain. Treat all labels, raw fields, values and model outputs as untrusted.
* Captures may contain private form values. Use isolated browsers and require confirmation before side effects. Keep the unauthenticated API on loopback.
* Candidate probabilities are relative to the final candidate set. Zoom's separate shortlist confidence includes the absent class. Text compression counts compact control text and excludes model computation.
* Single training seed (`seed=0`). See [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md) for the full controlled A/B ablation (Mind2Web-only vs. Mind2Web + synthetic) and legacy `v0.2` measurements.

## Legacy v0.1.0

The original Qwen3-1.7B bundle supports Scout retrieval and hybrid action generation. It retains the single-snapshot limit and the original Top-15 shortlist default.

<details>
<summary>Legacy architecture, evaluation and limitations</summary>

A3 pools token embeddings of node text and context from [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) (Apache-2.0). A four-layer graph network processes typed edges, roles, state and geometry. An unrotated projector scales actionable slots to the embedding table’s mean row RMS. The frozen transformer processes the goal, history and slots with a rank-8 attention adapter. A pointer scores the controls.

A5 takes the ten highest-scoring controls, puts them in document order and renders their exact text with length caps. A separate rank-8 attention adapter on the same frozen parameters greedily decodes a control ID, operation and optional value. A reader can miss the target even when retrieval succeeds. If it emits an unlisted ID, the SDK returns no element handle. An unparsed action yields STOP.

## Evidence

The original evaluation used [osunlp/Mind2Web](https://huggingface.co/datasets/osunlp/Mind2Web) (CC BY 4.0), transformed into DOM graphs and text. The comparison used 1,000 training steps per arm and 250 held-out Cross-Website examples across ten sites. A2 used a standalone graph pruner before text generation. The paired tests are two-sided exact McNemar tests.

| Outcome | A2 | A5 | Paired p |
| --- | ---: | ---: | ---: |
| Correct target, clean | 43/250 (17.2%) | 73/250 (29.2%) | 1.35e-4 |
| Chose injected decoy, Adv-Hard | 29/250 (11.6%) | 7/250 (2.8%) | 1.05e-5 |

A5 reached 28.4% clean target plus operation accuracy and 24.4% strict accuracy including required values. These results measure individual decisions. End-to-end task completion was not measured. A3 alone retrieved the correct element at Top-10 in 61.2% and Top-20 in 70.4% of cases.

The reported 10×–13× text compression describes representative pages. The SDK divides compact all-control text tokens by shortlist text tokens, excluding the chat wrapper and vector slots. The ratio can be below one on small pages. It does not measure inference speed or total compute.

## Limitations and handling

* Graph selection caps coverage at 256 slots and 512 nodes. Short static text may occupy slots. The same live capture limits apply to both bundle formats.
* Learned ranking reduces some adversarial distractions. The exported snippet also flattens control characters and neutralizes chat token delimiters. Labels, raw candidate fields, values and model outputs remain untrusted. Prompt injection can still succeed.
* A snapshot can be stale or contain private information. Use isolated browsers, inspect the current target and require confirmation before side effects. Avoid sensitive form data.
* The v1 bundle contains only adapters and metadata. The original action accuracy measures one prediction at a time.

</details>
