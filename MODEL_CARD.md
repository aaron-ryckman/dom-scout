# DOM Scout v0.2.2 (Bundle Format v0.2.0)

DOM Scout ranks controls for supervised browser research. A human should review every proposed action. The model often ranks the wrong control first, even when the intended target is in the shortlist.

> **Research preview weights notice:** Training data includes Mind2Web (CC BY 4.0) and WebLINX (**CC BY-NC-SA 4.0**, non-commercial). Release bundles also include the fine-tuned `ms-marco-MiniLM-L-6-v2` weights (Apache-2.0). Treat these checkpoints as research/evaluation artifacts; retrain without CC BY-NC-SA data before commercial distribution.

## Two-pass retrieval

1. **Scout V4** pools label and context embeddings from a frozen [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) backbone. A graph network processes typed DOM edges, roles, state and geometry. A gated projector combines lexical and structural features into one slot per action. Scout compares each pointer score to a learned absent-target score so controls from separate tiles can be ranked together.
2. **Candidate selection** keeps the best 128 controls by default. The optional 5C union uses a fine-tuned [22M MiniLM cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) with structural features. It takes 50 Scout controls and adds the best 50 unseen MiniLM controls, filling gaps from Scout. MiniLM scores the full captured set.
3. **Parallel Zoom V6** uses a second attention adapter on the same Qwen parameters. It reserves room for each control label and a learned `<SLOT>` embedding, then distributes spare tokens among contexts, preserving their beginnings and ends. One transformer pass reads the sequence. A bidirectional ranker compares the gathered slot states and adjusts the normalized pointer scores. Zoom returns a ranking without generating action text.

The package also supports a matched Qwen3-1.7B pair with token-level late interaction and a bidirectional Scout ranker. The results below refer to 4B. A v2 bundle contains Scout and Zoom adapters and optionally the complete fine-tuned MiniLM state. The Qwen weights are loaded separately.

## Evaluation

The original Mind2Web Cross-Website development evaluation used 250 examples (128 trajectories across 10 held-out websites) on precomputed v4 graphs (`<=512` actions / `<=768` nodes per tile, up to 3 tiles; 234/250 reachable). Because checkpoints were selected on this website-disjoint split, treat results as development-set measurements rather than an untouched test benchmark; the packaged SDK uses `<=256` actions / `<=512` nodes per tile (up to 6 tiles). All percentages below use `n = 250`. Top-K counts a hit when the correct control is among the first K predictions.

| Pass 1 selection | Top-10 | Top-20 | Top-30 | Top-50 | Median Zoom latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| Scout @128 | 76.4% | 83.6% | 87.2% | 89.6% | 139.6 ms |
| Scout + MiniLM @100, 50/50 | 76.8% | 85.6% | 87.6% | 90.0% | 114.3 ms |

Pure Scout followed by Zoom scored **35.2% Top-1** versus **32.4%** for a Qwen3-1.7B full-DOM text baseline. The two systems use different backbone sizes. These measurements cover single decisions. End-to-end task completion remains unmeasured.

The **114–140 ms** range is the median time for Zoom input construction and inference on an A100 in BF16 across these settings. Capture, Scout, optional MiniLM scoring and response formatting add time. The original evaluation used precomputed graphs. Live capture, tile size, hardware, precision and tokenizer can change coverage, latency and scores.

The [packaged SDK evaluation](TECHNICAL_REPORT.md#packaged-sdk-and-confidence-fallback) reached 86.4% Top-20 recall for both policies on the same 250 development pages with smaller tiles.

### Unseen Adv-Hard distractors

Attack success rate (ASR) measures how often an injected decoy ranked first. `att@20` measures how often it appeared anywhere in the Top-20. Both runs used 100 candidates. The adversarial union used a different split from the 50/50 clean benchmark.

| Selection | ASR | att@20 |
| --- | ---: | ---: |
| Scout @100 | 0.0% (0/250) | 4.0% (10/250) |
| Scout + MiniLM @100, 70/30 | 0.0% (0/250) | 3.6% (9/250) |

The **3.6–4.0%** shortlist exposure matters when passing results to another model. Zero observed first-place attacks gives no guarantee against new attacks or against attacks on the downstream reader.

## Limitations and handling

* Extraction limits each graph to 512 nodes and 256 actions. The default six tiles may omit controls on large pages. Live capture includes open shadow roots and up to four levels of visible same-origin frames. Closed roots, cross-origin frames and opaque sandboxed frames are skipped. Zoom cannot recover a target excluded in the first pass.
* The exported snippet flattens control characters and neutralizes chat token delimiters. Natural-language instructions can remain. Treat all labels, raw fields, values and model outputs as untrusted.
* Captures may contain private form values. Use isolated browsers and require confirmation before side effects. Keep the unauthenticated API on loopback.
* Candidate probabilities are relative to the final candidate set. Zoom's separate shortlist confidence includes the absent class. A high score can still occur when the target is absent. Text compression counts compact control text and excludes model computation.
* The package parity checks compare logits against training implementations on sample inputs. They do not rerun the full benchmark.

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
