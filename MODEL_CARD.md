# DOM Scout v0.1.0

**Intended use** is supervised browser research and candidate retrieval. This 1.7B research model often chooses the wrong control. Keep destructive, financial and account-changing actions under human control.

## How prediction works

A3 pools token embeddings of node text and context from [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) (Apache-2.0). A four-layer graph network processes typed edges, roles, state and geometry. An unrotated projector scales actionable slots to the embedding table’s mean row RMS. The frozen transformer processes the goal, history and slots with a rank-8 attention adapter. A pointer scores the controls.

A5 takes the ten highest-scoring controls, puts them in document order and renders their exact text with length caps. A separate rank-8 attention adapter on the same frozen parameters greedily decodes a control ID, operation and optional value. A reader can miss the target even when retrieval succeeds. If it emits an unlisted ID, the SDK returns no element handle. An unparsed action yields STOP.

## Evidence

The original evaluation used [osunlp/Mind2Web](https://huggingface.co/datasets/osunlp/Mind2Web) (CC BY 4.0), transformed into DOM graphs and text. The comparison used 1,000 training steps per arm and 250 held-out Cross-Website examples across ten sites. A2 used a standalone graph pruner before text generation. The paired tests are two-sided exact McNemar tests.

| Outcome | A2 | A5 | Paired p |
| --- | ---: | ---: | ---: |
| Correct target, clean | 43/250 (17.2%) | 73/250 (29.2%) | 1.4e-4 |
| Chose injected decoy, Adv-Hard | 29/250 (11.6%) | 7/250 (2.8%) | 1.05e-5 |

A5 reached 28.4% clean target plus operation accuracy and 24.4% strict accuracy including required values. These results measure individual decisions. End-to-end task completion was not measured. A3 alone retrieved the correct element at Top-10 in 61.2% and Top-20 in 70.4% of cases.

The reported 10×–13× text compression describes representative pages. The SDK divides compact all-control text tokens by shortlist text tokens, excluding the chat wrapper and vector slots. The ratio can be below one on small pages. It does not measure inference speed or total compute.

## Limitations and handling

* Graph selection caps coverage at 256 slots and 512 nodes. Short static text may occupy slots. Main-document capture can miss frame and shadow content.
* Learned ranking reduces some adversarial distractions. The exported snippet also flattens control characters and neutralizes chat token delimiters. Labels, raw candidate fields, values and model outputs remain untrusted. Prompt injection can still succeed.
* A snapshot can be stale or contain private information. Use isolated browsers, inspect the current target and require confirmation before side effects. Avoid sensitive form data.
* The release contains adapters only. CPU fp32 parity tests compare a small sample against the original models. Results can vary with tokenizer, precision and hardware. The package tests do not reproduce the full benchmark.
