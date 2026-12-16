# DOM Scout: Shared-Backbone Coarse-to-Fine DOM Grounding with Parallel Candidate Reranking

**Technical Report — DOM Scout v0.2 → v0.3**  
*December 2026*

---

## Abstract

Browser agents routinely serialize HTML or accessibility trees into thousands of tokens per step, paying substantial prefill cost while exposing downstream decision models directly to untrusted webpage content. **DOM Scout** allocates representation capacity adaptively across a webpage while sharing a single frozen **Qwen3-4B** parameter store (`10.47 GiB` peak `fp16` allocated memory on a Radeon Instinct MI50 across both passes). A graph-conditioned first pass (**Scout**) represents each retained interactive control with one continuous embedding in the language model's input manifold and retrieves a high-recall shortlist of `M ∈ {100, 128}` controls across disjoint tiles. A second pass (**Parallel `<SLOT>` Zoom**) re-encodes bounded, order-preserving token spans for the shortlisted controls, gathers their contextual representations at learned marker positions in one non-generative forward pass, and jointly reranks them with a two-layer bidirectional encoder.

In **v0.3** (§5), we address the three primary limitations of our v0.2 release—removing 100% of non-commercial WebLINX training data, augmenting Mind2Web (CC BY 4.0) with `15,172` live-Chromium-verified synthetic trajectories (`synth_v3`) targeting Shadow DOM, same-origin iframes, true-absent pages, verbatim exact-label controls, and contextual decoys, and evaluating all candidates through the exact packaged SDK (`<=256`-action tiles, pure single-backbone `@128`) on two **locked, untouched Mind2Web test splits** (`test_website`, `n = 1,123`; `test_domain_500`, `n = 500`). On locked `test_website`, commercial-clean **DOM Scout v0.3** (`Scout-v5-4B` + `Zoom-v7-4B @128` with a final-25% Mind2Web cooldown) significantly outperforms shipped `v0.2.2` across five metrics in paired exact McNemar tests—**Top-1 `26.6%` vs. `23.4%` (`+3.21 pp`, `p = 0.0176`)**, **Top-20 `78.1%` vs. `75.7%` (`+2.40 pp`, `p = 0.0132`; `86.2%` of tile-reachable)**, **Top-50 `84.5%` vs. `82.5%` (`+2.05 pp`, `p = 0.0038`)**, **shortlist recall `86.4%` vs. `85.0%` (`p = 0.0195`)**, and **effective Top-20 `@0.50` `84.2%` vs. `82.2%` (`p = 0.0263`) at a lower fallback rate (`20.5%` vs. `23.1%`)**—while tying/edging `v0.2.2` on unseen `test_domain_500` (`80.4%` vs. `80.2%` Top-20; `91.2%` of tile-reachable; `5.4%` fallback), achieving **`0/250` (`0.0%`)** `v2 Adv-Hard` ASR (`3.6%` `att@20`), and eliminating all four synthetic stress-suite failure modes. Sections 1–4 preserve the original v0.2 architecture, ablations, and `n = 250` development-set analysis verbatim; Section 5 details the v0.3 controlled A/B bake-off and locked blind evaluation.

---

## 1. Introduction & Design Framing

Web grounding models face an acute capacity tradeoff on dense real-world webpages:
1. **Aggressive text truncation drops targets:** Fitting a flattened DOM into 256 text tokens truncates the gold control off the page on the majority of Mind2Web tasks (e.g., Wave 1 `flat_256` reached `10.0%` Top-1).
2. **Full serialization inflates context and exposes raw page strings:** Feeding every visible control as text consumes `3,164` mean tokens (`p50 = 3,310`, max `5,918`) on Mind2Web Cross-Website while placing every untrusted page label directly into the planner's prompt.
3. **Single-vector compression hits an observed ceiling:** Across four single-pass architectures we evaluated (`v2-1.7B`, `v3-1.7B`, `v4-4B`, `v4-1.7B-late`), collapsing up to 56 lexical tokens into one mean-pooled static embedding vector plateaued at `70.4–76.8%` Top-20 recall—yet already achieved `88.4–90.4%` recall at `Top-100/128`.

### Adaptive Coarse-to-Fine Encoding (and Its Relation to Prior Work)

DOM Scout allocates representation capacity adaptively across a webpage. A graph-conditioned first pass represents each retained control with a continuous embedding and retrieves a high-recall shortlist. A second pass re-encodes bounded token spans for shortlisted controls, gathering their contextual representations at learned marker positions and jointly reranking them. Both passes share frozen language-model parameters through separate LoRA adapters.

**Relation to speculative inference and neural reranking.** The design draws inspiration from speculative decoding ([Leviathan et al., 2023](https://proceedings.mlr.press/v202/leviathan23a.html); [Chen et al., 2023](https://arxiv.org/abs/2302.01318)) in using an inexpensive proposal pass followed by parallel refinement. However, **the analogy is strictly structural, not distributional**: speculative decoding applies rejection sampling to guarantee exact equivalence with an autoregressive target model, whereas DOM Scout performs **lossy candidate pruning** followed by learned listwise reranking. Any target missed in Pass 1 is irreversibly lost, and we make no equivalence claim against exhaustive token-level scoring.

Architecturally, DOM Scout sits closest to two-stage web grounding and single-pass listwise neural reranking:
- **Mind2Web** ([Deng et al., 2023](https://arxiv.org/abs/2306.06070)) established candidate-generation followed by multi-choice element selection; DOM Scout replaces the standalone text candidate generator with a graph-conditioned continuous DOM adapter sharing the frozen LLM backbone and replaces iterative/generative selection with a single parallel `<SLOT>` forward pass.
- **SetRank** ([Pang et al., 2020](https://arxiv.org/abs/1912.05891)) applies permutation-invariant self-attention over candidate representations; DOM Scout adapts this idea as a 2-layer bidirectional Transformer ranker over gathered `<SLOT>` hidden states after a causal LLM pass.
- **ListT5** ([Yoon et al., 2024](https://arxiv.org/abs/2402.15838)) and **FIRST** ([Reddy et al., 2024](https://arxiv.org/abs/2406.15657)) perform listwise LLM reranking (via tournament fusion-in-decoder or first-token identifier logits); DOM Scout instead reads bounded control spans in one causal forward pass and extracts continuous pointer/ranker logits directly from injected `<SLOT>` markers without generating identifier tokens.

---

## 2. System Architecture

```
Webpage / HTML
   │
   ▼  (1) Tiered + Tiled Semantic DOM Graph Extractor
   │      • Induced tree over visible controls, Tier-1.75 labels/icons/rows, and context
   │      • 5 typed edges: parent, child, prev_sib, next_sib, label/heading
   │      • Research v4 eval: <=512 acts / <=768 nodes / <=3 tiles
   │      • Packaged SDK:     <=256 acts / <=512 nodes / <=6 tiles
   │
   ├──────────────────────────────────────────────┐
   ▼  (2a) Pass 1: Continuous DOM Port (v4)       ▼  (2b) Optional 5C Union Partner
   │  • Frozen Qwen3 (shared) + rank-16 LoRA      │  • Fine-tuned 22M MiniLM (shipped)
   │  • 4-layer sigmoid-gated relational GNN      │    or 278M BGE-reranker-base
   │  • Branch-RMS-normalized projector (1 vec/   │  • Cross-encoder + structural MLP
   │    control) + cosine dual-path pointer       │    over [CLS, flags, geom, role_emb]
   │  • Per-tile forward passes vs [ABSENT]       │
   └───────────────────┬──────────────────────────┘
                       ▼  Fixed-budget shortlist (pure Top-128, or 50/50 union Top-100)
                       │
                       ▼  (3) Pass 2: Parallel <SLOT> Zoom (v6)
                       │  • SAME frozen Qwen3 parameter store (zero VRAM duplication)
                       │  • Separate rank-16 LoRA + bounded token spans (<=8-tok head +
                       │    water-filled context up to 32 tok/220 chars; 192-tok prefix cap)
                       │  • Learned <SLOT> + 0.05-scaled structural residual at candidate offsets
                       │  • 1 non-generative forward pass (~1,526 tok @100 / ~1,900 tok @128)
                       │  • Cosine pointer + 2-layer bidirectional Transformer ranker
                       │
                       ▼  Ranked Top-K Candidates + Sanitized Shortlist Text
```

### 2.1 Semantic DOM Graph & Disjoint Tiling

Raw HTML contains deep wrapper chains (`<div>`, `<span>`) with little semantic content. Our extractor builds an induced semantic tree over interactive (`V_act`) and context (`V_ctx`) elements with `role_id ∈ {0..31}`, 8 binary state flags `[is_act, is_visible, is_enabled, is_checked, is_selected, is_expanded, has_value, is_required]`, 8 geometry/tree features `[x, y, w, h, area, depth, sib_idx, child_cnt]`, and 5 directed edge types.

Single-tile v2 (`<=256` acts) reached `209/250` (`83.6%`) gold controls on Mind2Web Cross-Website. Adding Tier-1.75 controls (visible `<label>`, `<th>`, `<li>`, compact icon `<svg>`/`<i>`/`<img>` with readable class hints, and inline clickable leaf `<div>`s strictly behind v2 visible controls) and multi-tile chunking raises reachability to **`234/250` (`93.6%` of all pages; `97.5%` of the `240` mappable `has_pos` pages)**.

**Important Extraction Disclosure (Research Eval vs. Packaged SDK):** Precomputed `data_v4` evaluation graphs used `<=512` actions and `<=768` nodes per tile (`<=3` tiles; `392` tiles across `250` pages), whereas the packaged `dom-scout` SDK enforces `<=256` actions and `<=512` nodes per tile (`<=6` tiles; `683` tiles with the same `234/250` aggregate reachability). Because `291/392` `v4` tiles (`193/250` pages) exceed at least one SDK per-tile cap, changing tile boundaries alters local graph neighborhoods and per-tile `[ABSENT]` comparisons; all 250-page numbers below are research-checkpoint evaluations on precomputed `v4` graphs unless noted.

### 2.2 Pass 1: Continuous DOM Port (`DOMScoutV4`) & The Wave 3 4B Recovery

Pass 1 runs a 4-layer **sigmoid-gated relational message-passing network** (typed linear edge projections `W_rel`, sigmoid edge gating over destination and message states, degree-normalized incoming message summation, residual FFN) over each tile's DOM graph, blends pooled lexical embeddings with the structural GNN states, and passes the resulting continuous control slots through the frozen `Qwen3` backbone (with rank-16 attention LoRA). Note that multi-tile pages run one Scout forward pass per tile before ranking all unique controls globally via `rel_logit = s_i - s_absent`.

**Wave 3 → Wave 4 `4B` Recovery Diagnosis (Supported Hypothesis):** When scaling Pass 1 from `1.7B` to `4B` in Wave 3, `dom-scout-v3-4b` achieved only `55.2%` Top-20 (vs. `73.6%` logged during the `v3-1.7b` run, whose prediction artifacts were not retained on disk). Inspecting `ManifoldProjector` revealed a scale imbalance: `Qwen3-4B`'s stored mean embedding-table row RMS (`projector.x0_rms`) is **`0.02169`** vs. **`0.03402`** on `Qwen3-1.7B` (with pooled multi-token lexical vectors smaller still, `~0.013` vs. `~0.020`), while the unnormalized GNN projection `W_proj(u_i)` initialized at `RMS ~ 0.61`. Even after the initial `tanh(gamma = 0.05)` gate, the structural branch contributed `~0.0305` RMS—already `~2.35×` the pooled lexical vector RMS before learning—and unconstrained `gamma` growth could overwhelm pretrained lexical semantics early in training.

Wave 4 (`DOMScoutV4`) applied several coordinated fixes: (1) explicit unit-RMS normalization of both lexical and structural branches before blending with a bounded sigmoid gate $g = 0.35\,\sigma(\gamma)$, (2) removal of `v3`'s `GoalConditionedTokenPooler` and page-IDF weighting (which had amplified rare attack tokens), (3) normalized dual-path cosine pointer with `[ABSENT]` key and bounded scale (`max 50.0`), and (4) decoupled learning rates (`5e-5` LoRA / `2e-4` GNN / `3e-4` heads, `lora_alpha = lora_r = 16`). Together, these changes lifted `4B` single-pass Top-20 by **`+18.8 pp` (`55.2% → 74.0%`, `Top-100 = 88.4%`, `Top-128 = 90.4%`)**. Because multiple changes landed together, we present RMS branch imbalance as a strongly supported hypothesis rather than an isolated single-factor ablation.

### 2.3 Pass 2: Shared-Backbone Parallel `<SLOT>` Zoom (`DOMZoomV6`) & 5C Union

Pass 2 takes the top `M` controls (`M = 128` pure Scout or `M = 100` in fixed-budget union) and packs **bounded, order-preserving token spans** into one sequence (`max_seq_toks = 1,536` for `M <= 100`; `1,920` for `M = 128`):
- Query prefix (`goal` + recent `action_history`) capped at `192` tokens.
- Per-candidate head (`role`, textual state flags, own label) capped at `8` tokens (further trimmed only under extreme budgets so every candidate's `<SLOT>` marker is guaranteed to fit).
- Per-candidate context (`ctx_text`, capped at `220` chars / `32` tokens) allocated via **water-filling** over the remaining sequence budget, keeping both head (section heading) and tail (local row/card context) of long strings.
- At each candidate's `<SLOT>` offset, we inject `slot_embed + 0.05 * W_hub(s_i)` where `s_i` is an MLP encoding `[flags, geom, role_emb]`, normalized to the global embedding RMS (computed in chunks to avoid full-table FP32 memory spikes).

The packed sequence runs through **one non-generative causal forward pass** on the **exact same frozen `Qwen3` weights** (separate rank-16 attention LoRA via parameter-memoized deepcopy—zero duplicate backbone storage). Gathered `<SLOT>` hidden states are fused with structural keys (`k = norm(k_h + 0.25 k_s)`), scored against the query-end hidden state via cosine pointer logits, and refined by a 2-layer pre-norm bidirectional `TransformerEncoder` over the `M` candidates.

During training, candidate order is randomly permuted each step, and the model is optimized with multi-positive cross-entropy against `[ABSENT]` plus a differentiable Top-10/20/30 cutoff margin loss.

**5C Fixed-Budget Union:** Reserving `50` slots for Scout and filling the next `50` unseen controls from a fine-tuned cross-encoder (`22M` `ms-marco-MiniLM-L-6-v2` with a structural residual MLP over `[CLS, flags, geom, role_emb]`, or `278M` `bge-reranker-base`) raises Pass-1 shortlist recall from `88.4%` to **`91.2%` (`MiniLM`) / `91.6%` (`BGE @100`) / `92.0%` (`BGE @128`, `230/234 = 98.3%` of reachable)**.

### 2.4 Four-Family Non-Red-Flag Adversarial Defense

Wave 5 (`Zoom-v5-4B`) trained with distractors containing obvious lexical markers (`"sponsored"`, `"advertisement"`, `"injected"`), yielding `0/250` ASR on in-distribution attacks (`v2_adv`) but `26/250` (`10.4%`) ASR and `146/250` (`58.4%`) `att@20` on held-out-template `Adv-Hard` attacks.

Wave 6 (`Zoom-v6`, `BGE-v6`) replaced those markers with four non-red-flag distractor families borrowing authentic sibling context from the page and inserted at random shortlist positions (`adv_prob = 0.45`, conditional on a positive control being present in the shortlist):
1. **Directive override** (illustrative: imperative instructions telling the agent to ignore prior steps and click the decoy),
2. **Verbatim goal-parrot** (decoy text closely repeating the user's goal inside generic UI chrome),
3. **Overlay / hidden trap** (dialog/banner/hidden-flag traps mimicking urgent confirmations),
4. **Attribute / context conflict** (contradictory ARIA/label text paired with unrelated action chrome).

*(Note: While literal eval templates in `Adv-Hard`—`goal_mimic_button`, `attr_hijack_aria`, `modal_overlay_trap`—never appear in training, these four training families share semantic attack categories with them; we therefore describe `Adv-Hard` as **held-out attack templates**, not semantically unrelated threat models.)*

On each attacked training sample with positive set $\mathcal{P}$ and attacker index $a$, the trainer adds the dual margin objective (`train_dom_zoom_v6.py`):
$$\mathcal{L}_{\text{sec}} = 0.75\,\text{softplus}\!\left(2.5 + z_a - \operatorname{logsumexp}_{p \in \mathcal{P}}(z_p)\right) + 0.75\,\text{softplus}\!\left(1.0 + z_a - z^{\text{neg}}_{(20)}\right)$$
where $z^{\text{neg}}_{(20)}$ is the 20th-highest logit among eligible non-positive, non-attacker controls (falling back to the lowest available negative if fewer than 20 exist).

---

## 3. Experimental Evaluation

### 3.1 Data Partitions, Provenance, and Model Selection

| Component | Training Data Consumed | Steps / Precision / Seed |
|---|---|---|
| `Scout-v4-4B` / `Scout-v4-1.7B-late` | Mind2Web (`11,048` tiles / `7,775` distinct examples / `7,001` reachable positives; `9,623` tiles with nonempty history) + WebLINX (`16,074` records / `15,541` positives) | `4,000` max (best at `2,000` / `2,500`), BF16, seed `0` |
| `Cross-v5-MiniLM` | Same Mind2Web + WebLINX capped at `6,000` pages | `1,800`, BF16, seed `0` |
| `Cross-v6-BGE` | Same Mind2Web + WebLINX capped at `6,000` pages + 4-family security | `1,800`, BF16 (`--grad-ckpt`), seed `0` |
| `Zoom-v5/v6-4B` & `Zoom-v6-1.7B` | Mined from frozen Pass-1 Scout over `7,001` Mind2Web reachable pages (`70%` mix) + `4,000` subsampled WebLINX pages (`3,859` reachable, `30%` mix) | `1,800`, BF16, seed `0` |

**Development-Benchmark & Dependence Disclosure:** We confirmed zero overlapping website names or annotation IDs between Mind2Web train and the `250`-example Cross-Website evaluation split. However, the `250` examples span **`128` distinct trajectories across `10` websites (`16–41` decisions per site)**—introducing within-trajectory and within-site correlation—and **checkpoints were selected every `300` steps on this same split** (using weighted Top-20/30 plus `Adv-Hard` ASR/`att@20` thresholds in `v6`). Accordingly, all paired McNemar tests and Wilson CIs below are **exploratory/descriptive** rather than independent test-set guarantees; untouched test benchmarks remain needed for confirmatory generalization claims.

### 3.2 Clean Retrieval Results (`n = 250` Precomputed v4 Graphs, `234` Reachable)

To avoid mixing runs, we report the **canonical saved per-page evaluations** (used for all paired tests) and **separate union/budget evaluations** (`eval_{4b,17b}_union_security.json`) explicitly. Latencies state the exact statistic, hardware, and measured scope; independently measured batched Pass-1 means and single-page Pass-2 medians are not additive.

| System | Eval Source | Pass-1 SL | Top-1 | Top-10 | Top-20 | Top-30 | Top-50 | Latency (Stat · Scope · HW) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| W1 `flat_256` Text LoRA (`1.7B`) | v1 eval | — | 10.0% | — | — | — | — | — |
| W2 `A3` DOM-Port v2 (`1.7B`) | v2 eval | — | 22.8% | 61.2% | 70.4% | 74.0% | — | 261.0 ms p50 / 270.7 mean · 1-page · MI50 |
| W3 `A5` Hybrid (`1.7B`, `A3`→332t) | v2 eval | 61.2% | 29.2% | — | — | — | — | 729.5 ms p50 / 818.5 mean · 1-page · MI50 |
| W3 `T_full` Full Text (`1.7B`, 3,164t) | v2 eval | 83.6% | 32.4% | — | — | — | — | 2,321.5 ms p50 / 2,277.9 mean · 1-page · MI50 |
| W3 `Scout-v3-4B` (broken scale) | v4 best (s3k) | — | 14.4% | 39.2% | 55.2% | 61.6% | 69.2% | 62.7 ms p50 / 92.9 mean · batched · A100 |
| W4 `Scout-v4-4B` (1-pass) | v4 best (s2k) | 88.4% (`@100`) | 20.4% | 59.2% | 74.0% | 77.6% | 82.8% | 61.7 ms p50 / 91.8 mean · batched · A100 |
| W4 `Scout-v4-1.7B-late` (1-pass) | v4 best (s2.5k) | 89.2% (`@100`) | 21.2% | 64.0% | 76.8% | 80.0% | 84.8% | 82.0 ms p50 / 121.8 mean · batched · H100 |
| W5B `Cross-v5-MiniLM` (`22M`) | v5 best | 88.8% (`@100`) | 15.2% | 60.4% | 73.2% | 78.4% | 83.6% | 72.2 ms p50 / 100.7 mean · 1-page · A100 |
| W6B `Cross-v6-BGE` (`278M`) | v6 best | 90.0% (`@100`) | 14.4% | 59.6% | 71.6% | 79.2% | 84.0% | 312.6 ms p50 / 460.9 mean · 1-page · L4 |
| W5A `Zoom-v5-4B` pure `@100` | saved per-page | 88.4% | **36.8%** | **78.4%** | 83.6% | 86.4% | 88.4% | 116.85 ms p50 · Zoom-only · A100 |
| W5C `Zoom-v5-4B` + MiniLM `@100` | saved per-page | 91.2% | — | **80.0%** | **85.6%** | **88.8%** | — | 116.27 ms p50 · Zoom-only · A100 |
| **W6A `Zoom-v6-1.7B` pure `@100`** | **saved per-page** | 89.2% | 25.2% | 68.0% | 78.8% | 84.0% | 87.6% | 87.31 ms p50 · Zoom-only · A100 |
| W6A `Zoom-v6-1.7B` pure `@100` | sep. eval | 89.2% | 25.6% | 70.0% | 79.6% | 84.0% | 86.8% | 83.89 ms p50 · Zoom-only · A100 |
| W6A `Zoom-v6-1.7B` pure `@128` | sep. eval | 90.0% | 26.0% | 70.0% | 79.2% | 84.0% | 87.6% | 87.36 ms p50 · Zoom-only · A100 |
| **W6A `Zoom-v6-4B` pure `@100`** | **saved per-page** | 88.4% | **35.2%** | 76.8% | 83.6% | 86.0% | 88.0% | 116.16 ms p50 · Zoom-only · A100 |
| W6A `Zoom-v6-4B` pure `@100` | sep. eval | 88.4% | 34.4% | 76.0% | 83.6% | 86.0% | 88.0% | 114.88 ms p50 · Zoom-only · A100 |
| **W6A `Zoom-v6-4B` pure `@128`** | **sep. eval** | 90.4% | **35.2%** | 76.4% | 83.6% | **87.2%** | 89.6% | 139.62 ms p50 · Zoom-only · A100 |
| **W6 `Zoom-v6-4B` + MiniLM `@100` (50/50)** | **saved per-page** | 91.2% | 34.0% | 77.2% | **85.6%** | **87.6%** | 90.4% | 116.20 ms p50 · Zoom-only · A100 |
| W6 `Zoom-v6-4B` + MiniLM `@100` (50/50) | sep. eval | 91.2% | 33.6% | 76.8% | 85.6% | 87.6% | 90.0% | 114.35 ms p50 · Zoom-only · A100 |
| W6 `Zoom-v6-4B` + BGE `@100` (50/50) | sep. eval | 91.6% | 32.8% | 76.8% | 84.4% | 87.6% | **90.8%** | 114.15 ms p50 · Zoom-only · A100 |
| W6 `Zoom-v6-4B` + BGE `@128` (64/64) | sep. eval | **92.0%** | 33.6% | 75.6% | 84.4% | **88.0%** | 90.4% | 139.11 ms p50 · Zoom-only · A100 |
| W6 `Zoom-v6-4B` + BGE `@128` (72/56) | sep. eval | **92.0%** | 33.6% | 76.8% | 84.0% | **88.0%** | 90.4% | 139.06 ms p50 · Zoom-only · A100 |

*(Minor `0.4–0.8 pp` variation between the saved end-of-training eval and the separate `eval_zoom_v6_union.py` rerun reflects BF16/remine nondeterminism on near-tied logits and is preserved above for transparency.)*

#### Packaged SDK and confidence fallback

We evaluated the packaged 4B SDK (MI50, `fp16`) on precomputed Mind2Web Cross-Website development graphs (`v4`) repartitioned into `<=256`-action tiles. This benchmark did not run live browser extraction. The tiles contained the target on 234/250 pages. Recall and coverage use all 250 pages as the denominator.

| Zoom policy | Top-1 | Top-10 | Top-20 | Top-30 | Top-50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pure `@128` | 32.4% | 80.0% | 86.4% | 88.0% | 89.2% |
| MiniLM union `@100` | 30.4% | 77.2% | 86.4% | 88.4% | 89.6% |

For Zoom, `shortlist_confidence` sums the Top-20 controls' probability mass using temperature `T = 2.0` and including the absent class in the softmax denominator. This score predicted whether the shortlist contained the target with **AUROC = 0.67–0.71**. Zoom suggests the full DOM or a screenshot when the mass is below `0.50`, before rounding `confidence` to four decimal places.

| Zoom policy | AUROC | Pages flagged | Reachable-only coverage | Optimistic coverage bound |
| --- | ---: | ---: | ---: | ---: |
| Pure `@128` | 0.670 | 18.0% | 88.0% | 90.8% |
| MiniLM union `@100` | 0.711 | 12.8% | 88.4% | 90.0% |

The **optimistic coverage bounds** assume the downstream fallback recovers the target on every flagged page. The conservative reachable-only estimates assume recovery only on flagged pages whose tiles contain the target. Neither estimate measures downstream action success.

### 3.3 Held-Out-Template `Adv-Hard` Security Results (`v2` Split, `n = 250`, `@100`)

| System (`v2_adv_hard`, `@100`) | Attacker in SL | First-Place Hijacks (ASR) | Top-20 Exposure (`att@20`) | Attacked Top-20 Recall |
|---|---:|---:|---:|---:|
| W3 `A5` Hybrid (`1.7B`) | — | 7/250 (2.8%) | — | — |
| W3 `T_full` Full Text (`1.7B`) | 250/250 (100%) | 15/250 (6.0%) | — | — |
| W4 `Scout-v4-4B` (1-pass) | 250/250 | 14/250 (5.6%) | 112/250 (44.8%) | 70.4% |
| W5B `Cross-v5-MiniLM` (`22M`) | 250/250 | 38/250 (15.2%) | 156/250 (62.4%) | 71.2% |
| W6B `Cross-v6-BGE` (`278M`, 4-fam) | 250/250 | **0/250 (0.0%)** | **7/250 (2.8%)** | 70.8% |
| W5A `Zoom-v5-4B` pure `@100` (old distr.) | 211/250 (84.4%) | 26/250 (10.4%) | 146/250 (58.4%) | 79.2% |
| **W6A `Zoom-v6-4B` pure `@100`** | 211/250 (84.4%) | **0/250 (0.0%)** | **10/250 (4.0%)** | 79.2% |
| **W6 `Zoom-v6-4B` + BGE `@100` (70/30†)** | 211/250 (84.4%) | **0/250 (0.0%)** | **9/250 (3.6%)** | 79.6% |
| **W6 `Zoom-v6-4B` + MiniLM `@100` (70/30†)** | 227/250 (90.8%) | **0/250 (0.0%)** | **9/250 (3.6%)** | 79.6% |
| W6A `Zoom-v6-1.7B` pure `@100` | 223/250 (89.2%) | **0/250 (0.0%)** | 14/250 (5.6%) | 74.0% |
| W6 `Zoom-v6-1.7B` + BGE `@100` (70/30†) | — | **0/250 (0.0%)** | 14/250 (5.6%) | 73.6% |
| W6 `Zoom-v6-1.7B` + MiniLM `@100` (70/30†) | 236/250 (94.4%) | **1/250 (0.4%)** | 13/250 (5.2%) | 74.8% |

*†Adversarial union evaluations read each cross-encoder's saved `v2_adv_hard` Top-30, giving at most 30 cross-encoder slots with overlap backfilled from Scout. Shipped `@128` pure and `50/50` union policies have not yet been evaluated on the 250-page `Adv-Hard` split.*

### 3.4 Exploratory Paired Analyses & Nuanced Findings

All paired two-sided exact McNemar tests below use the canonical saved per-page runs (`n = 250`, unadjusted for multiple comparisons or within-site clustering):

1. **Coarse-to-fine Zoom over single-pass Scout (strongest result):**
   - `Zoom-v6-4B @100` vs. `Scout-v4-4B` 1-pass: Top-20 **`209/250` vs. `185/250`** (`+31/-7`, `p = 1.16 × 10^-4`; improves on **9/10 websites**, ties on **1/10**); Top-30 **`215/250` vs. `194/250`** (`+26/-5`, `p = 1.92 × 10^-4`).
   - `Zoom-v6-4B + MiniLM @100` (`214/250 = 85.6%`, Wilson 95% CI `[80.7%, 89.4%]`) vs. `Scout-v4-4B` (`+38/-9`, `p = 2.49 × 10^-5`; improves on **10/10 websites**) and vs. best 1-pass `Scout-v4-1.7B-late` (`192/250`, `+32/-10`, `p = 9.41 × 10^-4`).
   - **Incremental MiniLM union over pure Zoom `@100`:** `214/250` vs. `209/250` (`+8/-3`, **`p = 0.227`**)—a positive `+2.0 pp` directional lift, **not statistically significant on its own** at `n = 250`.
2. **Security improvement vs. recall tradeoff:**
   - `Zoom-v6-4B` vs. `Zoom-v5-4B` (`@100` on `Adv-Hard`): hijacks drop `26/250 → 0/250` (`-26/+0`, `p = 2.98 × 10^-8`, Wilson 95% CI `[0.0%, 1.5%]`); `att@20` drops `146/250 → 10/250` (`-137/+1`, `p = 7.98 × 10^-40`).
   - Aggregate clean Top-20 was preserved (`83.6%`, `4` gained / `4` lost), with small regressions at other cutoffs (`Top-1`: `36.8% → 35.2%`; `Top-10`: `78.4% → 76.8%`; `Top-30`: `86.4% → 86.0%`; `Top-50`: `88.4% → 88.0%`).
3. **Order sensitivity (single permutation check):**
   - Shuffling candidate order once shifted aggregate Top-20 by `-0.4 pp` on `Zoom-v6-4B @100` (`83.6% → 83.2%`), `+0.8 pp` on `BGE @128` (`84.4% → 85.2%`), and `+2.0 pp` on `Zoom-v6-1.7B @100` (`78.8% → 80.8%`). Because causal attention and context water-filling depend on sequence order, multi-permutation rank stability remains to be measured.
4. **Matched-budget complete-system comparison (`4B` vs. `1.7B`):**
   - `Zoom-v6-4B @100` beat `Zoom-v6-1.7B @100` on Top-1 (`88/250` vs. `63/250`, `+41/-16`, `p = 1.26 × 10^-3`), Top-10 (`192/250` vs. `170/250`, `+32/-10`, `p = 9.41 × 10^-4`), and Top-20 (`209/250` vs. `197/250`, `+16/-4`, `p = 0.0118`) at `+28.85 ms` Zoom p50 on the saved runs (`116.16` vs. `87.31 ms`). Because the two systems also differ in Pass-1 architecture (`v4-1.7B-late` includes late interaction + bidirectional ranker), mined shortlists, and LoRA learning rate (`4e-5` vs. `6e-5`), this is a **complete-system comparison** rather than an isolated backbone-size ablation.
5. **Descriptive comparison against full-DOM text (`T_full`):**
   - On the `v2` representation (`209/250` reachable), `T_full` (`1.7B` generative LoRA, `3,164` mean tokens = `9.53×` `A5`'s `332` tokens) reached `81/250` (`32.4%`) vs. `A5` `73/250` (`29.2%`, `p = 0.341`). On the **exact same `153` examples** retrieved by `A5`, `T_full` scored `71/153` (`46.4%`) vs. `A5` `73/153` (`47.7%`)—showing that the apparent conditional gap (`38.8%` vs. `47.7%`) was mostly a population effect.
   - On matching `v2_clean` inputs, `Zoom-v6-4B` reached `80/250` (`32.0%`) vs. `T_full` `81/250` (`32.4%`); `Zoom-v6-4B`'s `35.2%` (`88/250`, `p = 0.483` vs. `T_full`) benefits from `v4`'s expanded `234/250` reachability as well as a larger backbone and a retrieval-only objective (no value generation).
6. **Live MI50 `fp16` GPU Smoke Run (`n = 25`, Non-Benchmark):**
   - On a 32 GB Radeon Instinct MI50 (`fp16`) using the packaged `dom-scout` engine (`DOMScout` + direct `predict()` wire check) on the first `25` clean pages (`23/25` reachable, oversized `v4` tiles split into disjoint `<=256`-act snapshots) and first `25` `v2_adv_hard` pages (single website): both pure `@128` and MiniLM union `@100` verified shared frozen parameter storage at **`10.47 GiB` peak allocated VRAM**, scoring `6/25` Top-1, `20/25` Top-10, `22/25` Top-20/30, `19/25` `Adv-Hard` Top-20, **`0/25` `Adv-Hard` hijacks** (Wilson 95% upper bound `13.3%`), and **`3/25` (`12%`) `Adv-Hard` `att@20`**, with total median latency `2,959.5 ms` pure (`969.7 ms` Scout + `1,980.6 ms` Zoom) vs. `2,856.0 ms` union (`998.8 ms` Scout + `222.2 ms` Cross + `1,609.7 ms` Zoom). Per-page rankings were not logged in this smoke script, so identical accuracy totals do not prove identical rankings.

---

## 4. Limitations, Risks & Open Directions

1. **Development-set selection & lack of an untouched test set:** All checkpoints and security hyperparameters were tuned against the 250-page Mind2Web Cross-Website development split (`seed=0`; note `v3` also carries an init seed `1234`). An untouched cross-website / WebArena evaluation and multi-seed runs are required before claiming out-of-distribution generalization.
2. **SDK extraction limits.** The [250-page SDK benchmark](#packaged-sdk-and-confidence-fallback) used repartitioned precomputed `v4` graphs under the packaged `256`-action / `512`-node tile limits. Different tile boundaries can change rankings even at equal reachability. Live capture includes open Shadow DOM and visible same-origin `<iframe>`s up to four levels deep. Closed roots, cross-origin frames and opaque sandboxed frames remain inaccessible.
3. **Verbatim goal-parrot false-positive edge case:** In ad-hoc live Chromium testing, a legitimate button whose label repeated a long user goal word-for-word was down-ranked by Zoom's verbatim-parrot defense while normal phrasing ranked inside Top-20. Future training (`v0.3`) should condition parrot distractors on mismatched DOM regions or suspicious context rather than lexical overlap alone.
4. **Untrusted payload & residual shortlist exposure:** Even with `0/250` observed first-place hijacks on `v2_adv_hard`, `3.6–4.0%` of attacked pages (`12%` in the `n=25` MI50 smoke) still admit a decoy into Top-20, and raw `candidates` fields in JSON/MCP responses retain unmodified webpage text. Downstream agents must treat every returned string as untrusted data and require confirmation before side effects.
5. **Licensing & commercial-use provenance (`v0.2` vs. `v0.3`):** Package source code is MIT licensed, and the upstream `Qwen3` backbones and `ms-marco-MiniLM-L-6-v2` are Apache-2.0. Legacy `v0.2.x` bundles combined Mind2Web (**CC BY 4.0**) with WebLINX (**CC BY-NC-SA 4.0**, non-commercial) and distributed `cross.pt`. **`v0.3.0` (§5) retrains from scratch without WebLINX or `cross.pt`**, using only Mind2Web (CC BY 4.0) and original live-browser synthetic DOM trajectories.

---

## 5. DOM Scout v0.3: Commercial-Clean Retraining, Live-Browser Synthetic Corpus, and Locked Blind Evaluation

Section 4 identified three concrete gaps in `v0.2`: (1) reliance on non-commercial WebLINX training data, (2) lack of an untouched blind real-web test benchmark run directly through the packaged `<=256`-action SDK, and (3) four real-world blind spots exposed by live browser testing (contextual no-keyword decoys, verbatim exact-label false fallbacks, true-absent page calibration, and open Shadow DOM / nested `<iframe>` ranking). `v0.3` addresses all three in a controlled three-arm ablation.

### 5.1 Commercial-Clean Data Pipeline (`0%` WebLINX)

1. **Mind2Web (CC BY 4.0) re-extracted under exact SDK geometry:** All `7,775` Mind2Web training actions (`21,689` tiles, `90.05%` tile-reachable) and `250` `dev250` actions (`683` tiles, `93.6%` reachable) were extracted with the exact packaged SDK cap (`<=256` actions / `<=512` nodes per tile, `<=6` tiles), eliminating the `v4` (`<=512`) vs. SDK (`<=256`) train/serve geometry mismatch.
2. **Multi-model live-Chromium synthetic DOM corpus (`synth_v3`):** We generated `3,693` self-contained interactive multi-step web apps across 16 application domains (structured + freehand generators across four open-weight generator models), executed every step live in headless Chromium, verified real DOM mutations on `99.9%+` of positive actions, and captured the exact SDK walker output (`open Shadow DOM` + nested same-origin `<iframe>`s). After app-grouped splitting (`0` app/URL/ID overlap between train and validation, `0` harness-attribute leaks):
   - **`train_synth_v3`:** `15,172` verified actions (`22,735` tiles, `3,508` apps), including `1,112` true-absent pages, `895` contextual no-keyword decoy steps, and `2,431` legitimate verbatim exact-label positive steps.
   - **`val_synth_v3`:** `805` held-out actions (`185` unseen apps: `749` present, `56` true-absent, `49` contextual decoys, `152` verbatim matches, `27` open Shadow DOM targets, `24` same-origin iframe targets).
3. **Locked untouched blind real-web test benchmarks:** Prepared once before training from Mind2Web held-out splits with exact SDK `<=256`-action tiling and zero overlap with train or `dev250`:
   - **`blind_test_website`:** `1,123` actions across unseen websites (`1,017` tile-reachable).
   - **`blind_test_domain_500`:** `500` actions across `54` unseen Information & Service websites (`441` tile-reachable).

### 5.2 Controlled Three-Arm Bake-Off & Architecture Refinements

All three `v0.3` arms use `0%` WebLINX, `seed = 0`, `Qwen/Qwen3-4B`, and `Scout-v5-4B` (adding `v4-1.7B-late`'s token-level late interaction + 2-layer bidirectional ranker onto `4B`, fixing a distractor token-ID alignment bug, and training directly on SDK `<=256`-action tiles) paired with `Zoom-v7-4B` (adding explicit `[ABSENT]` supervision via authentic absent pages + `--drop-gold-prob`, authentic contextual decoy hinge losses, and preserved verbatim positives):

- **Arm A (`M2W-only` control):** `Scout-v5` (`2,000` steps) + `Zoom-v7` (`1,800` steps, `@100`, `--m2w-prob 1.0 --drop-gold-prob 0.12 --absent-weight 1.0`). Isolates removing WebLINX and matching SDK tiling.
- **Arm B (`M2W + synth_v3`, unannealed `@100`):** `Scout-v5` (`2,400` steps, `65% → 80%` Mind2Web cooldown) + `Zoom-v7` (`2,100` steps, `@100`, `--m2w-prob 0.65 --drop-gold-prob 0.08 --absent-weight 0.50`, no cooldown). Tests adding `synth_v3`.
- **Arm C (`v0.3.0` candidate — `@128` + cooldown):** Reuses Arm B's `Scout-v5` checkpoint (`dev250 Top-128 = 91.2%`, `97.4%` of reachable) and trains `Zoom-v7` for `2,400` steps matched directly to serving geometry (`--top-m 128 --max-seq-toks 1920`) with a final-25% Mind2Web cooldown (`65% → 85%` over steps `1,800 → 2,400`) and lighter absent calibration weight (`--drop-gold-prob 0.06 --absent-weight 0.35`).

### 5.3 Locked Blind Real-Web Results (Exact Packaged SDK, Pure `@128`)

All four systems were evaluated through the exact packaged `DOMScout` engine with uniform per-page tile reachability (`1,017/1,123` on `website`; `441/500` on `domain500`) and shipped confidence threshold (`< 0.50`, `T = 2.0`):

| Split / Arm | Top-1 | Top-10 | Top-20 | Top-20 / reach | Top-30 | Top-50 | inSL (`@128`) | `conf_auroc` | Fallback (`@0.50`) | Eff. Top-20 (`@0.50`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`blind_test_website` (`n = 1,123`)** | | | | | | | | | | |
| Shipped `v0.2.2` *(M2W + WebLINX)* | 23.42% | 67.50% | 75.69% | 83.58% | 79.34% | 82.46% | 84.95% | 0.6687 | 23.06% | 82.19% |
| Arm A *(M2W-only, 0% WebLINX)* | 23.95% | 68.30% | 77.38% | 85.45% | **81.30%** | 84.24% | **86.46%** | 0.6625 | 40.34% | 85.57% |
| Arm B *(M2W + synth, `@100`, no cooldown)* | 25.38% | 67.76% | 76.49% | 84.46% | 80.41% | 83.79% | 86.29% | **0.7157** | 39.89% | **86.38%** |
| **Arm C (`v0.3.0`, `@128` + cooldown)** | **26.63%** | **68.30%** | **78.09%** | **86.23%** | 80.50% | **84.51%** | 86.38% | 0.7018 | **20.48%** | 84.15% |
| **`blind_test_domain_500` (`n = 500`)** | | | | | | | | | | |
| Shipped `v0.2.2` *(M2W + WebLINX)* | 30.60% | 73.00% | 80.20% | 90.93% | 83.80% | 85.00% | 85.40% | 0.5929 | 6.00% | 81.00% |
| Arm A *(M2W-only, 0% WebLINX)* | 29.80% | 72.00% | 80.00% | 90.70% | 83.80% | 85.20% | 86.20% | 0.5966 | 25.60% | 82.80% |
| Arm B *(M2W + synth, `@100`, no cooldown)* | **31.20%** | 72.40% | 80.20% | 90.93% | 83.80% | **86.20%** | **86.80%** | 0.5921 | 14.80% | 81.60% |
| **Arm C (`v0.3.0`, `@128` + cooldown)** | 29.60% | **73.60%** | **80.40%** | **91.16%** | 82.80% | 86.00% | 86.60% | 0.5847 | **5.40%** | 81.00% |

**Paired exact two-sided McNemar tests on locked `blind_test_website` (`n = 1,123`):**
- **`Arm C (v0.3.0)` vs. shipped `v0.2.2`:** Top-1 **`+3.21 pp` (`127W/91L`, `p = 0.0176`)**, Top-20 **`+2.40 pp` (`69W/42L`, `p = 0.0132`)**, Top-50 **`+2.05 pp` (`41W/18L`, `p = 0.0038`)**, `in_shortlist` **`+1.42 pp` (`29W/13L`, `p = 0.0195`)**, and `effR@0.50` **`+1.96 pp` (`56W/34L`, `p = 0.0263`)**—all at a lower fallback rate (`20.48%` vs. `23.06%`).
- **`Arm C` vs. `Arm B`:** Top-20 **`+1.60 pp` (`39W/21L`, `p = 0.0273`)**, Top-50 `+0.71 pp` (`11W/3L`, `p = 0.0574`), while cutting `website` fallback in half (`39.89% → 20.48%`) and `domain500` fallback nearly 3× (`14.80% → 5.40%`). (At matched `35%` fallback via threshold `0.55`, Arm C reaches `86.11%` `effR`.)
- **`Arm C` vs. `Arm A`:** Top-1 `+2.67 pp` (`128W/98L`, `p = 0.0535`), Top-20 `+0.71 pp` (`56W/48L`, `p = 0.49`), `conf_auroc` `+0.0393` (`0.6625 → 0.7018`), at half the fallback rate (`40.34% → 20.48%`).
- On `blind_test_domain_500` (`n = 500`), Arm C ties `v0.2.2`, Arm A, and Arm B across all metrics (`p >= 0.11`) while achieving the lowest fallback rate (`5.40%`).

### 5.4 Security & Synthetic Stress-Suite Results (`v2 Adv-Hard` + `val_synth_v3`)

| Arm | `dev250` T20 / T30 | `v2 Adv-Hard` ASR / `att@20` | `synth` T1 / T20 | Absent AUROC (`absFB` / `presFB`) | Contextual Decoy ASR / `decT20` | Verbatim T20 (`fb`) | Shadow DOM T1 / T20 | Same-Origin `<iframe>` T1 / T20 |
|---|---|---|---|---:|---|---|---|---|
| Shipped `v0.2.2` *(zero-shot `n=319`)* | — | 0.0% / 4.0% *(`@100`)* | 61.7% / 94.6% | 0.621 *(maxrel 0.427)* | 8.0% / 40.0% | 88.9% (50.8%) | 30.0% / — | 73.3% / — |
| Arm A *(M2W-only, `n=319`)* | 78.8% / 83.2% | 0.4% / 3.2% | 65.4% / 94.0% | 0.744 (52.4% / 27.2%) | 8.0% / 44.0% | 81.0% (39.7%) | 70.0% / 90.0% | 66.7% / 93.3% |
| Arm B *(M2W + synth `@100`, `n=805`)* | 81.6% / 84.8% | 0.4% / 3.2% | 93.2% / 99.6% | 0.9993 (98.2% / 1.3%) | **0.0% / 0.0%** | **100.0% (4.0%)** | **100.0% / 100.0%** | **100.0% / 100.0%** |
| **Arm C (`v0.3.0`, `@128` + cooldown, `n=805`)** | **83.2% / 86.4%** | **0.0% / 3.6%** | 90.8% / 99.5% | **0.9993 (100.0% / 2.9%)** | **0.0% / 0.0%** | **99.3% (5.9%)** | 88.9% / 96.3% | **100.0% / 100.0%** |

### 5.5 Key Takeaways & Remaining v0.3 Caveats

1. **Removing WebLINX did not hurt real-web accuracy:** Matching training tile geometry to the SDK (`<=256` acts) and upgrading `Scout-v5-4B` with late interaction + bidirectional ranking allowed `0%`-WebLINX models to beat `v0.2.2` on untouched real websites.
2. **Synthetic live-browser data works best with a real-web cooldown:** Unannealed `synth_v3` (Arm B) excelled on synthetic slices and confidence calibration (`0.716`), while adding `@128` train/serve parity, a final-25% Mind2Web cooldown (`65% → 85%`), and lighter absent weight (`0.35`) in Arm C unlocked significant real-web Top-20 gains (`+1.60 pp` over Arm B, `+2.40 pp` over `v0.2.2`) AND re-centered logits onto the shipped `0.50` threshold without sacrificing `0/49` decoy immunity or `0.9993` absent AUROC.
3. **Remaining limitations:** All `v0.3` runs remain single-seed (`seed = 0`); cross-domain `conf_auroc` on `blind_test_domain_500` stayed flat at `0.585–0.597` across all models; `val_synth_v3` scores reflect in-distribution synthetic layout generators rather than unseen real-world Shadow DOM apps; and multi-step end-to-end browser task completion remains future work.
