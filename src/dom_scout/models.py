"""Inference-only Scout, Zoom, MiniLM and legacy hybrid models."""

from __future__ import annotations

import copy
import math
import re
from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F

from .graph import (
    NUM_FLAGS,
    NUM_GEOM,
    NUM_RELS,
    NUM_ROLES,
    ROLE_TO_ID,
    PromptBuilder,
    act_node_order,
    format_history,
)


def load_backbone(backbone: str, device: torch.device, dtype: torch.dtype):
    """Load the unmodified language model once, before attaching either adapter."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, __version__

    dtype_key = "dtype" if int(__version__.split(".")[0]) >= 5 else "torch_dtype"
    tok = AutoTokenizer.from_pretrained(backbone)
    hf = AutoModelForCausalLM.from_pretrained(
        backbone, attn_implementation="sdpa", use_safetensors=True, **{dtype_key: dtype}
    )
    return hf.to(device).requires_grad_(False).eval(), tok


def _autocast(weight):
    if weight.dtype == torch.float32:
        return nullcontext()
    return torch.autocast(device_type=weight.device.type, dtype=weight.dtype)


class LoRALinear(nn.Module):
    """Apply a low-rank update without modifying the original projection."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.scaling = alpha / rank
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.empty(base.out_features, rank, dtype=torch.float32))

    @property
    def weight(self):
        return self.base.weight

    def forward(self, x):
        y = self.base(x)
        if not torch.is_autocast_enabled(x.device.type):
            x = x.float()
        delta = F.linear(F.linear(x, self.lora_A), self.lora_B)
        return y + (delta * self.scaling).to(y.dtype)


def _with_lora(hf, rank: int, alpha: float, targets: list[str]):
    # Independent module trees keep the two adapters permanently attached.
    # Memoizing each frozen parameter avoids duplicating backbone storage.
    model = copy.deepcopy(hf, {id(p): p for p in hf.parameters()})
    for layer in model.model.layers:
        attention = layer.self_attn
        for name in targets:
            projection = getattr(attention, name)
            if not isinstance(projection, nn.Linear):
                raise ValueError("Expected a linear attention projection")
            setattr(attention, name, LoRALinear(projection, rank, alpha))
    return model


@torch.no_grad()
def _load_adapter(module: nn.Module, state: dict, device: torch.device):
    """Require every adapter tensor and forbid overwriting frozen parameters."""
    parameters = {k: p for k, p in module.named_parameters() if p.requires_grad}
    if isinstance(module, (DOMPortScout, DOMScoutV4)):
        parameters["projector.x0_rms"] = module.projector.x0_rms
    if parameters.keys() != state.keys():
        raise ValueError("Adapter keys do not match the model")
    for key, parameter in parameters.items():
        if parameter.shape != state[key].shape:
            raise ValueError(f"Wrong adapter tensor shape for {key}")
        parameter.copy_(state[key])
    module.to(device).requires_grad_(False).eval()


class RMSNorm(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.weight


class RelGATLayer(nn.Module):
    """Gate each typed message, then average incoming messages per node."""

    def __init__(self, width: int, multiplier: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.W_rel = nn.Parameter(torch.empty(NUM_RELS, width, width))
        self.gate_dst = nn.Parameter(torch.empty(NUM_RELS, width))
        self.gate_msg = nn.Parameter(torch.empty(NUM_RELS, width))
        self.gate_bias = nn.Parameter(torch.empty(NUM_RELS))
        self.norm2 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, multiplier * width), nn.GELU(), nn.Linear(multiplier * width, width)
        )

    def forward(self, nodes, src, dst, rel):
        if src.numel():
            h = self.norm1(nodes)
            messages = torch.einsum("nd,rdk->rnk", h, self.W_rel)[rel, src]
            logits = (
                (h[dst] * self.gate_dst[rel]).sum(-1)
                + (messages * self.gate_msg[rel]).sum(-1)
                + self.gate_bias[rel]
            )
            weighted = torch.sigmoid(logits).unsqueeze(-1) * messages
            total = torch.zeros_like(h).index_add(0, dst, weighted)
            degree = h.new_zeros(len(h)).index_add(0, dst, torch.ones_like(logits))
            nodes = nodes + total / degree.clamp(min=1).unsqueeze(-1)
        return nodes + self.ffn(self.norm2(nodes))


class DOMTreeGNN(nn.Module):
    def __init__(self, hidden: int, width: int, layers: int, multiplier: int):
        super().__init__()
        self.text_norm = RMSNorm(hidden)
        self.W_text = nn.Linear(hidden, width)
        self.role_emb = nn.Embedding(NUM_ROLES, width)
        self.struct_mlp = nn.Sequential(
            nn.Linear(NUM_FLAGS + NUM_GEOM, width), nn.GELU(), nn.Linear(width, width)
        )
        self.ln0 = nn.LayerNorm(width)
        self.layers = nn.ModuleList(RelGATLayer(width, multiplier) for _ in range(layers))

    def forward(self, text, roles, flags, geom, edges):
        nodes = self.ln0(
            self.W_text(self.text_norm(text))
            + self.role_emb(roles)
            + self.struct_mlp(torch.cat([flags, geom], dim=-1))
        )
        src, dst, rel = edges.unbind(dim=1)
        for layer in self.layers:
            nodes = layer(nodes, src, dst, rel)
        return nodes


class ManifoldProjector(nn.Module):
    """Scale each unrotated slot to the mean row RMS of the embedding table."""

    def __init__(self, hidden: int, width: int):
        super().__init__()
        self.w_own = nn.Parameter(torch.empty(()))
        self.w_ctx = nn.Parameter(torch.empty(()))
        self.gamma = nn.Parameter(torch.empty(()))
        self.W_proj = nn.Linear(width, hidden)
        self.register_buffer("x0_rms", torch.empty(()))

    def forward(self, text, context, nodes):
        mix = self.w_own * text + self.w_ctx * context + self.gamma.tanh() * self.W_proj(nodes)
        return mix * torch.rsqrt(mix.pow(2).mean(-1, keepdim=True) + 1e-12) * self.x0_rms


class PointerHead(nn.Module):
    def __init__(self, hidden: int, width: int, dim: int):
        super().__init__()
        self.q_norm = RMSNorm(hidden)
        self.k_norm = RMSNorm(hidden)
        self.W_q = nn.Linear(hidden, dim)
        self.W_k = nn.Linear(hidden + width, dim)

    def forward(self, query, slots, nodes):
        q = self.W_q(self.q_norm(query))
        k = self.W_k(torch.cat([self.k_norm(slots), nodes], dim=-1))
        return torch.einsum("bp,bap->ba", q, k) / math.sqrt(q.shape[-1])


def _embedding_rms(weight):
    # Accumulate row norms in chunks to avoid a second copy of the embedding table.
    total = sum(float(block.float().pow(2).mean(-1).sqrt().sum()) for block in weight.split(8192))
    return total / len(weight)


def _pool(weight, tok, nodes, field, limit):
    """Mean-pool capped token sequences, with a zero vector for an empty field."""
    sequences = tok([node.get(field, "") for node in nodes], add_special_tokens=False)["input_ids"]
    return _pool_ids(weight, sequences, limit)


def _pool_ids(weight, sequences, limit):
    ids, offsets = [], []
    for sequence in sequences:
        offsets.append(len(ids))
        ids.extend(sequence[:limit])
    if not ids:
        return weight.new_zeros((len(sequences), weight.shape[1]), dtype=torch.float32)
    tokens = torch.tensor(ids, device=weight.device)
    boundaries = torch.tensor([*offsets, len(ids)], device=weight.device)
    lengths = boundaries[1:] - boundaries[:-1]
    if weight.device.type == "mps":
        # Some MPS builds lack embedding_bag. Only gather the rows used by this DOM.
        rows = torch.arange(len(sequences), device=weight.device).repeat_interleave(lengths)
        sums = weight.new_zeros((len(sequences), weight.shape[1])).index_add(0, rows, weight[tokens])
    else:
        sums = F.embedding_bag(tokens, weight, boundaries[:-1], mode="sum")
    return sums.float() / lengths.clamp(min=1).unsqueeze(-1)


class DOMPortScout(nn.Module):
    """A3 graph encoder, slot projector and pointer for one page at a time."""

    def __init__(self, hf, ck: dict):
        super().__init__()
        self.cfg = cfg = ck["cfg"]
        if cfg["aside_rotate"] or cfg["pointer_key"] != "both" or not cfg["use_lora"]:
            raise ValueError("Expected an unrotated A3 pointer checkpoint")
        weight = hf.get_input_embeddings().weight
        if not math.isclose(_embedding_rms(weight), float(ck["state_dict"]["projector.x0_rms"]), rel_tol=1e-3):
            raise ValueError("Backbone embedding scale does not match the scout checkpoint")
        hidden, width = weight.shape[1], cfg["d_g"]
        self.lm = _with_lora(hf, cfg["lora_r"], cfg["lora_alpha"], cfg["lora_targets"])
        self.gnn = DOMTreeGNN(hidden, width, cfg["gnn_layers"], cfg["gnn_ffn_mult"])
        self.projector = ManifoldProjector(hidden, width)
        self.pointer = PointerHead(hidden, width, cfg["d_p"])
        # Validate the complete v2 checkpoint, even though retrieval skips these heads.
        self.act_norm = RMSNorm(hidden)
        self.act_head = nn.Linear(hidden, 3)
        self.aux_goal_norm = RMSNorm(hidden)
        self.aux_goal = nn.Linear(hidden, width)
        self.aux_node = nn.Linear(width, width)
        _load_adapter(self, ck["state_dict"], weight.device)

    @torch.no_grad()
    def score(self, record: dict, tok) -> torch.Tensor:
        """Return one FP32 CPU logit per actionable element in act_idx order."""
        emb = self.lm.get_input_embeddings()
        weight, device = emb.weight, emb.weight.device
        nodes = record["nodes"]
        actions = torch.tensor([act_node_order(record)], device=device, dtype=torch.long)
        roles = torch.tensor([node["role_id"] for node in nodes], device=device, dtype=torch.long)
        flags = torch.tensor([node["flags"] for node in nodes], device=device, dtype=torch.float32)
        geom = torch.tensor([node["geom"] for node in nodes], device=device, dtype=torch.float32)
        edges = torch.tensor(record.get("edges", []), device=device, dtype=torch.long).reshape(-1, 3)

        with _autocast(weight):
            text = _pool(weight, tok, nodes, "text", self.cfg["max_text_toks"])
            context = _pool(weight, tok, nodes, "ctx_text", self.cfg["max_ctx_toks"])
        with torch.autocast(device.type, enabled=False):
            graph = self.gnn(text, roles, flags, geom, edges)[actions]
            slots = self.projector(text[actions], context[actions], graph)

        def encode(s):
            return tok(s, add_special_tokens=False)["input_ids"]

        goal = tok.decode(encode(record["goal"])[:self.cfg["max_goal_toks"]])
        history = format_history(record.get("action_history", []), self.cfg["max_history"])
        prefix = encode(f"User goal: {goal}\nPrevious actions:\n{history}\n<advisor>")
        suffix = encode("</advisor>\nSelect the target element and action:")
        with _autocast(weight):
            sequence = torch.cat([
                emb(torch.tensor(prefix, device=device)),
                slots[0].to(weight.dtype),
                emb(torch.tensor(suffix, device=device)),
            ])
            hidden = self.lm.model(inputs_embeds=sequence.unsqueeze(0), use_cache=False).last_hidden_state
        with torch.autocast(device.type, enabled=False):
            slot_states = hidden[:, len(prefix):len(prefix) + actions.shape[1]].float()
            return self.pointer(hidden[:, -1].float(), slot_states, graph)[0].cpu()


def parse_answer(raw: str) -> tuple[int, str | None]:
    uid = re.search(r"\be(\d+)\b", raw)
    action = re.search(r"\b(CLICK|TYPE|SELECT)\b", raw, re.IGNORECASE)
    return (int(uid[1]) if uid else -1), (action[1].upper() if action else None)


def parse_value(raw: str) -> str:
    match = re.search(r"Value:\s*(.*)", raw)
    return match[1].strip() if match else ""


class HybridTextReader(nn.Module):
    """A5 greedy action and value decoding from the compact candidate block."""

    def __init__(self, hf, ck: dict):
        super().__init__()
        cfg = ck["lora_cfg"]
        self.lm = _with_lora(hf, cfg["r"], cfg["alpha"], cfg["targets"])
        _load_adapter(self.lm, ck["state_dict"], hf.get_input_embeddings().weight.device)
        self.lm.config.use_cache = True
        if self.lm.generation_config is not None:
            self.lm.generation_config.use_cache = True
        self.cfg = ck["cfg"]
        # Value generation uses a longer evaluation window than the training target.
        self.max_new = 48 if self.cfg["train_value_gen"] else self.cfg["max_new_tokens"]
        self.eval()

    @torch.no_grad()
    def predict(self, record: dict, text: str, tok) -> tuple[str, int, str, str, int]:
        builder = PromptBuilder(tok, self.cfg["max_ctx"], self.max_new, self.cfg["max_history"])
        ids, _ = builder.build(record, text)
        if len(ids) + self.max_new > self.cfg["max_ctx"]:
            raise ValueError("Goal and history exceed the reader context window")
        weight = self.lm.get_input_embeddings().weight
        x = torch.tensor([ids], device=weight.device, dtype=torch.long)
        stops = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
        eos = [stop for stop in stops if isinstance(stop, int) and stop >= 0]
        pad = tok.pad_token_id if tok.pad_token_id is not None else (eos[0] if eos else 0)
        with _autocast(weight):
            output = self.lm.generate(
                input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=self.max_new,
                do_sample=False, eos_token_id=eos or None, pad_token_id=pad,
            )
        raw = tok.decode(output[0, len(ids):].tolist(), skip_special_tokens=False)
        raw = raw.replace("<|im_end|>", "").replace("<|endoftext|>", "")
        idx, action = parse_answer(raw)
        return action or "STOP", idx, parse_value(raw), raw, len(ids)


def _unit_rms(x, eps=1e-12):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)


class ManifoldProjectorV4(ManifoldProjector):
    """Normalize the lexical and structural branches before mixing them."""

    def __init__(self, hidden, width, gate_cap):
        super().__init__(hidden, width)
        self.gate_cap = gate_cap

    def forward(self, text, context, nodes):
        def lexical_unit(x):
            present = (x.square().sum(-1, keepdim=True) > 1e-12).to(x.dtype)
            return _unit_rms(x) * present

        lexical = lexical_unit(self.w_own * lexical_unit(text) + self.w_ctx * lexical_unit(context))
        structure = _unit_rms(self.W_proj(nodes))
        return self.x0_rms * _unit_rms(lexical + (self.gate_cap * self.gamma.sigmoid()) * structure)


class NormalizedPointerHeadV4(nn.Module):
    """Compare normalized query and candidate keys against a learned absent key."""

    def __init__(self, hidden, width, cfg):
        super().__init__()
        dim = cfg["d_p"]
        self.gnn_key_alpha = cfg["gnn_key_alpha"]
        self.max_scale = cfg["ptr_max_scale"]
        self.q_norm = RMSNorm(hidden)
        self.k_norm = RMSNorm(hidden)
        self.g_norm = nn.LayerNorm(width)
        self.W_q = nn.Linear(hidden, dim, bias=False)
        self.W_h = nn.Linear(hidden, dim, bias=False)
        self.W_g = nn.Linear(width, dim, bias=False)
        self.log_scale = nn.Parameter(torch.empty(()))
        self.absent_key = nn.Parameter(torch.empty(dim))
        self.absent_bias = nn.Parameter(torch.empty(1))

    def forward(self, query, slots, nodes):
        q = F.normalize(self.W_q(self.q_norm(query)), dim=-1)
        kh = F.normalize(self.W_h(self.k_norm(slots)), dim=-1)
        kg = F.normalize(self.W_g(self.g_norm(nodes)), dim=-1)
        key = F.normalize(kh + self.gnn_key_alpha * kg, dim=-1)
        scale = self.log_scale.exp().clamp(max=self.max_scale)
        pointer = scale * torch.einsum("bp,bap->ba", q, key)
        absent = scale * (q @ F.normalize(self.absent_key, dim=-1)) + self.absent_bias
        return pointer, absent, kh, kg, scale


class LateInteractionBidirRanker(nn.Module):
    """Compare prefix tokens with each control's label and context, then compare controls."""

    def __init__(self, hidden, cfg):
        super().__init__()
        dim = cfg["d_li"]
        self.q_norm = RMSNorm(hidden)
        self.W_q = nn.Linear(hidden, dim, bias=False)
        self.q_imp = nn.Linear(hidden, 1)
        self.W_own = nn.Linear(hidden, dim, bias=False)
        self.W_ctx = nn.Linear(hidden, dim, bias=False)
        self.li_weights = nn.Parameter(torch.empty(4))
        self.encoder = None
        if cfg["bidir_layers"] > 0:
            width = cfg["bidir_d"]
            self.in_proj = nn.Sequential(
                nn.Linear(2 * cfg["d_p"] + 9, width), nn.LayerNorm(width), nn.GELU()
            )
            layer = nn.TransformerEncoderLayer(
                width, cfg["bidir_heads"], cfg["bidir_ff"], cfg["bidir_dropout"],
                activation="gelu", batch_first=True, norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, cfg["bidir_layers"], enable_nested_tensor=False)
            self.out_norm = nn.LayerNorm(width)
            self.out_head = nn.Linear(width, 1)

    @staticmethod
    def _branch_scores(weight, projection, sequences, query, importance):
        # Project each vocabulary row once. An empty control contributes zero
        # to all three similarity features, even when other controls have text.
        lengths = torch.tensor([len(s) for s in sequences], device=weight.device)
        present = lengths > 0
        scores = query.new_zeros((len(sequences), 3))
        width = max(map(len, sequences))
        if width:
            mask = torch.arange(width, device=weight.device) < lengths[:, None]
            ids = torch.tensor([t for s in sequences for t in s], device=weight.device)
            unique, inverse = torch.unique(ids, return_inverse=True)
            keys = F.normalize(projection(weight[unique].float()), dim=-1)
            lookup = torch.zeros_like(mask, dtype=torch.long)
            lookup[mask] = inverse
            sims = (keys @ query.T)[lookup[present]]
            valid = mask[present].unsqueeze(-1)
            maxima = sims.masked_fill(~valid, -2.0).amax(dim=1).clamp(min=-1.0)
            means = (sims * valid.float()).sum(dim=1) / valid.sum(dim=1).float()
            scores[present, 0] = (maxima * importance).sum(-1)
            scores[present, 1] = maxima.amax(-1)
            scores[present, 2] = (means * importance).sum(-1)
        return scores.unsqueeze(0), present.view(1, -1, 1).float()

    def forward(self, weight, prefix, text, context, kh, kg, pointer, scale):
        q = F.normalize(self.W_q(self.q_norm(prefix)), dim=-1)
        importance = self.q_imp(prefix).squeeze(-1).softmax(-1)
        own, has_own = self._branch_scores(weight, self.W_own, text, q, importance)
        ctx, has_ctx = self._branch_scores(weight, self.W_ctx, context, q, importance)
        w = self.li_weights
        delta = w[0] * own[..., 0] + w[1] * ctx[..., 0] + w[2] * own[..., 1] + w[3] * ctx[..., 1]
        if self.encoder is not None:
            normalized = (pointer / scale.clamp(min=1.0)).clamp(-5.0, 5.0).unsqueeze(-1)
            features = torch.cat([kh, kg, normalized, has_own, has_ctx, own, ctx], dim=-1)
            padding = torch.zeros_like(pointer, dtype=torch.bool)
            states = self.encoder(self.in_proj(features), src_key_padding_mask=padding)
            delta = delta + self.out_head(self.out_norm(states)).squeeze(-1)
        return delta


class DOMScoutV4(nn.Module):
    """Score graph slots relative to an absent target, independently per tile."""

    def __init__(self, hf, ck: dict):
        super().__init__()
        self.cfg = cfg = ck["cfg"]
        if cfg["aside_rotate"] or cfg["pointer_key"] != "both" or not cfg["use_lora"]:
            raise ValueError("Expected an unrotated Scout V4 pointer checkpoint")
        weight = hf.get_input_embeddings().weight
        rms = float(ck["state_dict"]["projector.x0_rms"])
        if not math.isclose(_embedding_rms(weight), rms, rel_tol=1e-3):
            raise ValueError("Backbone embedding scale does not match the scout checkpoint")
        hidden, width = weight.shape[1], cfg["d_g"]
        self.lm = _with_lora(hf.requires_grad_(False), cfg["lora_r"], cfg["lora_alpha"], cfg["lora_targets"])
        self.gnn = DOMTreeGNN(hidden, width, cfg["gnn_layers"], cfg["gnn_ffn_mult"])
        self.projector = ManifoldProjectorV4(hidden, width, cfg["gate_cap"])
        self.pointer = NormalizedPointerHeadV4(hidden, width, cfg)
        self.late_ranker = None
        if cfg["late_interact"] or cfg["bidir_layers"] > 0:
            self.late_ranker = LateInteractionBidirRanker(hidden, cfg)
        # Validate all trained tensors, including heads unused during retrieval.
        self.act_norm = RMSNorm(hidden)
        self.act_head = nn.Linear(hidden, 3)
        self.aux_goal_norm = RMSNorm(hidden)
        self.aux_goal = nn.Linear(hidden, width)
        self.aux_node = nn.Linear(width, width)
        _load_adapter(self, ck["state_dict"], weight.device)

    @torch.no_grad()
    def score(self, record: dict, tok) -> torch.Tensor:
        """Return FP32 CPU relevance logits in action index order."""
        emb = self.lm.get_input_embeddings()
        weight, device = emb.weight, emb.weight.device
        nodes = record["nodes"]
        order = act_node_order(record)
        if not order:
            return torch.empty(0, dtype=torch.float32)
        actions = torch.tensor([order], device=device)
        roles = torch.tensor([n["role_id"] for n in nodes], device=device, dtype=torch.long)
        flags = torch.tensor([n["flags"] for n in nodes], device=device, dtype=torch.float32)
        geom = torch.tensor([n["geom"] for n in nodes], device=device, dtype=torch.float32)
        edges = torch.tensor(record.get("edges", []), device=device, dtype=torch.long).reshape(-1, 3)

        def encode(value):
            return tok(value, add_special_tokens=False)["input_ids"]

        def tokenize(field, token_field, limit):
            if all(token_field in n for n in nodes):
                sequences = [n[token_field] for n in nodes]
            else:
                sequences = encode([n.get(field, "") for n in nodes])
            return [s[:limit] for s in sequences]

        text_limit, ctx_limit = self.cfg["max_text_toks"], self.cfg["max_ctx_toks"]
        text_ids = tokenize("text", "text_token_ids", text_limit)
        ctx_ids = tokenize("ctx_text", "ctx_token_ids", ctx_limit)
        with _autocast(weight):
            text = _pool_ids(weight, text_ids, text_limit)
            context = _pool_ids(weight, ctx_ids, ctx_limit)
        with torch.autocast(device.type, enabled=False):
            graph = self.gnn(text, roles, flags, geom, edges)[actions]
            slots = self.projector(text[actions], context[actions], graph)

        goal = tok.decode(encode(record["goal"])[:self.cfg["max_goal_toks"]])
        history = format_history(record.get("action_history", []), self.cfg["max_history"])
        prefix = encode(f"User goal: {goal}\nPrevious actions:\n{history}\n<advisor>")
        suffix = encode("</advisor>\nSelect the target element and action:")
        with _autocast(weight):
            sequence = torch.cat([
                emb(torch.tensor(prefix, device=device)),
                slots[0].to(weight.dtype),
                emb(torch.tensor(suffix, device=device)),
            ])
            hidden = self.lm.model(inputs_embeds=sequence.unsqueeze(0), use_cache=False).last_hidden_state
        with torch.autocast(device.type, enabled=False):
            states = hidden[:, len(prefix):len(prefix) + len(order)].float()
            pointer, absent, kh, kg, scale = self.pointer(hidden[:, -1].float(), states, graph)
            if self.late_ranker is not None:
                pointer = pointer + self.late_ranker(
                    weight, hidden[0, :len(prefix)].float(),
                    [text_ids[i] for i in order], [ctx_ids[i] for i in order], kh, kg, pointer, scale,
                )
            return (pointer - absent.unsqueeze(1))[0].cpu()

    def score_tiles(self, records, tok) -> tuple[list[dict], torch.Tensor]:
        """Merge in tile order, keeping the first occurrence of each known backend ID."""
        acts, scores, seen = [], [], set()
        for record in sorted(records, key=lambda r: int(r.get("tile_idx", 0))):
            logits = self.score(record, tok)
            for idx, node_idx in enumerate(act_node_order(record)):
                node = record["nodes"][node_idx]
                bid = node.get("backend_node_id")
                if bid is not None and bid != "":
                    if str(bid) in seen:
                        continue
                    seen.add(str(bid))
                acts.append(node)
                scores.append(logits[idx])
        return acts, torch.stack(scores) if scores else torch.empty(0, dtype=torch.float32)


def format_query(record: dict) -> str:
    goal = " ".join(str(record.get("goal", "")).split())[:220]
    history = record.get("action_history") or []
    query = f"Task: {goal}"
    if history:
        query += " | Previous: " + " ; ".join(" ".join(str(h).split())[:90] for h in history[-4:])
    return query


def format_control(node: dict) -> str:
    role = str(node.get("role") or "element").strip() or "element"
    own = " ".join(str(node.get("text") or "").split())[:120]
    ctx = " ".join(str(node.get("ctx_text") or "").split())
    if len(ctx) > 180:
        ctx = ctx[:85] + " ... " + ctx[-90:]
    flags = node.get("flags") or [0] * NUM_FLAGS
    if len(flags) >= 8:
        states = [label for label, active in (
            ("hidden", not flags[1]), ("disabled", not flags[2]), ("checked", flags[3]),
            ("selected", flags[4]), ("expanded", flags[5]), ("required", flags[7]),
        ) if active]
        if states:
            role += " [" + ",".join(states) + "]"
    return role + ": " + " | ".join(filter(None, (own, ctx)))


def _features(node, key, size):
    values = list(node.get(key) or [])[:size]
    return values + [0.0] * (size - len(values))


def _trim_ctx_tokens(ctx_ids, budget):
    if budget <= 0:
        return []
    if len(ctx_ids) <= budget:
        return ctx_ids
    head = budget // 2
    return ctx_ids[:head] + ctx_ids[-(budget - head):]


def _context_budgets(contexts, separator, remaining):
    """Share the spare tokens evenly, redistributing unused shares in candidate order."""
    needed = [len(ctx) + len(separator) if ctx else 0 for ctx in contexts]
    allocated = [0] * len(contexts)
    active = [i for i, n in enumerate(needed) if n]
    while remaining > 0 and active:
        share = max(1, remaining // len(active))
        for i in active:
            give = min(share, needed[i] - allocated[i], remaining)
            allocated[i] += give
            remaining -= give
        active = [i for i in active if allocated[i] < needed[i]]
    return [max(0, n - len(separator)) for n in allocated]


def build_zoom_sample(tok, goal, history, cand_acts, max_seq_toks=1536, max_pref_toks=192):
    """Reserve every slot before allocating spare tokens to local context."""
    def encode(text):
        return tok.encode(text, add_special_tokens=False)

    query = format_query({"goal": goal, "action_history": history})
    ids = encode(query + "\nControls:\n")[:max_pref_toks]
    suffix = encode("\nSelect target control:")
    sep, newline = encode(" | "), encode("\n")
    heads, contexts, flags, geom, roles = [], [], [], [], []
    for node in cand_acts:
        role = str(node.get("role") or "elem").strip()[:16]
        own = " ".join(str(node.get("text") or "").split())[:96]
        ctx = " ".join(str(node.get("ctx_text") or "").split())[:220]
        fl = _features(node, "flags", NUM_FLAGS)
        labels = [name for name, active in (
            ("hid", not fl[1]), ("dis", not fl[2]), ("chk", fl[3]), ("sel", fl[4]),
        ) if active]
        states = "[" + ",".join(labels) + "]" if labels else ""
        head = encode(f"{role}{states} {own}".strip())[:8]
        heads.append(head or encode(role or "elem")[:2])
        contexts.append(encode(ctx)[:32] if ctx else [])
        flags.append(fl)
        geom.append(_features(node, "geom", NUM_GEOM))
        roles.append(int(node.get("role_id", ROLE_TO_ID.get(role, 0))) % NUM_ROLES)

    count = len(heads)
    available = max(0, max_seq_toks - len(ids) - len(suffix))
    fixed = 1 + len(newline)
    if sum(map(len, heads)) + fixed * count > available and count:
        cap = max(2, available // count - fixed)
        heads = [head[:cap] for head in heads]
    remaining = available - sum(map(len, heads)) - fixed * count
    budgets = _context_budgets(contexts, sep, remaining)
    positions = []
    for head, ctx, budget in zip(heads, contexts, budgets):
        ids.extend(head)
        if budget:
            ids.extend(sep)
            ids.extend(_trim_ctx_tokens(ctx, budget))
        positions.append(len(ids))
        ids.append(-1)
        ids.extend(newline)
    ids.extend(suffix)
    return dict(token_ids=ids, slot_positions=positions, query_pos=len(ids) - 1,
                flags=flags, geom=geom, role_id=roles, n_cands=count)


class DOMZoomV6(nn.Module):
    """Read all candidates together with a learned slot following each label."""

    def __init__(self, hf, ck):
        super().__init__()
        self.cfg = cfg = ck["cfg"]
        self.lm = _with_lora(hf.requires_grad_(False), cfg["lora_r"], cfg["lora_alpha"],
                             ["q_proj", "k_proj", "v_proj", "o_proj"])
        weight = hf.get_input_embeddings().weight
        hidden = weight.shape[1]
        # Zoom uses the global embedding RMS computed in chunks to avoid a full FP32 copy.
        sq_sum = sum(float(block.detach().float().square().sum()) for block in weight.split(8192))
        self.register_buffer("x0_rms", torch.tensor(math.sqrt(sq_sum / max(1, weight.numel())), dtype=torch.float32))
        self.slot_embed = nn.Parameter(torch.empty(hidden))
        self.role_emb = nn.Embedding(NUM_ROLES, 24)
        self.struct_enc = nn.Sequential(
            nn.Linear(NUM_FLAGS + NUM_GEOM + 24, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, 128)
        )
        self.struct_to_hub = nn.Linear(128, hidden, bias=False)
        self.q_norm, self.k_norm = RMSNorm(hidden), RMSNorm(hidden)
        self.s_norm = nn.LayerNorm(128)
        self.W_q = nn.Linear(hidden, 384, bias=False)
        self.W_h = nn.Linear(hidden, 384, bias=False)
        self.W_s = nn.Linear(128, 384, bias=False)
        self.log_scale = nn.Parameter(torch.empty(()))
        self.absent_key = nn.Parameter(torch.empty(384))
        self.absent_bias = nn.Parameter(torch.empty(1))
        self.rank_enc = None
        if cfg["bidir_layers"] > 0:
            self.rank_in = nn.Sequential(nn.Linear(769, 384), nn.LayerNorm(384), nn.GELU())
            layer = nn.TransformerEncoderLayer(
                384, 6, 768, dropout=0.1, activation="gelu", batch_first=True, norm_first=True
            )
            self.rank_enc = nn.TransformerEncoder(layer, cfg["bidir_layers"], enable_nested_tensor=False)
            self.rank_norm = nn.LayerNorm(384)
            self.rank_head = nn.Linear(384, 1)
        self.act_norm = RMSNorm(hidden)
        self.act_head = nn.Linear(hidden, 3)
        _load_adapter(self, ck["state_dict"], weight.device)

    @torch.no_grad()
    def score(self, goal, action_history, cand_acts, tok, max_seq_toks=1536):
        """Return CPU FP32 relevance in candidate order and three action logits."""
        if not cand_acts:
            raise ValueError("Zoom requires at least one candidate")
        item = build_zoom_sample(tok, goal, action_history, cand_acts, max_seq_toks)
        emb = self.lm.get_input_embeddings()
        weight = emb.weight
        device = weight.device
        ids = torch.tensor(item["token_ids"], device=device).clamp_min(0)
        positions = torch.tensor(item["slot_positions"], device=device)
        with torch.autocast(device.type, enabled=False):
            flags = torch.tensor(item["flags"], device=device, dtype=torch.float32)
            geom = torch.tensor(item["geom"], device=device, dtype=torch.float32)
            roles = self.role_emb(torch.tensor(item["role_id"], device=device))
            features = self.struct_enc(torch.cat([flags, geom, roles], dim=-1))
            base = self.x0_rms * _unit_rms(self.slot_embed.unsqueeze(0))
            residual = self.x0_rms * _unit_rms(self.struct_to_hub(features))
            slots = self.x0_rms * _unit_rms(base + 0.05 * residual)
        with _autocast(weight):
            sequence = emb(ids)
            sequence[positions] = slots.to(weight.dtype)
            hidden = self.lm.model(inputs_embeds=sequence.unsqueeze(0), use_cache=False).last_hidden_state
        with torch.autocast(device.type, enabled=False):
            query = hidden[:, item["query_pos"]].float()
            q = F.normalize(self.W_q(self.q_norm(query)), dim=-1)
            kh = F.normalize(self.W_h(self.k_norm(hidden[:, positions].float())), dim=-1)
            ks = F.normalize(self.W_s(self.s_norm(features.unsqueeze(0))), dim=-1)
            keys = F.normalize(kh + 0.25 * ks, dim=-1)
            scale = self.log_scale.exp().clamp(max=50.0)
            pointer = scale * torch.einsum("bp,bmp->bm", q, keys)
            if self.rank_enc is not None:
                normalized = (pointer / scale.clamp(min=1.0)).clamp(-5.0, 5.0).unsqueeze(-1)
                inputs = self.rank_in(torch.cat([kh, ks, normalized], dim=-1))
                states = self.rank_enc(inputs, src_key_padding_mask=torch.zeros_like(pointer, dtype=torch.bool))
                pointer = pointer + self.rank_head(self.rank_norm(states)).squeeze(-1)
            absent = scale * (q @ F.normalize(self.absent_key, dim=-1)) + self.absent_bias
            actions = self.act_head(self.act_norm(query))
            return (pointer - absent.unsqueeze(1))[0].cpu(), actions[0].cpu()


class MiniLMCrossEncoder(nn.Module):
    """Score query/control pairs with the fine-tuned classifier and structural residual."""

    def __init__(self, backbone, ck, device="cpu", dtype=torch.float32):
        super().__init__()
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(backbone)
        self.encoder = AutoModelForSequenceClassification.from_pretrained(
            backbone, num_labels=1, use_safetensors=True
        )
        self.max_len = ck["cfg"]["max_len"]
        self.dtype = dtype
        self.role_emb = nn.Embedding(NUM_ROLES, 16)
        width = self.encoder.config.hidden_size + NUM_FLAGS + NUM_GEOM + 16
        self.struct_mlp = nn.Sequential(
            nn.Linear(width, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 1)
        )
        self.load_state_dict(ck["state_dict"], strict=True)
        self.to(device).requires_grad_(False).eval()

    @torch.no_grad()
    def score(self, goal, action_history, cand_acts, batch_size=64):
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("Expected a positive batch size")
        device = self.role_emb.weight.device
        query = format_query({"goal": goal, "action_history": action_history})
        controls = [format_control(node) for node in cand_acts]
        order = sorted(range(len(controls)), key=lambda i: len(controls[i]))
        scores = torch.empty(len(order), dtype=torch.float32)
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            nodes = [cand_acts[i] for i in indices]
            batch = self.tokenizer([query] * len(indices), [controls[i] for i in indices],
                                   padding=True, truncation=True, max_length=self.max_len, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in batch.items()}
            flags = torch.tensor([_features(n, "flags", NUM_FLAGS) for n in nodes], device=device, dtype=torch.float32)
            geom = torch.tensor([_features(n, "geom", NUM_GEOM) for n in nodes], device=device, dtype=torch.float32)
            roles = [int(n.get("role_id", ROLE_TO_ID.get(str(n.get("role", "other")), 0))) % NUM_ROLES
                     for n in nodes]
            with torch.autocast(device.type, dtype=self.dtype, enabled=self.dtype != torch.float32):
                out = self.encoder(**inputs, output_hidden_states=True)
                cls = out.hidden_states[-1][:, 0].float()
                features = torch.cat([cls, flags, geom, self.role_emb(torch.tensor(roles, device=device))], dim=-1)
                logits = out.logits.squeeze(-1).float() + self.struct_mlp(features).squeeze(-1)
            scores[indices] = logits.float().cpu()
        return scores
