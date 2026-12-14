"""Inference-only DOM pointer and exact-text reader on a shared frozen backbone."""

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
    if isinstance(module, DOMPortScout):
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
    ids, offsets = [], []
    for sequence in sequences:
        offsets.append(len(ids))
        ids.extend(sequence[:limit])
    if not ids:
        return weight.new_zeros((len(nodes), weight.shape[1]), dtype=torch.float32)
    tokens = torch.tensor(ids, device=weight.device)
    boundaries = torch.tensor([*offsets, len(ids)], device=weight.device)
    lengths = boundaries[1:] - boundaries[:-1]
    if weight.device.type == "mps":
        # Some MPS builds lack embedding_bag. Only gather the rows used by this DOM.
        rows = torch.arange(len(nodes), device=weight.device).repeat_interleave(lengths)
        sums = weight.new_zeros((len(nodes), weight.shape[1])).index_add(0, rows, weight[tokens])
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
