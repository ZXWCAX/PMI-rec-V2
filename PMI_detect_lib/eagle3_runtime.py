# -*- coding: utf-8 -*-
"""Speculative decoding runtime for the EAGLE3 drafter.

Matches the training script A6000_EAGLE3.py (checkpoint format
pmi_qwen35_eagle3_single_v1). The draft is a single-layer structure advanced
step by step per the training convention: step k takes (target feature, latest
token) as the query, the original context key/value stays fixed, and the
key/value of past steps is injected diagonally; each step greedily emits one
candidate, and once the chain is full the target model verifies it in a single
forward. On rejection the linear recurrent state is restored and the accepted
prefix replayed.

Compared with training's multi-step full-sequence forward, this runtime only
updates the last position step by step and snapshots the current features as
context key/value — consistent with the official EAGLE-family inference
implementations and leaving the target model's greedy semantics unchanged.

Registration example:

    from PMI_detect_lib import register_speculative_backend
    from PMI_detect_lib.eagle3_runtime import Eagle3SpeculativeDecoder
    register_speculative_backend(
        "eagle3",
        lambda model, checkpoint, options: Eagle3SpeculativeDecoder(
            model, checkpoint, options),
    )

Then set VLM_SPECULATIVE_METHOD = "eagle3" and
SPECULATIVE_CHECKPOINT = ".../eagle3_final.pt".
Use SPECULATIVE_OPTIONS = {"ttt_steps": 8} to override the checkpoint's step limit.
"""

import math
import time

import torch
import torch.nn.functional as F
from torch import nn

try:
    from .speculative_decoding import SpeculativeDecoder
    from . import medusa_runtime as _shared
except ImportError:
    from speculative_decoding import SpeculativeDecoder
    import medusa_runtime as _shared

MedusaCompatibilityError = _shared.MedusaCompatibilityError
forward_target = _shared.forward_target
extract_hidden_and_logits = _shared.extract_hidden_and_logits
clone_model_inputs = _shared.clone_model_inputs
_validate_dynamic_cache = _shared._validate_dynamic_cache
_snapshot_recurrent_states = _shared._snapshot_recurrent_states
_restore_recurrent_states = _shared._restore_recurrent_states
_synchronize = _shared._synchronize
_step_inputs = _shared._step_inputs
resolve_dtype = _shared.resolve_dtype

CHECKPOINT_FORMAT = "pmi_qwen35_eagle3_single_v1"


# ---------------------------------------------------------------------------
# Model structure: keep in sync with A6000_EAGLE3.py (same state_dict names)
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = float(eps)

    def forward(self, hidden):
        input_dtype = hidden.dtype
        normalized = hidden.float()
        normalized = normalized * torch.rsqrt(
            normalized.pow(2).mean(dim=-1, keepdim=True) + self.eps
        )
        return (self.weight.float() * normalized).to(input_dtype)


def _apply_rope(value, position_ids, round_index: int):
    """value: [B, L, heads, head_dim]."""
    head_dim = value.shape[-1]
    if head_dim % 2:
        raise ValueError("RoPE 要求 head_dim 为偶数。")
    inv_freq = 1.0 / (
        10000 ** (
            torch.arange(0, head_dim, 2, device=value.device, dtype=torch.float32)
            / head_dim
        )
    )
    frequencies = (position_ids + int(round_index)).float().unsqueeze(-1) * inv_freq
    frequencies = torch.cat((frequencies, frequencies), dim=-1)
    cos = frequencies.cos().to(value.dtype).unsqueeze(2)
    sin = frequencies.sin().to(value.dtype).unsqueeze(2)
    rotated = torch.cat((-value[..., head_dim // 2:], value[..., : head_dim // 2]), dim=-1)
    return value * cos + rotated * sin


class Eagle3Attention(nn.Module):
    """Original-context attention + per-round diagonal attention."""

    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        if hidden_size % num_heads:
            raise ValueError("hidden_size 必须能被 draft-num-heads 整除。")
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.head_dim = self.hidden_size // self.num_heads
        self.q_proj = nn.Linear(2 * self.hidden_size, self.hidden_size, bias=False)
        self.k_proj = nn.Linear(2 * self.hidden_size, self.hidden_size, bias=False)
        self.v_proj = nn.Linear(2 * self.hidden_size, self.hidden_size, bias=False)
        self.o_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)


class Eagle3DecoderLayer(nn.Module):
    def __init__(self, hidden_size, num_heads, intermediate_size, norm_eps=1e-6):
        super().__init__()
        self.feature_norm = RMSNorm(hidden_size, norm_eps)
        self.embedding_norm = RMSNorm(hidden_size, norm_eps)
        self.attention = Eagle3Attention(hidden_size, num_heads)
        self.post_attention_norm = RMSNorm(hidden_size, norm_eps)
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)


def _get_output_layer(model):
    layer = model.get_output_embeddings()
    if layer is None:
        raise MedusaCompatibilityError("目标模型没有 LM 输出层")
    return layer


def _get_hidden_size(model):
    config = model.config
    for owner in (
        config, getattr(config, "text_config", None),
        getattr(config, "language_config", None),
    ):
        if owner is not None and hasattr(owner, "hidden_size"):
            return int(owner.hidden_size)
    return int(_get_output_layer(model).weight.shape[1])


class Eagle3DraftModel(nn.Module):
    """EAGLE3 core drafter (inference only); the target embedding and LM head
    are shared and frozen."""

    def __init__(
        self,
        target_model,
        feature_layers="auto",
        num_heads: int = 0,
        intermediate_size: int = 0,
        draft_dtype=torch.bfloat16,
    ):
        super().__init__()
        self.hidden_size = _get_hidden_size(target_model)
        text_config = getattr(target_model.config, "text_config", target_model.config)
        self.num_heads = int(num_heads or getattr(text_config, "num_attention_heads", 0))
        if self.num_heads < 1:
            raise ValueError("无法自动确定草稿注意力头数，请设置 num_heads。")
        self.intermediate_size = int(
            intermediate_size or getattr(text_config, "intermediate_size", 0)
        )
        if self.intermediate_size < 1:
            raise ValueError("无法自动确定 MLP 宽度，请设置 intermediate_size。")
        self.feature_layers = feature_layers
        self.resolved_feature_layers = None
        self.feature_fusion = nn.Linear(3 * self.hidden_size, self.hidden_size, bias=False)
        self.layer = Eagle3DecoderLayer(
            self.hidden_size,
            self.num_heads,
            self.intermediate_size,
            norm_eps=float(getattr(text_config, "rms_norm_eps", 1e-6)),
        )
        self.norm = RMSNorm(
            self.hidden_size, float(getattr(text_config, "rms_norm_eps", 1e-6)),
        )
        self.embed_tokens = target_model.get_input_embeddings()
        self.lm_head = _get_output_layer(target_model)
        if self.embed_tokens.weight.shape[1] != self.hidden_size:
            raise ValueError("目标 Token Embedding 与文本隐藏层维度不一致。")
        if self.lm_head.weight.shape[1] != self.hidden_size:
            raise ValueError("目标 LM Head 与文本隐藏层维度不一致。")
        for module in (self.feature_fusion, self.layer, self.norm):
            module.to(dtype=draft_dtype)
        for parameter in self.embed_tokens.parameters():
            parameter.requires_grad_(False)
        for parameter in self.lm_head.parameters():
            parameter.requires_grad_(False)

    def fuse_target_features(self, target_features):
        weight = self.feature_fusion.weight
        return self.feature_fusion(target_features.to(dtype=weight.dtype))


# ---------------------------------------------------------------------------
# Checkpoint loading
# ---------------------------------------------------------------------------

def load_eagle3_checkpoint(path, model):
    """Load only the EAGLE3 trainable parameters; the draft head is moved to
    the target model's device."""
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict) or checkpoint.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"不是本工程兼容的 EAGLE3 检查点：{path}")
    metadata = checkpoint["metadata"]
    required = ("num_heads", "intermediate_size")
    missing = [key for key in required if key not in metadata]
    if missing:
        raise ValueError(f"EAGLE3 metadata 缺少字段: {missing}")

    draft = Eagle3DraftModel(
        model,
        feature_layers=metadata.get("resolved_feature_layers") or metadata["feature_layers"],
        num_heads=int(metadata["num_heads"]),
        intermediate_size=int(metadata["intermediate_size"]),
        draft_dtype=resolve_dtype(metadata.get("draft_dtype", "bfloat16")),
    ).to(_get_output_layer(model).weight.device)
    incompatible = draft.load_state_dict(checkpoint["trainable_state"], strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(f"EAGLE3 检查点含未知参数: {incompatible.unexpected_keys}")
    frozen_names = {"embed_tokens.weight", "lm_head.weight"}
    unexpected_missing = [
        key for key in incompatible.missing_keys if key not in frozen_names
    ]
    if unexpected_missing:
        raise ValueError(f"EAGLE3 检查点缺少参数: {unexpected_missing}")
    draft.resolved_feature_layers = metadata.get("resolved_feature_layers")
    draft.eval()
    return draft, metadata


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def _resolve_layers(draft, states):
    """auto = 1/4, 1/2 and the last layer; matches the training script's
    resolve_feature_layers."""
    count = len(states) - 1
    if count < 1:
        raise MedusaCompatibilityError("目标模型没有可用 Decoder Hidden State。")
    if draft.resolved_feature_layers:
        return [int(index) for index in draft.resolved_feature_layers]
    spec = draft.feature_layers
    if spec in (None, "auto"):
        indices = [max(1, count // 4), max(1, count // 2), count]
    else:
        indices = [int(item) for item in str(spec).split(",")]
        if len(indices) != 3 or any(v < 0 or v > count for v in indices):
            raise ValueError(f"feature_layers 必须是 0～{count} 内的三个下标。")
    draft.resolved_feature_layers = indices
    return indices


def _build_fused(draft, outputs):
    """Concatenate and fuse the 3 target feature layers, returning every
    position visible to the current forward.

    Some models truncate hidden_states to the last few positions when
    logits_to_keep is passed; callers use "the last K new positions", which
    works for both the truncated and untruncated behaviors.
    """
    states = getattr(outputs, "hidden_states", None)
    if not states:
        raise MedusaCompatibilityError("目标模型未返回 hidden_states")
    indices = _resolve_layers(draft, states)
    selected = [states[index] for index in indices]
    shapes = {tuple(value.shape) for value in selected}
    if len(shapes) != 1:
        raise MedusaCompatibilityError(f"低／中／高层特征形状不一致：{shapes}")
    return draft.fuse_target_features(torch.cat(selected, dim=-1))


def _prefill_with_features(model, inputs):
    """Prefill: full-sequence multi-layer features are required, so
    logits_to_keep is not passed (some models would truncate hidden_states
    along with it); the last-position logits are taken from the full tensor."""
    kwargs = dict(inputs)
    kwargs.update({
        "output_hidden_states": True,
        "use_cache": True,
        "return_dict": True,
    })
    try:
        return model(**kwargs)
    except TypeError:
        kwargs["num_logits_to_keep"] = None
        try:
            return model(**kwargs)
        except TypeError:
            kwargs.pop("num_logits_to_keep")
            return model(**kwargs)

def _propose(draft, features_full, token_history, base_token_id, limit,
             eos_values):
    """Greedy multi-step candidate chain.

    features_full: [1, S, H], S = committed token count - 1 (training convention).
    token_history: all committed tokens (length S+1), the last one being base.
    Step 1 predicts t+2 from (last feature, base); later steps advance with
    the new candidates.
    """
    device = features_full.device
    sequence_length = features_full.shape[1]
    if sequence_length < 1:
        # A single-token context cannot form the training-aligned
        # (feature, token) sequence; skip drafting this cycle and only commit
        # the base token (the verification loop naturally supports K=1).
        return [int(base_token_id)]
    layer = draft.layer
    attention = layer.attention
    heads = attention.num_heads
    head_dim = attention.head_dim
    sqrt_head_dim = math.sqrt(head_dim)
    dtype = draft.feature_fusion.weight.dtype

    # Context key/value: in training k/v come from cat(token, feature) and
    # stay fixed afterwards, so they are computed once per propose call.
    context_tokens = torch.tensor(
        [token_history[1:sequence_length + 1]], dtype=torch.long, device=device,
    )
    context_embeddings = F.embedding(
        context_tokens, draft.embed_tokens.weight,
    ).to(dtype)
    # Training convention: token embeddings and features are normalized
    # separately inside the layer before attention.
    context_combined = torch.cat([
        layer.embedding_norm(context_embeddings),
        layer.feature_norm(features_full),
    ], dim=-1)
    context_positions = torch.arange(
        sequence_length, device=device,
    ).unsqueeze(0)
    base_key = attention.k_proj(context_combined).view(
        1, sequence_length, heads, head_dim,
    )
    base_key = _apply_rope(base_key, context_positions, 0).transpose(1, 2).contiguous()
    base_value = attention.v_proj(context_combined).view(
        1, sequence_length, heads, head_dim,
    ).transpose(1, 2).contiguous()

    # The query always sits at the last feature position; round_index offsets RoPE per step.
    query_position = torch.tensor([[sequence_length - 1]], device=device)
    feature_current = features_full[:, -1:, :]
    token_current = torch.tensor(
        [[int(base_token_id)]], dtype=torch.long, device=device,
    )
    # Diagonal cache: per the training convention, round-0 keys only serve as
    # base context and enter the cache from round 1 onwards.
    diagonal_keys = []
    diagonal_values = []
    drafted = []

    for round_index in range(int(limit)):
        normed_features = layer.feature_norm(feature_current)
        normed_embeddings = layer.embedding_norm(
            F.embedding(token_current, draft.embed_tokens.weight).to(dtype),
        )
        combined = torch.cat([normed_embeddings, normed_features], dim=-1)
        query = attention.q_proj(combined).view(1, 1, heads, head_dim)
        key = attention.k_proj(combined).view(1, 1, heads, head_dim)
        value = attention.v_proj(combined).view(1, 1, heads, head_dim)
        query = _apply_rope(query, query_position, round_index).transpose(1, 2)
        key = _apply_rope(key, query_position, round_index).transpose(1, 2)
        value = value.transpose(1, 2)

        # Causal attention over the original context (the query sits at the
        # last position, so the whole context is visible).
        scores = torch.matmul(query, base_key.transpose(2, 3)) / sqrt_head_dim
        # Diagonal attention over past rounds, per the training convention:
        # the round-0 key only serves as base context; from round 1 onwards
        # keys enter the diagonal cache and are fully visible to the query.
        if round_index >= 1:
            step_keys = diagonal_keys + [key]
            step_values = diagonal_values + [value]
        else:
            step_keys = []
            step_values = []
        for diagonal_key in step_keys:
            diagonal = (query * diagonal_key).sum(dim=-1, keepdim=True)
            scores = torch.cat((scores, diagonal / sqrt_head_dim), dim=-1)
        probabilities = F.softmax(scores.float(), dim=-1).to(query.dtype)
        output = torch.matmul(probabilities[..., :sequence_length], base_value)
        for index, previous_value in enumerate(step_values):
            diagonal_probability = probabilities[..., sequence_length + index]
            output = output + diagonal_probability.unsqueeze(-1) * previous_value
        output = output.transpose(1, 2).contiguous().view(1, 1, draft.hidden_size)
        feature_current = feature_current + attention.o_proj(output)

        normed = layer.post_attention_norm(feature_current)
        mlp = layer.down_proj(
            F.silu(layer.gate_proj(normed)) * layer.up_proj(normed),
        )
        feature_current = feature_current + mlp

        hidden = draft.norm(feature_current)
        logits = F.linear(
            hidden.to(draft.lm_head.weight.dtype),
            draft.lm_head.weight, draft.lm_head.bias,
        ).float()
        token = int(logits[0, 0].argmax(dim=-1).item())
        drafted.append(token)
        token_current = torch.tensor(
            [[token]], dtype=torch.long, device=device,
        )
        if round_index >= 1:
            diagonal_keys.append(key)
            diagonal_values.append(value)
        if token in eos_values:
            break

    return [int(base_token_id)] + drafted


def speculative_generate(model, draft, inputs, max_new_tokens=10240,
                         eos_token_id=None, ttt_steps=8, max_draft_tokens=0):
    """Return (token id list, stats); every cycle commits at least one token
    from the target model.

    Feature maintenance: the real model may truncate hidden_states to the last
    K positions when logits_to_keep is passed (Medusa only uses the last
    position and is unaffected; EAGLE3 needs full-sequence features as
    attention context). Prefill therefore requests full logits to capture
    full-sequence features; each verification cycle then only appends the K
    new positions incrementally, features of rejected positions are dropped,
    and rollback replays do not recompute features.
    """
    max_new_tokens = int(max_new_tokens)
    ttt_steps = int(ttt_steps)
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens 至少为 1")
    if ttt_steps < 1:
        raise ValueError("ttt_steps 必须大于等于 1")
    if int(inputs["input_ids"].shape[0]) != 1:
        raise MedusaCompatibilityError("当前 EAGLE3 运行时仅支持 batch=1")
    eos_values = set(
        eos_token_id if isinstance(eos_token_id, (list, tuple, set))
        else ([] if eos_token_id is None else [eos_token_id])
    )
    draft_limit = int(max_draft_tokens) or ttt_steps
    if draft_limit < 1:
        raise ValueError("max_draft_tokens 不能小于 1；0 表示沿用 ttt_steps")
    draft_limit = min(draft_limit, ttt_steps)
    input_device = inputs["input_ids"].device
    token_history = [int(token) for token in inputs["input_ids"][0].tolist()]
    generated = []
    proposed = accepted = verification_cycles = 0
    target_forward_calls = replay_forward_calls = 0
    committed_in_cycles = 0
    draft_seconds = verification_seconds = rollback_seconds = 0.0

    _synchronize(input_device)
    generate_started = time.perf_counter()
    with torch.no_grad():
        outputs = _prefill_with_features(model, clone_model_inputs(inputs))
        target_forward_calls += 1
        past = outputs.past_key_values
        _validate_dynamic_cache(model, past)
        past.activate_past_recording()
        hidden, base_logits = extract_hidden_and_logits(outputs, model)
        # Training convention: features = fused[:, :-1], token t+1 aligns with feature t.
        features_full = _build_fused(draft, outputs)
        next_logits = base_logits[0, -1].clone()
        past_length = int(inputs["input_ids"].shape[1])
        del outputs, hidden, base_logits
        _synchronize(input_device)
        prefill_seconds = time.perf_counter() - generate_started

        while len(generated) < max_new_tokens:
            remaining = max_new_tokens - len(generated)
            base_token_id = int(next_logits.argmax(dim=-1).item())
            generated.append(base_token_id)
            # The base token is newly committed this cycle and must join
            # token_history, keeping the training invariant
            # len(token_history) == len(features_full) + 1.
            token_history.append(base_token_id)
            if base_token_id in eos_values or remaining == 1:
                break

            draft_started = time.perf_counter()
            candidate_ids = _propose(
                draft, features_full, token_history, base_token_id,
                min(draft_limit, remaining - 1), eos_values,
            )
            draft_seconds += time.perf_counter() - draft_started
            proposed += len(candidate_ids) - 1

            recurrent_snapshot = _snapshot_recurrent_states(past)
            candidate_tensor = torch.tensor(
                candidate_ids, dtype=torch.long, device=input_device,
            ).view(1, -1)
            candidate_count = len(candidate_ids)
            verify_started = time.perf_counter()
            outputs = forward_target(
                model,
                _step_inputs(model, candidate_tensor, past, past_length),
                logits_to_keep=candidate_count,
            )
            target_forward_calls += 1
            verification_cycles += 1
            past = outputs.past_key_values
            hidden, verification_logits_all = extract_hidden_and_logits(
                outputs, model, required_logits=candidate_count,
            )
            # Keep only the verification window: some models ignore
            # logits_to_keep and return full logits; extract_hidden_and_logits
            # only validates shapes, so slice explicitly here.
            verification_logits = verification_logits_all[:, -candidate_count:, :]
            # hidden_states may be truncated to the K new positions: always
            # take the last K as the increment.
            fused_new = _build_fused(draft, outputs)[:, -candidate_count:]
            verification_seconds += time.perf_counter() - verify_started

            accepted_count = 1
            hit_accepted_eos = False
            for index in range(1, candidate_count):
                verified_id = int(
                    verification_logits[0, index - 1].argmax(dim=-1).item()
                )
                if verified_id != candidate_ids[index]:
                    break
                accepted_count += 1
                accepted += 1
                if candidate_ids[index] in eos_values:
                    hit_accepted_eos = True
                    break

            generated.extend(candidate_ids[1:accepted_count])
            token_history.extend(candidate_ids[1:accepted_count])
            committed_in_cycles += accepted_count
            # Features of the accepted prefix match the real prefix; append
            # them incrementally without waiting for the replay.
            features_full = torch.cat(
                [features_full, fused_new[:, :accepted_count]], dim=1,
            )
            next_logits = verification_logits[0, accepted_count - 1].clone()

            if accepted_count < candidate_count:
                rollback_started = time.perf_counter()
                past.crop(-candidate_count)
                _restore_recurrent_states(past, recurrent_snapshot)
                replay_tensor = candidate_tensor[:, :accepted_count]
                replay_outputs = forward_target(
                    model,
                    _step_inputs(model, replay_tensor, past, past_length),
                    logits_to_keep=1,
                )
                target_forward_calls += 1
                replay_forward_calls += 1
                past = replay_outputs.past_key_values
                replay_hidden, replay_logits = extract_hidden_and_logits(
                    replay_outputs, model,
                )
                next_logits = replay_logits[0, -1].clone()
                del replay_outputs, replay_hidden, replay_logits
                rollback_seconds += time.perf_counter() - rollback_started
            del recurrent_snapshot, outputs, hidden, verification_logits

            past_length += accepted_count
            if hit_accepted_eos:
                break

    _synchronize(input_device)
    generate_seconds = time.perf_counter() - generate_started
    decode_seconds = max(0.0, generate_seconds - prefill_seconds)
    stats = {
        "decoding_strategy": "eagle3",
        "generate_seconds": round(generate_seconds, 6),
        "prefill_seconds": round(prefill_seconds, 6),
        "decode_seconds": round(decode_seconds, 6),
        "draft_seconds": round(draft_seconds, 6),
        "verification_seconds": round(verification_seconds, 6),
        "rollback_seconds": round(rollback_seconds, 6),
        "max_draft_tokens": draft_limit,
        "ttt_steps": ttt_steps,
        "resolved_feature_layers": draft.resolved_feature_layers,
        "generated_tokens": len(generated),
        "tokens_per_second": (
            round(len(generated) / generate_seconds, 3)
            if generate_seconds > 0 else None
        ),
        "decode_tokens_per_second": (
            round(max(0, len(generated) - 1) / decode_seconds, 3)
            if decode_seconds > 0 and len(generated) > 1 else None
        ),
        "proposed_draft_tokens": proposed,
        "accepted_draft_tokens": accepted,
        "real_acceptance_rate": accepted / proposed if proposed else None,
        "verification_cycles": verification_cycles,
        "target_forward_calls": target_forward_calls,
        "replay_forward_calls": replay_forward_calls,
        "generated_tokens_per_verification": (
            committed_in_cycles / verification_cycles if verification_cycles else None
        ),
        "fallback_reason": None,
    }
    return generated, stats


class Eagle3SpeculativeDecoder(SpeculativeDecoder):
    """Unified backend wrapper.

    options:
    - ttt_steps: candidate step limit (default: the checkpoint metadata's
      ttt_steps, falling back to 8);
    - max_draft_tokens: further cap on candidates within those steps;
      0 = no extra limit.
    """

    method_name = "eagle3"

    def __init__(self, model, checkpoint, options=None):
        options = dict(options or {})
        self.draft, self.metadata = load_eagle3_checkpoint(checkpoint, model)
        self.ttt_steps = int(options.get("ttt_steps", 0) or self.metadata.get("ttt_steps", 8))
        if self.ttt_steps < 1:
            raise ValueError("ttt_steps 必须大于等于 1")
        self.max_draft_tokens = int(options.get("max_draft_tokens", 0) or 0)
        if self.max_draft_tokens < 0:
            raise ValueError("max_draft_tokens 不能为负；0 表示沿用 ttt_steps")

    @property
    def available_heads(self):
        return int(self.ttt_steps)

    @property
    def active_heads(self):
        return int(self.max_draft_tokens or self.ttt_steps)

    def generate(self, model, inputs, max_new_tokens, eos_token_id=None):
        generated, stats = speculative_generate(
            model, self.draft, inputs,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
            ttt_steps=self.ttt_steps,
            max_draft_tokens=self.max_draft_tokens,
        )
        stats["speculative_method"] = self.method_name
        return generated, stats
