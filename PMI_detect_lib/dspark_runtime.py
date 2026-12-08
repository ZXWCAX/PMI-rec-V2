# -*- coding: utf-8 -*-
"""Speculative decoding runtime for the DSpark draft head.

Matches the training script A6000_DSpark.py (checkpoint format
pmi_qwen35_dspark_single_v1). The draft predicts K candidates for positions
t+2..t+9 after the anchor in parallel and refines them sequentially with a
low-rank Markov head (chained greedy); a confidence head can truncate the
chain early by threshold. The target model verifies the prefix in a single
forward; on rejection the linear recurrent state is restored and the accepted
prefix replayed.

Registration example:

    from PMI_detect_lib import register_speculative_backend
    from PMI_detect_lib.dspark_runtime import DSparkSpeculativeDecoder
    register_speculative_backend(
        "dspark",
        lambda model, checkpoint, options: DSparkSpeculativeDecoder(
            model, checkpoint, options),
    )

Then set VLM_SPECULATIVE_METHOD = "dspark" and
SPECULATIVE_CHECKPOINT = ".../dspark_final.pt".
Use SPECULATIVE_OPTIONS = {"confidence_threshold": 0.5} to control truncation
(0 or missing = disabled; at least one candidate is always kept).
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

CHECKPOINT_FORMAT = "pmi_qwen35_dspark_single_v1"


# ---------------------------------------------------------------------------
# Model structure: keep in sync with A6000_DSpark.py (same state_dict names)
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


def _apply_rope(value, position_ids):
    head_dim = value.shape[-1]
    if head_dim % 2:
        raise ValueError("RoPE 要求 head_dim 为偶数。")
    inv_freq = 1.0 / (
        10000 ** (
            torch.arange(0, head_dim, 2, device=value.device, dtype=torch.float32)
            / head_dim
        )
    )
    frequencies = position_ids.float().unsqueeze(-1) * inv_freq
    frequencies = torch.cat((frequencies, frequencies), dim=-1)
    cos = frequencies.cos().to(value.dtype).unsqueeze(2)
    sin = frequencies.sin().to(value.dtype).unsqueeze(2)
    rotated = torch.cat((-value[..., head_dim // 2:], value[..., :head_dim // 2]), dim=-1)
    return value * cos + rotated * sin


class DSparkAttention(nn.Module):
    """Causal injection of the target prefix + bidirectional attention within a block."""

    def __init__(self, hidden_size: int, num_heads: int, norm_eps: float = 1e-6):
        super().__init__()
        if hidden_size % num_heads:
            raise ValueError("hidden_size 必须能被 draft-num-heads 整除。")
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.head_dim = self.hidden_size // self.num_heads
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, norm_eps)
        self.k_norm = RMSNorm(self.head_dim, norm_eps)

    def forward(self, hidden, target_context, context_positions, draft_positions, attention_mask):
        batch, query_length, _ = hidden.shape
        context_length = target_context.shape[1]
        query = self.q_norm(self.q_proj(hidden).view(
            batch, query_length, self.num_heads, self.head_dim,
        ))
        key_context = self.k_proj(target_context).view(
            batch, context_length, self.num_heads, self.head_dim,
        )
        key_draft = self.k_proj(hidden).view(
            batch, query_length, self.num_heads, self.head_dim,
        )
        value_context = self.v_proj(target_context).view(
            batch, context_length, self.num_heads, self.head_dim,
        )
        value_draft = self.v_proj(hidden).view(
            batch, query_length, self.num_heads, self.head_dim,
        )
        query = _apply_rope(query, draft_positions).transpose(1, 2)
        key_context = _apply_rope(key_context, context_positions)
        key_draft = _apply_rope(key_draft, draft_positions)
        keys = self.k_norm(torch.cat((key_context, key_draft), dim=1)).transpose(1, 2)
        values = torch.cat((value_context, value_draft), dim=1).transpose(1, 2)
        output = F.scaled_dot_product_attention(
            query, keys, values, attn_mask=attention_mask, dropout_p=0.0,
        )
        output = output.transpose(1, 2).contiguous().view(
            batch, query_length, self.hidden_size,
        )
        return self.o_proj(output)


class DSparkDecoderLayer(nn.Module):
    def __init__(self, hidden_size, num_heads, intermediate_size, norm_eps=1e-6):
        super().__init__()
        self.input_norm = RMSNorm(hidden_size, norm_eps)
        self.attention = DSparkAttention(hidden_size, num_heads, norm_eps)
        self.post_attention_norm = RMSNorm(hidden_size, norm_eps)
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, hidden, target_context, context_positions, draft_positions, attention_mask):
        residual = hidden
        attention = self.attention(
            self.input_norm(hidden), target_context, context_positions,
            draft_positions, attention_mask,
        )
        hidden = residual + attention
        normed = self.post_attention_norm(hidden)
        mlp = self.down_proj(F.silu(self.gate_proj(normed)) * self.up_proj(normed))
        return hidden + mlp


class MarkovHead(nn.Module):
    """Low-rank first-order transition bias: the product of B=V×r and r×V."""

    def __init__(self, vocab_size: int, rank: int):
        super().__init__()
        self.w1 = nn.Embedding(vocab_size, rank)
        self.w2 = nn.Linear(rank, vocab_size, bias=False)

    def previous_embeddings(self, token_ids):
        return self.w1(token_ids.long())

    def forward(self, base_logits, previous_ids):
        return base_logits + self.w2(self.previous_embeddings(previous_ids)).float()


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


class DSparkDraftModel(nn.Module):
    """Parallel DFlash-style backbone + Markov sequential refinement +
    confidence head (inference only)."""

    def __init__(
        self,
        target_model,
        feature_layers="auto",
        num_layers: int = 2,
        num_heads: int = 0,
        intermediate_size: int = 0,
        markov_rank: int = 256,
        block_size: int = 8,
        mask_token_id: int = 151669,
        draft_dtype=torch.bfloat16,
    ):
        super().__init__()
        self.hidden_size = _get_hidden_size(target_model)
        text_config = getattr(target_model.config, "text_config", target_model.config)
        self.num_heads = int(num_heads or getattr(text_config, "num_attention_heads", 0))
        self.intermediate_size = int(
            intermediate_size or getattr(text_config, "intermediate_size", 0)
        )
        if self.num_heads < 1 or self.intermediate_size < 1:
            raise ValueError("无法确定草稿头数或 MLP 宽度，请显式配置。")
        self.feature_layers = feature_layers
        self.resolved_feature_layers = None
        self.num_layers = int(num_layers)
        self.block_size = int(block_size)
        self.mask_token_id = int(mask_token_id)
        self.markov_rank = int(markov_rank)
        self.context_projection = nn.Linear(5 * self.hidden_size, self.hidden_size, bias=False)
        norm_eps = float(getattr(text_config, "rms_norm_eps", 1e-6))
        self.context_norm = RMSNorm(self.hidden_size, norm_eps)
        self.layers = nn.ModuleList([
            DSparkDecoderLayer(
                self.hidden_size, self.num_heads, self.intermediate_size, norm_eps,
            ) for _ in range(self.num_layers)
        ])
        self.norm = RMSNorm(self.hidden_size, norm_eps)
        self.embed_tokens = target_model.get_input_embeddings()
        self.lm_head = _get_output_layer(target_model)
        vocab_size = int(self.embed_tokens.weight.shape[0])
        if not 0 <= self.mask_token_id < vocab_size:
            raise ValueError(f"mask_token_id 必须在 0～{vocab_size - 1} 内。")
        self.markov = MarkovHead(vocab_size, self.markov_rank)
        self.confidence_projection = nn.Linear(self.hidden_size + self.markov_rank, 1)
        for module in (
            self.context_projection, self.context_norm, self.layers, self.norm,
            self.markov, self.confidence_projection,
        ):
            module.to(dtype=draft_dtype)
        for parameter in self.embed_tokens.parameters():
            parameter.requires_grad_(False)
        for parameter in self.lm_head.parameters():
            parameter.requires_grad_(False)


# ---------------------------------------------------------------------------
# Checkpoint loading
# ---------------------------------------------------------------------------

def load_dspark_checkpoint(path, model):
    """Load only the DSpark trainable parameters; the draft head is moved to
    the target model's device."""
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict) or checkpoint.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"不是本工程兼容的 DSpark 检查点：{path}")
    metadata = checkpoint["metadata"]
    required = (
        "num_layers", "num_heads", "intermediate_size", "markov_rank",
        "block_size", "mask_token_id",
    )
    missing = [key for key in required if key not in metadata]
    if missing:
        raise ValueError(f"DSpark metadata 缺少字段: {missing}")

    draft = DSparkDraftModel(
        model,
        feature_layers=metadata.get("resolved_feature_layers") or metadata["feature_layers"],
        num_layers=int(metadata["num_layers"]),
        num_heads=int(metadata["num_heads"]),
        intermediate_size=int(metadata["intermediate_size"]),
        markov_rank=int(metadata["markov_rank"]),
        block_size=int(metadata["block_size"]),
        mask_token_id=int(metadata["mask_token_id"]),
        draft_dtype=resolve_dtype(metadata.get("draft_dtype", "bfloat16")),
    ).to(_get_output_layer(model).weight.device)
    incompatible = draft.load_state_dict(checkpoint["trainable_state"], strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(f"DSpark 检查点含未知参数: {incompatible.unexpected_keys}")
    frozen_names = {"embed_tokens.weight", "lm_head.weight"}
    unexpected_missing = [
        key for key in incompatible.missing_keys if key not in frozen_names
    ]
    if unexpected_missing:
        raise ValueError(f"DSpark 检查点缺少参数: {unexpected_missing}")
    draft.resolved_feature_layers = metadata.get("resolved_feature_layers")
    draft.eval()
    return draft, metadata


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def _resolve_layers(draft, states):
    """Resolve target feature layer indices; auto matches the training script:
    1st, 1/4, 1/2, 3/4 and the last layer."""
    indices = draft.resolved_feature_layers
    if indices is None:
        count = len(states) - 1
        if count < 1:
            raise MedusaCompatibilityError("目标模型没有可用 Decoder Hidden State。")
        indices = (
            1,
            max(1, count // 4),
            max(1, count // 2),
            max(1, (3 * count) // 4),
            count,
        )
        draft.resolved_feature_layers = list(indices)
    return [int(index) for index in indices]


def _build_fused(draft, outputs):
    """Concatenate the target feature layers, returning every position visible
    to the current forward.

    Some models truncate hidden_states to the last few positions when
    logits_to_keep is passed; callers use "the last K new positions", which
    works for both the truncated and untruncated behaviors.
    """
    states = getattr(outputs, "hidden_states", None)
    if not states:
        raise MedusaCompatibilityError("目标模型未返回 hidden_states")
    selected = [states[index] for index in _resolve_layers(draft, states)]
    shapes = {tuple(value.shape) for value in selected}
    if len(shapes) != 1:
        raise MedusaCompatibilityError(f"目标特征形状不一致：{shapes}")
    return torch.cat(selected, dim=-1)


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

def _propose(draft, features_full, past_length, base_token_id, limit,
             confidence_threshold, eos_values):
    """Parallel block forward + Markov chained refinement + confidence truncation.

    Returns (candidate list including base, draft count before truncation);
    confidence truncation only shortens the chain and never changes any
    candidate token (greedy semantics unchanged).
    """
    device = features_full.device
    sequence_length = features_full.shape[1]
    anchor = int(past_length)
    count = max(1, min(int(draft.block_size), int(limit)))

    noise_ids = torch.full(
        (1, count), draft.mask_token_id, dtype=torch.long, device=device,
    )
    noise_ids[0, 0] = int(base_token_id)
    embeddings = F.embedding(noise_ids, draft.embed_tokens.weight)
    draft_dtype = draft.context_projection.weight.dtype
    hidden = embeddings.to(draft_dtype)
    context = draft.context_norm(
        draft.context_projection(features_full.to(draft_dtype)),
    )
    context_positions = torch.arange(sequence_length, device=device).unsqueeze(0)
    draft_positions = (
        anchor + torch.arange(count, device=device)
    ).view(1, -1)

    # The context may only see positions before the anchor; bidirectional
    # within the block, isolated between blocks (a single block = fully bidirectional).
    context_allowed = (
        torch.arange(sequence_length, device=device).view(1, 1, -1) < anchor
    ).expand(1, count, sequence_length)
    block_allowed = torch.ones(
        count, count, dtype=torch.bool, device=device,
    ).unsqueeze(0)
    full_mask = torch.cat(
        (context_allowed, block_allowed), dim=-1,
    ).view(1, 1, count, sequence_length + count)

    for layer in draft.layers:
        hidden = layer(hidden, context, context_positions, draft_positions, full_mask)
    hidden = draft.norm(hidden)
    base_logits = F.linear(
        hidden.to(draft.lm_head.weight.dtype),
        draft.lm_head.weight, draft.lm_head.bias,
    ).float()

    # Markov sequential refinement: candidate k is biased by candidate k-1 (chained).
    previous_embeddings = draft.markov.previous_embeddings(
        torch.tensor([[int(base_token_id)]], dtype=torch.long, device=device),
    )
    drafted = []
    confidences = []
    for index in range(count):
        markov_bias = draft.markov.w2(previous_embeddings[0, 0]).float()
        logits = base_logits[0, index] + markov_bias
        token = int(logits.argmax(dim=-1).item())
        confidence_input = torch.cat([
            hidden[0, index],
            previous_embeddings[0, 0].to(hidden.dtype),
        ], dim=-1)
        confidence = float(
            torch.sigmoid(
                draft.confidence_projection(confidence_input).float(),
            ).item(),
        )
        drafted.append(token)
        confidences.append(confidence)
        previous_embeddings = draft.markov.previous_embeddings(
            torch.tensor([[token]], dtype=torch.long, device=device),
        )
        if token in eos_values:
            break

    proposed_count = len(drafted)
    if confidence_threshold > 0:
        # Truncate at the first low-confidence position; the rest of the chain
        # is likely wrong too. Always keep at least one candidate.
        cut = None
        for index, confidence in enumerate(confidences):
            if confidence < confidence_threshold:
                cut = index
                break
        if cut is not None:
            drafted = drafted[:max(cut, 1)]

    return [int(base_token_id)] + drafted, proposed_count


def speculative_generate(model, draft, inputs, max_new_tokens=10240,
                         eos_token_id=None, max_draft_tokens=0,
                         confidence_threshold=0.0):
    """Return (token id list, stats); every cycle commits at least one token
    from the target model.

    Feature maintenance: the real model may truncate hidden_states to the last
    K positions when logits_to_keep is passed (Medusa only uses the last
    position and is unaffected; DSpark needs full-sequence features for
    context injection). Prefill therefore requests full logits to capture
    full-sequence features; each verification cycle then only appends the K
    new positions incrementally, features of rejected positions are dropped,
    and rollback replays do not recompute features.
    """
    max_new_tokens = int(max_new_tokens)
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens 至少为 1")
    if int(inputs["input_ids"].shape[0]) != 1:
        raise MedusaCompatibilityError("当前 DSpark 运行时仅支持 batch=1")
    eos_values = set(
        eos_token_id if isinstance(eos_token_id, (list, tuple, set))
        else ([] if eos_token_id is None else [eos_token_id])
    )
    draft_limit = int(max_draft_tokens) or int(draft.block_size)
    if draft_limit < 1 or draft_limit > int(draft.block_size):
        raise ValueError(
            f"max_draft_tokens 必须在 1～{draft.block_size} 内；0 表示全部候选"
        )
    confidence_threshold = float(confidence_threshold)
    if not 0.0 <= confidence_threshold < 1.0:
        raise ValueError("confidence_threshold 必须位于 [0, 1)；0 表示禁用截断")
    input_device = inputs["input_ids"].device
    generated = []
    proposed = accepted = verification_cycles = 0
    target_forward_calls = replay_forward_calls = 0
    committed_in_cycles = 0
    truncated_by_confidence = 0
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
            if base_token_id in eos_values or remaining == 1:
                break

            draft_started = time.perf_counter()
            candidate_ids, proposed_count = _propose(
                draft, features_full, past_length, base_token_id,
                min(draft_limit, remaining - 1),
                confidence_threshold, eos_values,
            )
            draft_seconds += time.perf_counter() - draft_started
            proposed += proposed_count
            if len(candidate_ids) - 1 < proposed_count:
                truncated_by_confidence += 1

            # Snapshot the fixed-size linear recurrent state; KV/conv state is
            # rolled back with crop.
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
            committed_in_cycles += accepted_count
            # Features of the accepted prefix match the real prefix; append
            # them incrementally without waiting for the replay.
            features_full = torch.cat(
                [features_full, fused_new[:, :accepted_count]], dim=1,
            )
            next_logits = verification_logits[0, accepted_count - 1].clone()

            if accepted_count < candidate_count:
                rollback_started = time.perf_counter()
                # LinearAttentionLayer only accepts negative counts: drop every
                # candidate verified this cycle.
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
        "decoding_strategy": "dspark",
        "generate_seconds": round(generate_seconds, 6),
        "prefill_seconds": round(prefill_seconds, 6),
        "decode_seconds": round(decode_seconds, 6),
        "draft_seconds": round(draft_seconds, 6),
        "verification_seconds": round(verification_seconds, 6),
        "rollback_seconds": round(rollback_seconds, 6),
        "max_draft_tokens": draft_limit,
        "confidence_threshold": confidence_threshold,
        "confidence_truncated_cycles": truncated_by_confidence,
        "block_size": int(draft.block_size),
        "markov_rank": int(draft.markov_rank),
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


class DSparkSpeculativeDecoder(SpeculativeDecoder):
    """Unified backend wrapper.

    options:
    - max_draft_tokens: candidate cap (default: use the full block_size);
    - confidence_threshold: confidence truncation threshold in [0,1), 0=disabled.
    """

    method_name = "dspark"

    def __init__(self, model, checkpoint, options=None):
        options = dict(options or {})
        self.draft, self.metadata = load_dspark_checkpoint(checkpoint, model)
        self.max_draft_tokens = int(options.get("max_draft_tokens", 0) or 0)
        if self.max_draft_tokens < 0:
            raise ValueError("max_draft_tokens 不能为负；0 表示使用全部候选")
        self.confidence_threshold = float(options.get("confidence_threshold", 0.0))
        if not 0.0 <= self.confidence_threshold < 1.0:
            raise ValueError("confidence_threshold 必须位于 [0, 1)")

    @property
    def available_heads(self):
        return int(self.draft.block_size)

    @property
    def active_heads(self):
        return int(self.max_draft_tokens or self.draft.block_size)

    def generate(self, model, inputs, max_new_tokens, eos_token_id=None):
        generated, stats = speculative_generate(
            model, self.draft, inputs,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
            max_draft_tokens=self.max_draft_tokens,
            confidence_threshold=self.confidence_threshold,
        )
        stats["speculative_method"] = self.method_name
        return generated, stats
