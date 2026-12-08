# -*- coding: utf-8 -*-
"""Lightweight Medusa heads matching the training project, plus Qwen3.5
hybrid-Cache speculative decoding.

Only batch=1 greedy decoding is supported. When candidates are rejected we do
not assume Cache.crop() can roll back the linear-attention recurrent state:
the pre-verification snapshot is restored first, then the accepted prefix is
replayed.
"""

import inspect
import time

import torch
import torch.nn.functional as F
from torch import nn

try:
    from .speculative_decoding import SpeculativeDecoder
except ImportError:
    from speculative_decoding import SpeculativeDecoder


class MedusaCompatibilityError(RuntimeError):
    """The current model or Cache cannot keep speculative decoding consistent."""


def resolve_dtype(name):
    try:
        return getattr(torch, str(name).lower())
    except AttributeError as exc:
        raise ValueError(f"不支持的 dtype: {name}") from exc


def get_output_layer(model):
    layer = model.get_output_embeddings()
    if layer is None:
        raise MedusaCompatibilityError("目标模型没有 LM 输出层")
    return layer


def get_hidden_size(model):
    config = model.config
    for owner in (
        config, getattr(config, "text_config", None),
        getattr(config, "language_config", None),
    ):
        if owner is not None and hasattr(owner, "hidden_size"):
            return int(owner.hidden_size)
    return int(get_output_layer(model).weight.shape[1])


class ResidualHeadBlock(nn.Module):
    def __init__(self, hidden_size, dtype=torch.float32):
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size).to(dtype=dtype)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, hidden):
        return hidden + F.silu(self.linear(hidden))


class FutureTokenHead(nn.Module):
    def __init__(self, hidden_size, vocab_size, base_output_layer,
                 num_layers=1, tie_output=True, head_dtype=torch.float32):
        super().__init__()
        self.blocks = nn.ModuleList([
            ResidualHeadBlock(hidden_size, dtype=head_dtype)
            for _ in range(num_layers)
        ])
        if tie_output:
            # Avoid allocating a full hidden_size x vocab_size copy on CPU first.
            self.output = nn.Linear(
                hidden_size, vocab_size, bias=False, device="meta",
            )
            self.output.weight = base_output_layer.weight
        else:
            self.output = nn.Linear(
                hidden_size, vocab_size, bias=False,
            ).to(dtype=head_dtype)
            with torch.no_grad():
                self.output.weight.copy_(base_output_layer.weight.to(head_dtype))

    def forward(self, hidden, token_ids=None):
        hidden = hidden.to(dtype=self.blocks[0].linear.weight.dtype)
        for block in self.blocks:
            hidden = block(hidden)
        weight = self.output.weight
        if token_ids is not None:
            # The draft only argmaxes over the candidate subset, so skip
            # projecting the full vocabulary.
            weight = weight[token_ids]
        return F.linear(
            hidden.to(dtype=weight.dtype), weight, self.output.bias,
        ).float()


class MedusaHeads(nn.Module):
    def __init__(self, model, num_heads=2, num_layers=1,
                 tie_output=True, head_dtype=torch.float32):
        super().__init__()
        output_layer = get_output_layer(model)
        vocab_size, hidden_size = output_layer.weight.shape
        if int(hidden_size) != get_hidden_size(model):
            raise MedusaCompatibilityError("LM Head 与文本隐藏层维度不一致")
        self.num_heads = int(num_heads)
        self.tie_output = bool(tie_output)
        self.heads = nn.ModuleList([
            FutureTokenHead(
                hidden_size, vocab_size, output_layer,
                num_layers=num_layers, tie_output=tie_output,
                head_dtype=head_dtype,
            )
            for _ in range(num_heads)
        ])

    def forward(self, hidden, token_ids=None, active_heads=None):
        selected = self.heads if active_heads is None else self.heads[:int(active_heads)]
        return [head(hidden, token_ids=token_ids) for head in selected]


def load_medusa_checkpoint(path, model):
    """Load only the extra heads; the original Qwen directory stays untouched."""
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict) or "trainable_state" not in checkpoint:
        raise ValueError("Medusa 检查点缺少 trainable_state")
    metadata = checkpoint.get("metadata") or {}
    required = ("num_heads", "num_layers", "tie_output")
    missing = [key for key in required if key not in metadata]
    if missing:
        raise ValueError(f"Medusa metadata 缺少字段: {missing}")

    output_device = get_output_layer(model).weight.device
    heads = MedusaHeads(
        model,
        num_heads=int(metadata["num_heads"]),
        num_layers=int(metadata["num_layers"]),
        tie_output=bool(metadata["tie_output"]),
        head_dtype=resolve_dtype(metadata.get("head_dtype", "float32")),
    ).to(output_device)
    incompatible = heads.load_state_dict(
        checkpoint["trainable_state"], strict=False,
    )
    if incompatible.unexpected_keys:
        raise ValueError(f"Medusa 检查点含未知参数: {incompatible.unexpected_keys}")
    unexpected_missing = [
        key for key in incompatible.missing_keys
        if not (metadata["tie_output"] and key.endswith("output.weight"))
    ]
    if unexpected_missing:
        raise ValueError(f"Medusa 检查点缺少参数: {unexpected_missing}")
    heads.eval()
    return heads, metadata


def clone_model_inputs(inputs):
    return {
        key: value.clone() if torch.is_tensor(value) else value
        for key, value in dict(inputs).items()
    }


def forward_target(model, inputs, logits_to_keep=1):
    kwargs = dict(inputs)
    kwargs.update({
        "output_hidden_states": True,
        "use_cache": True,
        "return_dict": True,
    })
    # Never retry blindly on TypeError: if the error happens inside the forward,
    # the Cache has already advanced.
    try:
        parameters = inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        parameters = {}
    if "logits_to_keep" in parameters:
        kwargs["logits_to_keep"] = int(logits_to_keep)
    elif "num_logits_to_keep" in parameters:
        kwargs["num_logits_to_keep"] = int(logits_to_keep)
    elif any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    ):
        kwargs["logits_to_keep"] = int(logits_to_keep)
    return model(**kwargs)


def extract_hidden_and_logits(outputs, model, required_logits=1):
    hidden_states = getattr(outputs, "hidden_states", None)
    if hidden_states:
        hidden = hidden_states[-1]
    elif hasattr(outputs, "last_hidden_state"):
        hidden = outputs.last_hidden_state
    else:
        raise MedusaCompatibilityError("目标模型未返回最后一层 hidden_states")
    logits = getattr(outputs, "logits", None)
    if logits is None:
        logits = get_output_layer(model)(hidden)
    if logits.ndim != 3 or logits.shape[1] < int(required_logits):
        raise MedusaCompatibilityError(
            f"需要至少 {required_logits} 个验证 logits，实际形状为 {tuple(logits.shape)}"
        )
    if not hasattr(outputs, "past_key_values"):
        raise MedusaCompatibilityError("目标模型未返回 past_key_values")
    return hidden, logits


def _validate_dynamic_cache(model, past):
    if past is None or not hasattr(past, "crop") or not hasattr(past, "layers"):
        raise MedusaCompatibilityError(
            "Medusa 需要支持 layers/crop 的 DynamicCache；请使用 Transformers 5.8.0"
        )
    if not callable(getattr(past, "activate_past_recording", None)):
        raise MedusaCompatibilityError(
            "Cache 缺少 activate_past_recording，无法安全回滚混合状态"
        )
    config = getattr(model, "config", None)
    text_config = getattr(config, "text_config", config)
    layer_types = getattr(text_config, "layer_types", None) or []
    if "linear_attention" in layer_types:
        recurrent_layers = [
            layer for layer in past.layers
            if isinstance(getattr(layer, "recurrent_states", None), dict)
        ]
        if not recurrent_layers:
            raise MedusaCompatibilityError("混合模型 Cache 中找不到 recurrent_states")


def _snapshot_recurrent_states(past):
    snapshots = []
    for index, layer in enumerate(past.layers):
        states = getattr(layer, "recurrent_states", None)
        if not isinstance(states, dict) or not states:
            continue
        saved = {}
        for key, value in states.items():
            if not torch.is_tensor(value):
                raise MedusaCompatibilityError(
                    f"第 {index} 层 recurrent_states[{key!r}] 不是 Tensor"
                )
            saved[key] = value.clone()
        snapshots.append((index, saved))
    return snapshots


def _restore_recurrent_states(past, snapshots):
    for index, saved in snapshots:
        states = past.layers[index].recurrent_states
        states.clear()
        states.update({key: value.clone() for key, value in saved.items()})


def _synchronize(device):
    if getattr(device, "type", None) == "cuda":
        torch.cuda.synchronize(device)


def _step_inputs(model, token_ids, past, past_length):
    device = token_ids.device
    count = int(token_ids.shape[1])
    # A batch=1 cache continuation has no padding, so do not pass a 2-D mask of
    # past+current length: Qwen3.5 linear attention would broadcast it against
    # the current-length hidden_states. Without it, standard attention builds
    # the causal mask from Cache/cache_position and GDN uses None.
    return {
        "input_ids": token_ids,
        "cache_position": torch.arange(
            past_length, past_length + count, dtype=torch.long, device=device,
        ),
        "past_key_values": past,
    }


def _resolve_active_heads(heads, active_heads):
    available = len(getattr(heads, "heads", ())) or int(getattr(heads, "num_heads", 0))
    if available < 1:
        raise MedusaCompatibilityError("Medusa 检查点没有可用附加头")
    requested = int(active_heads or 0)
    if requested < 0:
        raise ValueError("active_heads 不能小于 0；0 表示使用全部头")
    active = available if requested == 0 else requested
    if active > available:
        raise ValueError(f"active_heads={active} 超过检查点头数 {available}")
    return active, available


class _AdaptiveHeadTracker:
    """Dynamically disable deep Medusa heads by sliding-window acceptance rate.

    Per-head proposed/accepted counts are recorded after each verification
    cycle and evaluated every `window` cycles: the first head below the
    threshold caps the active count there (never below min_heads); every
    `probe_every` windows the active count may grow back by one so deep heads
    recover after the content distribution shifts. Acceptance is a chained
    prefix, so disabling deep heads just shortens the chain without affecting
    the shallow ones.
    """

    def __init__(self, available, initial, window=32, threshold=0.3,
                 min_heads=1, probe_every=4):
        if window < 1:
            raise ValueError("adaptive_window 必须大于 0")
        if not 0.0 < threshold <= 1.0:
            raise ValueError("adaptive_threshold 必须位于 (0, 1]")
        if min_heads < 1:
            raise ValueError("adaptive_min_heads 必须大于 0")
        if probe_every < 1:
            raise ValueError("adaptive_probe_every 必须大于 0")
        self.available = int(available)
        self.current = max(int(min_heads), min(int(initial), self.available))
        self.min_active = self.current
        self.window = int(window)
        self.threshold = float(threshold)
        self.min_heads = int(min_heads)
        self.probe_every = int(probe_every)
        # Skip pruning decisions on too few samples to avoid noise kills.
        self.min_samples = max(4, self.window // 4)
        self.p_proposed = [0] * self.available
        self.p_accepted = [0] * self.available
        self.cycles = 0
        self.windows = 0
        self.trims = 0

    def update(self, proposed_heads, accepted_heads):
        """Record one verification cycle: the first proposed_heads heads drafted,
        of which the first accepted_heads were accepted."""
        proposed_heads = max(0, min(int(proposed_heads), self.available))
        accepted_heads = max(0, min(int(accepted_heads), proposed_heads))
        for i in range(proposed_heads):
            self.p_proposed[i] += 1
            if i < accepted_heads:
                self.p_accepted[i] += 1
        self.cycles += 1
        if self.cycles >= self.window:
            self._evaluate()

    def _evaluate(self):
        self.windows += 1
        trim_at = None
        for i in range(self.min_heads, self.current):
            proposed = self.p_proposed[i]
            if proposed >= self.min_samples:
                if self.p_accepted[i] / proposed < self.threshold:
                    trim_at = i
                    break
        if trim_at is not None:
            self.current = max(self.min_heads, trim_at)
            self.trims += 1
            self.min_active = min(self.min_active, self.current)
        elif self.windows % self.probe_every == 0:
            # Tentatively grow back one head, leaving a recovery channel.
            self.current = min(self.available, self.current + 1)
        self.p_proposed = [0] * self.available
        self.p_accepted = [0] * self.available
        self.cycles = 0

    def acceptance_rates(self):
        return [
            round(accepted / proposed, 3) if proposed else None
            for proposed, accepted in zip(self.p_proposed, self.p_accepted)
        ]


def speculative_generate(model, heads, inputs, max_new_tokens=10240,
                         eos_token_id=None, draft_top_k=0, active_heads=0,
                         adaptive_heads=False, adaptive_window=32,
                         adaptive_threshold=0.3, adaptive_min_heads=1,
                         adaptive_probe_every=4):
    """Return (token id list, stats); every cycle commits at least one token
    from the base LM.

    With draft_top_k>0 the draft only predicts among the top-K tokens of the
    current target distribution; the target model still verifies the full
    vocabulary, so out-of-subset drafts only cause rejections and never change
    greedy semantics. active_heads=0 uses every head in the checkpoint; N>0
    computes only the first N consecutive heads. adaptive_heads=True enables
    adaptive pruning: deep heads are disabled based on their sliding-window
    acceptance rate to reduce partial rejections and rollback replays (greedy
    semantics unchanged; pruned heads simply stop proposing candidates).
    """
    max_new_tokens = int(max_new_tokens)
    draft_top_k = int(draft_top_k)
    active_head_count, available_head_count = _resolve_active_heads(
        heads, active_heads,
    )
    tracker = (
        _AdaptiveHeadTracker(
            available=available_head_count,
            initial=active_head_count,
            window=adaptive_window,
            threshold=adaptive_threshold,
            min_heads=adaptive_min_heads,
            probe_every=adaptive_probe_every,
        )
        if adaptive_heads else None
    )
    if draft_top_k < 0:
        raise ValueError("draft_top_k 不能小于 0")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens 至少为 1")
    if int(inputs["input_ids"].shape[0]) != 1:
        raise MedusaCompatibilityError("当前 Medusa 运行时仅支持 batch=1")
    eos_values = set(
        eos_token_id if isinstance(eos_token_id, (list, tuple, set))
        else ([] if eos_token_id is None else [eos_token_id])
    )
    input_device = inputs["input_ids"].device
    generated = []
    proposed = accepted = verification_cycles = 0
    target_forward_calls = replay_forward_calls = 0
    committed_in_cycles = 0
    draft_seconds = verification_seconds = rollback_seconds = 0.0

    _synchronize(input_device)
    generate_started = time.perf_counter()
    with torch.no_grad():
        outputs = forward_target(
            model, clone_model_inputs(inputs), logits_to_keep=1,
        )
        target_forward_calls += 1
        past = outputs.past_key_values
        _validate_dynamic_cache(model, past)
        # Enabling recording after prefill is enough: the first candidate update
        # captures the pre-verification state used by crop rollback. The
        # recurrent state is still restored separately below, since crop does
        # not rewind it automatically.
        past.activate_past_recording()
        hidden, base_logits = extract_hidden_and_logits(outputs, model)
        last_hidden = hidden[0, -1].clone()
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
            candidate_ids = [base_token_id]
            vocab_size = int(next_logits.shape[-1])
            active_draft_k = min(draft_top_k, vocab_size) if draft_top_k else vocab_size
            current_heads = (
                tracker.current if tracker is not None else active_head_count
            )
            if active_draft_k < vocab_size:
                draft_token_ids = torch.topk(
                    next_logits, k=active_draft_k, dim=-1,
                ).indices
                future_logits = heads(
                    last_hidden.view(1, 1, -1), token_ids=draft_token_ids,
                    active_heads=current_heads,
                )
            else:
                draft_token_ids = None
                future_logits = heads(
                    last_hidden.view(1, 1, -1), active_heads=current_heads,
                )
            hit_draft_eos = False
            for logits in future_logits:
                draft_index = int(logits[0, -1].argmax(dim=-1).item())
                token_id = (
                    int(draft_token_ids[draft_index].item())
                    if draft_token_ids is not None else draft_index
                )
                candidate_ids.append(token_id)
                if token_id in eos_values or len(candidate_ids) >= remaining:
                    hit_draft_eos = token_id in eos_values
                    break
            draft_seconds += time.perf_counter() - draft_started
            proposed += len(candidate_ids) - 1

            # The snapshot only holds the fixed-size linear recurrent state;
            # KV/convolution state is rolled back with crop.
            recurrent_snapshot = _snapshot_recurrent_states(past)
            candidate_tensor = torch.tensor(
                candidate_ids, dtype=torch.long, device=input_device,
            ).view(1, -1)
            candidate_count = len(candidate_ids)
            verification_inputs = _step_inputs(
                model, candidate_tensor, past, past_length,
            )
            verify_started = time.perf_counter()
            outputs = forward_target(
                model, verification_inputs, logits_to_keep=candidate_count,
            )
            target_forward_calls += 1
            verification_cycles += 1
            past = outputs.past_key_values
            hidden, verification_logits = extract_hidden_and_logits(
                outputs, model, required_logits=candidate_count,
            )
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

            if tracker is not None:
                # candidate_ids-1 heads proposed; the first accepted_count-1 were accepted.
                tracker.update(len(candidate_ids) - 1, accepted_count - 1)
            generated.extend(candidate_ids[1:accepted_count])
            committed_in_cycles += accepted_count
            next_logits = verification_logits[0, accepted_count - 1].clone()
            last_hidden = hidden[0, accepted_count - 1].clone()

            if accepted_count < candidate_count:
                rollback_started = time.perf_counter()
                # LinearAttentionLayer only accepts negative counts: drop every
                # candidate verified this cycle. A plain DynamicLayer also keeps
                # current_length-candidate_count for negative values.
                past.crop(-candidate_count)
                _restore_recurrent_states(past, recurrent_snapshot)
                replay_tensor = candidate_tensor[:, :accepted_count]
                replay_inputs = _step_inputs(
                    model, replay_tensor, past, past_length,
                )
                replay_outputs = forward_target(
                    model, replay_inputs, logits_to_keep=1,
                )
                target_forward_calls += 1
                replay_forward_calls += 1
                past = replay_outputs.past_key_values
                # After replay the state matches the committed prefix; logits
                # and hidden are taken from that same forward.
                replay_hidden, replay_logits = extract_hidden_and_logits(
                    replay_outputs, model,
                )
                last_hidden = replay_hidden[0, -1].clone()
                next_logits = replay_logits[0, -1].clone()
                del replay_outputs, replay_hidden, replay_logits
                rollback_seconds += time.perf_counter() - rollback_started
            del recurrent_snapshot, outputs, hidden, verification_logits

            past_length += accepted_count
            if hit_accepted_eos or (hit_draft_eos and accepted_count == candidate_count):
                break

    _synchronize(input_device)
    generate_seconds = time.perf_counter() - generate_started
    decode_seconds = max(0.0, generate_seconds - prefill_seconds)
    stats = {
        "decoding_strategy": "medusa",
        "generate_seconds": round(generate_seconds, 6),
        "prefill_seconds": round(prefill_seconds, 6),
        "decode_seconds": round(decode_seconds, 6),
        "draft_seconds": round(draft_seconds, 6),
        "verification_seconds": round(verification_seconds, 6),
        "rollback_seconds": round(rollback_seconds, 6),
        "draft_top_k": draft_top_k,
        "active_medusa_heads": active_head_count,
        "available_medusa_heads": available_head_count,
        "generated_tokens": len(generated),
        "tokens_per_second": (
            round(len(generated) / generate_seconds, 3)
            if generate_seconds > 0 else None
        ),
        "decode_tokens_per_second": (
            round(max(0, len(generated) - 1) / decode_seconds, 3)
            if decode_seconds > 0 and len(generated) > 1 else None
        ),
        "proposed_medusa_tokens": proposed,
        "accepted_medusa_tokens": accepted,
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
        "adaptive_heads": bool(tracker is not None),
        "adaptive_active_heads": tracker.current if tracker is not None
        else active_head_count,
        "adaptive_min_active_heads": tracker.min_active if tracker is not None
        else active_head_count,
        "adaptive_windows": tracker.windows if tracker is not None else 0,
        "adaptive_trims": tracker.trims if tracker is not None else 0,
        "adaptive_head_acceptance": tracker.acceptance_rates()
        if tracker is not None else None,
    }
    return generated, stats


class MedusaSpeculativeDecoder(SpeculativeDecoder):
    """Unified backend wrapper; active_heads only selects the first N heads,
    without retraining or modifying the checkpoint."""

    method_name = "medusa"

    def __init__(self, model, checkpoint, active_heads=0, draft_top_k=0,
                 adaptive_heads=False, adaptive_window=32,
                 adaptive_threshold=0.3, adaptive_min_heads=1,
                 adaptive_probe_every=4):
        self.heads, self.metadata = load_medusa_checkpoint(checkpoint, model)
        prompt_mode = self.metadata.get("prompt_mode")
        if prompt_mode not in ("PMI-patch", "all"):
            raise ValueError(
                f"检查点训练模式为 {prompt_mode!r}，仅接受 PMI-patch 或 all"
            )
        self.active_heads, self.available_heads = _resolve_active_heads(
            self.heads, active_heads,
        )
        self.draft_top_k = int(draft_top_k)
        if self.draft_top_k < 0:
            raise ValueError("draft_top_k 不能小于 0")
        # Adaptive pruning parameters (all defaults keep legacy behavior).
        self.adaptive_heads = bool(adaptive_heads)
        self.adaptive_window = int(adaptive_window)
        self.adaptive_threshold = float(adaptive_threshold)
        self.adaptive_min_heads = int(adaptive_min_heads)
        self.adaptive_probe_every = int(adaptive_probe_every)
        if self.adaptive_window < 1:
            raise ValueError("adaptive_window 必须大于 0")
        if not 0.0 < self.adaptive_threshold <= 1.0:
            raise ValueError("adaptive_threshold 必须位于 (0, 1]")
        if self.adaptive_min_heads < 1:
            raise ValueError("adaptive_min_heads 必须大于 0")
        if self.adaptive_probe_every < 1:
            raise ValueError("adaptive_probe_every 必须大于 0")

    def generate(self, model, inputs, max_new_tokens, eos_token_id=None):
        generated, stats = speculative_generate(
            model, self.heads, inputs,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
            draft_top_k=self.draft_top_k,
            active_heads=self.active_heads,
            adaptive_heads=self.adaptive_heads,
            adaptive_window=self.adaptive_window,
            adaptive_threshold=self.adaptive_threshold,
            adaptive_min_heads=self.adaptive_min_heads,
            adaptive_probe_every=self.adaptive_probe_every,
        )
        stats["speculative_method"] = self.method_name
        return generated, stats
