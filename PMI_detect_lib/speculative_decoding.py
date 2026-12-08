# -*- coding: utf-8 -*-
"""Pluggable speculative decoding backend interface.

The VLM only depends on SpeculativeDecoder.generate, never on the concrete
Medusa, EAGLE3, DSpark or JetSpec implementations. A new backend implements
generate and registers itself through register_speculative_backend, after
which the same batch recognition and comparison scripts can use it.
"""

from abc import ABC, abstractmethod


class SpeculativeDecoder(ABC):
    """Unified output: (generated_token_ids, generation_stats)."""

    method_name = "unknown"

    @abstractmethod
    def generate(self, model, inputs, max_new_tokens, eos_token_id=None):
        """Generate tokens on a batch=1 input; the implementation must preserve
        the target model's output semantics."""
        raise NotImplementedError


_BACKENDS = {}


def normalize_method_name(name):
    return str(name or "none").strip().lower().replace("_", "").replace("-", "")


def register_speculative_backend(name, factory, replace=False):
    """Register a factory(model, checkpoint, options) -> SpeculativeDecoder."""
    key = normalize_method_name(name)
    if key in ("", "none", "greedy"):
        raise ValueError("none/greedy 不是推测解码后端名称")
    if not callable(factory):
        raise TypeError("推测解码后端 factory 必须可调用")
    if key in _BACKENDS and not replace:
        raise ValueError(f"推测解码后端已注册：{key}")
    _BACKENDS[key] = factory


def available_speculative_backends():
    return ["medusa", *sorted(_BACKENDS)]


def create_speculative_decoder(method, model, checkpoint=None, options=None):
    """Create a backend by name; Medusa is imported lazily, other algorithms
    register themselves independently."""
    key = normalize_method_name(method)
    if key in ("", "none", "greedy"):
        raise ValueError("none/greedy 不需要创建推测解码后端")
    if key == "medusa":
        try:
            from .medusa_runtime import MedusaSpeculativeDecoder
        except ImportError:
            from medusa_runtime import MedusaSpeculativeDecoder
        return MedusaSpeculativeDecoder(
            model=model, checkpoint=checkpoint, **dict(options or {}),
        )
    if key not in _BACKENDS:
        raise NotImplementedError(
            f"推测解码后端 {method!r} 尚未注册；当前可用："
            f"{available_speculative_backends()}"
        )
    return _BACKENDS[key](
        model=model, checkpoint=checkpoint, options=dict(options or {}),
    )
