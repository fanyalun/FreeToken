from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from freetoken.core import get_active_batch
from freetoken.layers import (
    BaseOP,
    LinearColParallelMerged,
    LinearReplicated,
    LinearRowParallel,
    make_moe_layer,
    silu_and_mul,
)

if TYPE_CHECKING:
    from freetoken.models.config import ModelConfig


class _SharedExpert(BaseOP):
    """Always-present shared SwiGLU expert of width ``shared_expert_intermediate_size``."""

    def __init__(
        self, config: ModelConfig, hidden_size: int, intermediate_size: int, *, prefix: str = ""
    ):
        self.gate_up_proj = LinearColParallelMerged(
            hidden_size, [intermediate_size, intermediate_size], has_bias=False,
            quant_config=config.quant, prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = LinearRowParallel(
            intermediate_size, hidden_size, has_bias=False,
            quant_config=config.quant, prefix=f"{prefix}.down_proj",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj.forward(silu_and_mul(self.gate_up_proj.forward(x)))


class Qwen3_5DenseMLP(_SharedExpert):
    """Dense (non-MoE) SwiGLU MLP for dense Qwen3.x checkpoints (e.g. 27B): ``gate_up_proj``
    (fused gate|up) + ``down_proj`` at full ``intermediate_size``. Same structure as the shared
    expert, so it reuses ``_SharedExpert`` directly and keeps the state-dict keys flat
    (``...layers.N.mlp.{gate_up_proj,down_proj}``)."""

    def __init__(self, config: ModelConfig, *, prefix: str = ""):
        super().__init__(config, config.hidden_size, config.intermediate_size, prefix=prefix)


class Qwen3_5MoE(BaseOP):
    """Routed MoE (256 experts, top-8) plus a gated shared expert:

        out = routed(x) + sigmoid(shared_expert_gate(x)) * shared_expert(x)

    Router softmaxes over all experts, takes top-k, and renormalizes (HF semantics).
    """

    def __init__(self, config: ModelConfig, layer_id: int | None = None, *, prefix: str = ""):
        self.experts = make_moe_layer(
            config,
            layer_id=layer_id,
            renormalize=config.norm_topk_prob,
            quant_config=config.quant,
            prefix=f"{prefix}.experts",
        )
        # routers stay bf16 whatever the checkpoint quantizes
        self.gate = LinearReplicated(config.hidden_size, config.num_experts, has_bias=False)
        self.shared_expert = _SharedExpert(
            config, config.hidden_size, config.shared_expert_intermediate_size,
            prefix=f"{prefix}.shared_expert",
        )
        self.shared_expert_gate = LinearReplicated(config.hidden_size, 1, has_bias=False)

    def _shared(self, x):
        return self.shared_expert.forward(x) * torch.sigmoid(self.shared_expert_gate.forward(x))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        num_tokens, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)
        # Compute the router + shared expert BEFORE the routed experts: the fused MoE
        # kernel may write into ``hidden_states`` in place, which would corrupt the
        # shared expert's input (HF also evaluates the shared expert first).
        router_logits = self.gate.forward(hidden_states)
        batch = get_active_batch()
        cache = getattr(self.experts, "offload_cache", None)
        prompt = getattr(cache, "trispec_prefill", None) if getattr(batch, "is_prefill", False) else None
        if prompt is not None or getattr(batch, "routed_prefill", False):
            from freetoken.moe.fused import fused_topk

            layer = self.experts
            if prompt is not None or (cache is not None and cache.buffer_slots and cache.prefill_overlap
                    and cache._copy_fused_ok and cache.prefill_copy_stream is not None
                    and layer.quant_method.kernel.name == "fused"):
                weights, ids = fused_topk(hidden_states, router_logits, layer.top_k, layer.renormalize)
                hits = cache.prompt_frequencies(ids)
                stage = (prompt.stage_prompt(cache, layer.layer_id, hits) if prompt is not None
                         else cache.stage_routed_experts(layer.layer_id, hits))
                with stage as views:
                    shared = self._shared(hidden_states)
                routed = layer.staged_prefill(hidden_states, weights, ids, hits, views)
                return (routed + shared).view(num_tokens, hidden_dim)
        shared = self._shared(hidden_states)
        draft = getattr(batch, "specmoe", None)
        if draft is not None:
            routed = draft.draft(self.experts, hidden_states, router_logits)
        else:
            routed = self.experts.forward(hidden_states=hidden_states, router_logits=router_logits)
        return (routed + shared).view(num_tokens, hidden_dim)


__all__ = ["Qwen3_5MoE", "Qwen3_5DenseMLP"]
