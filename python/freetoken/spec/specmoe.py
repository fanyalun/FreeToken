"""Serial SpecMoE self-drafting from resident or HotTemporal experts."""
from __future__ import annotations

from contextlib import contextmanager
from copy import copy

import torch

from freetoken.attention.linear import build_fla_metadata, gdn_slot
from freetoken.core import Batch, get_global_ctx
from freetoken.engine.sample import make_device_tensor
from freetoken.kvcache.linear_state_pool import LinearStatePool
from freetoken.moe.speculative_gpu import GPUExpertCache
from freetoken.moe.trispec_overlap import RoutedPrefill
from freetoken.scheduler.mm import make_mrope_positions
from .proposer import Proposer, SpecProposal


def pin_hot(cache, layer, hits, stage, k):
    """Keep the k most frequent experts of this pass in the layer's private pool."""
    mapping = cache.slot_for_id[layer]
    owners, usage = cache.pool_state(layer)
    hot = hits.topk(k).indices
    # Full's shared overflow will be overwritten by the next layer. Promote
    # those hot rows after GEMM, while protecting already resident winners.
    missing = hot[mapping[hot] < 0]
    if missing.numel():
        first = layer * cache.num_experts
        protected = torch.isin(owners, first + hot)
        age = usage.masked_fill(protected, torch.iinfo(usage.dtype).max)
        victims = age.topk(missing.numel(), largest=False).indices
        old = owners[victims]
        for src, dst in zip(stage, cache.pool_bank_views(layer), strict=True):
            dst.index_copy_(0, victims, src.index_select(0, missing))
        mapping[old[old >= 0].long() - first] = -1
        mapping[missing] = victims.int()
        owners[victims] = (first + missing).int()
        usage[victims] = cache.step
    return hot, missing.numel()


class HotPrefill(RoutedPrefill):
    def __init__(self, experts):
        super().__init__(experts.cache)
        self.experts = experts

    def reset(self):
        self.experts.hot.clear()

    @contextmanager
    def stage_prompt(self, cache, li, hits):
        with super().stage_prompt(cache, li, hits) as views:
            yield views
        if li not in self.experts.hot:
            self.experts.pin(li, hits, views)


class SpecMoEExperts(GPUExpertCache):
    def __init__(self, engine, k, pool):
        self.pool = pool
        cache = engine.moe_offload_cache
        if not cache or min(cache.pool_sizes) < 8 or cache.buffer_slots != 2 * cache.num_experts:
            raise ValueError("SpecMoE requires two staging buffers and at least eight slots per layer")
        super().__init__(cache, engine.stream, max_loops=1, max_rows=engine.config.max_running_req * (k + 1),
                         top_k=8, prefetch=False, layer_quota=0, compact_control=True, implementation="optimized")
        self.hot = {}
        self.reset_request_metrics()

    def reset_request_metrics(self):
        super().reset_request_metrics()
        self.draft_routes = self.promotions = self.refreshes = 0

    def request_metrics(self):
        return dict(super().request_metrics(), specmoe_draft_routes=self.draft_routes,
                    specmoe_d2d_promotions=self.promotions, specmoe_layer_refreshes=self.refreshes)

    def pin(self, li, hits, stage):
        self.hot[li], moved = pin_hot(self.cache, li, hits, stage, self.top_k)
        self.promotions += moved
        self.refreshes += 1

    def route(self, layer, hidden, weights, ids, **kwargs):
        if self.phase != "verify":
            raise RuntimeError("Only Full may access the SpecMoE demand loader")
        result = super().route(layer, hidden, weights, ids, **kwargs)
        self.pin(layer.layer_id, self.demand, self.bank_views)
        return result

    def draft(self, layer, hidden, logits, scale=None):
        li = layer.layer_id
        mapping = self.cache.slot_for_id[li]
        if self.pool == "hot":
            # N=K selects the same eight pinned experts for every row.
            chosen = self.hot[li]
            scores = logits.index_select(1, chosen).float()
            slots = mapping[chosen].expand(len(hidden), -1).contiguous()
        else:
            # Pinning guarantees at least K valid slots. Exclude staging
            # buffers and choose independently for each live request.
            scores = logits.float().masked_fill(mapping < 0, -torch.inf)
            scores, chosen = scores.topk(self.top_k, dim=-1)
            slots = mapping[chosen].contiguous()
        weights = scores.softmax(-1)
        if scale is not None:
            weights = weights * scale[chosen].float()
        self.draft_routes += slots.numel()
        return layer._expert_gemm(self.cache, hidden, weights, slots, views=self.cache.pool_bank_views(li),
                                  n=None, alphas=self.cache.alphas_for_slots(li), is_prefill=False)


class SpecMoEProposer(Proposer):
    experts = None
    observe = None
    private = None

    @classmethod
    def adjust_config(cls, config, override):
        super().adjust_config(config, override)
        if (not getattr(config, "offline_mode", False) or config.dtype != torch.bfloat16
                or config.page_size != 1 or config.cache_type != "naive" or config.attention_backend != "triton"
                or config.moe_cache_scope != "per-layer-buffered" or config.moe_strategy != "offload"
                or not config.moe_prefill_overlap or config.moe_cpu_layers or config.speculative_draft_model_path
                or config.speculative_mode or config.model_config.num_experts_per_tok != 8
                or config.hf_config.architectures[0] not in ("Qwen3_5MoeForConditionalGeneration",
                                                            "Gemma4ForConditionalGeneration")):
            raise ValueError("SpecMoE needs the offline Qwen3.6 or Gemma 4 BF16 top-8 offload profile")
        override("cuda_graph_bs", [])
        override("cuda_graph_max_bs", 0)

    @classmethod
    def num_steps(cls, config):
        return 4, 16

    def __init__(self, config, target_model):
        super().__init__(config, target_model)
        self.target = target_model

    def attach(self, ctx):
        super().attach(ctx)
        pool = get_global_ctx().linear_state_pool
        if pool is not None:
            self.private = LinearStatePool(pool._group, pool.num_slots, self.config.dtype, ctx.device, tp_size=1)

    def detach(self, *, keep_kv):
        if self.experts is not None:
            self.experts.cache.trispec_prefill = None
        self.private = self.experts = None
        super().detach(keep_kv=keep_kv)

    def propose(self, reqs, rows, pending):
        if self.experts is None or len(self.experts.hot) != self.experts.cache.num_layers:
            raise RuntimeError("Install the SpecMoE profile and prefill before self-drafting")
        if any(not r.sampling_params.is_greedy or r.sampling_params.presence_penalty
               or r.sampling_params.frequency_penalty for r in reqs):
            raise ValueError("SpecMoE expects greedy decoding without penalties")
        ctx = get_global_ctx()
        # Page allocation covers the provisional suffix. Full rewrites its
        # K/V before commit. Only a private pool may advance the recurrent state.
        if self.private is not None:
            for req in reqs:
                slot = gdn_slot(req)
                self.private.conv_states[:, slot].copy_(ctx.linear_state_pool.conv_states[:, slot])
                self.private.recurrent_states[:, slot].copy_(ctx.linear_state_pool.recurrent_states[:, slot])
        self.counts = [min(self.k, r.max_device_len - r.cached_len - 2) for r in reqs]
        ids = pending[:, None].expand(-1, self.k).clone()
        for step in range(max(self.counts)):
            active = [i for i, n in enumerate(self.counts) if step < n]
            index = make_device_tensor(active, torch.long, self.ctx.device)
            views = [copy(reqs[i]) for i in active]
            for r in views:
                r.cached_len += step
                r.device_len = r.cached_len + 1
            batch = Batch(views, "decode")
            batch.padded_reqs = views
            batch.specmoe = self.experts
            batch.active_table_idx = rows[index]
            batch.input_ids = pending[index] if step == 0 else ids[index, step - 1]
            batch.positions = make_device_tensor([r.cached_len for r in views], torch.int32, self.ctx.device)
            batch.out_loc = self.ctx.page_table[batch.active_table_idx, batch.positions.long()]
            if self.config.model_config.model_is_mrope:
                batch.mrope_positions = make_mrope_positions(batch, self.ctx.device)
            if self.private is not None:
                batch.fla_metadata = build_fla_metadata(batch, self.ctx.device, self.private)
            ctx.attn_backend.prepare_metadata(batch)
            with ctx.forward_batch(batch, linear_state_pool=self.private), self.target.forward_host_ctx(batch, False):
                ids[index, step] = self.target.forward().argmax(-1).to(ids.dtype)
        if self.observe is not None:
            self.observe(dict(old=[r.uid for r in reqs], proposed=self.counts))
        return SpecProposal(ids.long())
