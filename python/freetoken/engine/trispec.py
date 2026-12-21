"""Opt-in, single-GPU BF16 TriSpec for FreeToken's offline continuous scheduler."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Callable, TYPE_CHECKING

import torch
from freetoken.trispec import PREFETCH, default_prefetch

if TYPE_CHECKING:
    from freetoken.moe.speculative_gpu import GPUExpertCache


@dataclass
class TriSpec:
    experts: GPUExpertCache
    share_prefill: bool
    margin: float
    observe: Callable[[dict], None] | None = None
    defer_prefill: bool = True

    def window(self, reqs, loops, counts, prefill):
        if self.observe is not None:
            self.observe(dict(old=[r.uid for r in reqs], rounds=loops, proposed=counts,
                              prefill=[r.uid for r in prefill.reqs] if prefill else [],
                              shared=self.share_prefill and prefill is not None))


def enable_trispec(llm, *, share_prefill=True, routed_prefill=True, defer_prefill=True,
                   margin=0.50, prefetch=None, observe=None):
    """Call after LLM construction, before the first generate. Returns live controls.

    share_prefill=False runs the same admission and stopping policy, with two
    separate target forwards. The switch can be changed between generate calls.
    Set routed_prefill=False at setup to stream complete layers instead.
    defer_prefill=True admits queued prompts just before the next natural
    Full, without interrupting Draft/Pre. Idle prefill is always immediate.
    Select prefetch before CUDA Graph capture. All policies use
    the same controller allocation and preserve demand overlap and reuse.
    """
    from freetoken.spec.gemma_online import GemmaOnlineRuntime
    from freetoken.moe.trispec_overlap import Overlap
    from .qwen_online_batch import QwenBatchedOnlineRuntime

    if not math.isfinite(margin) or margin < 0:
        raise ValueError("margin must be finite and nonnegative")
    en, rt = llm.engine, llm.online_spec
    cfg, cache = en.config, en.moe_offload_cache
    if prefetch is None:
        prefetch = default_prefetch(cfg.max_running_req)
    if prefetch not in PREFETCH:
        raise ValueError(f"prefetch must be one of {PREFETCH}")
    qwen = isinstance(rt, QwenBatchedOnlineRuntime)
    if not (qwen or isinstance(rt, GemmaOnlineRuntime)):
        raise ValueError("TriSpec requires Qwen MTP or Gemma 4 assistant three-level decoding")
    if not (cfg.offline_mode and cfg.speculative_mode == "three_level_gpu" and
            cfg.speculative_depth == 4 and cfg.speculative_max_loops == 3 and
            not cfg.speculative_skip_last_preverify and cfg.speculative_preverify_top_h == 1 and
            en.dtype == torch.bfloat16 and cfg.tp_info.size == 1 and cfg.page_size == 1 and
            cfg.attention_backend == "triton" and cfg.max_running_req <= 8 and
            cfg.model_config.num_experts_per_tok == 8 and cache is not None and
            cache.prefill_overlap and cache.buffer_slots == 2 * cache.num_experts and
            not cache.prefill_hit_d2d and not cache.cpu_layer_ids and not cache._unpinned_layers):
        raise ValueError("Expected the offline TP1 BF16 D4 x 3, top-1 + ready, double-buffered profile")
    if llm.decode_manager.runnable or llm.prefill_manager.runnable or getattr(rt, 'trispec', None):
        raise RuntimeError("Enable TriSpec once, on an idle scheduler")
    if qwen:
        if (rt.runner.tree or rt.coordinator.margin_tree or cfg.speculative_preverify_token_map
                or rt.width != 16 or rt.coordinator.inner_width != 5 or rt.pool is None
                or rt.forwards or rt.runner.reference_ar):
            raise ValueError("Expected a fresh Qwen3.6 linear MTP chain with 16 target rows")
        ctrl = rt.coordinator.experts
    else:
        ctrl = rt.runner.experts
        if rt.runner.k != 15 or rt.runner._gemma_graphs:
            raise ValueError("Expected a fresh Gemma 4 model with 16 target rows")
    if not (ctrl and ctrl.buffered and ctrl.verify_prefetch_distance == 1 and ctrl.prefetch and ctrl.verify_prefetch_enabled
            and ctrl.inner_rows >= cfg.max_running_req * 5 and ctrl.max_rows >= cfg.max_running_req * 16):
        raise ValueError("Enable the GPU speculative prefetch controller before loading the model")
    if ctrl.active or ctrl.graphs:
        raise RuntimeError("Install before the first speculative forward")
    staged = prefetch in ("priority", "staged")
    if staged and (
        ctrl.layer_quota != 1 or ctrl.layer_quotas is not None or ctrl.gap_capacity != 9
        or ctrl.verify_layer_quotas[1:] != (1,) * (cache.num_layers - 1)
        or ctrl.prefetch_cutoff is not None
    ):
        raise ValueError("Staged prefetch requires fixed 1/8/1 quotas (gap capacity 9) without a cutoff")
    with torch.cuda.stream(en.stream):
        if ctrl.copy_stream == en.stream:
            ctrl.copy_stream = torch.cuda.Stream(device=en.device)
        state = TriSpec(ctrl, share_prefill, margin, observe, defer_prefill=defer_prefill)
        ctrl.staged_prefetch = staged
        ctrl.overlap = Overlap(ctrl, qwen, priority=prefetch == "priority")
        if prefetch == "off":
            ctrl.prefetch = ctrl.verify_prefetch_enabled = False
            ctrl.gap_capacity = ctrl.layer_quota = 0
            ctrl.layer_quotas = None
            ctrl.verify_layer_quotas = (0,) * cache.num_layers
            if qwen:
                rt.chain_layer_prefetch = False
        cache.trispec_prefill = ctrl.overlap if routed_prefill else None
        if qwen:
            rt.margins = torch.empty(ctrl.inner_rows, device=en.device, dtype=torch.float32)
        else:
            rt.runner.trispec = state
            if rt.runner._gemma_graphs is None:
                rt.runner.proposer.trispec_pool = torch.cuda.graph_pool_handle()
        rt.trispec = state
    return state


def enable_baseline(llm, *, depth, p_min=None, observe=None):
    """Install demand-only prompt transfers and an optional raw draft -> Full chain."""
    from freetoken.moe.trispec_overlap import RoutedPrefill
    from freetoken.spec.gemma_online import GemmaOnlineRuntime
    from .qwen_online_batch import QwenBatchedOnlineRuntime

    en, rt = llm.engine, llm.online_spec
    cache = en.moe_offload_cache
    if (not en.config.offline_mode or getattr(cache, "trispec_prefill", None) is not None
            or llm.decode_manager.runnable or llm.prefill_manager.runnable):
        raise RuntimeError("Install a baseline once on an idle offline engine")
    if depth == 0:
        if rt is not None or llm.spec is not None:
            raise ValueError("AR requires a target without a draft model")
        ctrl = None
    else:
        qwen = isinstance(rt, QwenBatchedOnlineRuntime)
        if not (qwen or isinstance(rt, GemmaOnlineRuntime)):
            raise ValueError("Expected the Qwen or Gemma batched runtime")
        ctrl = rt.coordinator.experts if qwen else rt.runner.experts
        if (not ctrl or not ctrl.buffered or ctrl.prefetch or ctrl.active or ctrl.graphs
                or not en.config.speculative_skip_last_preverify):
            raise ValueError("Expected buffered raw draft verification without prefetch")
        if qwen:
            if rt.forwards or rt.runner.tree or depth + 1 > rt.width:
                raise ValueError("Expected a fresh Qwen chain with sufficient verification rows")
            # Only the live window shrinks. Preserve the allocated graph scratch.
            rt.two_level_depth = depth
            rt.coordinator.budget = replace(rt.coordinator.budget, max_loops=1, submit_rows=depth + 1)
            rt.coordinator.outer_width = depth + 1
            rt.draft_p_min = p_min
            rt.observe_two_level = observe
            if p_min is not None:
                rt.confidence = torch.empty(en.config.max_running_req * rt.width, device=en.device,
                                            dtype=torch.float32)
        else:
            runner = rt.runner
            if (runner.k != depth or en.config.speculative_max_loops != 1 or runner._gemma_graphs != {}
                    or runner.proposer.draft_graph or runner.proposer.draft.config.use_ordered_embeddings):
                raise ValueError("Expected a fresh Gemma assistant and target graph pool")
            runner.proposer.draft_p_min = p_min
            runner.observe_two_level = observe
        if ctrl.copy_stream == en.stream:
            ctrl.copy_stream = torch.cuda.Stream(device=en.device)
    with torch.cuda.stream(en.stream):
        cache.trispec_prefill = RoutedPrefill(cache)
    return ctrl


def advance_qwen(rt, scheduler, reqs):
    """Advance one round and return published rows and the admitted prompt batch."""
    prefill = None
    if not rt.trispec.defer_prefill:
        prefill = scheduler.prefill_manager.schedule_next_batch(scheduler.prefill_budget)
    ctrl = rt.coordinator.experts
    remaining = {r.uid: r.max_device_len - r.input_ids.numel() for r in reqs}
    states = [rt._window(r, remaining[r.uid]) for r in reqs]
    eos = scheduler.eos_token_ids
    active = [r for r, s in zip(reqs, states) if not s.window.stopped and s.window.candidate_limit]
    if prefill is None and active:
        rows = [rt.requests[r.uid] for r in active]
        starts = [s.provisional.target_valid_len for s in rows]
        widths = [s.window.next_width(4, remaining[r.uid]) for r, s in zip(active, rows)]
        hints = None
        if rows[0].loop_count and (rt.chain_layer_prefetch or ctrl.protected_top_k):
            hints = torch.cat([s.routes for s in rows], dim=1)
        ids = rt._propose(scheduler, active, widths)
        result = rt._target_batch(active, starts, ids, widths, True, prefix_routes=hints)
        if result is None:
            raise RuntimeError("Pre verification exceeded private expert capacity")
        pred, hidden = result
        # Graph results must survive the private commit/reconciliation replays.
        if rows[0].loop_count < 2:
            pred, hidden = pred.clone(), hidden.clone()
        tokens, counts, matches, _ = rt._accept(active, ids, pred, widths, widths, eos)
        rt._commit(active, counts, True)
        stride = rt.forward_widths["preverify"]
        gaps = rt.margins[:len(rows)*stride].view(len(rows), stride).tolist()
        keep = []
        for i, (r, s, n) in enumerate(zip(active, rows, counts)):
            offset = len(s.window.candidates)
            s.routes[:, offset:offset+n].copy_(ctrl.hint_history[0, :, i*stride:i*stride+n])
            gap = min(gaps[i][:n])
            s.window.append(tokens[i], dict(drafted=widths[i]-1, accepted=matches[i], margin=gap))
            s.provisional.target_valid_len += n
            s.window.stopped = (gap < rt.trispec.margin or s.loop_count >= 3 or
                                (not r.sampling_params.ignore_eos and tokens[i][-1] in eos) or
                                not s.window.next_width(4, remaining[r.uid]))
            if not s.window.stopped:
                keep.append(i)
        if keep:
            live = [active[i] for i in keep]
            ns = [counts[i] for i in keep]
            rt._prefetch_gap(live, sum(ns))
            try:
                rt._reconcile(live, [starts[i] for i in keep], pred[keep], hidden[keep], ns, True)
            except BaseException:
                rt._join_gap()
                raise
            return {}, None
    if rt.trispec.defer_prefill:
        # Admission allocates KV and ends queue timing. Leave both untouched
        # until every surviving request has stopped extending its window.
        prefill = scheduler.prefill_manager.schedule_next_batch(scheduler.prefill_budget)
    if rt.trispec.observe is not None:
        rt.trispec.window(reqs, [s.loop_count for s in states], [len(s.window.candidates) for s in states], prefill)
    rt._join_gap()
    if prefill is not None and rt.trispec.share_prefill:
        rt._prepare_prefill(scheduler, prefill)
        rt.joint_prefill = prefill
    try:
        return rt._full_verify(scheduler, reqs, remaining, eos), prefill
    finally:
        rt.joint_prefill = None
