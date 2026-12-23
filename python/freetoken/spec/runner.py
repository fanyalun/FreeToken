"""SpecRunner: the target side of speculative decoding and the order of one step; the Proposer it holds is the draft side."""

from __future__ import annotations

from threading import Lock
from typing import TYPE_CHECKING, List

import torch

from freetoken.engine.sample import make_device_tensor
from freetoken.engine.spec_protocol import SpecForwardOutput

from .proposer import DraftContext, Proposer, SpecProposal
from .rejection import reject, reject_with_draft_probs

if TYPE_CHECKING:
    from freetoken.core import Batch, Req
    from freetoken.engine.sample import BatchSamplingArgs
    from freetoken.models.blocks import FeatureSink
    from freetoken.models.config import SlotStateSpec


def proposer_class(config) -> type[Proposer]:
    from freetoken.models.register import _load_attr

    specialized = dict(config.model_spec.spec_proposers).get(config.speculative_algorithm)
    if specialized:
        return _load_attr(*specialized.split(":"))
    if config.speculative_algorithm == "eagle3":
        raise ValueError("EAGLE3 requires a Qwen3 MoE target and its matching draft")
    if config.speculative_algorithm == "mtp" and config.speculative_eagle_topk > 1:
        from .mtp.tree import MTPTreeProposer

        return MTPTreeProposer
    from freetoken.spec import PROPOSERS

    module, attr = PROPOSERS[config.speculative_algorithm].split(":")
    return _load_attr(module, attr)


class SpecRunner:
    """Implements engine.spec_protocol.SpecRuntime; the engine loads it by name and never imports freetoken.spec."""

    def __init__(self, config, engine) -> None:
        self.config = config
        self.device = engine.device
        self.k = config.decode_rows_per_req - 1
        self.proposer = proposer_class(config)(config, engine.model)
        self.radix_lookahead = self.proposer.radix_lookahead
        self.engine = None
        self._request_lock = Lock()
        self.experts = None
        self._expert_epoch = 0
        # the step's drafts, from propose_into to the verify_step of the same batch
        self._proposal: SpecProposal | None = None

    @classmethod
    def adjust_config(cls, config, override) -> None:
        proposer_cls = proposer_class(config)
        proposer_cls.adjust_config(config, override)
        default_k, max_k = proposer_cls.num_steps(config)
        if config.speculative_num_steps == 0:
            override("speculative_num_steps", default_k)
        if not 1 <= config.speculative_num_steps <= max_k:
            raise ValueError(
                f"--speculative-num-steps must be in [1, {max_k}] for "
                f"{config.speculative_algorithm}, got {config.speculative_num_steps}"
            )
        if config.model_spec.spec_proposers and config.speculative_num_steps + 1 > config.max_seq_len:
            raise ValueError("assistant verification window exceeds context capacity")
        if config.speculative_algorithm == "mtp" and not config.model_spec.spec_proposers:
            from freetoken.engine.speculative_config import resolve_tree_shape

            _, nodes = resolve_tree_shape(config, config.speculative_num_steps)
            if nodes > config.max_seq_len:
                raise ValueError("the MTP verification node budget exceeds the context capacity")
            override("speculative_num_draft_tokens", nodes)

    @classmethod
    def prepare_target(cls, config, model) -> None:
        proposer_class(config).prepare_target(config, model)

    @classmethod
    def budget(cls, config) -> tuple[int, int]:
        return proposer_class(config).budget(config)

    @classmethod
    def slot_states(cls, config) -> tuple[SlotStateSpec, ...]:
        return proposer_class(config).slot_states(config)

    _gemma_graphs = None
    _gemma_workspace = None

    def attach(self, engine) -> None:
        """Second construction phase, after the pools and before graph capture."""
        self.engine = engine
        self.tree_captures = {}
        full = self.config.speculative_mode == "three_level_gpu" and self.config.speculative_graph == "full"
        if full:
            from .gemma_graph import GemmaGraphWorkspace
            self._gemma_graphs = {}
            self.proposer.trispec_pool = torch.cuda.graph_pool_handle()
            self._gemma_workspace = GemmaGraphWorkspace(engine, self.proposer.trispec_pool)
        if self.config.speculative_mode == "three_level_gpu" and self.config.speculative_prefetch:
            from freetoken.moe.speculative_gpu import GPUExpertCache
            self.experts = GPUExpertCache.from_engine(
                engine, max_loops=1, max_rows=self.config.max_running_req * (self.k + 1),
                inner_rows=self.config.max_running_req * (self.config.speculative_depth + 1),
                use_graph=False, preverify_policy=None,
                preverify_top_k=self.config.speculative_preverify_top_h, implementation="optimized",
                compact_control=True, router_ranked=True)
        elif full:
            from freetoken.moe.speculative_gpu import GPUExpertCache
            self.experts = GPUExpertCache(
                engine.moe_offload_cache, engine.stream, max_loops=1,
                max_rows=self.config.max_running_req * (self.k + 1),
                inner_rows=self.config.max_running_req * (self.config.speculative_depth + 1),
                top_k=self.config.model_config.num_experts_per_tok, prefetch=False,
                layer_quota=0, verify_layer_quota=0, gap_capacity=0, compact_control=True,
                implementation="optimized", preverify_top_k=self.config.speculative_preverify_top_h,
                prefetch_top_k=3, accepted_prefix=True, router_ranked=True)
        self._host = torch.zeros(self.config.max_running_req + 1, self.k + 2, dtype=torch.int64, pin_memory=True)
        pool = engine.linear_state_pool
        states = {s.name: pool.slot_state(s.name) for s in self.config.spec_slot_states} if pool is not None else {}
        self.proposer.attach(DraftContext(
            page_table=engine.page_table, num_pages=engine.num_pages, device=engine.device,
            stream=engine.stream, dummy_req=engine.dummy_req, slot_states=states,
        ))

    def detach(self, *, keep_kv: bool) -> None:
        self.tree_captures.clear()
        self._gemma_graphs = None
        self._gemma_workspace = None
        if self.experts is not None:
            self.experts.close(abort=True)
            self.experts = None
        self.proposer.detach(keep_kv=keep_kv)

    def capture_graphs(self, bs_list: List[int], pool) -> None:
        self.proposer.capture_graphs(bs_list, pool)

    def prepare_verify_capture(self, batch: Batch) -> None:
        batch.features = self.feature_sink(batch)
        if self.config.speculative_algorithm == "mtp" and self.config.speculative_eagle_topk > 1:
            from .mtp.tree_graph import TreeVerifyCapture

            capture = TreeVerifyCapture(self.engine, batch, self.config.speculative_num_steps)
            self.tree_captures[batch.size] = capture

    def feature_sink(self, batch: Batch) -> FeatureSink | None:
        return self.proposer.feature_sink(batch)

    def on_prefill(self, batch: Batch, next_tokens_gpu: torch.Tensor) -> None:
        self.proposer.on_prefill(batch, next_tokens_gpu)

    def propose_into(self, reqs: List[Req], token_pool: torch.Tensor) -> None:
        """Draft k tokens per request into token_pool after its pending token at cached_len."""
        rows = make_device_tensor([r.table_idx for r in reqs], torch.int64, self.device)
        cols = make_device_tensor([r.cached_len for r in reqs], torch.int64, self.device)
        self._proposal = self.proposer.propose(reqs, rows, token_pool[rows, cols])
        cols = cols.unsqueeze(1) + 1 + torch.arange(self.k, device=self.device)
        token_pool[rows.unsqueeze(1), cols] = self._proposal.draft_token_ids.to(token_pool.dtype)

    def make_online_runtime(self):
        if self.config.speculative_mode == "three_level_gpu" and self.config.speculative_algorithm == "mtp":
            from .gemma_online import GemmaOnlineRuntime

            return GemmaOnlineRuntime(self)
        return None

    def begin_experts(self):
        if self.experts is not None:
            self._expert_epoch += 1
            self.experts.begin(self._expert_epoch)

    def verify_step(self, batch: Batch, sample_args: BatchSamplingArgs) -> SpecForwardOutput:
        if self.experts is None:
            return self._verify_step(batch, sample_args)
        if batch.speculative_draft_counts is None:
            self.begin_experts()
        try:
            if self.config.speculative_algorithm == "specmoe":
                from .gemma_online import _row_mask
                self.experts.set_phase("verify")
                batch.speculative_draft_counts = self.proposer.counts
                batch.speculative_row_mask = _row_mask([n + 1 for n in self.proposer.counts],
                                                       batch.rows_per_req, self.device)
            out = self._verify_step(batch, sample_args)
        except BaseException:
            self.experts.close(abort=True)
            raise
        self.experts.close()
        return out

    def on_commit(self, counts) -> None:
        if self.experts is not None:
            self.experts.check_error()
            self.experts.commit_heat(counts, self._verify_width)

    def _verify_step(self, batch: Batch, sample_args: BatchSamplingArgs) -> SpecForwardOutput:
        engine = self.engine
        bs, width = batch.size, self.k + 1
        if self.config.speculative_mode == "three_level_gpu" and batch.speculative_draft_counts is None:
            self._preverify(batch)
        if getattr(self.proposer, "evict", None) is not None:
            from .gemma_online import narrow_verify
            batch = narrow_verify(batch, engine.attn_backend)
            width = batch.rows_per_req
        self._verify_width = width
        # each request's rows read its pending token then its drafts
        drafts = batch.input_ids[: bs * width].view(bs, width)[:, 1:].to(torch.int64)
        proposal, self._proposal = self._proposal, None
        batch.features = self.feature_sink(batch)
        if proposal.trees is not None:
            from .mtp.tree import verify_tree

            out, emitted = verify_tree(engine, batch, sample_args, self.proposer, proposal.trees)
        else:
            logits = self._target_logits(batch)[: bs * width]
            if proposal.draft_support_probs is not None:
                out, emitted = reject_with_draft_probs(
                    logits, drafts, proposal.draft_support_ids, proposal.draft_support_probs, sample_args, engine.sampler,
                )
            else:
                out, emitted = reject(logits, drafts, sample_args, engine.sampler)
            if batch.speculative_draft_counts is not None:
                emitted = emitted.minimum(emitted.new_tensor(batch.speculative_draft_counts))
        host = self._host.flatten()[:bs * (width + 1)].view(bs, width + 1)
        host.copy_(torch.cat([out, emitted.unsqueeze(1)], dim=1), non_blocking=True)
        copy_done = torch.cuda.Event()
        copy_done.record(engine.stream)
        # after the D2H is queued: the drain waits for the copy only, while the draft's work overlaps it
        self.proposer.post_verify(batch, out, emitted)
        return SpecForwardOutput(out, host[:, :width], copy_done, host[:, width])

    def _target_logits(self, batch: Batch, *, first=False):
        joint = hasattr(batch, "joint_prefill")
        if joint and (self._gemma_graphs is None or getattr(self.experts.cache, "trispec_prefill", None) is None):
            from freetoken.engine.shared_prefill import paired_forward
            return paired_forward(self.engine, self.experts, batch, batch.joint_prefill, qwen=False)
        if self._gemma_graphs is None or self.experts is None:
            return self.engine.forward_logits(batch)
        from .gemma_graph import GemmaVerifyGraph

        full = self.experts.phase == "verify"
        key = full, first, batch.size, batch.rows_per_req
        if joint:
            key += ("joint",)
        if key not in self._gemma_graphs:
            self._gemma_graphs[key] = GemmaVerifyGraph(self.engine, batch.rows_per_req, batch.size,
                                                         self._gemma_workspace)
        if joint:
            return self._gemma_graphs[key].paired(self.engine, self.experts, batch)
        quotas = self.experts.layer_quotas
        if first or (not full and quotas is not None and not any(quotas[:self.experts.prefetch_cutoff])):
            # An empty prefix or zero effective quotas leave the copy stream outside capture.
            batch.preverify_prefix_routes = None
            batch.defer_preverify_prefetch = True
        return self._gemma_graphs[key].forward(self.engine, batch)

    def _preverify(self, batch: Batch) -> None:
        """Build each provisional chain in private tail slots. Full Verify rewrites all of them."""
        from copy import copy
        from freetoken.core import Batch

        engine, proposer, cfg = self.engine, self.proposer, self.config
        width = self.k + 1
        tokens = batch.input_ids.view(-1, width)
        if cfg.speculative_algorithm == "mtp":
            # The standalone engine drains a window without a server polling loop.
            from .gemma_online import GemmaWindow

            window = GemmaWindow(self, batch, ())
            while window.advance():
                pass
            window.finish()
            return
        counts = []
        for i, req in enumerate(batch.reqs):
            used = 0
            for loop in range(cfg.speculative_max_loops):
                room = self.k - used
                if room == 0:
                    break
                pos = req.cached_len + used
                anchor = tokens[i, used:used+1]
                draft = proposer.chain(req.table_idx, pos, anchor, min(room, cfg.speculative_depth))
                if cfg.speculative_skip_last_preverify and loop == cfg.speculative_max_loops - 1:
                    tokens[i, used+1:used+1+len(draft)] = draft
                    used += len(draft)
                    break
                view = copy(req)
                view.cached_len, view.device_len = pos, pos + 1 + len(draft)
                inner = Batch([view], "verify", rows_per_req=1+len(draft))
                inner.padded_reqs = [view]
                inner.input_ids = torch.cat((anchor, draft.to(anchor.dtype)))
                inner.positions = torch.arange(pos, view.device_len, dtype=torch.int32, device=self.device)
                inner.out_loc = engine.page_table[req.table_idx, pos:view.device_len]
                inner.active_table_idx = batch.active_table_idx[i:i+1]
                inner.preverify_top_h = cfg.speculative_preverify_top_h
                inner.features = proposer.feature_sink(inner)
                engine.attn_backend.prepare_metadata(inner)
                predictions = self._target_logits(inner, first=not (used or i)).argmax(-1)
                proposer.materialize(inner)
                accepted = int((draft == predictions[:-1]).cumprod(0).sum())
                take = min(accepted + 1, room)
                tokens[i, used+1:used+1+take] = predictions[:take]
                used += take
            counts.append(used)
        batch.speculative_draft_counts = counts
        # A backend may reuse plan buffers between forwards.
        engine.attn_backend.prepare_metadata(batch)

    def release(self, req: Req) -> None:
        self.proposer.release(req)

    def generate(self, input_ids, **kwargs):
        from freetoken.scheduler.config import SchedulerConfig
        from .assistant import generate_single_request

        if isinstance(self.config, SchedulerConfig):
            raise ValueError("the scheduler owns this engine; use LLM.generate or the HTTP API")
        if not self._request_lock.acquire(blocking=False):
            raise RuntimeError("another request is active on this standalone engine")
        try:
            return generate_single_request(self.engine, input_ids, **kwargs)
        finally:
            self._request_lock.release()
