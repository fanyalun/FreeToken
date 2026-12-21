"""Chain proposers whose committed features follow the target's paged KV slots."""
from __future__ import annotations

import json

import torch

from freetoken.core import get_global_ctx
from freetoken.models.qwen3_moe.eagle3 import Eagle3Draft
from freetoken.spec.proposer import Proposer, SpecProposal, check_draft_path
from freetoken.utils.hf import optional_hf_file


def _draft_config(path):
    check_draft_path(path)
    file = optional_hf_file(path, "config.json")
    if file is None:
        raise ValueError(f"{path} has no assistant config.json")
    with open(file, encoding="utf-8") as f:
        return json.load(f)


class _Features:
    def __init__(self, batch, taps):
        self.spans = [(r.table_idx, r.cached_len, r.device_len) for r in batch.reqs]
        self.wanted_layers = frozenset(taps)
        self.rows = {}

    def layer_output(self, layer_id, x, residual=None, num_streams=1):
        self.rows[layer_id] = x.clone() if residual is None else x + residual

    def final_hidden(self, x):
        if not self.wanted_layers:
            self.rows[None] = x


class _AssistantProposer(Proposer):
    taps = ()

    @classmethod
    def adjust_config(cls, config, override):
        super().adjust_config(config, override)
        if not config.speculative_draft_model_path:
            raise ValueError(f"{config.speculative_algorithm} on this target needs --speculative-draft-model-path")
        if config.use_dummy_weight or config.speculative_token_map:
            raise ValueError("external assistants require real weights and their own vocabulary mapping")
        if config.speculative_eagle_topk != 1 or config.speculative_num_draft_tokens is not None:
            raise ValueError("external assistants currently implement chain proposals (speculative_eagle_topk=1)")
        if config.speculative_graph not in (None, "eager") and config.speculative_mode != "three_level_gpu":
            raise ValueError("external assistants currently require eager execution")
        cls.check_target(_draft_config(config.speculative_draft_model_path), config.model_config)
        # The expert controller has its own stage graphs, outside generic verify capture.
        override("cuda_graph_bs", [])
        override("cuda_graph_max_bs", 0)

    @classmethod
    def num_steps(cls, config):
        return (3, config.speculative_num_steps if config.speculative_mode == "three_level_gpu" else 8)

    @classmethod
    def budget(cls, config):
        return 0, config.dtype.itemsize * config.model_config.hidden_size

    def __init__(self, config, target_model):
        super().__init__(config, target_model)
        self.embed = target_model.model.embed_tokens
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.hidden = None

    def attach(self, ctx):
        super().attach(ctx)
        if self.hidden is None:
            n = (ctx.num_pages + 1) * self.config.page_size
            self.hidden = torch.empty((n, self.config.model_config.hidden_size), device=ctx.device, dtype=self.config.dtype)

    def detach(self, *, keep_kv):
        if not keep_kv:
            self.hidden = None
        super().detach(keep_kv=keep_kv)

    def feature_sink(self, batch):
        return _Features(batch, self.taps)

    def propose(self, reqs, rows, pending):
        if self.config.speculative_mode == "three_level_gpu":
            # The scheduler reserves the whole window. Each real inner chain is generated
            # when its pre-verification batch can see the preceding round's features.
            ids = pending[:, None].expand(-1, self.k)
        else:
            ids = torch.stack([self.chain(r.table_idx, r.cached_len, token, self.k)
                               for r, token in zip(reqs, pending)])
        return SpecProposal(ids)

    def materialize(self, batch):
        self.hidden.index_copy_(0, batch.out_loc.long(), batch.features.rows[None])

    def on_prefill(self, batch, next_tokens_gpu):
        self.materialize(batch)

    def post_verify(self, batch, out, emitted):
        # The scheduler returns rejected slots to the allocator. Nothing keyed by a request
        # or a sequence length outlives rollback, eviction, cancellation or a slot reuse.
        self.materialize(batch)


class GemmaMTPProposer(_AssistantProposer):
    @staticmethod
    def check_target(c, target):
        t = c.get("text_config") or {}
        if (c.get("architectures") != ["Gemma4AssistantForCausalLM"] or not target.is_moe
                or c.get("backbone_hidden_size") != target.hidden_size or t.get("vocab_size") != target.vocab_size
                or t.get("num_kv_shared_layers", -1) != t.get("num_hidden_layers") or c.get("quantization_config")):
            raise ValueError("expected a matching Gemma 4 MoE MTP assistant with fully shared KV")
        specs = {g.is_swa: g for g in target.kv_cache_group_specs()}
        for swa, heads, dim in ((True, t["num_key_value_heads"], t["head_dim"]),
                                (False, t.get("num_global_key_value_heads") or t["num_key_value_heads"],
                                 t.get("global_head_dim") or t["head_dim"])):
            if swa not in specs or (heads, dim) != (specs[swa].num_kv_heads, specs[swa].head_dim):
                raise ValueError("Gemma assistant KV heads or head dimension do not match target")
        if t["sliding_window"] > target.swa_attention_group().sliding_window:
            raise ValueError("assistant requires more sliding KV than the target retains")

    def __init__(self, config, target_model):
        from transformers import Gemma4AssistantForCausalLM

        super().__init__(config, target_model)
        model, info = Gemma4AssistantForCausalLM.from_pretrained(
            config.speculative_draft_model_path, dtype=config.dtype, attn_implementation="eager",
            use_safetensors=True, output_loading_info=True,
        )
        if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError(f"incomplete or incompatible Gemma assistant weights: {info}")
        self.draft = model.eval().to(self.device)
        self.window = model.config.text_config.sliding_window
        self.draft_graph = None
        self.layers = {g.is_swa: g.layer_ids[-1] for g in config.model_config.kv_cache_group_specs()}

    def detach(self, *, keep_kv):
        self.draft_graph = None
        if hasattr(self, "trispec_pool"):
            del self.trispec_pool
        super().detach(keep_kv=keep_kv)

    def shared_kv(self, slots):
        pool = get_global_ctx().kv_cache
        result = {}
        slots = slots.view(-1, slots.shape[-1])
        for swa, layer in self.layers.items():
            loc = pool.translate_loc_from_full_to_swa(slots[:, -self.window:]) if swa else slots
            indices = loc.flatten().long()

            def gather(storage):
                cache = storage.flatten(0, 1)
                return cache.index_select(0, indices).view(*loc.shape, *cache.shape[1:]).transpose(1, 2)

            result["sliding_attention" if swa else "full_attention"] = (
                gather(pool.k_cache(layer)), gather(pool.v_cache(layer)))
        return result

    def propose(self, reqs, rows, pending):
        if self.config.speculative_mode == "three_level_gpu":
            return super().propose(reqs, rows, pending)
        return SpecProposal(self.chains(rows, [r.cached_len for r in reqs], pending, self.k))

    def chain(self, row, start, pending, n):
        rows = torch.tensor([row], dtype=torch.long, device=self.device)
        return self.chains(rows, [start], pending.reshape(1), n)[0]

    def chains(self, rows, starts, pending, depth):
        from freetoken.engine.sample import make_device_tensor
        from .gemma_graph import GemmaDraftGraph, draft_chain

        lengths = make_device_tensor(starts, torch.int64, self.device)
        maximum, bs = max(starts), len(starts)
        if ((self.config.speculative_graph == "full" or hasattr(self, "trispec_pool"))
                and depth == self.config.speculative_depth
                and maximum <= self.window and not self.draft.config.use_ordered_embeddings):
            if self.draft_graph is None:
                self.draft_graph = {}
            if bs not in self.draft_graph:
                self.draft_graph[bs] = GemmaDraftGraph(self, bs)
            return self.draft_graph[bs].forward(self, rows, lengths, pending, depth)
        return draft_chain(self, rows, lengths, pending.long(), depth, torch.arange(maximum, device=self.device))


class Eagle3Proposer(_AssistantProposer):
    check_target = staticmethod(Eagle3Draft.geometry)

    @classmethod
    def budget(cls, config):
        c = _draft_config(config.speculative_draft_model_path)
        _, _, kv, d = cls.check_target(c, config.model_config)
        return 0, config.dtype.itemsize * (config.model_config.hidden_size + 2*kv*d)

    def __init__(self, config, target_model):
        super().__init__(config, target_model)
        path = config.speculative_draft_model_path
        self.draft = Eagle3Draft(path, _draft_config(path), config.model_config, self.embed, self.device, config.dtype)
        self.taps = self.draft.taps
        self.kv = None

    def attach(self, ctx):
        super().attach(ctx)
        if self.kv is None:
            self.kv = self.hidden.new_empty((2, len(self.hidden), self.draft.kv_heads, self.draft.dim))

    def detach(self, *, keep_kv):
        if not keep_kv:
            self.kv = None
        super().detach(keep_kv=keep_kv)

    def materialize(self, batch):
        features = torch.cat([batch.features.rows[i] for i in self.taps], dim=-1)
        self.hidden.index_copy_(0, batch.out_loc.long(), self.draft.linear(features, "fc"))
        offset = 0
        for row, start, end in batch.features.spans:
            # Store an edge in the slot of its RIGHT token. A radix hit then restores
            # both its target feature and its EAGLE KV with the usual (unshifted) key.
            lo = max(1, start)
            if lo < end:
                ids = batch.input_ids[offset+lo-start : offset+end-start]
                slots = self.ctx.page_table[row, lo-1:end].long()
                x = self.draft.inputs(ids, self.hidden[slots[:-1]])
                k, v = self.draft.keys_values(x, torch.arange(lo-1, end-1, device=ids.device))
                self.kv[0].index_copy_(0, slots[1:], k)
                self.kv[1].index_copy_(0, slots[1:], v)
            offset += end - start

    def chain(self, row, start, pending, n):
        slots = self.ctx.page_table[row, :start].long()
        hidden = self.hidden[slots[-1]].reshape(1, -1)
        past = tuple(cache.index_select(0, slots[1:]) for cache in self.kv)
        token = pending.reshape(1)
        result = []
        for p in range(start-1, start-1+n):
            token, hidden, past = self.draft.step(token, hidden, torch.full((1,), p, device=self.device), past)
            result.append(token)
        return torch.cat(result)


@torch.inference_mode()
def generate_single_request(engine, input_ids, *, max_tokens, eos_ids, cancel, prompt_chunk_size, images):
    """A standalone Engine uses the same paged prefill, verify, drain and cancellation as serving."""
    import time
    from dataclasses import fields
    from freetoken.core import SamplingParams
    from freetoken.engine.config import EngineConfig
    from freetoken.engine.qwen_mtp import GenerationResult
    from freetoken.message import AbortBackendMsg, DetokenizeMsg, ErrorReplyMsg, UserMsg
    from freetoken.mm.processor import get_mm_processor
    from freetoken.scheduler import Scheduler, SchedulerConfig

    ids = torch.as_tensor(input_ids, dtype=torch.int32, device="cpu")
    if ids.ndim != 1 or not ids.numel() or type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("a nonempty 1D prompt and positive max_tokens are required")
    if prompt_chunk_size is not None and (type(prompt_chunk_size) is not int or prompt_chunk_size < 1):
        raise ValueError("prompt_chunk_size must be positive")
    cfg = engine.config
    result = GenerationResult([], 0.0, 0.0)
    eos = set(eos_ids)
    if any(type(t) is not int or not 0 <= t < cfg.model_config.vocab_size for t in eos):
        raise ValueError("EOS token outside vocabulary")
    if cancel is not None and cancel.is_set():
        return result
    msg = UserMsg(uid=0, input_ids=ids, sampling_params=SamplingParams(max_tokens=max_tokens))
    if images:
        processor = get_mm_processor(cfg.model_path, cfg.mm)
        if processor is None:
            raise ValueError("image input is not supported for this target")
        mm = processor.apply(ids, images)
        msg.input_ids, msg.mm_items = mm.input_ids, mm.mm_items
        msg.mrope_positions, msg.mrope_delta = mm.mrope_positions, mm.mrope_delta
    if len(msg.input_ids) + max_tokens > engine.max_seq_len:
        raise ValueError("prompt plus output cap exceeds context capacity")
    settings = {f.name: getattr(cfg, f.name) for f in fields(EngineConfig) if f.init}
    scfg = SchedulerConfig(**settings, offline_mode=True, cache_type="naive",
                           max_extend_tokens=min(prompt_chunk_size or 8192, cfg.max_forward_len))
    started = time.perf_counter()

    def collect(messages):
        for m in messages:
            if isinstance(m, ErrorReplyMsg):
                raise ValueError(m.error)
            if isinstance(m, DetokenizeMsg) and m.next_tokens:
                if not result.token_ids:
                    result.ttft_seconds = time.perf_counter() - started
                result.token_ids.extend(m.next_tokens)

    with torch.cuda.stream(engine.stream):
        scheduler = Scheduler(scfg, engine=engine)
        scheduler.eos_token_ids, scheduler.send_result = eos, collect
        with scheduler.engine_stream_ctx:
            engine.stream.wait_stream(scheduler.stream)
            scheduler._process_one_msg(msg)
            try:
                while scheduler.prefill_manager.runnable or scheduler.decode_manager.runnable:
                    if cancel is not None and cancel.is_set():
                        break
                    item = scheduler._schedule_next_batch()
                    if item is None:
                        raise RuntimeError("a standalone request could not be admitted within the cache budget")
                    out = scheduler._forward(item)
                    n = len(result.token_ids)
                    scheduler._process_last_data((item, out))
                    if item.batch.phase == "verify":
                        drafted = (item.batch.speculative_draft_counts or [engine.spec.k])[0]
                        accepted = int(out.emitted_cpu[0])
                        returned = len(result.token_ids) - n
                        result.rounds.append(dict(drafted=drafted, matched_drafts=accepted,
                                                  returned_drafts=min(accepted, returned), returned_tokens=returned))
            finally:
                if scheduler.prefill_manager.runnable or scheduler.decode_manager.runnable:
                    scheduler._process_one_msg(AbortBackendMsg(uid=0))
    result.wall_seconds = time.perf_counter() - started
    return result
