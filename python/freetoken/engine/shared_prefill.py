"""Run a pending Full and an admitted text prefill against one set of MoE weights.

Attention metadata, logits, KV ownership, and commits stay separate. Advance both
batches through layer i before allowing the prefill streamer to reuse its bank.
"""
import torch
import triton
import triton.language as tl

from freetoken.kernel.fast_index_copy import fast_index_copy_multi_jit


@triton.jit
def _promotions(dst, src, count, slots, rows, size, counters, admissions, hits,
                cold_dst, cold_src, cold_n, prefetched, verify, unused,
                base, stage, E: tl.constexpr, PREFETCH: tl.constexpr):
    i = tl.arange(0, E)
    n = tl.load(count)
    use = i < n
    target = tl.load(dst + i, use, 0)
    eid = tl.load(src + i, use, 0)
    if PREFETCH:
        target += base
    if hits is not None:
        # Full reads physical slots. Overflow uses bank 0, safe because routed
        # prefill never streams the next layer before this Full has finished.
        cold = use & (tl.load(hits + eid, use, 0) == 0)
        pos = tl.cumsum(cold.to(tl.int32), 0) - 1
        tl.store(cold_dst + pos, target, cold)
        tl.store(cold_src + pos, eid, cold)
        tl.store(cold_n, tl.sum(cold.to(tl.int32), 0))
        if PREFETCH:
            # _publish_verify only installs ownership for a paired layer.
            # Attribute actual host fetches separately from D2D reuse.
            tl.store(prefetched + eid, 1, cold)
            tl.store(verify + eid, 1, cold)
            tl.store(unused + eid, 1, cold)
        use = use & ~cold
        n = tl.sum(use.to(tl.int32), 0)
        use = use & (target != stage + eid)
    else:
        # Whole-layer mode reads overflow in place. Do not overwrite the
        # other bank, which may be streaming the next prompt layer.
        use = use & (target >= 2 * E)
    pos = tl.cumsum(use.to(tl.int32), 0) - 1
    tl.store(slots + pos, target, use)
    tl.store(rows + pos, stage + eid, use)
    copied = tl.sum(use.to(tl.int32), 0)
    tl.store(size, copied)
    # Match STAT_NAMES: the admission kernels count the plan before its
    # source is known. Only actual host reads belong in demand/prefetch IO.
    tl.atomic_add(counters + (1 if PREFETCH else 0), -n)
    tl.atomic_add(counters + (14 if PREFETCH else 13), -n)
    tl.atomic_add(admissions, n)
    tl.atomic_add(admissions + 1, copied)


class SharedLayer:
    def __init__(self, ctrl):
        self.ctrl = ctrl
        self.defer_finish = False
        self.next_layer = None
        self.layer = None
        self.views = None
        self.hits = None

    def stage(self, layer, views, hits=None):
        if self.layer is not None:
            raise RuntimeError("Prefill advanced past an unconsumed expert bank")
        self.layer, self.views, self.hits = layer, views, hits
        if self.next_layer == layer.layer_id:
            from freetoken.moe.speculative_gpu import _signal_verify_prefetch
            li = self.next_layer
            plan = self.ctrl.verify_plans[li]
            self.admit(li, plan, prefetch=True)
            _signal_verify_prefetch[(1,)](self.ctrl.verify_ready, plan[3], li)
            self.next_layer = None

    def admit(self, li, plan, *, prefetch):
        ctrl = self.ctrl
        cache = ctrl.cache
        e = cache.num_experts
        buf = ctrl.overlap.device
        host = ctrl.overlap.host
        _promotions[(1,)](*plan[1:], *buf[1:], ctrl.counters, ctrl.overlap.admissions,
                          self.hits, *host[1:], ctrl.prefetched_device[li],
                          ctrl.verify_prefetched[li], ctrl.unused_prefetch[li],
                          cache.pool_bases[cache.pool_of_layer[li]], (li % 2) * e,
                          e, prefetch, num_warps=1)
        if self.hits is not None:
            ctrl._copy(li, host, physical=True, retire=False, kind="verify" if prefetch else None)
        feat = cache._copy_feat_bytes[cache.layer_layout[li]]
        fast_index_copy_multi_jit(ctrl.bank_ptrs, ctrl.bank_ptrs, feat, *buf[1:], blocks_per_bank=32)

    def verify(self, layer, hidden, weights, ids, slots):
        if self.layer is not layer:
            raise RuntimeError("Full and prefill must consume the same MoE layer")
        c, li = self.ctrl.cache, layer.layer_id
        if self.hits is None:
            result = layer._expert_gemm(c, hidden, weights, ids, views=self.views, n=layer.num_experts,
                                        alphas=c.alphas_for_layer(li), is_prefill=False)
        else:
            result = layer._expert_gemm(c, hidden, weights, slots, views=self.ctrl.bank_views, n=None,
                                        alphas=c.alphas_for_slots(li, physical=True), is_prefill=False)
        if not self.defer_finish:
            self.finish()
        return result

    def finish(self):
        self.ctrl.cache.release_prefill_layer(self.layer.layer_id)
        self.layer = self.views = self.hits = None
        self.ctrl.overlap.shared_layers += 1


class QwenJointGraph:
    """One Full graph per layer for a fixed batch and verification width."""

    def __init__(self, pool):
        self.pool = pool
        self.layers = {}
        self.hits = self.inputs = self.output = None

    def layer(self, layer, pair, model, batch):
        from freetoken.models.blocks import embed_input_ids

        li = pair.layer.layer_id
        if self.hits is None:
            self.hits = torch.empty_like(pair.hits)
        self.hits.copy_(pair.hits)
        pair.hits = self.hits
        if li in self.layers:
            graph, pair.next_layer, pair.ctrl.verify_inflight = self.layers[li]
            graph.replay()
            return

        def run():
            args = self.inputs if li else (embed_input_ids(model.model.embed_tokens, batch.input_ids, batch), None)
            hidden, residual = layer.forward(*args)
            # Both streams must survive prompt work and shared graph pool reuse.
            if li + 1 == pair.ctrl.cache.num_layers:
                h, _ = model.model.norm.forward(hidden, residual)
                tokens = model.lm_head.greedy(h).int()
                if self.output is None:
                    self.output = torch.empty_like(tokens), torch.empty_like(h)
                self.output[0].copy_(tokens)
                self.output[1].copy_(h)
            else:
                if self.inputs is None:
                    self.inputs = torch.empty_like(hidden), torch.empty_like(residual)
                self.inputs[0].copy_(hidden)
                self.inputs[1].copy_(residual)

        # The eager pass advances the live request once. Capture records the
        # same work and its Python prefetch state for subsequent batches.
        graph = torch.cuda.CUDAGraph()
        inflight = pair.ctrl.verify_inflight
        run()
        pair.ctrl.verify_inflight = inflight
        pair.next_layer = None
        with torch.cuda.graph(graph, stream=pair.ctrl.stream, pool=self.pool):
            run()
        self.pool = graph.pool()
        self.layers[li] = graph, pair.next_layer, pair.ctrl.verify_inflight


def paired_forward(engine, ctrl, full, prompt, *, qwen, verify_graph=None):
    from freetoken.models.blocks import embed_input_ids

    ctx, model = engine.ctx, engine.model
    core = model.model
    if not prompt.is_prefill or full.phase != "verify":
        raise ValueError("Joint Full and prefill require two distinct batches")
    # Qwen gathers its image rows during prompt preparation. Gemma reaches
    # this joint forward before Engine.forward_batch consumes the encoder jobs.
    if prompt.mm_gather_plan:
        if prompt.mm_embeds is None:
            engine._run_mm_encoder(prompt)
        if prompt.mm_embeds.shape[0] != prompt.mm_rows.numel():
            raise RuntimeError("Missing joint prefill image rows")
        engine.mm_joints = getattr(engine, "mm_joints", 0) + 1
    # Both may overwrite the shared staging area. Quiesce outstanding Pre
    # transfers before the first overwrite.
    ctrl.stream.wait_stream(ctrl.copy_stream)
    pair = SharedLayer(ctrl)
    pair.defer_finish = verify_graph is not None
    batches = (prompt, full)
    state = []
    for b in batches:
        if b is full and verify_graph is not None:
            state.append(())
            continue
        with ctx.forward_batch(b):
            x = embed_input_ids(core.embed_tokens, b.input_ids, b)
            state.append((x, None) if qwen else (x,))
    try:
        full.shared_layer = prompt.shared_layer = pair
        for layer in core.layers.op_list:
            for i, b in enumerate(batches):
                with ctx.forward_batch(b):
                    if b is full and verify_graph is not None:
                        verify_graph.layer(layer, pair, model, full)
                        pair.finish()
                        continue
                    out = layer.forward(*state[i])
                    state[i] = out if qwen else (out,)
            if pair.layer is not None:
                raise RuntimeError("Unpaired expert stage")
    finally:
        del full.shared_layer, prompt.shared_layer
    outputs = []
    for b, args in zip(batches, state):
        with ctx.forward_batch(b):
            if qwen and b is full and verify_graph is not None:
                outputs.append(verify_graph.output)
            elif qwen:
                h, _ = core.norm.forward(*args)
                outputs.append((model.lm_head.greedy(h).int(), h))
            else:
                if b is full and verify_graph is not None:
                    b.features.final_hidden(verify_graph.hidden)
                    outputs.append(verify_graph.logits)
                else:
                    outputs.append(model.project(core.norm.forward(*args)))
    prompt.joint_output = outputs[0]
    return outputs[1]
