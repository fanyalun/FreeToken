"""BF16 and block-FP8 ready/cold projection overlap and second-buffer reuse for TriSpec."""
from contextlib import contextmanager
from functools import partial

import torch
import triton
import triton.language as tl

from freetoken import kernel, layers
from freetoken.kernel.fast_index_copy import fast_index_copy_multi_jit
from freetoken.kernel.triton.activation import _fast_ex2, _fast_tanh


@triton.jit
def _mark(dst, count, pending, counters, layer_counters, INDEX: tl.constexpr,
          BYTES: tl.constexpr, E: tl.constexpr, CAP: tl.constexpr):
    # The controller serializes layers. Finish marking all physical destinations
    # before the projection kernels can see this plan, including an empty plan.
    slot = tl.arange(0, CAP)
    tl.store(pending + slot, 0)
    n = tl.load(count)
    if counters is not None:
        tl.atomic_add(counters + INDEX, n * BYTES)
        tl.atomic_add(layer_counters + INDEX, n * BYTES)
    i = tl.arange(0, E)
    ok = i < n
    physical = tl.load(dst + i, ok, 0)
    tl.debug_barrier()
    tl.store(pending + physical, 1, ok)


@triton.jit
def _expert(a, b, out, weights, slots, pending, N, K,
            TOP_K: tl.constexpr, DOWN: tl.constexpr, MUL: tl.constexpr,
            COLD: tl.constexpr, ACT: tl.constexpr,
            BN: tl.constexpr, BK: tl.constexpr):
    r = tl.program_id(0)
    block = tl.program_id(1)
    expert = tl.load(slots + r).to(tl.int64)
    weight = tl.load(weights + r)
    valid = (expert >= 0) & (weight != 0.)
    cold = tl.load(pending + expert, valid, 0) != 0
    j = tl.arange(0, BN)
    # Hot down is the only writer for dropped routes. Both projections
    # skip their weight and activation reads, including all padding lanes.
    if not valid:
        if DOWN and not COLD:
            tl.store(out + r * N + block * BN + j, 0.)
        return
    if cold != COLD:
        return
    row = r if DOWN else r // TOP_K
    if ACT:
        col = block * (BN // 2) + j // 2 + (j % 2) * (N // 2)
    else:
        col = block * BN + j
    k = tl.arange(0, BK)
    x = a + row * K + k
    w = b + expert * N * K + col[None,:] * K + k[:,None]
    accum = tl.zeros((BN,),tl.float32)
    for _ in range(0,tl.cdiv(K,BK)):
        v = tl.load(x)
        tile = tl.load(w)
        accum += tl.sum(v[:,None] * tile,axis=0)
        x += BK
        w += BK
    if MUL:
        accum *= weight
    if ACT:
        # Preserve the intermediate BF16 rounding of the original two kernels.
        gate, up = tl.split(tl.reshape(accum.to(tl.bfloat16).to(tl.float32),(BN//2,2)))
        if ACT == 1:
            value = gate / (1. + _fast_ex2(-gate * 1.4426950408889634))
        else:
            z = 0.7978845608028654 * (gate + 0.044715 * gate * gate * gate)
            value = 0.5 * gate * (1. + _fast_tanh(z))
        idx = block * (BN // 2) + tl.arange(0,BN // 2)
        tl.store(out + r * (N // 2) + idx, (value * up).to(tl.bfloat16))
    else:
        tl.store(out + r * N + col,accum.to(tl.bfloat16))


def _fused(x, w1, w2, weights, slots, activation, weight_input, alpha, limit,
             plan, gate_ready, down_ready, main, e, pending):
    m, top = slots.shape
    n = slots.numel()
    assert all(t.is_contiguous() for t in (x,w1,w2,weights,slots))
    assert weights.dtype == torch.float32 and slots.dtype == torch.int32
    assert x.dtype == torch.bfloat16 and x.shape == (m,w1.shape[2])
    assert w1.shape[2]%64 == w2.shape[2]%64 == 0
    assert activation in ('silu','gelu_tanh')
    act_kind = 1 if activation == "silu" else 2
    act = x.new_empty((n, w2.shape[2]))
    down = x.new_empty((m, top, w2.shape[1]))
    for cold in (False,True):
        if cold:
            main.wait_event(gate_ready)
        _expert[(n,w1.shape[1]//32)](
            x,w1,act,weights,slots,pending,w1.shape[1],w1.shape[2],
            top,False,weight_input,cold,act_kind,32,64,num_warps=8)
        if cold:
            main.wait_event(down_ready)
        _expert[(n,w2.shape[1]//32)](
            act,w2,down,weights,slots,pending,w2.shape[1],w2.shape[2],
            top,True,not weight_input,cold,0,32,64,num_warps=8)
    result = torch.empty_like(x)
    kernel.moe_sum_reduce_triton(down,result)
    return result


@triton.jit
def _order(slots, weights, dst, n, pending, order, sizes, nr,
           BLOCK: tl.constexpr, EXPERTS: tl.constexpr, CAP: tl.constexpr):
    # A single CTA builds the map after the old overflow copies have joined.
    slot = tl.arange(0, CAP)
    tl.store(pending + slot, 0)
    tl.debug_barrier()
    i = tl.arange(0, EXPERTS)
    ok = i < tl.load(n)
    physical = tl.load(dst + i, ok, 0)
    tl.store(pending + physical, 1, ok)
    tl.debug_barrier()
    r = tl.arange(0, BLOCK)
    s = tl.load(slots + r, r < nr, -1)
    live = (s >= 0) & (tl.load(weights + r, r < nr, 0.) != 0.)
    cold = tl.load(pending + s, live, 0) != 0
    hot = live & ~cold
    h = tl.cumsum(hot.to(tl.int32), 0)
    c = tl.cumsum(cold.to(tl.int32), 0)
    tl.store(order + h - 1, r, hot)
    tl.store(order + nr + c - 1, r, cold)
    tl.store(sizes, tl.sum(hot.to(tl.int32), 0))
    tl.store(sizes + 1, tl.sum(cold.to(tl.int32), 0))


@triton.jit
def resident_decode(a, b, out, weights, slots, order, size, N, K,
                    TOP_K: tl.constexpr, DOWN: tl.constexpr, MUL: tl.constexpr,
                    BN: tl.constexpr, BK: tl.constexpr):
    # Match the native decode kernel's BF16 dot and reduction geometry.
    index = tl.program_id(0)
    if index >= tl.load(size):
        return
    route = tl.load(order + index)
    expert = tl.load(slots + route).to(tl.int64)
    row = route if DOWN else route // TOP_K
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    x = a + row * K + k
    w = b + expert * N * K + col[None, :] * K + k[:, None]
    accum = tl.zeros((BN,), tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        v = tl.load(x)
        tile = tl.load(w, mask=col[None, :] < N, other=0.)
        accum += tl.sum(v[:, None] * tile, axis=0)
        x += BK
        w += BK
    if MUL:
        accum *= tl.load(weights + route)
    tl.store(out + route * N + col, accum.to(tl.bfloat16), col < N)


def _grouped(x, w1, w2, weights, slots, activation, weight_input, alpha, limit,
             plan, gate_ready, down_ready, main, e, pending, *, scales=None):
    m, top = slots.shape
    n = slots.numel()
    gate_dim = w1.shape[1]
    assert all(t.is_contiguous() for t in (x, w1, w2, weights, slots))
    assert weights.dtype == torch.float32 and slots.dtype == torch.int32
    assert x.dtype == torch.bfloat16 and x.shape == (m, w1.shape[2])
    assert w1.shape[2] % 64 == w2.shape[2] % 64 == 0
    order = torch.empty(2*n, dtype=torch.int32, device=x.device)
    sizes = torch.empty(2, dtype=torch.int32, device=x.device)
    _order[(1,)](slots, weights, plan[1], plan[3], pending, order, sizes, n,
                 triton.next_power_of_2(n), e, pending.numel(), num_warps=4)
    fused = scales is not None and activation == "silu" and not weight_input
    gate = None if fused else torch.zeros((n, gate_dim), dtype=x.dtype, device=x.device)
    act = torch.empty((n, gate_dim//2), dtype=x.dtype, device=x.device)
    # Do not alias the two projections. Cold activation must not clobber
    # completed resident outputs. Dropped and padded lanes stay exactly zero.
    down = torch.zeros((m, top, w2.shape[1]), dtype=x.dtype, device=x.device)

    def project(src, bank, dst, cold, is_down):
        N, K = bank.shape[1:]
        if scales is not None:
            from freetoken.kernel.triton.fp8_blockscale_moe import _decode_gemm

            _decode_gemm(src, bank, scales[int(is_down)], dst.view(m, top, -1), weights, slots,
                         weight_input != is_down, is_down, order=order[cold*n:], size=sizes[cold:],
                         fuse_silu=fused and not is_down)
            return
        resident_decode[(n, triton.cdiv(N, 32))](
            src, bank, dst, weights, slots, order[cold*n:], sizes[cold:], N, K,
            top, is_down, weight_input != is_down, 32, 64, num_warps=8)

    for cold in (0, 1):
        if cold:
            main.wait_event(gate_ready)
        project(x, w1, act if fused else gate, cold, False)
        if not fused:
            layers.gated_act_and_mul(activation, gate, act, alpha=alpha, limit=limit)
        if cold:
            main.wait_event(down_ready)
        project(act, w2, down, cold, True)
    result = torch.empty_like(x)
    kernel.moe_sum_reduce_triton(down, result)
    return result


@triton.jit
def _partition(dst, src, count, lookup, heat, host_dst, host_src, host_n, gpu_dst, gpu_src, gpu_n,
               keep_dst, keep_src, keep_n, stats, saved, diag, base, K, E: tl.constexpr, PRE: tl.constexpr):
    i = tl.arange(0, E)
    valid = i < tl.load(count)
    eid = tl.load(src + i, valid, 0)
    target = tl.load(dst + i, valid, 0)
    slot = tl.load(lookup + eid, valid, -1)
    local = valid & (slot >= 0)
    archived = local
    if diag is not None:
        staged = local & (slot >= 2 * E)
        origin = slot // (2 * E)
        slot = slot & (2 * E - 1)
        # Invalidate the prediction after this first demand. The D2D read
        # precedes any new proposal or archive on the same compute stream.
        tl.store(lookup + eid, -1, staged)
        tl.atomic_add(stats + (38 if PRE else 39), tl.sum(staged.to(tl.int32), 0))
        tl.atomic_add(diag + 2, tl.sum((staged & (origin == 1)).to(tl.int32), 0))
        tl.atomic_add(diag + 3, tl.sum((staged & (origin == 2)).to(tl.int32), 0))
        tl.atomic_add(diag + 4, tl.sum((staged & (origin == 3)).to(tl.int32), 0))
        if not PRE:
            tl.atomic_add(stats + 15, tl.sum((staged & (origin == 3)).to(tl.int32), 0))
        wrong = local & ((slot < base) | (slot >= base + K) | (origin > 3))
        tl.atomic_add(diag + 1, tl.sum(wrong.to(tl.int32), 0))
        archived = local & ~staged
    cold = valid & ~local
    a = tl.cumsum(cold.to(tl.int32), 0) - 1
    b = tl.cumsum(local.to(tl.int32), 0) - 1
    tl.store(host_src + a, eid, cold)
    tl.store(host_dst + a, target, cold)
    tl.store(gpu_src + b, slot, local)
    tl.store(gpu_dst + b, target, local)
    n = tl.sum(local.to(tl.int32), 0)
    tl.store(host_n, tl.sum(cold.to(tl.int32), 0))
    tl.store(gpu_n, n)
    tl.atomic_add(stats, -n)
    tl.atomic_add(stats + (12 if PRE else 13), -n)
    tl.atomic_add(saved + (0 if PRE else 1), tl.sum(archived.to(tl.int32), 0))
    if not PRE:
        # Only rows sourced from this layer's current overflow. Rank by recent
        # accepted heat then previous reuse, with ascending expert ID as tie break.
        spill = valid & (target < E)
        hot = tl.load(heat + eid, spill, 0).to(tl.int64)
        key = tl.where(spill, -(2 * hot + archived.to(tl.int64)), 1) * E + i
        order = (tl.sort(key) & (E - 1)).to(tl.int32)
        size = tl.minimum(tl.sum(spill.to(tl.int32), 0), K)
        mark = i < size
        from_slot = tl.gather(target, order, 0)
        tl.store(keep_src + i, from_slot, mark)
        tl.store(keep_dst + i, base + i, mark)
        tl.store(keep_n, size)
        tl.atomic_add(saved + 2, size)


@triton.jit
def _publish(lookup, src, dst, n, diag, E: tl.constexpr):
    # Native overflow slot == expert id. Give each expert one writer.
    i = tl.arange(0, E)
    j = tl.arange(0, 8)
    hit = j < tl.load(n)
    expert = tl.load(src + j, hit, -1)
    local = tl.load(dst + j, hit, -1)
    value = tl.max(tl.where(i[:, None] == expert[None, :], local[None, :], -1), 1)
    if diag is not None:
        tl.atomic_add(diag + 5, tl.sum((tl.load(lookup + i) >= 2 * E).to(tl.int32), 0))
    tl.store(lookup + i, value)


@triton.jit
def _prompt_plan(hits, mapping, base, stage, host_dst, host_src, host_n,
                 local_dst, local_src, local_n, stats, E: tl.constexpr):
    # Keep logical IDs in the stage. No decode slot is allocated or evicted.
    e = tl.arange(0, E)
    used = tl.load(hits + e) > 0
    slot = tl.load(mapping + e)
    cold = used & (slot < 0)
    local = used & (slot >= 0)
    a = tl.cumsum(cold.to(tl.int32), 0) - 1
    b = tl.cumsum(local.to(tl.int32), 0) - 1
    tl.store(host_dst + a, stage + e, cold)
    tl.store(host_src + a, e, cold)
    tl.store(local_dst + b, stage + e, local)
    tl.store(local_src + b, base + slot, local)
    reads = tl.sum(cold.to(tl.int32), 0)
    copies = tl.sum(local.to(tl.int32), 0)
    tl.store(host_n, reads)
    tl.store(local_n, copies)
    tl.atomic_add(stats, reads)
    tl.atomic_add(stats + 1, copies)


class RoutedPrefill:
    """Identical demand-only prompt transfers for AR, two-level and TriSpec."""

    diag = None

    def __init__(self, cache):
        from .speculative_gpu import copy_plan

        self.e = cache.num_experts
        self.prompt_counts = torch.zeros(2, dtype=torch.int64, device=cache.device)
        self.prompt_layers = 0
        self.host = copy_plan(self.e, cache.device)
        self.device = copy_plan(self.e, cache.device)

    @contextmanager
    def stage_prompt(self, cache, li, hits):
        """Overlap this layer's routed copies with the model's shared MLP."""
        if li == 0:
            # Begin invalidates all of bank B, including unconsumed predictions.
            if self.diag is not None:
                self.diag[6].add_((self.lookup >= 2 * self.e).sum())
            cache.begin_prefill()
        self.prompt_layers += 1
        main, copy = torch.cuda.current_stream(cache.device), cache.prefill_copy_stream
        bank = cache._copy_dst_ptrs
        feat = cache._copy_feat_bytes[cache.layer_layout[li]]
        # The previous Full may still be using the shared scratch plans.
        copy.wait_stream(main)
        with torch.cuda.stream(copy):
            _prompt_plan[(1,)](hits, cache.slot_for_id[li], cache.pool_bases[cache.pool_of_layer[li]],
                                li % 2 * self.e, *self.host[1:], *self.device[1:],
                                self.prompt_counts, self.e, num_warps=1)
            fast_index_copy_multi_jit(bank, cache._copy_src_ptrs[li], feat, *self.host[1:])
            fast_index_copy_multi_jit(bank, bank, feat, *self.device[1:], blocks_per_bank=32)
        try:
            yield cache.stage_views(li, li % 2)
        finally:
            main.wait_stream(copy)


class Overlap(RoutedPrefill):
    """One plan per layer on the engine stream. All device state survives graph replay."""

    def __init__(self, ctrl, qwen, *, priority=False):
        cache = ctrl.cache
        e, count = cache.num_experts, cache.num_layers
        schema = tuple(cache.bank_schema)
        if schema == ("gate_up", "down"):
            gate, down = ctrl.bank_views
            valid = gate.dtype == down.dtype == torch.bfloat16
            self.project = _fused if qwen else _grouped
        elif qwen and schema == ("gate_up", "gate_up_scale", "down", "down_scale"):
            gate, gs, down, ds = ctrl.bank_views
            valid = all(w.dtype == torch.float8_e4m3fn and s.dtype == torch.bfloat16
                        and w.shape[1] % 128 == w.shape[2] % 128 == 0
                        and s.shape[:2] == (w.shape[0], w.shape[1] // 128)
                        and s.shape[2] >= w.shape[2] // 128 for w, s in ((gate, gs), (down, ds)))
            self.project = partial(_grouped, scales=(gs, ds))
        else:
            raise ValueError(f"Unsupported TriSpec expert banks: {schema}")
        if not (cache._copy_fused_ok and cache.decode_target == "gpu" and not ctrl.hybrid_phases
                and valid
                and e == (256 if qwen else 128) and count < e <= count * 8
                and min(cache.pool_bases) >= 2*e and len(set(ctrl.expert_bytes)) == 1
                and gate.shape == (down.shape[0], 2*down.shape[2], down.shape[1])):
            raise ValueError("Expected BF16 or Qwen block-FP8 expert banks and buffered GPU pools")
        self.weights = gate, down
        self.priority = priority
        self.e, self.layers = e, count
        self.bytes = ctrl.expert_bytes[0]
        self.pending = torch.empty(triton.next_power_of_2(gate.shape[0]), device=cache.device, dtype=torch.int8)
        self.saved = torch.zeros(3, dtype=torch.int64, device=cache.device)
        self.lookup = torch.full((count, e), -1, dtype=torch.int32, device=cache.device)
        if ctrl.staged_prefetch:
            self.diag = torch.zeros(7, dtype=torch.int64, device=cache.device)
            self.proposals = torch.empty((3, count), dtype=torch.int32, device=cache.device)
        self.shared_layers = 0
        self.admissions = torch.zeros(2, dtype=torch.int64, device=cache.device)
        super().__init__(cache)
        self.keep = ctrl._new_plan()
        self.banks = []
        # Each projection's ready event must cover both the weights and their block scales.
        width = len(schema) // 2
        for li in range(count):
            feat = cache._copy_feat_bytes[cache.layer_layout[li]]
            self.banks.append([tuple(t[j:j+width] for t in (ctrl.bank_ptrs, cache._copy_src_ptrs[li], feat))
                               for j in (0, width)])
        # Both prefill policies can overwrite either stage.
        cache.trispec_overflow = self.lookup

    def prefetch(self, ctrl, li, *, verify):
        from .trispec_stage import plan_layer

        plan = ctrl.verify_plans[li] if verify else ctrl.layer_plans[li]
        plan_layer(ctrl, li, plan, verify)
        ctrl.copy_stream.wait_stream(ctrl.stream)
        with torch.cuda.stream(ctrl.copy_stream):
            ctrl._copy(li, plan, physical=True, retire=False, kind="verify" if verify else "layer")

    def stage_metrics(self):
        dropped, bad, pre, gap, full, expired, flushed = self.diag.tolist()
        return dict(displaced_archive=dropped, invalid_stage=bad,
                    stage_pre_used=pre, stage_gap_used=gap, stage_verify_used=full,
                    stage_expired=expired, stage_flush=flushed,
                    stage_remaining=int((self.lookup >= 2 * self.e).sum()),
                    stage_d2d_bytes=(pre + gap + full) * self.bytes)

    def transfer(self, ctrl, li):
        from .speculative_gpu import _count_copy_bytes

        e, count = self.e, self.layers
        start = e + li*e//count
        end = e + (li+1)*e//count
        plan = ctrl.plans[0]
        _partition[(1,)](*plan[1:], self.lookup[li], ctrl.heat[li], *self.host[1:], *self.device[1:],
                         *self.keep[1:], ctrl.counters, self.saved, self.diag, start, end-start, e,
                         ctrl.phase == "preverify", num_warps=1)
        # Reused rows must be read before the next archive overwrites them.
        if ctrl.staged_prefetch and ctrl.phase == "verify" and li > 0:
            # Layer i-1 issued i's staging copy on this stream. Finish
            # reading its plan before allowing a demand to reuse that row.
            ctrl.stream.wait_stream(ctrl.copy_stream)
        self._local_copy(ctrl, li, self.device)
        if self.project is _fused:
            _mark[(1,)](self.host[1], self.host[3], self.pending, ctrl.transfer_bytes,
                        ctrl.layer_transfer_bytes[li], int(ctrl.phase == "verify"), self.bytes, e,
                        self.pending.numel(), num_warps=4)
        else:
            _count_copy_bytes[(1,)](self.host[3], ctrl.transfer_bytes, int(ctrl.phase == "verify"),
                                    self.bytes, ctrl.layer_transfer_bytes[li])
        gate, down = self.banks[li]
        io = ctrl.copy_stream
        io.wait_stream(ctrl.stream)
        with torch.cuda.stream(io):
            fast_index_copy_multi_jit(*gate, *self.host[1:])
            gate_ready = io.record_event()
            fast_index_copy_multi_jit(*down, *self.host[1:])
            return gate_ready, io.record_event()

    def _local_copy(self, ctrl, li, plan):
        c = ctrl.cache
        feat = c._copy_feat_bytes[c.layer_layout[li]]
        fast_index_copy_multi_jit(ctrl.bank_ptrs, ctrl.bank_ptrs, feat, *plan[1:], blocks_per_bank=32)

    def compute(self, ctrl, layer, hidden, weights, slots, events):
        out = self.project(hidden, *self.weights, weights, slots, layer.activation, layer.apply_router_weight_on_input,
                           layer.alpha, layer.limit, self.host, *events, ctrl.stream, self.e, self.pending)
        if ctrl.phase == "verify":
            li = layer.layer_id
            self._local_copy(ctrl, li, self.keep)
            _publish[(1,)](self.lookup[li], self.keep[2], self.keep[1], self.keep[3], self.diag, self.e, num_warps=1)
        return out
