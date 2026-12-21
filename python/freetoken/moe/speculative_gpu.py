from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from freetoken.core import get_active_batch
from .speculative_cache import NoEvictableSlot


STAT_NAMES = (
    "demand_loads", "prefetch_loads", "preverify_native_routes", "preverify_retained_routes",
    "verify_native_routes", "verify_retained_routes", "target_unique_experts", "target_initial_missing",
    "target_timely_prefetch", "layer_prefetch_loads", "gap_prefetch_loads", "route_calls",
    "preverify_demand_loads", "verify_demand_loads",
    "verify_prefetch_loads", "verify_prefetch_used", "verify_prefetch_capacity_shortfall",
    "hybrid_cpu_routes", "hybrid_cpu_unique_experts", "hybrid_gpu_routes",
    "hybrid_preverify_cpu_routes", "hybrid_verify_cpu_routes",
    "hybrid_preverify_cpu_unique_experts", "hybrid_verify_cpu_unique_experts",
    "preverify_threshold_retained_routes", "preverify_extra_hit_routes",
    "target_predicted_expert_intersection", "preverify_predicted_unique_experts",
    "demand_prediction_reclaims", "prefetch_prediction_reclaims", "cache_conflict_windows",
    "cce_native_routes", "cce_replaced_routes", "cce_ready_routes",
    "moe_spec_layer_calls", "moe_spec_unique_experts", "moe_spec_budget_violations", "moe_spec_cold_experts",
    "buffered_prefetch_first_used_pre", "buffered_prefetch_first_used_full",
)

BYTE_NAMES = ("preverify_demand_loads", "verify_demand_loads", "layer_prefetch_loads",
              "gap_prefetch_loads", "verify_prefetch_loads", "target_timely_prefetch", "verify_prefetch_used")

_CCE_NATIVE = tl.constexpr(STAT_NAMES.index("cce_native_routes"))
_CCE_REPLACED = tl.constexpr(STAT_NAMES.index("cce_replaced_routes"))
_CCE_READY = tl.constexpr(STAT_NAMES.index("cce_ready_routes"))
_MOE_SPEC_CALLS = tl.constexpr(STAT_NAMES.index("moe_spec_layer_calls"))
_MOE_SPEC_UNIQUE = tl.constexpr(STAT_NAMES.index("moe_spec_unique_experts"))
_MOE_SPEC_VIOLATIONS = tl.constexpr(STAT_NAMES.index("moe_spec_budget_violations"))
_MOE_SPEC_COLD = tl.constexpr(STAT_NAMES.index("moe_spec_cold_experts"))
_PREVERIFY_CACHE_CONFLICT = tl.constexpr(5)


@triton.jit
def _moe_spec_shortlist(logits, shortlist, valid_rows, row_mask, stride_row, stride_expert,
                        ROWS: tl.constexpr, EXPERTS: tl.constexpr, BUDGET: tl.constexpr,
                        BLOCK_ROWS: tl.constexpr, BLOCK_EXPERTS: tl.constexpr,
                        mapping=None, pending=None):
    experts = tl.arange(0, BLOCK_EXPERTS)
    ranked = experts
    if BUDGET:
        score = tl.full((BLOCK_EXPERTS,), 0, tl.float32)
        for tile in range(tl.cdiv(ROWS, BLOCK_ROWS)):
            rows = tile * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
            valid = rows < ROWS
            if valid_rows is not None:
                valid &= rows < tl.load(valid_rows)
            if row_mask is not None:
                valid &= tl.load(row_mask + rows, rows < ROWS, False)
            present = valid[:, None] & (experts[None, :] < EXPERTS)
            raw = tl.load(logits + rows[:, None] * stride_row + experts[None, :] * stride_expert,
                          present, 0).to(tl.float32)
            raw = tl.where(experts[None, :] < EXPERTS, raw, -float("inf"))
            mass = tl.exp(raw - tl.max(raw, 1)[:, None])
            probabilities = mass / tl.sum(mass, 1)[:, None]
            score += tl.sum(tl.where(present & (probabilities == probabilities), probabilities, 0.0), 0)
        # Nonnegative float bit order matches probability order. Lower IDs win ties.
        key = (score.to(tl.uint32, bitcast=True).to(tl.uint64) << 32) | (BLOCK_EXPERTS - 1 - experts).to(tl.uint64)
        ordered = tl.sort(key, descending=True)
        ranked = BLOCK_EXPERTS - 1 - ordered.to(tl.uint32).to(tl.int32)
    keep = experts < BUDGET
    if mapping is not None:
        slot = tl.load(mapping + ranked, ranked < EXPERTS, -1)
        keep |= (slot >= 0) & (tl.load(pending + slot, slot >= 0, 1) == 0)
    tl.store(shortlist + ranked, keep, ranked < EXPERTS)


@triton.jit(do_not_specialize=["layer"])
def _rerank_cache_prior(logits, weights, ids, mapping, pending, biases, stats, layer,
                        stride_row, stride_expert, valid_rows, row_mask,
                        EXPERTS: tl.constexpr, BLOCK: tl.constexpr, TOP_K: tl.constexpr,
                        PROTECTED: tl.constexpr, RENORMALIZE: tl.constexpr):
    row = tl.program_id(0)
    valid = row >= 0
    if valid_rows is not None:
        valid &= row < tl.load(valid_rows)
    if row_mask is not None:
        valid &= tl.load(row_mask + row)
    if valid:
        experts = tl.arange(0, BLOCK)
        lanes = tl.arange(0, TOP_K)
        native = tl.load(ids + row * TOP_K + lanes)
        raw = tl.load(logits + row * stride_row + experts * stride_expert,
                      experts < EXPERTS, -float("inf")).to(tl.float32)
        slots = tl.load(mapping + layer * EXPERTS + experts, experts < EXPERTS, -1)
        ready = (slots >= 0) & (tl.load(pending + slots, slots >= 0, 1) == 0)
        ranked = raw + tl.where(ready, tl.load(biases + layer), 0.0)
        ranked = tl.where(ranked == ranked, ranked, -1e30)
        ranked = tl.where(experts < EXPERTS, ranked, -float("inf"))
        selected = native
        if PROTECTED:
            protected = tl.sum(((experts[:, None] == native[None, :]) &
                                (lanes[None, :] < PROTECTED)).to(tl.int32), 1) > 0
            ranked = tl.where(protected, -float("inf"), ranked)
        for rank in tl.static_range(PROTECTED, TOP_K):
            maximum = tl.max(ranked, 0)
            winner = tl.min(tl.where((ranked == maximum) & (experts < EXPERTS), experts, BLOCK), 0)
            selected = tl.where(lanes == rank, winner, selected)
            ranked = tl.where(experts == winner, -float("inf"), ranked)
        in_native = tl.sum((selected[:, None] == native[None, :]).to(tl.int32), 1) > 0
        replaced = tl.sum((~in_native).to(tl.int32), 0)
        if replaced > 0:
            # Cache bias changes selection only. Keep native math when the set is unchanged.
            chosen = tl.gather(raw, selected, 0)
            normalized = tl.exp(chosen - tl.max(raw, 0))
            if RENORMALIZE:
                normalizer = tl.sum(normalized, 0)
            else:
                normalizer = tl.sum(tl.exp(raw - tl.max(raw, 0)), 0)
            normalized /= tl.where(normalizer > 0.0, normalizer, 1.0)
            tl.store(weights + row * TOP_K + lanes, normalized)
            tl.store(ids + row * TOP_K + lanes, selected)
            tl.atomic_add(stats + _CCE_REPLACED, replaced)


@triton.jit
def _prediction_victim(available, counts, usage, slots):
    coldest = tl.min(tl.where(available, counts, 2147483647), 0)
    eligible = available & (counts == coldest)
    oldest = tl.min(tl.where(eligible, usage, 9223372036854775807), 0)
    return tl.min(tl.where(eligible & (usage == oldest), slots, 2147483647), 0)


@triton.jit
def _prefetch_priority(position, column, layer, LAYERS: tl.constexpr, TOPK: tl.constexpr, WIDTH: tl.constexpr = 0):
    if WIDTH:
        return (layer * WIDTH + position) * TOPK + column
    return (position * LAYERS + layer) * TOPK + column


@triton.jit
def _plan(ids, weights, mapping, pending, refs, history, ready_history, widths, final_history,
          queue, demand, output_slots, output_weights, cursor, stats, initial, prefetched, used,
          LAYER, LAYERS: tl.constexpr, EXPERTS: tl.constexpr, ROWS: tl.constexpr,
          TOPK: tl.constexpr, MAX_ROWS: tl.constexpr, PREVERIFY: tl.constexpr,
          N: tl.constexpr, E: tl.constexpr, error, CHECK_PENDING: tl.constexpr,
          weight_history, keep_history, KEEP_HITS: tl.constexpr, RENORMALIZE: tl.constexpr,
          COLLECT_SIGNALS: tl.constexpr, INNER_ROWS: tl.constexpr = 4, valid_rows=None,
          verify_prefetched=None, POLICY: tl.constexpr = False, RETAIN_TOPK: tl.constexpr = 4,
          importance=None, TAU: tl.constexpr = 0.0, RETAIN_ROUTES: tl.constexpr = True,
          selected_mask=None, transfer_bytes=None, EXPERT_BYTES: tl.constexpr = 0, layer_transfer_bytes=None,
          row_mask=None, CACHE_PRIOR: tl.constexpr = False, MOE_SPEC_BUDGET: tl.constexpr = -1,
          MOE_SPEC_KEEP_HITS: tl.constexpr = False,
          ROWS_PER_REQUEST: tl.constexpr = 0, row_positions=None, PREFETCH_TOP_K: tl.constexpr = 0,
          prefetch_ids=None, PROTECT_TOP_K: tl.constexpr = 0, hint_history=None,
          prefix_routes=None, PREFIX_WIDTH: tl.constexpr = 0, BUFFERED: tl.constexpr = False,
          ROUTER_RANKED: tl.constexpr = False):
    k = tl.arange(0, N)
    rows = ROWS if valid_rows is None else tl.load(valid_rows)
    valid = k < rows * TOPK
    if row_mask is not None:
        valid &= tl.load(row_mask + k // TOPK, k < ROWS * TOPK, False)
    e = tl.load(ids + k, valid, 0)
    w = tl.load(weights + k, valid, 0)
    valid_native = valid
    if PREVERIFY and MOE_SPEC_KEEP_HITS:
        valid &= e >= 0
        e = tl.where(valid, e, 0)
    loop = tl.load(cursor)
    owner = LAYER * EXPERTS + e
    slot = tl.load(mapping + owner, valid, -1)
    ready = valid & (slot >= 0) & (tl.load(pending + tl.maximum(slot, 0), valid, 0) == 0)
    if CHECK_PENDING and not POLICY:
        if tl.sum((valid & (slot >= 0) & ~ready).to(tl.int32), 0) > 0:
            tl.store(error, 3)
    experts = tl.arange(0, E)
    if PREVERIFY:
        # Replacing a layer observation is idempotent during graph warmup/replay.
        base = (loop * LAYERS + LAYER) * INNER_ROWS * TOPK
        hints = history if hint_history is None else hint_history
        old = tl.load(hints + base + k, k < INNER_ROWS * TOPK, -1)
        candidate, candidate_valid = e, valid
        if prefetch_ids is not None:
            # Routing can replace or omit native experts when restricting compute.
            candidate = tl.load(prefetch_ids + k, valid_native, -1)
            candidate_valid = valid_native & (candidate >= 0) & (candidate < EXPERTS)
        column = k % TOPK
        new_count = tl.histogram(e, E, mask=valid)
        old_mask = old >= 0
        if PROTECT_TOP_K:
            old_mask &= column < PROTECT_TOP_K
            new_refs = tl.histogram(candidate, E, mask=candidate_valid & (column < PROTECT_TOP_K))
        else:
            new_refs = new_count
        old_count = tl.histogram(old, E, mask=old_mask)
        if MOE_SPEC_BUDGET >= 0:
            unique = tl.sum((new_count > 0).to(tl.int32), 0)
            cold = tl.histogram(e, E, mask=valid & ~ready)
            cold_unique = tl.sum((cold > 0).to(tl.int32), 0)
            budgeted = cold_unique if MOE_SPEC_KEEP_HITS else unique
            tl.atomic_add(stats + _MOE_SPEC_CALLS, 1)
            tl.atomic_add(stats + _MOE_SPEC_UNIQUE, unique)
            tl.atomic_add(stats + _MOE_SPEC_COLD, cold_unique)
            tl.atomic_add(stats + _MOE_SPEC_VIOLATIONS, (budgeted > MOE_SPEC_BUDGET).to(tl.int32))
        value = tl.load(refs + LAYER * EXPERTS + experts, experts < EXPERTS, 0)
        if not BUFFERED:
            tl.store(refs + LAYER * EXPERTS + experts,
                     value + new_refs - old_count if RETAIN_ROUTES else 0, experts < EXPERTS)
        tl.store(history + base + k, tl.where(valid, e, -1), k < INNER_ROWS * TOPK)
        if hint_history is not None and (not BUFFERED or prefetch_ids is not None):
            tl.store(hint_history + base + k, tl.where(candidate_valid, candidate, -1), k < INNER_ROWS * TOPK)
        tl.store(ready_history + base + k, ready, k < INNER_ROWS * TOPK)
        tl.store(widths + loop * LAYERS + LAYER, rows)
        columns = tl.arange(0, triton.next_power_of_2(TOPK))
        neighbors = (k // TOPK)[:, None] * TOPK + columns[None, :]
        neighbor_valid = valid[:, None] & (columns[None, :] < TOPK)
        neighbor_weights = tl.load(weights + neighbors, neighbor_valid, 0)
        better = ((neighbor_weights > w[:, None])
                  | ((neighbor_weights == w[:, None]) & (columns[None, :] < (k % TOPK)[:, None])))
        # Gemma's router returns IDs in rank order before applying its learned output scales.
        rank = column if ROUTER_RANKED else tl.sum((better & neighbor_valid).to(tl.int32), 1)
        if BUFFERED and prefetch_ids is None:
            # Keep native rank even when a router backend returns its top-k unsorted.
            dst = tl.where(valid, (k // TOPK) * TOPK + rank, k)
            tl.store(hint_history + base + dst, tl.where(valid, e, -1), k < INNER_ROWS * TOPK)
        if CACHE_PRIOR:
            threshold_keep = valid
            tl.atomic_add(stats + _CCE_NATIVE, tl.sum(valid.to(tl.int32), 0))
            tl.atomic_add(stats + _CCE_READY, tl.sum(ready.to(tl.int32), 0))
        elif POLICY:
            threshold_keep = valid & (w.to(tl.float32) * tl.load(importance + LAYER) >= TAU)
        else:
            threshold_keep = valid & (rank < RETAIN_TOPK)
        keep = valid & ((ready & KEEP_HITS) | threshold_keep)
        tl.atomic_add(stats + 24, tl.sum(threshold_keep.to(tl.int32), 0))
        tl.atomic_add(stats + 25, tl.sum((keep & ~threshold_keep).to(tl.int32), 0))
        if COLLECT_SIGNALS:
            tl.store(weight_history + base + k, w, k < INNER_ROWS * TOPK)
            tl.store(keep_history + base + k, keep, k < INNER_ROWS * TOPK)
        if RENORMALIZE:
            neighbor_keep = tl.gather(keep, tl.minimum(neighbors, N - 1).reshape(
                (N * triton.next_power_of_2(TOPK),)), 0).reshape((N, triton.next_power_of_2(TOPK)))
            mass = tl.sum(tl.where(neighbor_valid & neighbor_keep, neighbor_weights, 0), 1)
            w = w / tl.where(mass > 0, mass, 1)
    else:
        predicted_active = tl.load(refs + LAYER * EXPERTS + experts, experts < EXPERTS, 0) > 0
        if not BUFFERED:
            tl.store(refs + LAYER * EXPERTS + experts, 0, experts < EXPERTS)
        tl.store(final_history + LAYER * MAX_ROWS * TOPK + k, e, valid)
        keep = valid
    if CHECK_PENDING and POLICY:
        if tl.sum((keep & (slot >= 0) & ~ready).to(tl.int32), 0) > 0:
            tl.store(error, 3)
    count = tl.histogram(e, E, mask=keep)
    tl.store(demand + experts, count, experts < EXPERTS)
    # A 256-expert reduction avoids a wide final-window query-by-query matrix.
    actual = tl.histogram(e, E, mask=valid) > 0
    if PREVERIFY:
        candidate_owner = LAYER * EXPERTS + candidate
        candidate_slot = slot if prefetch_ids is None else tl.load(mapping + candidate_owner, candidate_valid, -1)
        row = k // TOPK
        width: tl.constexpr = ROWS_PER_REQUEST or ROWS
        position = row % width
        if row_positions is not None:
            position = (tl.load(row_positions + row, candidate_valid, 0)
                        - tl.load(row_positions + row - position, candidate_valid, 0)).to(tl.int32)
        eligible = candidate_valid & (candidate_slot < 0)
        if PREFETCH_TOP_K:
            eligible &= column < PREFETCH_TOP_K
        if PROTECT_TOP_K:
            first_round = loop == 0
            if prefix_routes is not None:
                first = tl.load(prefix_routes + (row // width) * PREFIX_WIDTH * TOPK, candidate_valid, -1)
                first_round = first < 0
            eligible &= first_round & (row % width < 2)
        priority = _prefetch_priority(position, column, LAYER, LAYERS, TOPK)
        if not BUFFERED:
            tl.atomic_min(queue + candidate_owner, priority, eligible)
        tl.atomic_add(stats + 2, tl.sum(valid_native.to(tl.int32), 0))
        tl.atomic_add(stats + 3, tl.sum(keep.to(tl.int32), 0))
    else:
        tl.atomic_add(stats + 26, tl.sum((actual & predicted_active).to(tl.int32), 0))
        tl.atomic_add(stats + 27, tl.sum(predicted_active.to(tl.int32), 0))
        initial_hit = tl.load(initial + LAYER * EXPERTS + experts, experts < EXPERTS, 0)
        was_prefetched = tl.load(prefetched + LAYER * EXPERTS + experts, experts < EXPERTS, 0)
        local_slot = tl.load(mapping + LAYER * EXPERTS + experts, experts < EXPERTS, -1)
        local_ready = (local_slot >= 0) & (tl.load(pending + tl.maximum(local_slot, 0), experts < EXPERTS, 0) == 0)
        timely = actual & was_prefetched & local_ready
        if verify_prefetched is not None:
            predicted = tl.load(verify_prefetched + LAYER * EXPERTS + experts, experts < EXPERTS, 0)
            tl.atomic_add(stats + 15, tl.sum((actual & predicted & local_ready).to(tl.int32), 0))
            if transfer_bytes is not None:
                tl.atomic_add(transfer_bytes + 6, tl.sum((actual & predicted & local_ready).to(tl.int64), 0) * EXPERT_BYTES)
                tl.atomic_add(layer_transfer_bytes + 6, tl.sum((actual & predicted & local_ready).to(tl.int64), 0) * EXPERT_BYTES)
            tl.store(verify_prefetched + LAYER * EXPERTS + experts, 0, experts < EXPERTS)
        tl.store(used + LAYER * EXPERTS + experts, 1, (experts < EXPERTS) & timely)
        tl.atomic_add(stats + 4, tl.sum(valid.to(tl.int32), 0))
        tl.atomic_add(stats + 5, tl.sum(valid.to(tl.int32), 0))
        tl.atomic_add(stats + 6, tl.sum(actual.to(tl.int32), 0))
        tl.atomic_add(stats + 7, tl.sum((actual & ~initial_hit).to(tl.int32), 0))
        tl.atomic_add(stats + 8, tl.sum((timely & ~initial_hit).to(tl.int32), 0))
        if transfer_bytes is not None:
            tl.atomic_add(transfer_bytes + 5, tl.sum((timely & ~initial_hit).to(tl.int64), 0) * EXPERT_BYTES)
            tl.atomic_add(layer_transfer_bytes + 5, tl.sum((timely & ~initial_hit).to(tl.int64), 0) * EXPERT_BYTES)
    tl.store(output_weights + k, tl.where(keep, w, 0), k < ROWS * TOPK)
    if selected_mask is not None:
        tl.store(selected_mask + k, keep, k < ROWS * TOPK)
    tl.store(output_slots + k, e, k < ROWS * TOPK)
    tl.atomic_add(stats + 11, 1)


@triton.jit
def _tile_demand(ids, keep, demand, SIZE: tl.constexpr, EXPERTS: tl.constexpr,
                 N: tl.constexpr, E: tl.constexpr):
    k = tl.arange(0, N)
    e = tl.load(ids + k, k < SIZE, 0)
    active = tl.load(keep + k, k < SIZE, 0)
    counts = tl.histogram(e, E, mask=(k < SIZE) & active)
    experts = tl.arange(0, E)
    tl.store(demand + experts, counts, experts < EXPERTS)


@triton.jit
def _count_copy_bytes(count, counters, INDEX: tl.constexpr, BYTES: tl.constexpr, layer_counters=None):
    tl.atomic_add(counters + INDEX, tl.load(count) * BYTES)
    if layer_counters is not None:
        tl.atomic_add(layer_counters + INDEX, tl.load(count) * BYTES)


@triton.jit
def _prefetch_budget(weights, cpu_ids, copies, budget,
                     SIZE: tl.constexpr, EXPERTS: tl.constexpr, N: tl.constexpr, E: tl.constexpr,
                     COPY_US: tl.constexpr, LAUNCH_US: tl.constexpr,
                     GPU_FIXED_US: tl.constexpr, GPU_ROUTE_US: tl.constexpr, CPU_EXPERT_US: tl.constexpr,
                     DEMAND_COPY_US: tl.constexpr, LIMIT: tl.constexpr, ROUND_UP: tl.constexpr = False,
                     tail_us=None, HEADROOM: tl.constexpr = 1.0):
    r = tl.arange(0, N)
    gpu = tl.sum((tl.load(weights + r, r < SIZE, 0) != 0).to(tl.int32), 0)
    cpu_time = 0.0
    if cpu_ids is not None:
        ids = tl.load(cpu_ids + r, r < SIZE, -1)
        counts = tl.histogram(ids, E, mask=(r < SIZE) & (ids >= 0))
        unique = tl.sum((counts > 0).to(tl.int32), 0)
        cpu_time = tl.maximum(0.0, unique * CPU_EXPERT_US - tl.load(copies) * DEMAND_COPY_US - LAUNCH_US)
    window = tl.maximum(GPU_FIXED_US + gpu * GPU_ROUTE_US, cpu_time)
    if tail_us is not None:
        window += tl.load(tail_us)
    copies_fit = tl.maximum(0.0, HEADROOM * window - LAUNCH_US) / COPY_US
    count = tl.ceil(copies_fit) if ROUND_UP else tl.floor(copies_fit)
    tl.store(budget, tl.minimum(count.to(tl.int32), LIMIT))


@triton.jit
def _count_cross_layer_bytes(owners, count, counters, EXPERTS: tl.constexpr, BYTES: tl.constexpr,
                             N: tl.constexpr, INDEX: tl.constexpr):
    k = tl.arange(0, N)
    valid = k < tl.load(count)
    owner = tl.load(owners + k, valid, 0)
    tl.atomic_add(counters + (owner // EXPERTS) * 7 + INDEX, BYTES, valid)


@triton.jit
def _admit(mapping, owners_ptr, usage_ptr, clock_ptr, refs, pending_ptr, demand, queue,
           plan_owners, plan_slots, plan_src, plan_count, error, stats, prefetched,
           LAYER, EXPERTS: tl.constexpr, SLOTS: tl.constexpr, TOTAL: tl.constexpr,
           PREFETCH: tl.constexpr, QUOTA: tl.constexpr, GAP: tl.constexpr,
           C: tl.constexpr, E: tl.constexpr, PREVERIFY: tl.constexpr = False,
           owner_pools=None, POOL: tl.constexpr = 0, quota_remaining=None):
    c = tl.arange(0, C)
    e = tl.arange(0, E)
    base = 0 if GAP else LAYER * EXPERTS
    limit: tl.constexpr = TOTAL if GAP else EXPERTS
    cached = tl.load(owners_ptr + c, c < SLOTS, -1)
    usage = tl.load(usage_ptr + c, c < SLOTS, 9223372036854775807)
    protected = tl.load(refs + tl.maximum(cached, 0), (c < SLOTS) & (cached >= 0), 0) > 0
    pending = tl.load(pending_ptr + c, c < SLOTS, 1) != 0
    clock = tl.load(clock_ptr)
    if PREFETCH:
        priority = tl.load(queue + base + e, e < limit, 2147483647)
        present = tl.load(mapping + base + e, e < limit, -1) >= 0
        desired = (e < limit) & ~present & (priority < 2147483647)
        if GAP and owner_pools is not None:
            desired &= tl.load(owner_pools + e, e < limit, -1) == POOL
        order = priority
    else:
        counts = tl.load(demand + e, e < EXPERTS, 0)
        desired = (e < EXPERTS) & (counts > 0)
        order = e
    active = tl.full((C,), False, tl.int1)
    if not GAP:
        cached_local = cached - LAYER * EXPERTS
        active = (cached_local >= 0) & (cached_local < EXPERTS)
        active &= tl.load(demand + tl.maximum(tl.minimum(cached_local, EXPERTS - 1), 0), c < SLOTS, 0) > 0
    count = 0
    selected = 0
    running = True
    budget = QUOTA if PREFETCH else EXPERTS
    if quota_remaining is not None:
        budget = tl.minimum(budget, tl.load(quota_remaining))
    while (tl.sum(desired.to(tl.int32), 0) > 0) & running & (selected < budget):
        choice = tl.min(tl.where(desired, order, 2147483647), 0)
        expert = tl.min(tl.where(desired & (order == choice), e, 2147483647), 0)
        global_owner = base + expert
        slot = tl.load(mapping + global_owner)
        if slot < 0:
            eligible = (c < SLOTS) & ~protected & ~pending & ~active
            best = tl.min(tl.where(eligible, usage, 9223372036854775807), 0)
            slot = tl.min(tl.where(eligible & (usage == best), c, 2147483647), 0)
            if slot == 2147483647:
                if not PREFETCH:
                    tl.store(error, 1)
                running = False
            else:
                previous = tl.sum(tl.where(c == slot, cached, 0), 0)
                if previous >= 0:
                    tl.store(mapping + previous, -1)
                tl.store(mapping + global_owner, slot)
                tl.store(owners_ptr + slot, global_owner)
                tl.store(pending_ptr + slot, 1)
                tl.store(plan_owners + count, global_owner)
                tl.store(plan_src + count, global_owner % EXPERTS)
                tl.store(plan_slots + count, slot)
                tl.store(prefetched + global_owner, PREFETCH)
                cached = tl.where(c == slot, global_owner, cached)
                pending |= c == slot
                count += 1
        if running:
            clock += 1
            tl.store(usage_ptr + slot, clock)
            usage = tl.where(c == slot, clock, usage)
            if PREFETCH:
                tl.store(queue + global_owner, 2147483647)
        desired &= e != expert
        selected += 1
    tl.store(plan_count, count)
    if quota_remaining is not None:
        tl.store(quota_remaining, tl.load(quota_remaining) - count)
    tl.store(clock_ptr, clock)
    tl.atomic_add(stats + (1 if PREFETCH else 0), count)
    if PREFETCH:
        tl.atomic_add(stats + (10 if GAP else 9), count)
    else:
        tl.atomic_add(stats + (12 if PREVERIFY else 13), count)


@triton.jit
def _admit_optimized(mapping, owners_ptr, usage_ptr, clock_ptr, refs, pending_ptr, demand, queue,
           plan_owners, plan_slots, plan_src, plan_count, error, stats, prefetched,
           LAYER, EXPERTS: tl.constexpr, SLOTS: tl.constexpr, TOTAL: tl.constexpr,
           PREFETCH: tl.constexpr, QUOTA: tl.constexpr, GAP: tl.constexpr,
           C: tl.constexpr, E: tl.constexpr, PREVERIFY: tl.constexpr = False,
           VERIFY_PREFETCH: tl.constexpr = False, CURRENT_LAYER: tl.constexpr = -1,
           verify_ready=None, cache_conflict=None, control=None,
           owner_pools=None, POOL: tl.constexpr = 0, quota_remaining=None,
           REF_ADMISSION: tl.constexpr = True, DEMAND_RESERVE: tl.constexpr = 0,
           prefix_queue=None, prefix_inflight=None, FILTER_VERIFY_ROUTES: tl.constexpr = False,
           PREFETCH_CUTOFF: tl.constexpr = -1, PROTECT: tl.constexpr = False):
    if PREVERIFY and PROTECT:
        if tl.load(error) != 0:
            tl.store(plan_count, 0)
            return
    if control is not None:
        if (tl.load(control + 3) != 0) | (tl.load(control + 4) != 0) | (tl.load(control + 5) == 0) | (tl.load(control + 2) != 0):
            tl.store(plan_count, 0)
            return
    e = tl.arange(0, E)
    base = 0 if GAP else LAYER * EXPERTS
    limit: tl.constexpr = TOTAL if GAP else EXPERTS
    slots = tl.load(mapping + base + e, e < limit, -1)
    clock = tl.load(clock_ptr)
    if PREFETCH:
        reference_counts = tl.load(refs + base + e, e < limit, 0)
        if VERIFY_PREFETCH:
            tl.store(verify_ready + LAYER, 0)
            order = e
            desired = (e < limit) & (slots < 0) & (reference_counts > 0)
            if FILTER_VERIFY_ROUTES:
                desired &= tl.load(queue + base + e, e < limit, 2147483647) < 2147483647
        elif prefix_queue is not None:
            order = tl.load(prefix_queue + e, e < limit, 2147483647)
            current_layer = (e < limit) & (e // EXPERTS == LAYER)
            current = tl.load(queue + e, current_layer, 2147483647)
            # Keep every accepted-prefix candidate ahead of this round's guesses.
            fallback_offset: tl.constexpr = 1 << 30
            order = tl.minimum(order, tl.where(current < fallback_offset, current + fallback_offset, 2147483647))
            inflight = tl.load(prefix_inflight + e, e < limit, 1) != 0
            desired = (e < limit) & (slots < 0) & ~inflight & (order < 2147483647)
        else:
            order = tl.load(queue + base + e, e < limit, 2147483647)
            desired = (e < limit) & (slots < 0) & (order < 2147483647)
        if GAP and owner_pools is not None:
            desired &= tl.load(owner_pools + e, e < limit, -1) == POOL
        if PREFETCH_CUTOFF >= 0 and not VERIFY_PREFETCH:
            desired &= base + e < PREFETCH_CUTOFF * EXPERTS
        wanted = tl.minimum(tl.sum(desired.to(tl.int32), 0), QUOTA)
        if quota_remaining is not None:
            wanted = tl.minimum(wanted, tl.load(quota_remaining))
        ranks = tl.full((E,), 0, tl.int32)
        hits = tl.full((E,), False, tl.int1)
        successful = 0
    else:
        counts = tl.load(demand + e, e < EXPERTS, 0)
        requested = (e < EXPERTS) & (counts > 0)
        ranks = tl.cumsum(requested.to(tl.int32), 0)
        hits = requested & (slots >= 0)
        desired = requested & (slots < 0)
        order = e
        successful = tl.sum(requested.to(tl.int32), 0)
    count = 0
    has_work = wanted > 0 if PREFETCH else tl.sum(desired.to(tl.int32), 0) > 0
    if has_work:
        c = tl.arange(0, C)
        cached = tl.load(owners_ptr + c, c < SLOTS, -1)
        usage = tl.load(usage_ptr + c, c < SLOTS, 9223372036854775807)
        prediction_counts = tl.load(refs + tl.maximum(cached, 0), (c < SLOTS) & (cached >= 0), 0)
        victim_counts = tl.where(cached < 0, -1, prediction_counts)
        protected = prediction_counts > 0
        pending = tl.load(pending_ptr + c, c < SLOTS, 1) != 0
        active = tl.full((C,), False, tl.int1)
        if PREFETCH and (not GAP or prefix_queue is not None):
            demand_layer = LAYER if prefix_queue is not None else CURRENT_LAYER
            local = cached - demand_layer * EXPERTS
            active = (local >= 0) & (local < EXPERTS)
            active &= tl.load(demand + tl.minimum(tl.maximum(local, 0), EXPERTS - 1), c < SLOTS, 0) > 0
        if not PREFETCH:
            local = cached - base
            active = (local >= 0) & (local < EXPERTS)
            active &= tl.load(demand + tl.minimum(tl.maximum(local, 0), EXPERTS - 1), c < SLOTS, 0) > 0
        if VERIFY_PREFETCH and PREFETCH_CUTOFF > 0:
            cached_layer = cached // EXPERTS
            active |= protected & (cached_layer > CURRENT_LAYER) & (cached_layer < PREFETCH_CUTOFF)
        eligible = (c < SLOTS) & ~pending & ~active
        if PREVERIFY and PROTECT:
            eligible &= ~protected
            if not PREFETCH:
                misses = tl.sum(desired.to(tl.int32), 0)
                if misses > tl.sum(eligible.to(tl.int32), 0):
                    tl.store(error, _PREVERIFY_CACHE_CONFLICT)
                    tl.store(cache_conflict, 1)
                    tl.store(plan_count, 0)
                    return
        running = True
        budget = wanted if PREFETCH else EXPERTS
        if PREFETCH and DEMAND_RESERVE:
            available = tl.sum(((c < SLOTS) & ~pending).to(tl.int32), 0)
            if PREVERIFY and PROTECT:
                available = tl.sum(((c < SLOTS) & ~pending & ~protected).to(tl.int32), 0)
            budget = tl.minimum(budget, tl.maximum(0, available - DEMAND_RESERVE))
        while (tl.sum(desired.to(tl.int32), 0) > 0) & running & (count < budget):
            slot = _prediction_victim(eligible, victim_counts, usage, c)
            candidates = desired
            if PREFETCH and REF_ADMISSION:
                victim = tl.sum(tl.where(c == slot, victim_counts, 0), 0)
                candidates &= reference_counts > victim
                if VERIFY_PREFETCH:
                    hottest = tl.max(tl.where(candidates, reference_counts, -1), 0)
                    candidates &= reference_counts == hottest
            priority = tl.min(tl.where(candidates, order, 2147483647), 0)
            expert = tl.min(tl.where(candidates & (order == priority), e, 2147483647), 0)
            rank = 0 if PREFETCH else tl.sum(tl.where(e == expert, ranks, 0), 0)
            admitted = (slot != 2147483647) & (expert != 2147483647)
            if not admitted:
                if not PREFETCH:
                    tl.store(error, 1)
                    successful = rank - 1
                running = False
            else:
                if PREVERIFY and not PROTECT and cache_conflict is not None:
                    reclaimed = tl.sum(((c == slot) & protected).to(tl.int32), 0)
                    if reclaimed:
                        tl.store(cache_conflict, 1)
                        tl.atomic_add(stats + (29 if PREFETCH else 28), 1)
                owner = base + expert
                previous = tl.sum(tl.where(c == slot, cached, 0), 0)
                if previous >= 0:
                    tl.store(mapping + previous, -1)
                if VERIFY_PREFETCH or prefix_queue is not None:
                    # Keep the slot reserved but invisible to demand until the copy finishes.
                    tl.store(owners_ptr + slot, -1)
                else:
                    tl.store(mapping + owner, slot)
                    tl.store(owners_ptr + slot, owner)
                    tl.store(prefetched + owner, PREFETCH)
                tl.store(pending_ptr + slot, 1)
                tl.store(plan_owners + count, owner)
                tl.store(plan_src + count, owner % EXPERTS)
                tl.store(plan_slots + count, slot)
                if PREFETCH:
                    successful += 1
                    rank = successful
                    if not VERIFY_PREFETCH:
                        tl.store(queue + owner, 2147483647)
                    if prefix_queue is not None:
                        if not PROTECT:
                            tl.store(prefix_queue + owner, 2147483647)
                        tl.store(prefix_inflight + owner, 1)
                tl.store(usage_ptr + slot, clock + rank)
                eligible &= c != slot
                count += 1
            desired &= e != expert
    if not PREFETCH:
        # Hits cannot be victims; defer their writes to preserve a failed admission's prefix.
        tl.store(usage_ptr + tl.maximum(slots, 0), clock + ranks, hits & (ranks <= successful))
    tl.store(clock_ptr, clock + successful)
    tl.store(plan_count, count)
    if quota_remaining is not None:
        tl.store(quota_remaining, tl.load(quota_remaining) - count)
    tl.atomic_add(stats + (1 if PREFETCH else 0), count)
    if PREFETCH:
        if VERIFY_PREFETCH:
            tl.atomic_add(stats + 14, count)
            tl.atomic_add(stats + 16, wanted - count)
        else:
            tl.atomic_add(stats + (10 if GAP and prefix_queue is None else 9), count)
    else:
        tl.atomic_add(stats + (12 if PREVERIFY else 13), count)


@triton.jit
def _resolve(mapping, pending, local_ids, slots, weights, plan_slots, plan_count,
             LAYER, EXPERTS: tl.constexpr, SIZE: tl.constexpr, N: tl.constexpr,
             valid_rows=None, TOPK: tl.constexpr = 1, error=None):
    k = tl.arange(0, N)
    valid = k < SIZE
    if valid_rows is not None:
        valid &= k < tl.load(valid_rows) * TOPK
    if error is not None:
        valid &= tl.load(error) == 0
    e = tl.load(local_ids + k, valid, 0)
    valid &= e >= 0
    slot = tl.load(mapping + LAYER * EXPERTS + e, valid, -1)
    w = tl.load(weights + k, valid, 0)
    fallback = tl.min(tl.where(valid & (slot >= 0), slot, 2147483647), 0)
    fallback = tl.where(fallback == 2147483647, 0, fallback)
    tl.store(slots + k, tl.where(valid & (w != 0) & (slot >= 0), slot, fallback), k < SIZE)
    tl.store(weights + k, tl.where(valid & (slot >= 0), w, 0), k < SIZE)


@triton.jit
def _ready(pending, slots, count, N: tl.constexpr):
    k = tl.arange(0, N)
    n = tl.load(count)
    s = tl.load(slots + k, k < n, 0)
    tl.store(pending + s, 0, k < n)


@triton.jit
def _signal_verify_prefetch(ready, count, layer):
    # Only the compute stream publishes cache mappings.
    if tl.load(count) > 0:
        tl.atomic_xchg(ready + layer, 1, sem="release", scope="gpu")


@triton.jit
def _publish_verify_prefetch(mapping, owners, pending, prefetched, verify_prefetched,
                             plan_owners, plan_slots, counts, ready, layer_offsets,
                             CAPACITY: tl.constexpr, N: tl.constexpr, first_layer, DRAIN: tl.constexpr = False,
                             prefix_inflight=None, unused_prefetch=None):
    layer = first_layer + tl.program_id(0)
    count = tl.load(counts + layer)
    if count > 0:
        if DRAIN:
            done = tl.load(ready + layer) != 0
        else:
            done = tl.atomic_add(ready + layer, 0, sem="acquire", scope="gpu") != 0
        if done or DRAIN:
            k = tl.arange(0, N)
            owner = tl.load(plan_owners + layer * CAPACITY + k, k < count, 0)
            slot = tl.load(plan_slots + layer * CAPACITY + k, k < count, 0)
            offset = tl.load(layer_offsets + layer)
            # A late copy must leave the slot installed by demand in place.
            publish = done & (k < count) & (tl.load(mapping + owner, k < count, -1) < 0)
            tl.store(mapping + owner, slot, publish)
            tl.store(owners + offset + slot, tl.where(publish, owner, -1), k < count)
            tl.store(pending + offset + slot, 0, k < count)
            if prefetched is not None:
                tl.store(prefetched + owner, 1, publish)
            if unused_prefetch is not None:
                tl.store(unused_prefetch + owner, 1, publish)
            if prefix_inflight is not None:
                tl.store(prefix_inflight + owner, 0, k < count)
            if not DRAIN and verify_prefetched is not None:
                tl.store(verify_prefetched + owner, 1, publish)
            tl.store(counts + layer, 0)


@triton.jit
def _ready_layers(pending, slots, counts, CAPACITY: tl.constexpr, N: tl.constexpr, layer_offsets=None):
    layer = tl.program_id(0)
    k = tl.arange(0, N)
    count = tl.load(counts + layer)
    s = tl.load(slots + layer * CAPACITY + k, k < count, 0)
    base = 0 if layer_offsets is None else tl.load(layer_offsets + layer)
    tl.store(pending + base + s, 0, k < count)
    tl.store(counts + layer, 0)


@triton.jit
def _copy_global(src_ptrs, dst_ptrs, feature_bytes, owners, slots, count,
                 EXPERTS: tl.constexpr, BANKS: tl.constexpr, BLOCK: tl.constexpr):
    bank = tl.program_id(1)
    units = tl.load(feature_bytes + bank) // 4
    n = tl.load(count)
    k = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    for begin in range(0, tl.cdiv(n * units, 8 * BLOCK)):
        offset = begin * 8 * BLOCK + k
        row, col = offset // units, offset % units
        owner = tl.load(owners + row, offset < n * units, 0)
        slot = tl.load(slots + row, offset < n * units, 0)
        source = tl.load(src_ptrs + (owner // EXPERTS) * BANKS + bank)
        destination = tl.load(dst_ptrs + bank)
        src = (source + (owner % EXPERTS) * units * 4).to(tl.pointer_type(tl.int32))
        dst = (destination + slot * units * 4).to(tl.pointer_type(tl.int32))
        value = tl.load(src + col, offset < n * units, 0)
        tl.store(dst + col, value, offset < n * units)


@triton.jit
def _copy_global_vectorized(src_ptrs, dst_ptrs, feature_bytes, owners, slots, count,
                            EXPERTS: tl.constexpr, BANKS: tl.constexpr, BLOCK: tl.constexpr):
    bank = tl.program_id(1)
    units = tl.multiple_of(tl.load(feature_bytes + bank) // 4, 4)
    destination = tl.multiple_of(tl.load(dst_ptrs + bank), 16).to(tl.pointer_type(tl.int32))
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK // 4) * 4
    for row in range(tl.load(count)):
        owner = tl.load(owners + row)
        slot = tl.load(slots + row)
        source = tl.multiple_of(tl.load(src_ptrs + (owner // EXPERTS) * BANKS + bank), 16).to(tl.pointer_type(tl.int32))
        src = source + tl.multiple_of((owner % EXPERTS) * units, 4)
        dst = destination + tl.multiple_of(slot * units, 4)
        for begin in range(tl.cdiv(units, 8 * BLOCK)):
            offset = begin * 8 * BLOCK + col
            tl.inline_asm_elementwise(
                "{ .reg .pred p; .reg .b32 r<4>; setp.ne.b32 p, $3, 0; "
                "@p ld.global.v4.b32 {r0, r1, r2, r3}, [$1]; "
                "@p st.global.v4.b32 [$2], {r0, r1, r2, r3}; mov.u32 $0, 0; }",
                constraints="=r,l,l,r", args=[src + offset, dst + offset, (offset < units).to(tl.int32)],
                dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _gap_routes(routes, refs, queue, WIDTH: tl.constexpr, SIZE: tl.constexpr, TOPK: tl.constexpr,
                LAYERS: tl.constexpr, EXPERTS: tl.constexpr, N: tl.constexpr, E: tl.constexpr,
                PREFETCH_TOP_K: tl.constexpr = 0, PROTECT_TOP_K: tl.constexpr = 0, BUFFERED: tl.constexpr = False):
    layer = tl.program_id(0)
    k = tl.arange(0, N)
    e = tl.arange(0, E)
    ids = tl.load(routes + layer * SIZE + k, k < SIZE, -1)
    valid = ids >= 0
    column = k % TOPK
    if refs is not None:
        counts = tl.histogram(ids, E, mask=valid & (column < (PROTECT_TOP_K or TOPK)))
        tl.store(refs + layer * EXPERTS + e, counts, e < EXPERTS)
    if PREFETCH_TOP_K:
        valid &= column < PREFETCH_TOP_K
    priority = column if BUFFERED else _prefetch_priority(k // TOPK % WIDTH, column, layer, LAYERS, TOPK, WIDTH if PROTECT_TOP_K else 0)
    tl.atomic_min(queue + layer * EXPERTS + ids, priority, valid)


@triton.jit
def _limit_gap_candidates(queue, mapping, budget, SIZE: tl.constexpr, N: tl.constexpr):
    k = tl.arange(0, N)
    priority = tl.load(queue + k, k < SIZE, 2147483647)
    missing = tl.load(mapping + k, k < SIZE, -1) < 0
    candidates = (k < SIZE) & missing & (priority < 2147483647)
    limit = tl.load(budget)
    if tl.sum(candidates.to(tl.int32), 0) > limit:
        key = priority.to(tl.int64) * SIZE + k
        remaining = candidates
        for _ in range(limit):
            first = tl.min(tl.where(remaining, key, 9223372036854775807), 0)
            remaining &= key != first
        tl.store(queue + k, 2147483647, remaining)


@triton.jit
def _decide(refs, history, widths, queue, consumed, LOOP, LAYERS: tl.constexpr,
            EXPERTS: tl.constexpr, TOPK: tl.constexpr, E: tl.constexpr,
            protected=None, error=None, DEVICE_COUNT: tl.constexpr = False,
            INNER_ROWS: tl.constexpr = 4, context=None, mapping=None, REQUEUE: tl.constexpr = False,
            PROTECT_TOP_K: tl.constexpr = 0, prefix_queue=None, PREFETCH_TOP_K: tl.constexpr = 0,
            MAX_ROWS: tl.constexpr = 0, offset=0, BUFFERED: tl.constexpr = False):
    if context is not None:
        LOOP = tl.load(context + 2)
        offset = tl.load(context + 3)
    if DEVICE_COUNT:
        failure = tl.load(error)
        if (failure != 0) & (failure != _PREVERIFY_CACHE_CONFLICT):
            return
        consumed = tl.where(failure == _PREVERIFY_CACHE_CONFLICT, 0, tl.load(consumed))
    layer = tl.program_id(0)
    k = tl.arange(0, triton.next_power_of_2(INNER_ROWS * TOPK))
    base = (LOOP * LAYERS + layer) * INNER_ROWS * TOPK
    width = tl.load(widths + LOOP * LAYERS + layer)
    ids = tl.load(history + base + k, k < width * TOPK, -1)
    rejected = k // TOPK >= consumed
    column = k % TOPK
    observe = ~rejected if BUFFERED else rejected
    counts = tl.histogram(ids, E, mask=observe & (ids >= 0) & (column < (PROTECT_TOP_K or TOPK)))
    e = tl.arange(0, E)
    value = tl.load(refs + layer * EXPERTS + e, e < EXPERTS, 0) + (counts if BUFFERED else -counts)
    tl.store(refs + layer * EXPERTS + e, value, e < EXPERTS)
    if prefix_queue is not None:
        priority = column if BUFFERED else _prefetch_priority(offset + k // TOPK, column, layer, LAYERS, TOPK, MAX_ROWS)
        tl.atomic_min(prefix_queue + layer * EXPERTS + ids, priority,
                      ~rejected & (ids >= 0) & (column < PREFETCH_TOP_K))
    elif REQUEUE:
        tl.store(queue + layer * EXPERTS + e, 2147483647, e < EXPERTS)
        tl.debug_barrier()
        priority = _prefetch_priority(k // TOPK, k % TOPK, layer, LAYERS, TOPK)
        tl.atomic_min(queue + layer * EXPERTS + ids, priority, ~rejected & (ids >= 0))
    else:
        tl.store(queue + layer * EXPERTS + e, 2147483647, (e < EXPERTS) & (value == 0))
    if DEVICE_COUNT:
        resident = tl.full((E,), True, tl.int1)
        if mapping is not None:
            resident = tl.load(mapping + layer * EXPERTS + e, e < EXPERTS, -1) >= 0
        tl.store(protected + layer, tl.sum(((value > 0) & resident & (e < EXPERTS)).to(tl.int32), 0))
    # Rejected history is kept for audit; widths fences future idempotent updates.


@triton.jit
def _control(tokens, consumed, accepted, terminal, error, protected, pending, output,
             candidate_buffer, candidates, candidate_limit, remaining, completed,
             ROWS: tl.constexpr, LAYERS: tl.constexpr, SLOTS: tl.constexpr,
             ROUTES: tl.constexpr, DEPTH: tl.constexpr, MAX_LOOPS: tl.constexpr,
             INNER: tl.constexpr, AUDIT: tl.constexpr, STAGE_CANDIDATES: tl.constexpr,
             context=None, CPU_FALLBACK: tl.constexpr = False,
             cache_conflict=None, RUNTIME_ADMISSION: tl.constexpr = False, eos_mask=None):
    if context is not None:
        completed = tl.load(context + 2) + 1
        candidates = tl.load(context + 3)
        candidate_limit = tl.load(context + 4)
        remaining = tl.load(context + 5)
    count = tl.load(consumed)
    finished = tl.load(terminal)
    if INNER and RUNTIME_ADMISSION and eos_mask is not None:
        # Inner acceptance is capped by its width, so terminal alone does not mean EOS.
        token = tl.load(tokens + tl.maximum(count - 1, 0))
        finished = tl.load(eos_mask + token)
    failure = tl.load(error)
    total, blocked, width, stop = 0, 0, 0, 0
    if INNER:
        conflict = failure == _PREVERIFY_CACHE_CONFLICT
        layers = tl.arange(0, triton.next_power_of_2(LAYERS))
        total = tl.sum(tl.load(protected + layers, layers < LAYERS, 0), 0)
        width = tl.maximum(0, tl.minimum(DEPTH + 1,
            tl.minimum(candidate_limit - candidates - count, remaining - candidates - count)))
        if AUDIT:
            slots = tl.arange(0, triton.next_power_of_2(SLOTS))
            blocked = tl.sum((tl.load(pending + slots, slots < SLOTS, 0) != 0).to(tl.int32), 0)
            # The target's last-layer join must retire all prefetch copies before admission.
            failure = tl.where(blocked != 0, 2, failure)
        pressure = (total + width * ROUTES > SLOTS) & (not CPU_FALLBACK) & (not RUNTIME_ADMISSION)
        stop = tl.where(completed >= MAX_LOOPS, 1, tl.where(pressure, 2, 0))
        if conflict:
            count, width, stop = 0, 0, 3
            failure = tl.where(failure == _PREVERIFY_CACHE_CONFLICT, 0, failure)
            tl.store(error, failure)
    # Carry reclamation diagnostics in the existing control readback.
    blocked = blocked.to(tl.int64)
    if cache_conflict is not None:
        blocked |= tl.load(cache_conflict).to(tl.int64) << 32
    tl.store(output + 0, count)
    tl.store(output + 1, tl.load(accepted))
    tl.store(output + 2, finished)
    tl.store(output + 3, failure)
    tl.store(output + 4, stop)
    tl.store(output + 5, width)
    tl.store(output + 6, total)
    tl.store(output + 7, blocked)
    rows = tl.arange(0, triton.next_power_of_2(ROWS))
    values = tl.load(tokens + rows, rows < ROWS, 0)
    tl.store(output + 8 + rows, values, rows < ROWS)
    if INNER and STAGE_CANDIDATES:
        tl.store(candidate_buffer + candidates + rows, values, (rows < count) & (failure == 0))


@triton.jit
def _gap_control(cache_conflict, output):
    blocked = tl.load(output + 7) & 0xffffffff
    tl.store(output + 7, blocked | (tl.load(cache_conflict).to(tl.int64) << 32))


def copy_plan(capacity, device):
    arrays = [torch.empty(capacity, dtype=torch.int32, device=device) for _ in range(3)]
    return (*arrays, torch.zeros(1, dtype=torch.int64, device=device))


class GPUExpertCache:
    gpu_schedule = True

    @classmethod
    def from_engine(cls, engine, *, max_loops, max_rows, inner_rows, use_graph,
                    preverify_policy, **overrides):
        config = engine.config
        hybrid = (getattr(config, "moe_strategy", "offload") == "hybrid"
                  and getattr(config, "speculative_expert_scheduler", "gpu") == "gpu")
        cutoff = getattr(config, "speculative_prefetch_cutoff", None)
        from freetoken.engine.speculative_prefetch import resolve_prefetch_rates, uses_accepted_prefix
        accepted_prefix = uses_accepted_prefix(config)
        auto = (config.speculative_prefetch_layer_experts is None and config.speculative_prefetch_layer_quotas is None,
                config.speculative_verify_prefetch_layer_experts is None and config.speculative_verify_prefetch_layer_quotas is None,
                config.speculative_prefetch_gap_capacity is None)
        rates = (resolve_prefetch_rates(engine, preverify_rows=inner_rows if auto[0] or auto[2] else None,
                                        verify_rows=max_rows if auto[1] else None)
                 if config.speculative_prefetch and any(auto) else None)
        options = dict(
            max_loops=max_loops, max_rows=max_rows, inner_rows=inner_rows,
            use_graph=use_graph, preverify_policy=preverify_policy,
            top_k=config.model_config.num_experts_per_tok,
            prefetch=getattr(config, "speculative_prefetch", True),
            audit=getattr(config, "speculative_audit", False),
            layer_quota=config.speculative_prefetch_layer_experts if config.speculative_prefetch_layer_experts is not None else engine.moe_offload_cache.num_experts,
            layer_quotas=getattr(config, "speculative_prefetch_layer_quotas", None),
            gap_capacity=config.speculative_prefetch_gap_capacity if config.speculative_prefetch_gap_capacity is not None else engine.moe_offload_cache.num_experts + 1,
            demand_fence=getattr(config, "speculative_prefetch_demand_fence", False),
            verify_layer_quota=config.speculative_verify_prefetch_layer_experts if config.speculative_verify_prefetch_layer_experts is not None else engine.moe_offload_cache.num_experts,
            verify_layer_quotas=getattr(config, "speculative_verify_prefetch_layer_quotas", None),
            compact_control=getattr(config, "speculative_compact_control", True),
            implementation=getattr(config, "speculative_execution_implementation", "reference"),
            hybrid_phases=tuple(config.speculative_hybrid_phases) if hybrid else (),
            prefetch_rates=rates, auto_prefetch=auto, prefetch_cutoff=cutoff,
            accepted_prefix=accepted_prefix,
            prefetch_top_k=getattr(config, "speculative_prefetch_top_k", None) if accepted_prefix else None,
        )
        if rates is not None:
            experts = engine.moe_offload_cache.num_experts
            if auto[0]:
                options["layer_quotas"] = tuple(experts if p is not None else 0 for p in rates[0])
            if auto[1]:
                distance = max(1, cutoff or 0)
                options["verify_layer_quotas"] = tuple(
                    experts if i >= distance and rates[1][i - distance] is not None and p is not None else 0
                    for i, p in enumerate(rates[1]))
            if auto[2] and any(p is None for p in rates[0]):
                options["gap_capacity"] = 0
        options.update(overrides)
        return cls(engine.moe_offload_cache, engine.stream, **options)

    def __init__(self, cache, stream, *, max_loops, max_rows, top_k=8, prefetch=True,
                 use_graph=False, audit=False, layer_quota=4, gap_capacity=0, compact_control=False,
                 implementation="reference", keep_hits=True, renormalize=False, collect_signals=False,
                 inner_rows=4, layer_quotas=None, demand_fence=False,
                 verify_layer_quota=0, verify_layer_quotas=None,
                 hybrid_phases=(), preverify_policy=None, preverify_top_k=None,
                 prefetch_rates=None, auto_prefetch=(False, False, False),
                 prefetch_cutoff=None, accepted_prefix=False, prefetch_top_k=None, router_ranked=False):
        from .preverify_policy import PreverifyPolicy
        self.buffered = bool(getattr(cache, "buffer_slots", 0))
        if self.buffered and implementation != "optimized":
            raise ValueError("buffered speculative scheduling requires optimized GPU execution")
        if preverify_top_k is not None:
            if type(preverify_top_k) is not int or not 0 <= preverify_top_k <= top_k:
                raise ValueError("Pre-Verify top-k must fit the native routing width")
            if preverify_policy is not None and preverify_policy.top_k != preverify_top_k:
                raise ValueError("Pre-Verify top-k conflicts with policy")
        default_top_k = 1 if self.buffered else 4
        self.preverify_policy = preverify_policy or PreverifyPolicy(
            top_k=default_top_k if preverify_top_k is None else preverify_top_k)
        self.preverify_top_k = self.preverify_policy.top_k
        if self.preverify_policy.replacement == "identity" and renormalize:
            raise ValueError("identity replacement requires original expert weights")
        if self.preverify_policy.kind == "modes" and len(self.preverify_policy.importance) != cache.num_layers:
            raise ValueError("MoDES layer coverage mismatch")
        self.cache_prior_bias = None
        if self.preverify_policy.kind == "cache_prior":
            strength = self.preverify_policy.cache_prior_strength
            ranges = self.preverify_policy.logit_ranges
            if top_k != 8 or renormalize:
                raise ValueError("Cache-Prior requires native top-8 routing and native mixing weights")
            if strength:
                if len(ranges) != cache.num_layers:
                    raise ValueError("Cache-Prior layer coverage mismatch")
                self.cache_prior_bias = torch.tensor([strength * x for x in ranges],
                                                     dtype=torch.float32, device=cache.device)
        self.moe_spec_budget = self.preverify_policy.moe_spec_budget
        self.moe_spec_keep_hits = self.preverify_policy.moe_spec_keep_hits
        self._moe_spec_mask = None
        if self.preverify_policy.kind == "moe_spec":
            if self.preverify_top_k != top_k or self.moe_spec_budget > cache.num_experts:
                raise ValueError("MoE-Spec budget must fit native routing and the expert count")
            if self.moe_spec_budget < cache.num_experts:
                self._moe_spec_mask = torch.empty(cache.num_experts, dtype=torch.bool, device=cache.device)
        self.importance = torch.tensor(self.preverify_policy.importance or (1.0,) * cache.num_layers,
                                       dtype=torch.float32, device=cache.device)
        if (cache.device.type != "cuda" or cache.decode_target not in ("gpu", "hybrid")
                or cache.cpu_layer_ids or cache._unpinned_layers):
            raise ValueError("GPU speculative scheduling requires pinned GPU-offload experts")
        if min(max_loops, max_rows, top_k) < 1 or min(layer_quota, gap_capacity) < 0:
            raise ValueError("invalid GPU speculative cache geometry")
        self.cache, self.stream = cache, stream
        self.prefetch, self.use_graph, self.audit = prefetch, use_graph, audit
        self.compact_control = compact_control
        if implementation not in ("reference", "optimized"):
            raise ValueError("unknown speculative execution implementation")
        if implementation == "optimized" and not compact_control:
            raise ValueError("optimized execution requires compact control")
        self.implementation = implementation
        self.hybrid_phases = tuple(hybrid_phases)
        self.hybrid_max_fetch = cache.hybrid_max_fetch
        self.hybrid_fetch_fraction = tuple(cache.hybrid_fetch_fraction or [0.0] * cache.num_layers)
        self.hybrid_ready = False
        if self.hybrid_phases and (cache.decode_target != "hybrid" or implementation != "optimized" or not compact_control):
            raise ValueError("speculative Hybrid requires optimized compact hybrid cache")
        self.cpu_stream = torch.cuda.Stream(device=cache.device) if self.hybrid_phases else None
        self.cpu_fork = torch.cuda.Event() if self.hybrid_phases else None
        self.cpu_done = torch.cuda.Event() if self.hybrid_phases else None
        self.hybrid_outputs = {}
        self.profile_hybrid = False
        self.keep_hits, self.renormalize, self.collect_signals = keep_hits, renormalize, collect_signals
        self.retain_routes = True
        optimized = implementation == "optimized"
        self.optimize_admission = self.optimize_copy = self.cross_layer_prefetch = self.stage_candidates = optimized
        if prefetch_cutoff is not None and (
                type(prefetch_cutoff) is not int or not 0 <= prefetch_cutoff <= cache.num_layers
                or not optimized or cache.decode_target != "gpu"):
            raise ValueError("prefetch cutoff must be a MoE layer count with optimized GPU offload")
        self.prefetch_cutoff = prefetch_cutoff
        self.verify_prefetch_distance = max(1, prefetch_cutoff or 0)
        if prefetch_cutoff == 0:
            gap_capacity = 0
        self.layer_quota, self.gap_capacity = layer_quota, gap_capacity
        self.prefetch_rates = prefetch_rates
        self.auto_preverify, self.auto_verify, self.auto_gap = auto_prefetch
        self.auto_gap = self.auto_gap and gap_capacity > 1
        if layer_quotas is not None and (len(layer_quotas) != cache.num_layers
                or any(type(q) is not int or q < 0 for q in layer_quotas)):
            raise ValueError("layer prefetch quotas must have one nonnegative integer per MoE layer")
        self.layer_quotas = tuple(layer_quotas) if layer_quotas is not None else None
        if type(verify_layer_quota) is not int or verify_layer_quota < 0:
            raise ValueError("verify prefetch quota must be a nonnegative integer")
        if verify_layer_quotas is not None and (len(verify_layer_quotas) != cache.num_layers
                or any(type(q) is not int or q < 0 for q in verify_layer_quotas)
                or verify_layer_quotas[0] != 0):
            raise ValueError("verify prefetch quotas require one nonnegative integer per layer and first quota 0")
        quotas = tuple(verify_layer_quotas) if verify_layer_quotas is not None else (0,) + (verify_layer_quota,) * (cache.num_layers - 1)
        self.verify_layer_quotas = tuple(q if prefetch and i >= self.verify_prefetch_distance else 0
                                         for i, q in enumerate(quotas))
        self.verify_prefetch_enabled = any(self.verify_layer_quotas)
        if self.verify_prefetch_enabled and (not optimized or not compact_control):
            raise ValueError("verify prefetch requires optimized compact GPU execution")
        self.demand_fence = demand_fence
        self.max_loops, self.max_rows, self.top_k = max_loops, max_rows, top_k
        self.protected_top_k = min(4, top_k) if (accepted_prefix or self.buffered) and optimized else 0
        self.router_ranked = router_ranked
        if router_ranked and prefetch_top_k is not None:
            self.protected_top_k = min(self.protected_top_k, prefetch_top_k)
        prefetch_limit = self.protected_top_k or top_k
        self.prefetch_top_k = prefetch_limit if prefetch_top_k is None else prefetch_top_k
        if type(self.prefetch_top_k) is not int or not 1 <= self.prefetch_top_k <= prefetch_limit:
            raise ValueError(f"Prefetch top-k must be between 1 and {prefetch_limit}")
        self.filter_verify_routes = False
        self.inner_rows, self.valid_rows = inner_rows, None
        self.eos_mask = None
        self.plan_capacity = max(cache.num_experts, min(max(0, gap_capacity - 1), cache.num_layers * cache.num_experts))
        self.copy_stream = torch.cuda.Stream(device=cache.device)
        self.refs = torch.zeros_like(cache.slot_for_id, dtype=torch.int32)
        self.unused_prefetch = torch.zeros_like(self.refs, dtype=torch.bool) if self.buffered else None
        self.pending = torch.zeros_like(cache.id_of_slot)
        self.pool_pending = [self.pending[base:base + size]
                             for base, size in zip(cache.pool_bases, cache.pool_sizes)]
        self.layer_offsets = torch.tensor([cache.pool_bases[p] for p in cache.pool_of_layer],
                                          dtype=torch.int32, device=cache.device)
        if self.buffered:
            self.layer_sizes = torch.tensor([cache.pool_sizes[p] for p in cache.pool_of_layer],
                                            dtype=torch.int32, device=cache.device)
            self.heat = torch.zeros_like(self.refs)
            self.heat_history = torch.zeros((4, *self.heat.shape), dtype=torch.int32, device=cache.device)
            self.heat_index = 0
            self.pair_owners = torch.empty_like(self.refs)
            self.pair_slots = torch.empty_like(self.refs)
            self.pair_counts = torch.zeros_like(self.layer_sizes)
            self.gap_starts = torch.empty_like(self.layer_sizes)
            self.gap_allowed = torch.empty_like(self.layer_sizes)
            self.gap_cursor = torch.zeros(1, dtype=torch.int32, device=cache.device)
            self.bank_views = tuple(cache.bank_caches.values())
            self.bank_ptrs = torch.tensor([b.data_ptr() for b in self.bank_views], dtype=torch.int64, device=cache.device)
        self.owner_pools = torch.tensor(cache.pool_of_layer, dtype=torch.int32,
                                        device=cache.device).repeat_interleave(cache.num_experts)
        self.queue = torch.full_like(cache.slot_for_id, 2147483647)
        self.prefix_queue = None
        self.initial = torch.zeros_like(cache.slot_for_id, dtype=torch.bool)
        self.prefetched_device = torch.zeros_like(self.initial)
        self.used_device = torch.zeros_like(self.initial)
        self.cursor = torch.zeros(1, dtype=torch.int32, device=cache.device)
        self.error = torch.zeros_like(self.cursor)
        self.cache_conflict = torch.zeros_like(self.cursor)
        self.last_cache_conflict = False
        self.request_counters = torch.zeros(len(STAT_NAMES), dtype=torch.int64, device=cache.device)
        self.protected = torch.zeros(cache.num_layers, dtype=torch.int32, device=cache.device)
        self.control_device = torch.empty(max(max_rows, inner_rows) + 8, dtype=torch.int64, device=cache.device)
        self.control_host = torch.empty(max(max_rows, inner_rows) + 8, dtype=torch.int64, pin_memory=True)
        self.control_event = torch.cuda.Event()
        self.candidate_buffer = torch.empty(max_rows, dtype=torch.int32, device=cache.device)
        self.counters = torch.zeros(len(STAT_NAMES), dtype=torch.int64, device=cache.device)
        self.transfer_bytes = torch.zeros(7, dtype=torch.int64, device=cache.device)
        self.layer_transfer_bytes = torch.zeros((cache.num_layers, 7), dtype=torch.int64, device=cache.device)
        self.request_transfer_bytes = torch.zeros_like(self.transfer_bytes)
        self.request_layer_transfer_bytes = torch.zeros_like(self.layer_transfer_bytes)
        self.expert_bytes = [sum(bank[0].numel() * bank.element_size() for bank in cache.pool_bank_views(li))
                             for li in range(cache.num_layers)]
        shape = (max_loops, cache.num_layers, inner_rows, top_k)
        self.history = torch.full(shape, -1, dtype=torch.int32, device=cache.device)
        self.hint_history = (torch.full_like(self.history, -1)
                             if self.buffered or (self.protected_top_k and self.preverify_policy.kind in ("cache_prior", "moe_spec"))
                             else self.history)
        self.ready_history = torch.zeros(shape, dtype=torch.bool, device=cache.device)
        self.weight_history = torch.zeros(shape, dtype=torch.float32, device=cache.device)
        self.keep_history = torch.zeros(shape, dtype=torch.bool, device=cache.device)
        self.widths = torch.zeros(shape[:2], dtype=torch.int32, device=cache.device)
        self.final_history = torch.full((cache.num_layers, max_rows, top_k), -1, dtype=torch.int32, device=cache.device)
        self.plans = [self._new_plan() for _ in range(2)]
        self.gap_plan = self._new_plan()
        self.gap_plans = [self.gap_plan]
        if not self.buffered:
            self.gap_plans.extend(self._new_plan() for _ in cache.pool_sizes[1:])
        self.gap_remaining = torch.zeros(1, dtype=torch.int32, device=cache.device)
        self.prefetch_budget = torch.zeros_like(self.gap_remaining)
        self.gap_budget = torch.zeros_like(self.gap_remaining)
        self.layer_plan_arrays = [torch.empty((cache.num_layers, self.plan_capacity), dtype=torch.int32,
                                             device=cache.device) for _ in range(3)]
        self.layer_plan_counts = torch.zeros(cache.num_layers, dtype=torch.int64, device=cache.device)
        self.layer_plans = [(*(a[li] for a in self.layer_plan_arrays), self.layer_plan_counts[li:li + 1])
                            for li in range(cache.num_layers)]
        self.verify_plans = None
        self.verify_prefetched = None
        self.verify_inflight = False
        if self.verify_prefetch_enabled:
            self.verify_plan_arrays = [torch.empty_like(a) for a in self.layer_plan_arrays]
            self.verify_plan_counts = torch.zeros_like(self.layer_plan_counts)
            self.verify_ready = torch.empty_like(self.layer_plan_counts, dtype=torch.int32)
            self.verify_plans = [(*(a[li] for a in self.verify_plan_arrays), self.verify_plan_counts[li:li + 1])
                                 for li in range(cache.num_layers)]
            self.verify_prefetched = torch.zeros_like(self.initial)
        self.gap_active = False
        self.gap_planned = False
        self.demand = torch.zeros(cache.num_experts, dtype=torch.int32, device=cache.device)
        self.outputs, self.route_masks, self.graphs = {}, {}, {}
        self.graph_replays, self.input_offset, self.profiler = 0, 0, None
        self.ledger = self
        self.active = False
        self.src_ptrs = torch.stack(cache._copy_src_ptrs) if getattr(cache, "_copy_fused_ok", False) else torch.tensor(
            [[sources[li].data_ptr() for sources, _ in cache.banks] for li in range(cache.num_layers)],
            dtype=torch.int64, device=cache.device)
        self.pool_dst_ptrs = [torch.tensor([bank.data_ptr() for bank in views], dtype=torch.int64,
                                           device=cache.device) for views in cache._pool_bank_views]
        self.pool_feature_bytes = [torch.tensor([bank[0].numel() * bank.element_size() for bank in views],
                                                dtype=torch.int64, device=cache.device)
                                   for views in cache._pool_bank_views]
        self.dst_ptrs, self.feature_bytes = self.pool_dst_ptrs[0], self.pool_feature_bytes[0]
        self.vector_copy_aligned = all(
            bank[0].numel() * bank.element_size() % 16 == 0 and bank.data_ptr() % 16 == 0
            for views in cache._pool_bank_views for bank in views) and all(
            source.data_ptr() % 16 == 0 for sources, _ in cache.banks for source in sources)

    def prepare_hybrid(self):
        if self.hybrid_ready:
            return
        executor = self.cache.cpu_executor
        required_widths = set(range(1, max(self.max_rows, self.inner_rows) + 1))
        if not executor._flag_sync or not required_widths.issubset(executor.grouped_widths):
            raise RuntimeError("speculative Hybrid requires pre-registered grouped memop tasks for every width")
        with torch.cuda.stream(self.stream):
            executor.validate_grouped_graph(self.stream)
            for rows in sorted(required_widths):
                self.hybrid_outputs[rows] = (
                    torch.empty((rows, self.top_k), dtype=torch.int32, device=self.cache.device),
                    torch.empty((rows, self.top_k), dtype=torch.float32, device=self.cache.device))
            self.profile_hybrid = os.getenv("FREETOKEN_SPECULATIVE_HYBRID_TRACE", "0") == "1"
            self.profile_hybrid_workers = self.profile_hybrid and hasattr(executor._ext, "set_profile_workers")
            if hasattr(executor._ext, "set_profile_workers"):
                executor._ext.set_profile_workers(self.profile_hybrid_workers)
        self.hybrid_ready = True

    def _new_plan(self):
        return copy_plan(self.plan_capacity, self.cache.device)

    def reserve_verify_rows(self, rows):
        if self.active or self.graphs:
            raise RuntimeError("verify capacity must be reserved before active requests or capture")
        if type(rows) is not int or rows < 1:
            raise ValueError("verify rows must be positive")
        if rows <= self.max_rows:
            return
        self.max_rows = rows
        device = self.cache.device
        self.control_device = torch.empty(max(rows, self.inner_rows) + 8, dtype=torch.int64, device=device)
        self.control_host = torch.empty_like(self.control_device, device="cpu", pin_memory=True)
        self.candidate_buffer = torch.empty(rows, dtype=torch.int32, device=device)
        self.final_history = torch.full((self.cache.num_layers, rows, self.top_k), -1,
                                        dtype=torch.int32, device=device)

    @property
    def layer_prefetch_enabled(self):
        return self.prefetch_cutoff != 0 and (any(self.layer_quotas) if self.layer_quotas is not None else bool(self.layer_quota))

    overlap = None
    staged_prefetch = False

    def begin(self, epoch):
        if self.active or getattr(self.cache, "speculative_controller", None) is not None:
            raise RuntimeError("expert cache already has an active speculative owner")
        self.stream.wait_stream(self.copy_stream)
        self.refs.zero_()
        self.filter_verify_routes = False
        self.pending.zero_()
        self.layer_plan_counts.zero_()
        if self.verify_prefetch_enabled:
            self.verify_plan_counts.zero_()
            self.verify_prefetched.zero_()
            self.verify_inflight = False
        for plan in self.gap_plans:
            plan[3].zero_()
        self.gap_active = False
        self.gap_planned = False
        self.queue.fill_(2147483647)
        if (self.protected_top_k and self.prefetch) or self.prefix_queue is not None:
            self._reset_prefix_queue()
        self.history.fill_(-1)
        if self.hint_history is not self.history:
            self.hint_history.fill_(-1)
        self.widths.zero_()
        self.final_history.fill_(-1)
        self.initial.copy_(self.cache.slot_for_id >= 0)
        if self.buffered:
            self.unused_prefetch.logical_and_(self.initial)
        self.prefetched_device.zero_()
        self.used_device.zero_()
        self.counters.zero_()
        self.transfer_bytes.zero_()
        self.layer_transfer_bytes.zero_()
        self.error.zero_()
        self.cache_conflict.zero_()
        self.last_cache_conflict = False
        self.epoch, self.phase, self.loop = epoch, "preverify", 0
        self.records, self.stats, self.prefetched, self.used_prefetch = [], {}, set(), set()
        self.cache.speculative_controller = self
        self.active = True

    def set_phase(self, phase, loop=0):
        if phase not in ("preverify", "verify") or not 0 <= loop < self.max_loops:
            raise ValueError("invalid GPU speculative phase or loop")
        self.phase, self.loop = phase, loop
        self.cursor.fill_(loop)
        if phase == "verify" and self.protected_top_k and self.verify_prefetch_enabled:
            self.queue.copy_(self.prefix_queue)
            self.filter_verify_routes = True

    def commit_heat(self, counts, width, paths=None):
        """Count only the Full Verify input rows that reached canonical request state."""
        if not self.buffered:
            return
        rows = [i * width + j for i, count in enumerate(counts) for j in range(count)]
        if not rows:
            return
        device = self.final_history.device
        selected = torch.tensor(rows, device=device, dtype=torch.long)
        if paths is not None:
            selected = selected // width * width + paths.flatten().index_select(0, selected).long()
        ids = self.final_history.index_select(1, selected).flatten(1)
        previous = self.heat_history[self.heat_index]
        self.heat.sub_(previous)
        previous.zero_().scatter_add_(1, ids.clamp_min(0).long(), (ids >= 0).to(previous.dtype))
        self.heat.add_(previous)
        self.heat_index = (self.heat_index + 1) % len(self.heat_history)

    def _buffered_prefetch(self, layer, plan, *, verify, quota, budget):
        from .speculative_buffered import prefetch_pairs, reserve_prefetch

        c = self.cache
        e, b = c.num_experts, triton.next_power_of_2(c.num_experts)
        ready = self.verify_ready if verify else self.prefix_ready
        ready[layer:layer + 1].zero_()
        counts = self.verify_plan_counts if verify else self.layer_plan_counts
        prefetch_pairs[(1,)](c.slot_for_id, c.id_of_slot, c.usage, self.pending, self.refs, self.heat,
            self.queue if verify else self.prefix_queue, self.layer_offsets, self.layer_sizes,
            self.pair_owners, self.pair_slots, counts, layer, e, b, e,
            demand=None if verify else self.demand, budget=budget, QUOTA=quota)
        reserve_prefetch[(1,)](c.slot_for_id, c.id_of_slot, c.usage, c.step, self.pending,
            self.layer_offsets, self.pair_owners, self.pair_slots, counts, *plan[:3],
            self.prefetched_device, self.unused_prefetch, self.counters, layer, e, e, b, 14 if verify else 9)

    def _allocate(self, layer, plan, *, prefetch=False, gap=False, quota=0, verify_prefetch=False,
                  control=None, pool=None, quota_remaining=None, queue=None, demand_rows=0, prefix=False,
                  current_layer=None):
        c = self.cache
        if self.buffered:
            self._buffered_prefetch(layer, plan, verify=verify_prefetch, quota=quota, budget=quota_remaining)
            return
        pool = c.pool_of_layer[layer] if pool is None else pool
        size = c.pool_sizes[pool]
        kernel = _admit_optimized if self.optimize_admission else _admit
        demand_reserve = 0
        if demand_rows and self.phase not in self.hybrid_phases:
            tile_rows = min(demand_rows, max(1, size // self.top_k))
            demand_reserve = min(c.num_experts, tile_rows * self.top_k)
        # CPU lookahead uses separate hints instead of persistent window references.
        extra = dict(VERIFY_PREFETCH=verify_prefetch,
                     CURRENT_LAYER=layer if current_layer is None else current_layer,
                     verify_ready=self.verify_ready if verify_prefetch else None, cache_conflict=self.cache_conflict,
                     control=control, REF_ADMISSION=self.retain_routes,
                     FILTER_VERIFY_ROUTES=verify_prefetch and self.filter_verify_routes,
                     PREFETCH_CUTOFF=-1 if self.prefetch_cutoff is None else self.prefetch_cutoff,
                     DEMAND_RESERVE=demand_reserve, PROTECT=bool(self.protected_top_k)) if self.optimize_admission else {}
        if prefix:
            extra.update(prefix_queue=self.prefix_queue, prefix_inflight=self.prefix_inflight)
        cross_layer = gap or prefix
        kernel[(1,)](c.slot_for_id, c._pool_id_of_slot[pool], c._pool_usage[pool], c.step,
            self.refs, self.pool_pending[pool],
            self.demand, self.queue if queue is None else queue, *plan, self.error, self.counters, self.prefetched_device,
            layer, c.num_experts, size, c.num_experts * c.num_layers,
            prefetch, quota, cross_layer, triton.next_power_of_2(size),
            triton.next_power_of_2(c.num_experts * c.num_layers if cross_layer else c.num_experts),
            self.phase == "preverify",
            num_warps=8 if size >= 2048 or prefix else 4, owner_pools=self.owner_pools if cross_layer else None,
            POOL=pool, quota_remaining=quota_remaining, **extra)

    def _copy(self, layer, plan, *, retire=True, kind=None, physical=False):
        c = self.cache
        pool = c.pool_of_layer[layer]
        owners, slots, src, count = plan
        index = (0 if getattr(self, "phase", "verify") == "preverify" else 1) if kind is None else {"layer": 2, "verify": 4}[kind]
        _count_copy_bytes[(1,)](count, self.transfer_bytes, index, self.expert_bytes[layer], self.layer_transfer_bytes[layer])
        if getattr(c, "_copy_fused_ok", False):
            from freetoken.kernel.fast_index_copy import fast_index_copy_multi_jit
            dst = self.bank_ptrs if physical else c._copy_dst_ptrs_pool[pool]
            fast_index_copy_multi_jit(dst, c._copy_src_ptrs[layer],
                                      c._copy_feat_bytes[c.layer_layout[layer]], slots, src, count)
        else:
            dst = self.bank_ptrs if physical else self.pool_dst_ptrs[pool]
            _copy_global[(8, len(c.banks))](self.src_ptrs, dst, self.pool_feature_bytes[pool],
                owners, slots, count, c.num_experts, len(c.banks), 256)
        if retire:
            _ready[(1,)](self.pool_pending[pool], slots, count, triton.next_power_of_2(self.plan_capacity))

    def queue_gap_routes(self, routes, width, *, update_refs=True, queue=None):
        c = self.cache
        size = routes.shape[1] * self.top_k
        _gap_routes[(c.num_layers,)](routes, self.refs if update_refs else None,
            self.queue if queue is None else queue, width, size, self.top_k,
            c.num_layers, c.num_experts, triton.next_power_of_2(size), triton.next_power_of_2(c.num_experts),
            PREFETCH_TOP_K=self.prefetch_top_k if self.prefetch_top_k < self.top_k else 0,
            PROTECT_TOP_K=self.protected_top_k, BUFFERED=self.buffered)

    def _reset_prefix_queue(self):
        if self.prefix_queue is None:
            self.prefix_queue = torch.empty_like(self.queue)
            self.prefix_inflight = torch.empty_like(self.initial)
            self.prefix_ready = torch.empty_like(self.layer_plan_counts, dtype=torch.int32)
        self.prefix_queue.fill_(2147483647)
        self.prefix_inflight.zero_()
        self.prefix_ready.zero_()

    def queue_preverify_prefix(self, routes, width):
        self._reset_prefix_queue()
        self.queue_gap_routes(routes, width, update_refs=bool(self.protected_top_k), queue=self.prefix_queue)

    def _copy_across_layers(self, pool, plan, index, *, physical=False):
        c = self.cache
        owners, slots, _, count = plan
        size = self.expert_bytes[c.pool_of_layer.index(pool)]
        _count_copy_bytes[(1,)](count, self.transfer_bytes, index, size)
        _count_cross_layer_bytes[(1,)](owners, count, self.layer_transfer_bytes, c.num_experts, size,
                                      triton.next_power_of_2(self.plan_capacity), index)
        vectorized = self.optimize_copy and self.vector_copy_aligned
        kernel = _copy_global_vectorized if vectorized else _copy_global
        dst = self.bank_ptrs if physical else self.pool_dst_ptrs[pool]
        kernel[(8, len(c.banks))](self.src_ptrs, dst, self.pool_feature_bytes[pool],
            owners, slots, count, c.num_experts, len(c.banks), 1024 if vectorized else 256, num_warps=4)

    def _plan_gap(self, control=None):
        if self.staged_prefetch:
            from .trispec_stage import plan_gap
            if control is not None:
                raise ValueError("staged prefetch requires the offline TriSpec scheduler")
            return plan_gap(self)
        if self.auto_gap:
            self.gap_remaining.copy_(self.gap_budget)
        else:
            self.gap_remaining.fill_(max(0, self.gap_capacity - 1))
        if self.buffered:
            from .speculative_buffered import fair_gap, prefetch_pairs, reserve_prefetch

            c = self.cache
            e, layers = c.num_experts, c.num_layers
            b = triton.next_power_of_2(e)
            prefetch_pairs[(layers,)](c.slot_for_id, c.id_of_slot, c.usage, self.pending, self.refs,
                self.heat, self.queue, self.layer_offsets, self.layer_sizes, self.pair_owners,
                self.pair_slots, self.pair_counts, 0, e, b, e, budget=self.gap_remaining,
                QUOTA=self.gap_capacity - 1, control=control,
                CUTOFF=-1 if self.prefetch_cutoff is None else self.prefetch_cutoff)
            fair_gap[(1,)](self.pair_counts, self.gap_starts, self.gap_allowed, self.gap_remaining,
                self.gap_cursor, self.gap_plan[3], layers, triton.next_power_of_2(layers), e)
            reserve_prefetch[(layers,)](c.slot_for_id, c.id_of_slot, c.usage, c.step, self.pending,
                self.layer_offsets, self.pair_owners, self.pair_slots, self.gap_allowed, *self.gap_plan[:3],
                self.prefetched_device, self.unused_prefetch, self.counters, 0, e, e, b, 10, starts=self.gap_starts)
            return
        if len(self.gap_plans) > 1:
            total = (self.cache.num_layers if self.prefetch_cutoff is None else self.prefetch_cutoff) * self.cache.num_experts
            _limit_gap_candidates[(1,)](self.queue, self.cache.slot_for_id, self.gap_remaining,
                                       total, triton.next_power_of_2(total), num_warps=8)
        for pool, plan in enumerate(self.gap_plans):
            self._allocate(-1, plan, prefetch=True, gap=True, quota=self.gap_capacity - 1,
                           control=control, pool=pool, quota_remaining=self.gap_remaining)

    def update_gap_budget(self, window_us):
        if not self.auto_gap:
            return max(0, self.gap_capacity - 1)
        from .bench_profile import prefetch_count
        rates = [p for p in (self.prefetch_rates[0] if self.prefetch_rates else ()) if p is not None]
        window = window_us * 0.95 if self.protected_top_k else window_us
        count = (prefetch_count(window, max(p[0] for p in rates), max(p[1] for p in rates),
                                self.gap_capacity - 1, round_up=not self.protected_top_k) if rates else 0)
        self.gap_budget.fill_(count)
        return count

    def _layer_budget(self, layer, destination, weights, cpu_ids, tail_us=None):
        index = int(self.phase == "verify")
        rates = self.prefetch_rates[index] if self.prefetch_rates is not None else None
        current, target = (rates[layer], rates[destination]) if rates is not None else (None, None)
        if current is None or target is None:
            return self.prefetch_budget.zero_()
        copy, launch = target[:2]
        last_preverify = self.protected_top_k and index == 0 and layer == self.cache.num_layers - 1
        _prefetch_budget[(1,)](weights, cpu_ids, self.plans[0][3], self.prefetch_budget,
            weights.numel(), self.cache.num_experts, triton.next_power_of_2(weights.numel()),
            triton.next_power_of_2(self.cache.num_experts), copy, launch,
            current[2], current[3], current[4], current[0], self.cache.num_experts,
            ROUND_UP=index == 0 and not last_preverify, tail_us=tail_us,
            HEADROOM=0.95 if last_preverify else 1.0)
        return self.prefetch_budget

    def join_gap(self):
        if self.gap_active:
            self.stream.wait_stream(self.copy_stream)
            self.retire_gap()
            self.gap_active = False

    def retire_gap(self):
        if self.staged_prefetch:
            return
        for pool, plan in enumerate(self.gap_plans):
            _ready[(1,)](self.pending if self.buffered else self.pool_pending[pool], plan[1], plan[3],
                          triton.next_power_of_2(self.plan_capacity))

    def retire_layers(self, *, prefix=None):
        if self.staged_prefetch:
            self.stream.wait_stream(self.copy_stream)
            return
        if prefix is None:
            prefix = bool(self.protected_top_k) and self.prefix_queue is not None
        self.stream.wait_stream(self.copy_stream)
        if prefix:
            self._publish_prefix(self.cache.num_layers, waited=True)
        else:
            _ready_layers[(self.cache.num_layers,)](self.pending, self.layer_plan_arrays[1],
                self.layer_plan_counts, self.plan_capacity, triton.next_power_of_2(self.plan_capacity),
                self.layer_offsets)

    def _publish_prefix(self, layers, *, waited=False):
        _publish_verify_prefetch[(layers,)](self.cache.slot_for_id, self.cache.id_of_slot, self.pending,
            self.prefetched_device, None, *self.layer_plan_arrays[:2], self.layer_plan_counts, self.prefix_ready,
            self.layer_offsets, self.plan_capacity, triton.next_power_of_2(self.plan_capacity), 0,
            DRAIN=waited, prefix_inflight=self.prefix_inflight, unused_prefetch=self.unused_prefetch)

    def wait_demand(self):
        if self.prefetch and self.demand_fence and self.cross_layer_prefetch and self.phase == "preverify":
            # A device dependency bounds quota overruns without a host round trip.
            self.stream.wait_stream(self.copy_stream)

    def _publish_verify(self, layer, layers, *, waited=False, from_prefill=False):
        # A promotion from the prefill stage needs the same ownership updates,
        # but it must not count as a successful speculative host transfer.
        _publish_verify_prefetch[(layers,)](self.cache.slot_for_id, self.cache.id_of_slot, self.pending,
            None if from_prefill else self.prefetched_device, None if from_prefill else self.verify_prefetched,
            *self.verify_plan_arrays[:2],
            self.verify_plan_counts, self.verify_ready, self.layer_offsets,
            self.plan_capacity, triton.next_power_of_2(self.cache.num_experts), layer, DRAIN=waited,
            unused_prefetch=None if from_prefill else self.unused_prefetch)

    def retire_verify(self):
        # The capture joins here after the last demand, even if a copy finished too late for its layer.
        if self.verify_prefetch_enabled and self.verify_inflight:
            self.stream.wait_stream(self.copy_stream)
            self._publish_verify(0, self.cache.num_layers, waited=True)
            self.verify_inflight = False

    @property
    def cache_prior_active(self):
        return (self.phase == "preverify" and self.cache_prior_bias is not None
                and self.preverify_policy.cache_prior_protected < self.top_k)

    def rerank_cache_prior(self, layer, logits, weights, ids):
        c, li = self.cache, layer.layer_id
        if logits is None or logits.shape != (ids.shape[0], c.num_experts):
            raise ValueError("Cache-Prior needs the original router logits")
        _rerank_cache_prior[(ids.shape[0],)](
            logits, weights, ids, c.slot_for_id, self.pool_pending[c.pool_of_layer[li]],
            self.cache_prior_bias, self.counters, li, logits.stride(0), logits.stride(1),
            self.valid_rows, getattr(get_active_batch(), "speculative_row_mask", None),
            c.num_experts, triton.next_power_of_2(c.num_experts), self.top_k,
            self.preverify_policy.cache_prior_protected, layer.renormalize, num_warps=1,
        )

    @property
    def moe_spec_active(self):
        return self.phase == "preverify" and self._moe_spec_mask is not None

    def moe_spec_shortlist(self, layer, logits):
        if logits is None or logits.ndim != 2 or logits.shape[1] != self.cache.num_experts:
            raise ValueError("MoE-Spec needs the full softmax router logits")
        rows, experts = logits.shape
        c = self.cache
        mapping = c.slot_for_id[layer] if self.moe_spec_keep_hits else None
        pending = self.pool_pending[c.pool_of_layer[layer]] if self.moe_spec_keep_hits else None
        _moe_spec_shortlist[(1,)](
            logits, self._moe_spec_mask, self.valid_rows, getattr(get_active_batch(), "speculative_row_mask", None),
            logits.stride(0), logits.stride(1), rows, experts, self.moe_spec_budget,
            min(8, triton.next_power_of_2(rows)), triton.next_power_of_2(experts),
            mapping, pending, num_warps=4,
        )
        return self._moe_spec_mask

    def route(self, layer, hidden, weights, ids, *, moe_spec_logits=None, native_ids=None):
        c, li, rows = self.cache, layer.layer_id, hidden.shape[0]
        pool = c.pool_of_layer[li]
        pending = self.pool_pending[pool]
        pool_size = c.pool_sizes[pool]
        if not 0 <= li < c.num_layers or not 1 <= rows <= (self.inner_rows if self.phase == "preverify" else self.max_rows):
            raise ValueError("GPU speculative route exceeds layer or row capacity")
        if ids.shape != (rows, self.top_k) or weights.shape != ids.shape:
            raise ValueError("GPU speculative route shape mismatch")
        ids, weights = ids.contiguous(), weights.contiguous()
        if not self.staged_prefetch and self.phase == "verify" and self.verify_prefetch_enabled and self.verify_layer_quotas[li]:
            self._publish_verify(li, 1, from_prefill=getattr(get_active_batch(), "shared_layer", None) is not None)
        # Batch fences replace per-expert host polling and join every captured fork.
        if not self.cross_layer_prefetch:
            self.copy_stream.wait_stream(self.stream)
            self.stream.wait_stream(self.copy_stream)
        key = li, rows
        if key not in self.outputs:
            self.outputs[key] = torch.empty_like(ids), torch.empty_like(weights)
            self.route_masks[key] = torch.empty_like(ids, dtype=torch.bool)
        slots, selected = self.outputs[key]
        batch = get_active_batch()
        preverify = self.phase == "preverify"
        prefix_routes = getattr(batch, "preverify_prefix_routes", None)
        prefix = (preverify and self.prefetch and self.layer_prefetch_enabled
                  and (bool(self.protected_top_k) or prefix_routes is not None))
        if prefix and li > 0 and not self.buffered:
            self._publish_prefix(li)
        tail_us = getattr(batch, "preverify_tail_us", None) if li == c.num_layers - 1 and preverify else None
        request_rows = batch.rows_per_req if getattr(batch, "phase", None) == "verify" else rows
        prefix_width = 0 if prefix_routes is None else prefix_routes.shape[1] // (rows // request_rows)
        quota = self.layer_quota if self.layer_quotas is None else self.layer_quotas[li]
        if moe_spec_logits is not None and self.protected_top_k:
            from freetoken.kernel.triton.moe_router import fused_topk_softmax

            _, native_ids = fused_topk_softmax(moe_spec_logits, self.top_k, renormalize=False)
        _plan[(1,)](ids, weights, c.slot_for_id, pending, self.refs, self.history, self.ready_history,
            self.widths, self.final_history, self.queue, self.demand, slots, selected, self.cursor,
            self.counters, self.initial, self.prefetched_device, self.used_device,
            li, c.num_layers, c.num_experts, rows, ids.shape[1], self.max_rows, self.phase == "preverify",
            triton.next_power_of_2(max(self.inner_rows * ids.shape[1], ids.numel())), triton.next_power_of_2(c.num_experts),
            self.error, self.cross_layer_prefetch, self.weight_history, self.keep_history,
            self.keep_hits, self.renormalize, self.collect_signals, self.inner_rows, self.valid_rows,
            self.verify_prefetched if self.phase == "verify" else None,
            self.preverify_policy.kind == "modes", self.preverify_top_k,
            self.importance, self.preverify_policy.tau, RETAIN_ROUTES=self.retain_routes,
            selected_mask=self.route_masks[key], transfer_bytes=self.transfer_bytes, EXPERT_BYTES=self.expert_bytes[li],
            layer_transfer_bytes=self.layer_transfer_bytes[li],
            row_mask=getattr(batch, "speculative_row_mask", None),
            CACHE_PRIOR=self.preverify_policy.kind == "cache_prior",
            MOE_SPEC_BUDGET=self.moe_spec_budget if self.moe_spec_budget is not None else -1,
            MOE_SPEC_KEEP_HITS=self.moe_spec_keep_hits,
            ROWS_PER_REQUEST=request_rows,
            row_positions=getattr(batch, "positions", None) if preverify else None,
            PREFETCH_TOP_K=self.prefetch_top_k if preverify and self.prefetch_top_k < self.top_k else 0,
            prefetch_ids=native_ids, PROTECT_TOP_K=self.protected_top_k,
            hint_history=self.hint_history if self.hint_history is not self.history else None,
            prefix_routes=prefix_routes, PREFIX_WIDTH=prefix_width, BUFFERED=self.buffered, ROUTER_RANKED=self.router_ranked)
        identity = None
        if self.phase == "preverify" and self.preverify_policy.replacement == "identity":
            # Snapshot the contribution before Hybrid rewrites selected weights or GEMM overwrites hidden.
            mass = (weights.float() - selected.float()).sum(-1, keepdim=True)
            identity = hidden.float() * mass
        prior_prefetch = self.layer_quota if self.layer_quotas is None else any(self.layer_quotas[:li])
        if li > 0 and prior_prefetch:
            self.wait_demand()
        tile_rows = rows if self.buffered or self.phase in self.hybrid_phases else max(1, pool_size // self.top_k)
        if rows <= tile_rows:
            result = self._route_tile(layer, hidden, ids, slots, selected, self.valid_rows,
                                      last=True, demand_rows=rows, prefix=prefix, tail_us=tail_us)
        else:
            result = torch.empty_like(hidden)
            for start in range(0, rows, tile_rows):
                end = min(start + tile_rows, rows)
                tile_ids = ids[start:end]
                _tile_demand[(1,)](tile_ids, self.route_masks[key][start:end], self.demand,
                    tile_ids.numel(), c.num_experts, triton.next_power_of_2(tile_ids.numel()),
                    triton.next_power_of_2(c.num_experts))
                valid = None if self.valid_rows is None else (self.valid_rows - start).clamp(0, end - start)
                result[start:end].copy_(self._route_tile(layer, hidden[start:end], tile_ids,
                    slots[start:end], selected[start:end], valid, last=end == rows, demand_rows=rows,
                    prefix=prefix, tail_us=tail_us))
        if li == c.num_layers - 1:
            if self.cross_layer_prefetch and self.phase == "preverify" and self.prefetch and self.layer_prefetch_enabled:
                if not getattr(batch, "defer_preverify_prefetch", False):
                    self.retire_layers(prefix=prefix)
            elif self.phase == "verify" and self.verify_prefetch_enabled:
                # Paired copies consume prompt weights on this stream. Join the
                # external copy stream outside the per-layer capture.
                if not getattr(getattr(batch, "shared_layer", None), "defer_finish", False):
                    self.retire_verify()
            elif not self.cross_layer_prefetch:
                self.stream.wait_stream(self.copy_stream)
        from .preverify_policy import merge_identity
        return merge_identity(result, identity)

    def _route_tile(self, layer, hidden, ids, slots, selected, valid_rows, *, last, demand_rows,
                    prefix=False, tail_us=None):
        c, li, rows = self.cache, layer.layer_id, hidden.shape[0]
        shared = getattr(get_active_batch(), "shared_layer", None)
        pool = c.pool_of_layer[li]
        pending, pool_size = self.pool_pending[pool], c.pool_sizes[pool]
        hybrid = self.phase in self.hybrid_phases
        cpu_pending = None
        if hybrid:
            from .offload_kernels import _HYBRID_FETCH_ROUND
            from .speculative_hybrid import _partition

            if not self.hybrid_ready:
                raise RuntimeError("prepare speculative Hybrid before capture")
            cpu_ids, cpu_weights = self.hybrid_outputs[rows]
            if self.profile_hybrid:
                torch.cuda.nvtx.range_push(f"HYBRID/PLAN/{self.phase}/layer={li}/rows={rows}")
            fraction = min(65536, max(0, round(self.hybrid_fetch_fraction[li] * 65536)))
            _partition[(1,)](c.slot_for_id, c._pool_id_of_slot[pool], c._pool_usage[pool], c.step, self.refs, pending,
                ids, selected, cpu_ids, cpu_weights, slots, self.demand, *self.plans[0], self.counters,
                li, c.num_experts, pool_size, rows, self.top_k,
                max(self.max_rows, self.inner_rows) * self.top_k, self.hybrid_max_fetch, fraction, _HYBRID_FETCH_ROUND,
                triton.next_power_of_2(c.num_experts), triton.next_power_of_2(pool_size),
                triton.next_power_of_2(max(self.max_rows, self.inner_rows) * self.top_k),
                self.phase == "preverify", valid_rows, cache_conflict=self.cache_conflict,
                row_mask=getattr(get_active_batch(), "speculative_row_mask", None),
                error=self.error, PROTECT=bool(self.protected_top_k),
                num_warps=8 if pool_size >= 2048 else 4)
            if self.profile_hybrid:
                torch.cuda.nvtx.range_pop()
                torch.cuda.nvtx.range_push("HYBRID/CPU_D2H_READY")
            self.cpu_fork.record(self.stream)
            with torch.cuda.stream(self.cpu_stream):
                self.cpu_stream.wait_event(self.cpu_fork)
                cpu_pending = c.cpu_executor.decode_submit(li, hidden, cpu_weights, cpu_ids, grouped=True)
            if self.profile_hybrid:
                torch.cuda.nvtx.range_pop()
                torch.cuda.nvtx.range_push("HYBRID/GPU_WEIGHT_IO")
            self._copy(li, self.plans[0])
            if self.profile_hybrid:
                torch.cuda.nvtx.range_pop()
        elif self.buffered:
            from .speculative_buffered import buffered_demand

            buffered_demand[(1,)](c.slot_for_id, c.id_of_slot, c.usage, c.step, self.pending,
                self.refs, self.heat, self.demand, ids, self.route_masks[li, rows], slots,
                *self.plans[0], self.prefetched_device, self.unused_prefetch, self.counters, li, c.pool_bases[pool], pool_size,
                c.num_experts, triton.next_power_of_2(c.num_experts), ids.numel(),
                triton.next_power_of_2(ids.numel()), self.phase == "preverify",
                STAT_NAMES.index("buffered_prefetch_first_used_pre" if self.phase == "preverify" else "buffered_prefetch_first_used_full"))
            if shared is not None:
                shared.admit(li, self.plans[0], prefetch=False)
            elif self.overlap is None:
                self._copy(li, self.plans[0], physical=True, retire=False)
            else:
                events = self.overlap.transfer(self, li)
        else:
            self._allocate(li, self.plans[0])
            _resolve[(1,)](c.slot_for_id, pending, ids, slots, selected, *self.plans[0][1::2],
                li, c.num_experts, ids.numel(), triton.next_power_of_2(ids.numel()), valid_rows, self.top_k,
                error=self.error if self.phase == "preverify" and self.protected_top_k else None)
            self._copy(li, self.plans[0])
        quota = self.layer_quotas[li] if self.layer_quotas is not None else self.layer_quota
        prefetch_layer = self.prefetch_cutoff is None or li < self.prefetch_cutoff or (prefix and not self.buffered)
        if self.buffered and prefix:
            batch = get_active_batch()
            # Online forwards with an empty prefix have no admissible copies.
            # Offline and margin-tree forwards keep their prefix in device queues.
            if hasattr(batch, "preverify_prefix_routes") and batch.preverify_prefix_routes is None:
                prefetch_layer = False
        if self.staged_prefetch:
            # Paired prompt layers own both buffers.
            if shared is None and last:
                if self.phase == "preverify" and quota and prefetch_layer:
                    self.overlap.prefetch(self, li, verify=False)
                elif self.phase == "verify" and li + 1 < c.num_layers:
                    self.overlap.prefetch(self, li + 1, verify=True)
        elif last and self.phase == "preverify" and self.prefetch and quota and prefetch_layer:
            plan = self.layer_plans[li] if self.cross_layer_prefetch else self.plans[1]
            budget = (self._layer_budget(li, li, selected, cpu_ids if hybrid else None, tail_us)
                      if self.auto_preverify else None)
            self._allocate(li, plan, prefetch=True, quota=quota, quota_remaining=budget, demand_rows=demand_rows,
                           prefix=prefix)
            self.copy_stream.wait_stream(self.stream)
            with torch.cuda.stream(self.copy_stream):
                if prefix:
                    if self.buffered:
                        self._copy(li, plan, retire=False, kind="layer")
                    else:
                        self._copy_across_layers(pool, plan, 2)
                    _signal_verify_prefetch[(1,)](self.prefix_ready, plan[3], li)
                else:
                    self._copy(li, plan, retire=not self.cross_layer_prefetch, kind="layer")
        destination = li + self.verify_prefetch_distance
        if not self.staged_prefetch and last and self.phase == "verify" and self.verify_prefetch_enabled and destination < c.num_layers:
            quota = self.verify_layer_quotas[destination]
            if quota:
                plan = self.verify_plans[destination]
                self.verify_inflight = True
                budget = self._layer_budget(li, destination, selected, cpu_ids if hybrid else None) if self.auto_verify else None
                self._allocate(destination, plan, prefetch=True, quota=quota, verify_prefetch=True,
                               quota_remaining=budget, demand_rows=demand_rows, current_layer=li)
                if shared is not None:
                    # Resolve against the next prompt stage before publishing.
                    shared.next_layer = destination
                else:
                    self.copy_stream.wait_stream(self.stream)
                    with torch.cuda.stream(self.copy_stream):
                        self._copy(destination, plan, retire=False, kind="verify")
                        _signal_verify_prefetch[(1,)](self.verify_ready, plan[3], destination)
        if hybrid and self.profile_hybrid:
            torch.cuda.nvtx.range_push("HYBRID/GPU_EXPERT_COMPUTE")
        views = self.bank_views if self.buffered else c.pool_bank_views(li)
        alphas = c.alphas_for_slots(li, physical=True) if self.buffered else c.alphas_for_slots(li)
        if shared is not None:
            result = shared.verify(layer, hidden, selected, ids, slots)
        elif self.overlap is not None:
            result = self.overlap.compute(self, layer, hidden, selected, slots, events)
        else:
            result = layer._expert_gemm(c, hidden, selected, slots, views=views, n=None, alphas=alphas, is_prefill=False)
        if hybrid and self.profile_hybrid:
            torch.cuda.nvtx.range_pop()
        if hybrid:
            if self.profile_hybrid:
                torch.cuda.nvtx.range_push("HYBRID/CPU_DONE_H2D_JOIN")
            with torch.cuda.stream(self.cpu_stream):
                cpu_result = c.cpu_executor.decode_sync(cpu_pending)
                self.cpu_done.record(self.cpu_stream)
            self.stream.wait_event(self.cpu_done)
            if self.profile_hybrid:
                torch.cuda.nvtx.range_pop()
                torch.cuda.nvtx.range_push("HYBRID/MERGE")
            result.add_(cpu_result)
            if self.profile_hybrid:
                torch.cuda.nvtx.range_pop()
        return result

    def decide(self, loop, consumed):
        c = self.cache
        _decide[(c.num_layers,)](self.refs, self.history, self.widths, self.queue, consumed,
            loop, c.num_layers, c.num_experts, self.top_k, triton.next_power_of_2(c.num_experts),
            INNER_ROWS=self.inner_rows, REQUEUE=self.prefetch and self.gap_capacity > 1)

    def select_tree_path(self, path, count, rows):
        nodes = torch.arange(rows, device=path.device)
        order = torch.arange(path.numel(), device=path.device)
        rank = torch.where((nodes[:, None] == path[None, :]) & (order[None, :] < count),
                           order[None, :], rows).amin(1)
        permutation = torch.where(rank < rows, rank, rows + nodes).argsort()
        # Preserve every rejected row exactly once: _decide subtracts their
        # reference counts before gap prefetch and the next admission check.
        histories = (self.history, self.ready_history, self.weight_history, self.keep_history)
        if self.hint_history is not self.history:
            histories += (self.hint_history,)
        for history in histories:
            if history.numel() == self.history.numel():
                view = history.view(self.max_loops, self.cache.num_layers, self.inner_rows, self.top_k)
                selected = view[self.loop, :, :rows].index_select(1, permutation)
                view[self.loop, :, :rows].copy_(selected)

    def read_control(self, tokens, commit, *, loop=None, candidates=0, candidate_limit=0,
                     remaining=0, depth=3):
        self.write_control(tokens, commit, inner=loop is not None, loop=loop,
                           candidates=candidates, candidate_limit=candidate_limit,
                           remaining=remaining, depth=depth)
        return self.drain_control(tokens.numel())

    def write_control(self, tokens, commit, *, inner, loop=None, candidates=0, candidate_limit=0,
                      remaining=0, depth=3, context=None, eos_mask=None):
        c = self.cache
        if inner:
            _decide[(c.num_layers,)](self.refs, self.hint_history, self.widths, self.queue, commit.input_count,
                0 if loop is None else loop, c.num_layers, c.num_experts, self.top_k,
                triton.next_power_of_2(c.num_experts), self.protected, self.error, True,
                self.inner_rows, context,
                mapping=c.slot_for_id if self.optimize_admission or "preverify" in self.hybrid_phases else None,
                REQUEUE=self.prefetch and self.gap_capacity > 1,
                PROTECT_TOP_K=self.protected_top_k,
                prefix_queue=self.prefix_queue if self.protected_top_k else None,
                PREFETCH_TOP_K=self.prefetch_top_k, MAX_ROWS=self.max_rows, offset=candidates, BUFFERED=self.buffered)
        _control[(1,)](tokens, commit.input_count, commit.accepted_drafts, commit.terminal,
            self.error, self.protected, self.pending, self.control_device,
            self.candidate_buffer, candidates, candidate_limit, remaining, 0 if loop is None else loop + 1,
            tokens.numel(), c.num_layers, c.cache_size, c.num_layers * self.top_k,
            depth, self.max_loops, inner, self.audit or context is not None, self.stage_candidates,
            context, CPU_FALLBACK="preverify" in self.hybrid_phases,
            cache_conflict=self.cache_conflict, RUNTIME_ADMISSION=self.optimize_admission,
            eos_mask=self.eos_mask if eos_mask is None else eos_mask)
        if inner and self.optimize_admission and self.prefetch and self.gap_capacity > 1:
            # Pending checks above describe the completed forward, before this new plan.
            self.stream.wait_stream(self.copy_stream)
            if self.protected_top_k:
                self.queue.copy_(self.prefix_queue)
            self._plan_gap(self.control_device)
            _gap_control[(1,)](self.cache_conflict, self.control_device)
            self.gap_planned = True

    def drain_control(self, rows):
        size = rows + 8
        self.control_host[:size].copy_(self.control_device[:size], non_blocking=True)
        self.control_event.record(self.stream)
        self.control_event.synchronize()
        if self.hybrid_phases:
            self.cache.cpu_executor.raise_if_unhealthy()
        values = self.control_host[:size].tolist()
        self.last_cache_conflict = bool(values[7] >> 32)
        values[7] &= 0xffffffff
        if values[4] == 3:
            self.gap_planned = False
        if values[3] == 2:
            raise RuntimeError("pending expert copies at the loop admission boundary")
        if values[3] == 3:
            raise RuntimeError("current layer consumed a pending expert")
        if values[3]:
            raise NoEvictableSlot("GPU speculative cache cannot fit exact working set with R=0")
        return values

    def finish_loop(self, continuing):
        if self.gap_planned or (continuing and self.prefetch and self.gap_capacity > 1
                                and not self.optimize_admission):
            if not self.gap_planned:
                self.stream.wait_stream(self.copy_stream)
                self._plan_gap()
            self.copy_stream.wait_stream(self.stream)
            with torch.cuda.stream(self.copy_stream):
                for pool, plan in enumerate(self.gap_plans):
                    self._copy_across_layers(pool, plan, 3, physical=self.buffered)
                    if not self.cross_layer_prefetch:
                        _ready[(1,)](self.pool_pending[pool], plan[1], plan[3],
                                      triton.next_power_of_2(self.plan_capacity))
            self.gap_active = self.cross_layer_prefetch
            self.gap_planned = False
        self.queue.fill_(2147483647)

    def check_error(self, *, allow_cache_conflict=False):
        error = self.error.item()
        if allow_cache_conflict and error == _PREVERIFY_CACHE_CONFLICT.value:
            return True
        if error:
            raise NoEvictableSlot("GPU speculative cache cannot fit exact working set with R=0")
        return False

    def capacity(self):
        self.check_error()
        protected = int((self.refs > 0).sum().item())
        blocked = int(((self.pending != 0) & (self.refs.flatten()[self.cache.id_of_slot.clamp(min=0).long()] == 0)).sum().item())
        return dict(protected_experts=protected, blocked_slots=blocked,
                    available_slots=self.cache.cache_size - protected - blocked)

    def export_records(self):
        history, widths = self.history.cpu().tolist(), self.widths.cpu().tolist()
        final = self.final_history.cpu().tolist()
        ready = self.ready_history.cpu().tolist() if self.audit else None
        weights = self.weight_history.cpu().tolist() if self.collect_signals else None
        kept = self.keep_history.cpu().tolist() if self.collect_signals else None
        records = []
        for loop in range(self.loop_count):
            for layer in range(self.cache.num_layers):
                width = widths[loop][layer]
                row = dict(phase="preverify", loop=loop, layer=layer, ids=history[loop][layer][:width])
                if ready is not None:
                    row["ready"] = ready[loop][layer][:width]
                if weights is not None:
                    row["weights"] = weights[loop][layer][:width]
                    row["kept"] = kept[loop][layer][:width]
                records.append(row)
        records.extend(dict(phase="verify", loop=0, layer=layer, ids=ids[:self.verify_rows])
                       for layer, ids in enumerate(final))
        self.records = records
        return records

    def close(self, *, abort=False):
        if not self.active:
            return
        if self.gap_planned:
            self.finish_loop(False)
        self.stream.wait_stream(self.copy_stream)
        if self.cpu_stream is not None:
            with torch.cuda.stream(self.cpu_stream):
                self.cache.cpu_executor.drain_pending()
            self.stream.wait_stream(self.cpu_stream)
        if self.cross_layer_prefetch:
            self.join_gap()
            self.retire_layers()
        self.retire_verify()
        self.counters[30].add_(self.cache_conflict[0])
        self.request_counters.add_(self.counters)
        self.request_transfer_bytes.add_(self.transfer_bytes)
        self.request_layer_transfer_bytes.add_(self.layer_transfer_bytes)
        self.cache_conflict.zero_()
        for plan in self.gap_plans:
            plan[3].zero_()
        self.layer_plan_counts.zero_()
        if self.compact_control and not self.audit:
            if abort:
                self.stream.synchronize()
            self.refs.zero_()
            self.cache.speculative_controller = None
            self.active = False
            return
        self.stream.synchronize()
        self.stats = dict(zip(STAT_NAMES, self.counters.cpu().tolist()))
        self.stats.update(pending_demand_experts=0, demand_slot_waits=0, capacity_failures=int(self.error.item()))
        self.stats["expert_bytes_by_layer"] = list(self.expert_bytes)
        self.stats["expert_bytes"] = self.expert_bytes[0] if len(set(self.expert_bytes)) == 1 else None
        self.stats.update({name + "_bytes": value for name, value in zip(BYTE_NAMES, self.transfer_bytes.cpu().tolist())})
        self.stats["demand_loads_bytes"] = self.stats["preverify_demand_loads_bytes"] + self.stats["verify_demand_loads_bytes"]
        self.stats["prefetch_loads_bytes"] = sum(self.stats[name + "_bytes"] for name in BYTE_NAMES[2:5])
        self.stats["logical_total_loads"] = self.stats["demand_loads"] + self.stats["prefetch_loads"]
        self.stats["logical_total_bytes"] = self.stats["demand_loads_bytes"] + self.stats["prefetch_loads_bytes"]
        self.prefetched = set(self.prefetched_device.flatten().nonzero().flatten().cpu().tolist())
        self.used_prefetch = set(self.used_device.flatten().nonzero().flatten().cpu().tolist())
        if self.use_graph:
            self.graph_replays += self.stats["route_calls"]
        self.refs.zero_()
        self.cache.speculative_controller = None
        self.active = False

    def reset_request_metrics(self):
        if self.active:
            raise RuntimeError("request metrics reset requires an idle expert controller")
        self.request_counters.zero_()
        self.request_transfer_bytes.zero_()
        self.request_layer_transfer_bytes.zero_()
        if self.overlap is not None:
            self.overlap.lookup.fill_(-1)
            self.overlap.saved.zero_()
            if self.staged_prefetch:
                self.overlap.diag.zero_()
            self.overlap.shared_layers = 0
            self.overlap.admissions.zero_()
            self.overlap.prompt_counts.zero_()
            self.overlap.prompt_layers = 0

    def request_metrics(self):
        counters = dict(zip(STAT_NAMES, self.request_counters.cpu().tolist()))
        counters.update(available=True, scope="gpu_decode")
        values = self.request_transfer_bytes.cpu().tolist()
        counters.update({name + "_bytes": value for name, value in zip(BYTE_NAMES, values)})
        counters["logical_total_bytes"] = sum(values[:5])
        counters["logical_total_loads"] = counters["demand_loads"] + counters["prefetch_loads"]
        counters["expert_bytes_by_layer"] = list(self.expert_bytes)
        counters["layer_transfer_bytes"] = [dict(zip(BYTE_NAMES, row))
                                             for row in self.request_layer_transfer_bytes.cpu().tolist()]
        if self.overlap is not None:
            pre, full, writes = self.overlap.saved.tolist()
            if self.staged_prefetch:
                counters.update(self.overlap.stage_metrics())
            reused, promoted = self.overlap.admissions.tolist()
            cold, local = self.overlap.prompt_counts.tolist()
            counters.update(routed_prefill_layers=self.overlap.prompt_layers,
                            routed_prefill_loads=cold, routed_prefill_hits=local,
                            routed_prefill_bytes=cold * self.overlap.bytes)
            counters.update(shared_layers=self.overlap.shared_layers, shared_experts=reused,
                            shared_cache_writes=promoted,
                            reused_pre=pre, reused_full=full, reused_writes=writes,
                            reuse_d2d_bytes=(pre+full+writes)*self.overlap.bytes)
        return counters

    def transfer_audit(self):
        return dict(mechanism="GPU mapped-host copy kernel", transfers=[], target_consumers=[],
                    note="logical load counters only; no per-expert CUDA-event timing")
