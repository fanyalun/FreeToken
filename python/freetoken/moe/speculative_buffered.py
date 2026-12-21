"""Admission for one private expert pool per layer and shared decode overflow."""

import triton
import triton.language as tl


@triton.jit
def _stable_order(order, values, B: tl.constexpr):
    # The previous order breaks ties, including the final expert/slot ID tie.
    i = tl.arange(0, B)
    key = tl.gather(values, order, 0).to(tl.int64) * B + i
    return tl.gather(order, (tl.sort(key) & (B - 1)).to(tl.int32), 0)


@triton.jit
def _victims(owners, usage, pending, refs, heat, demand, base, size, first,
             EXPERTS: tl.constexpr, B: tl.constexpr):
    i = tl.arange(0, B)
    old = tl.load(owners + base + i, i < size, -1)
    expert = tl.maximum(old - first, 0)
    eligible = (i < size) & (tl.load(pending + base + i, i < size, 1) == 0)
    if demand is not None:
        eligible &= (old < 0) | (tl.load(demand + expert, old >= 0, 0) == 0)
    r = tl.load(refs + old, old >= 0, -1)
    h = tl.load(heat + old, old >= 0, 0)
    age = tl.load(usage + base + i, i < size, 0)
    order = _stable_order(i, age, B)
    order = _stable_order(order, h, B)
    order = _stable_order(order, tl.where(eligible, r, 2147483647), B)
    return order, tl.sum(eligible.to(tl.int32), 0)


@triton.jit
def buffered_demand(mapping, owners, usage, clock, pending, refs, heat, demand,
                    ids, keep, slots, plan_owners, plan_dst, plan_src, count, prefetched, unused,
                    stats, layer, base, size, EXPERTS: tl.constexpr, B: tl.constexpr,
                    ROUTES: tl.constexpr, R: tl.constexpr, PREVERIFY: tl.constexpr, USED_STAT: tl.constexpr):
    e = tl.arange(0, B)
    first = layer * EXPERTS
    active = tl.load(demand + e, e < EXPERTS, 0) > 0
    slot = tl.load(mapping + first + e, e < EXPERTS, -1)
    hit = active & (slot >= 0)
    newly_used = hit & tl.load(unused + first + e, hit, False)
    tl.atomic_add(stats + USED_STAT, tl.sum(newly_used.to(tl.int32), 0))
    tl.store(unused + first + e, 0, active)
    miss = active & ~hit
    num = tl.sum(miss.to(tl.int32), 0)
    now = tl.load(clock) + 1
    tl.store(clock, now)
    physical = base + slot
    if num > 0:
        victims, available = _victims(owners, usage, pending, refs, heat, demand, base, size,
                                      first, EXPERTS, B)
        rank = tl.cumsum(miss.to(tl.int32), 0) - 1
        local = tl.gather(victims, tl.maximum(rank, 0), 0)
        admit = miss & (rank < available)
        old = tl.load(owners + base + local, admit, -1)
        tl.store(mapping + old, -1, admit & (old >= 0))
        tl.store(unused + old, 0, admit & (old >= 0))
        tl.store(mapping + first + e, local, admit)
        tl.store(owners + base + local, first + e, admit)
        tl.store(usage + base + local, now, admit)
        tl.store(prefetched + first + e, 0, miss)
        # Overflow row e belongs to this GEMM only. Neither ownership map names it.
        physical = tl.where(hit, physical, tl.where(admit, base + local, e))
        tl.store(plan_owners + rank, first + e, miss)
        tl.store(plan_src + rank, e, miss)
        tl.store(plan_dst + rank, physical, miss)
    tl.store(usage + base + slot, now, hit)
    tl.store(count, num)
    tl.atomic_add(stats, num)
    tl.atomic_add(stats + (12 if PREVERIFY else 13), num)
    k = tl.arange(0, R)
    q = tl.load(ids + k, k < ROUTES, 0)
    use = tl.load(keep + k, k < ROUTES, False)
    fallback = tl.min(tl.where(active, physical, 2147483647), 0)
    fallback = tl.where(fallback == 2147483647, 0, fallback)
    tl.store(slots + k, tl.where(use, tl.gather(physical, tl.maximum(q, 0), 0), fallback), k < ROUTES)


@triton.jit
def prefetch_pairs(mapping, owners, usage, pending, refs, heat, queue, offsets, sizes,
                   out_experts, out_slots, counts, first_layer, EXPERTS: tl.constexpr, B: tl.constexpr,
                   STRIDE: tl.constexpr, demand=None, budget=None, QUOTA: tl.constexpr = 0,
                   control=None, CUTOFF: tl.constexpr = -1):
    layer = first_layer + tl.program_id(0)
    limit = QUOTA if budget is None else tl.minimum(QUOTA, tl.load(budget))
    if CUTOFF >= 0:
        limit = tl.where(layer < CUTOFF, limit, 0)
    if control is not None:
        proceed = ((tl.load(control + 2) == 0) & (tl.load(control + 3) == 0)
                   & (tl.load(control + 4) == 0) & (tl.load(control + 5) > 0))
        limit = tl.where(proceed, limit, 0)
    i = tl.arange(0, B)
    first = layer * EXPERTS
    rank = tl.load(queue + first + i, i < EXPERTS, 2147483647)
    r = tl.load(refs + first + i, i < EXPERTS, 0)
    candidate = ((i < EXPERTS) & (rank < 2147483647) & (r > 0)
                 & (tl.load(mapping + first + i, i < EXPERTS, -1) < 0))
    if demand is not None:
        candidate &= tl.load(demand + i, i < EXPERTS, 0) == 0
    n = tl.minimum(tl.sum(candidate.to(tl.int32), 0), limit)
    if n > 0:
        base = tl.load(offsets + layer)
        size = tl.load(sizes + layer)
        victims, available = _victims(owners, usage, pending, refs, heat, demand, base, size,
                                      first, EXPERTS, B)
        h = tl.load(heat + first + i, i < EXPERTS, 0)
        order = _stable_order(i, rank, B)
        order = _stable_order(order, -h, B)
        order = _stable_order(order, tl.where(candidate, -r, 2147483647), B)
        old = tl.load(owners + base + victims, i < available, -1)
        old_r = tl.load(refs + old, old >= 0, -1)
        old_h = tl.load(heat + old, old >= 0, 0)
        new_r, new_h = tl.gather(r, order, 0), tl.gather(h, order, 0)
        take = (i < n) & (i < available) & ((new_r > old_r) | ((new_r == old_r) & (new_h > old_h)))
        # Candidates decrease and victims increase in the same lexicographic order.
        tl.store(out_experts + layer * STRIDE + i, first + order, take)
        tl.store(out_slots + layer * STRIDE + i, victims, take)
        n = tl.sum(take.to(tl.int32), 0)
    tl.store(counts + layer, n)


@triton.jit
def fair_gap(counts, starts, allowed, budget, cursor, total, LAYERS: tl.constexpr,
             B: tl.constexpr, MAX_PER_LAYER: tl.constexpr):
    i = tl.arange(0, B)
    first = tl.load(cursor)
    layer = (first + i) % LAYERS
    n = tl.load(counts + layer, i < LAYERS, 0).to(tl.int32)
    limit = tl.load(budget)
    lo, hi = 0, MAX_PER_LAYER
    while lo < hi:
        mid = (lo + hi + 1) // 2
        fits = tl.sum(tl.minimum(n, mid), 0) <= limit
        lo, hi = tl.where(fits, mid, lo), tl.where(fits, hi, mid - 1)
    take = tl.minimum(n, lo)
    spare = limit - tl.sum(take, 0)
    extra = (n > lo) & (tl.cumsum((n > lo).to(tl.int32), 0) <= spare)
    take += extra.to(tl.int32)
    ends = tl.cumsum(take, 0)
    tl.store(allowed + layer, take, i < LAYERS)
    tl.store(starts + layer, ends - take, i < LAYERS)
    used = tl.sum(take, 0)
    tl.store(total, used)
    if used > 0:
        last = tl.max(tl.where(extra, i, -1), 0)
        tl.store(cursor, (first + tl.maximum(last + 1, 1)) % LAYERS)


@triton.jit
def reserve_prefetch(mapping, owners, usage, clock, pending, offsets, proposals, victims, counts,
                     plan_owners, plan_slots, plan_src, prefetched, unused, stats, layer0,
                     STRIDE: tl.constexpr, EXPERTS: tl.constexpr, B: tl.constexpr,
                     KIND: tl.constexpr, starts=None):
    layer = layer0 + tl.program_id(0)
    i = tl.arange(0, B)
    n = tl.load(counts + layer)
    use = i < n
    owner = tl.load(proposals + layer * STRIDE + i, use, 0)
    local = tl.load(victims + layer * STRIDE + i, use, 0)
    physical = tl.load(offsets + layer) + local
    old = tl.load(owners + physical, use, -1)
    tl.store(mapping + old, -1, use & (old >= 0))
    tl.store(unused + old, 0, use & (old >= 0))
    tl.store(pending + physical, 1, use)
    tl.store(usage + physical, tl.load(clock), use)
    if starts is not None:
        # Every gap copy joins before the next target reads its layer.
        pos = tl.load(starts + layer) + i
        tl.store(mapping + owner, local, use)
        tl.store(owners + physical, owner, use)
        tl.store(prefetched + owner, 1, use)
        tl.store(unused + owner, 1, use)
        tl.store(plan_slots + pos, physical, use)
    else:
        # In-forward lookahead can be late. The existing ready-event publisher
        # installs it only if demand hasn't already installed another copy.
        pos = i
        tl.store(owners + physical, -1, use)
        tl.store(plan_slots + pos, local, use)
    tl.store(plan_owners + pos, owner, use)
    tl.store(plan_src + pos, owner % EXPERTS, use)
    tl.atomic_add(stats + 1, n)
    tl.atomic_add(stats + KIND, n)
