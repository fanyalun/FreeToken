"""Staging into the shared second bank without changing private admission.

The per-layer lookup stores physical slot + origin * (2 * E).
Origin 0 identifies an archived overflow, 1 Pre, 2 gap, 3 Full.
The only consumer is the existing demand partition. The compute stream
orders the reads after all staged writes for the requested layer.
"""
import triton
import triton.language as tl


@triton.jit
def _choose(mapping, lookup, refs, heat, queue, li, E: tl.constexpr,
            L: tl.constexpr, demand, PRIORITY: tl.constexpr):
    i = tl.arange(0, E)
    start = E + li * E // L
    end = E + (li + 1) * E // L
    at = li * E + i
    private = tl.load(mapping + at)
    old = tl.load(lookup + at)
    rank = tl.load(queue + at)
    votes = tl.load(refs + at)
    h = tl.load(heat + at)
    candidate = (old < 0) & (private < 0) & (votes > 0) & (rank < 8)
    if demand is not None:
        candidate &= tl.load(demand + i) == 0
    # Four windows of heat, each with at most 256 rows. Rank and ID
    # break ties between candidates.
    value = votes * 4096 + h
    score = (value * 8 + (7 - tl.minimum(rank, 7))) * E + E - 1 - i
    best = tl.max(tl.where(candidate, score, -1), 0)
    eid = E - 1 - (best & (E - 1))
    # The layer owns at most eight rows. Identify vacant rows first.
    occupied = old >= 0
    slot = old & (2 * E - 1)
    mask = tl.sum(tl.where(occupied, 1 << ((slot - start) & 7), 0), 0)
    j = tl.arange(0, 8)
    empty = tl.min(tl.where(((mask & (1 << j)) == 0) & (start + j < end), j, 8), 0)
    free = empty < 8
    # A resident duplicate of a private expert is cheapest. Keep other
    # predictions until they are consumed or this layer's next Full.
    eligible = (old >= 0) & (old < 2 * E)
    key = tl.where(private >= 0, 0, value + 1) * E + i
    victim = tl.min(tl.where(eligible, key, 2147483647), 0)
    drop = victim & (E - 1)
    replace = victim < 2147483647
    if not PRIORITY:
        # Dynamic competition requires a strict win over a nonduplicate.
        replace = replace & (victim // E <= (best // E) // 8)
    take = (best >= 0) & (free | replace)
    row = tl.where(free, start + empty, tl.load(lookup + li * E + drop))
    return eid, row, tl.where(free, -1, drop), take


@triton.jit
def _emit(lookup, owners, slots, ids, stats, diag, li, pos, eid, row, drop,
          take, E: tl.constexpr, L: tl.constexpr, PHASE: tl.constexpr):
    first = li * E
    victim = take & (drop >= 0)
    tl.store(lookup + first + drop, -1, victim)
    tl.store(lookup + first + eid, row + PHASE * (2 * E), take)
    tl.store(owners + pos, first + eid, take)
    tl.store(slots + pos, row, take)
    tl.store(ids + pos, eid, take)
    bad = (row < E + li * E // L) | (row >= E + (li + 1) * E // L)
    if PHASE == 2:
        n = tl.sum(take.to(tl.int32), 0)
        displaced = tl.sum(victim.to(tl.int32), 0)
        error = tl.sum((take & bad).to(tl.int32), 0)
        tl.atomic_add(stats + 1, n)
        tl.atomic_add(stats + 10, n)
        tl.atomic_add(diag, displaced)
        tl.atomic_add(diag + 1, error)
    else:
        tl.atomic_add(stats + 1, 1, take)
        tl.atomic_add(stats + (14 if PHASE == 3 else 9), 1, take)
        tl.atomic_add(diag, 1, victim)
        tl.atomic_add(diag + 1, 1, take & bad)


@triton.jit
def layer_plan(mapping, lookup, refs, heat, queue, owners, slots, ids, count,
               stats, diag, li, E: tl.constexpr, L: tl.constexpr, PHASE: tl.constexpr,
               demand=None, PRIORITY: tl.constexpr = False, LIMIT: tl.constexpr = 1):
    n = 0
    for i in tl.static_range(LIMIT):
        if i > 0:
            # Each selection must see the preceding reservation and eviction.
            tl.debug_barrier()
        eid, row, drop, take = _choose(mapping, lookup, refs, heat, queue, li, E, L, demand, PRIORITY)
        _emit(lookup, owners, slots, ids, stats, diag, li, n, eid, row, drop, take, E, L, PHASE)
        n += take.to(tl.int32)
    tl.store(count, n)


@triton.jit
def gap_candidates(mapping, lookup, refs, heat, queue, proposals, E: tl.constexpr,
                   L: tl.constexpr, PRIORITY: tl.constexpr = False):
    li = tl.program_id(0)
    eid, row, drop, take = _choose(mapping, lookup, refs, heat, queue, li, E, L, None, PRIORITY)
    tl.store(proposals + li, tl.where(take, eid, -1))
    tl.store(proposals + L + li, row)
    tl.store(proposals + 2 * L + li, drop)


@triton.jit
def gap_plan(lookup, proposals, cursor, owners, slots, ids, count, stats, diag,
             E: tl.constexpr, L: tl.constexpr, B: tl.constexpr, LIMIT: tl.constexpr):
    i = tl.arange(0, B)
    first = tl.load(cursor)
    li = (first + i) % L
    eid = tl.load(proposals + li, i < L, -1)
    pos = tl.cumsum((eid >= 0).to(tl.int32), 0) - 1
    take = (eid >= 0) & (pos < LIMIT)
    row = tl.load(proposals + L + li, i < L, 0)
    drop = tl.load(proposals + 2 * L + li, i < L, -1)
    _emit(lookup, owners, slots, ids, stats, diag, li, pos, eid, row, drop, take, E, L, 2)
    n = tl.sum(take.to(tl.int32), 0)
    last = tl.max(tl.where(take, i, -1), 0)
    tl.store(count, n)
    tl.store(cursor, (first + last + 1) % L)


def plan_layer(ctrl, li, plan, verify):
    o = ctrl.overlap
    quota = ctrl.verify_layer_quotas[li] if verify else ctrl.layer_quota
    capacity = (li + 1) * o.e // o.layers - li * o.e // o.layers
    layer_plan[(1,)](ctrl.cache.slot_for_id, o.lookup, ctrl.refs, ctrl.heat,
                     ctrl.queue if verify else ctrl.prefix_queue,
                     *plan, ctrl.counters, o.diag, li, o.e, o.layers, 3 if verify else 1,
                     None if verify else ctrl.demand, o.priority, min(quota, capacity), num_warps=1)


def plan_gap(ctrl):
    o = ctrl.overlap
    gap_candidates[(o.layers,)](ctrl.cache.slot_for_id, o.lookup, ctrl.refs, ctrl.heat,
                                ctrl.queue, o.proposals, o.e, o.layers, o.priority, num_warps=1)
    gap_plan[(1,)](o.lookup, o.proposals, ctrl.gap_cursor, *ctrl.gap_plan, ctrl.counters,
                   o.diag, o.e, o.layers, triton.next_power_of_2(o.layers),
                   ctrl.gap_capacity - 1, num_warps=1)
