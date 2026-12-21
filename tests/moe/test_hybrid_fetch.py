"""Hybrid decode's bandwidth-matched fetch split.

Covers the profile reader of --moe-hybrid-max-fetch auto, which turns the `ft bench bw`
row of each MoE layer kind into a fetch fraction.
"""

import json
import math
import os

import pytest
import torch

from freetoken.moe.bench_profile import PROFILE_VERSION, default_profile_path, fetch_fraction, layer_kind_key, load_layer_kinds, locked_fetch_fraction


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("batch_size", [1, 4])
def test_cpu_bandwidth_probe_counts_all_batch_routes(batch_size, monkeypatch):
    from freetoken.moe.benchbw import Workload, _build_cpu_moe_executor, _cpu_moe_bank_sources, _time_cpu_moe

    h, inter, experts, top_k = 128, 64, 32, 4
    wl = Workload("probe", h, inter, experts, top_k, ("bf16",))
    banks = _cpu_moe_bank_sources("bf16", h, inter, experts)
    for expert in range(experts):
        banks['gate_up'][expert].fill_((expert + 1) / 1000)
        banks['down'][expert].fill_((expert + 1) / 2000)
    executor = _build_cpu_moe_executor("bf16", wl, banks, 2, experts, batch_size=batch_size)
    expert_bytes = (2 * inter * h + h * inter) * 2
    try:
        with monkeypatch.context() as patch:
            clock = iter([10.0, 10.001])
            patch.setattr('freetoken.moe.benchbw.time.perf_counter', lambda: next(clock))
            bandwidth = _time_cpu_moe(executor, wl, expert_bytes, experts, 1)
        assert bandwidth == pytest.approx(batch_size * top_k * expert_bytes / 1e6)
        io = executor._io
        expected = []
        for row in range(batch_size):
            x = io['x'][row].float()
            total = torch.zeros(h)
            for route in range(top_k):
                expert = ((8 * batch_size + row) * top_k + route) % experts
                gate, up = (banks['gate_up'][expert].float() @ x).chunk(2)
                hidden = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16).float()
                total += (banks['down'][expert].float() @ hidden) * io['w'][row, route]
            expected.append(total)
        torch.testing.assert_close(io['y'].float(), torch.stack(expected), rtol=0.02, atol=1e-5)
    finally:
        executor.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("rows,valid,fraction,cap,preverify,open_slots", [
    (1, 1, .25, 1, False, 16),
    (4, 4, .413, 1, True, 16),
    (17, 11, .413, 1, False, 16),
    (4, 2, 0., 1, True, 16),
    (4, 4, 0., 0, False, 16),
    (17, 17, 1., 1, False, 16),
    (4, 4, .5, 1, False, 2),
    (4, 0, .5, 1, True, 16),
])
def test_three_level_bandwidth_partition_matches_cpu_oracle(rows, valid, fraction, cap, preverify, open_slots):
    import triton
    from freetoken.moe.offload_cache import OffloadMoeCache
    from freetoken.moe.speculative_hybrid import _partition

    experts, slots, top_k = 64, 64, 4
    cache = OffloadMoeCache(num_layers=1, num_experts=experts, cache_size=slots,
                           device=torch.device("cuda"), decode_target="hybrid")
    owners, usage = cache.pool_state(0)
    owners[:2] = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    cache.slot_for_id[0, :2] = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    host_ids = torch.arange(rows * top_k, dtype=torch.int32).reshape(rows, top_k) % experts
    host_weights = torch.full((rows, top_k), .25)
    if preverify:
        host_weights[:, 1:] = 0
    active = (torch.arange(rows)[:, None] < valid) & (host_weights != 0)
    counts = torch.bincount(host_ids[active].long(), minlength=experts)
    missing = sorted((e for e in range(2, experts) if counts[e]), key=lambda e: (-int(counts[e]), e))
    fixed = round(fraction * 65536)
    if fixed:
        target = len(missing) * fixed / 65536
        candidates = {int(target), min(len(missing), int(target) + 1)}
        chosen = min(candidates, key=lambda q: (max(q * (1-fixed/65536), (len(missing)-q) * fixed/65536), q))
    else:
        chosen = cap
    available = open_slots - sum(bool(counts[e]) for e in (0, 1))
    chosen = min(chosen, len(missing), available)
    fetched = set(missing[:chosen])
    expected_gpu = active & torch.tensor([[int(e) < 2 or int(e) in fetched for e in row] for row in host_ids])
    ids, weights = host_ids.cuda(), host_weights.cuda()
    cpu_ids, cpu_weights, gpu_slots = torch.empty_like(ids), torch.empty_like(weights), torch.empty_like(ids)
    refs = torch.zeros(experts, dtype=torch.int32, device="cuda")
    pending = torch.zeros(slots, dtype=torch.int32, device="cuda")
    pending[open_slots:] = 1
    demand = counts.to(device="cuda", dtype=torch.int32)
    plan = [torch.empty(experts, dtype=torch.int32, device="cuda") for _ in range(3)]
    plan_count = torch.zeros(1, dtype=torch.int64, device="cuda")
    stats = torch.zeros(32, dtype=torch.int64, device="cuda")
    valid_rows = torch.tensor([valid], dtype=torch.int32, device="cuda")
    _partition[(1,)](cache.slot_for_id, owners, usage, cache.step, refs, pending,
        ids, weights, cpu_ids, cpu_weights, gpu_slots, demand, *plan, plan_count, stats,
        0, experts, slots, rows, top_k, rows*top_k, cap, fixed, 0, experts, slots,
        triton.next_power_of_2(rows*top_k), preverify, valid_rows)
    assert int(plan_count) == chosen and set(plan[2][:chosen].cpu().tolist()) == fetched
    assert torch.equal(weights.cpu(), torch.where(expected_gpu, host_weights, 0))
    assert torch.equal(cpu_weights.cpu(), torch.where(active & ~expected_gpu, host_weights, 0))
    assert torch.equal(cpu_ids.cpu(), torch.where(active & ~expected_gpu, host_ids, -1))
    assert not bool((weights.cpu() * cpu_weights.cpu()).any())
    assert torch.equal((weights + cpu_weights).cpu(), torch.where(active, host_weights, 0))


def test_layer_kind_rows_give_fetch_fractions(tmp_path):
    bf16 = layer_kind_key("bf16", {}, 2048, 768, 8, 12)
    gguf = layer_kind_key("gguf", {"gate_up_type": 12, "down_type": 14}, 2048, 768, 8, 12)
    assert gguf == "gguf[down_type=14,gate_up_type=12]:2048x768:top8:t12"
    prof = {
        "version": PROFILE_VERSION,
        "gpu": {"name": "FAKE GPU"},
        "layer_kinds": {
            bf16: {"cpu_moe_gbs": 100.0, "pcie_gather_gbs": 40.0},
            # overlapped (contended) pair wins over the standalone numbers when present
            gguf: {"cpu_moe_gbs": 100.0, "pcie_gather_gbs": 40.0, "cpu_moe_overlap_gbs": 90.0, "pcie_gather_overlap_gbs": 30.0},
        },
    }
    path = tmp_path / "benchbw.json"
    path.write_text(json.dumps(prof))
    rows = load_layer_kinds(path=str(path))
    # standalone fallback: full-contention assumption -> pcie / cpu
    assert fetch_fraction(rows[bf16]) == pytest.approx(0.4)
    # overlapped pair preferred: pcie_ov / (pcie_ov + cpu_ov)
    assert fetch_fraction(rows[gguf]) == pytest.approx(0.25)
    # a locked layer's fetch adds a memcpy at the CPU MoE rate before the gather: p / (2p + c), from the same pair
    assert locked_fetch_fraction(rows[bf16]) == pytest.approx(40 / 180)
    assert locked_fetch_fraction(rows[gguf]) == pytest.approx(30 / 150)
    # another thread count is another kind
    assert layer_kind_key("bf16", {}, 2048, 768, 8, 6) not in rows
    # a profile from different hardware is ignored
    assert load_layer_kinds(gpu_name="OTHER", path=str(path)) is None
    # so is one of another version
    path.write_text(json.dumps({**prof, "version": PROFILE_VERSION - 1}))
    assert load_layer_kinds(path=str(path)) is None


def test_profile_lookup_prefers_the_gpu_uuid_file(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.delenv("FREETOKEN_BENCHBW_PATH", raising=False)
    uuid = "GPU-2f3a9b1c-0000-1111-2222-333344445555"

    def write(path, name, row):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump({"version": PROFILE_VERSION, "gpu": {"name": name}, "layer_kinds": {"k": row}}, f)

    # legacy single file only: used when the name matches, ignored otherwise
    write(default_profile_path(), "FAKE GPU", "legacy")
    assert load_layer_kinds(gpu_name="FAKE GPU", gpu_uuid=uuid) == {"k": "legacy"}
    assert load_layer_kinds(gpu_name="OTHER", gpu_uuid=uuid) is None
    # this card's own file wins over the legacy one
    write(default_profile_path(uuid), "FAKE GPU", "card")
    assert load_layer_kinds(gpu_name="FAKE GPU", gpu_uuid=uuid) == {"k": "card"}


@pytest.mark.parametrize("hybrid", [False, True])
@pytest.mark.parametrize("widths,times,max_rows,measured_us", [
    ([4, 17], [50.0, 220.0], 4, 50.0),
    ([4, 17], [50.0, 220.0], 17, 220.0),
    ([16, 68], [180.0, 600.0], 16, 180.0),
    ([16, 68], [180.0, 600.0], 68, 600.0),
])
def test_prefetch_budget_fits_the_measured_copy_window(hybrid, widths, times, max_rows, measured_us):
    from freetoken.moe.bench_profile import prefetch_rates, prefetch_count

    row = dict(top_k=8, pcie_gather_gbs=24.0, pcie_gather_overlap_gbs=16.0,
               cpu_moe_gbs=64.0, cpu_moe_overlap_gbs=32.0,
               pcie_copy_launch_us=4.0, pcie_copy_expert_us=200.0,
               gpu_moe=dict(version=2, rows=widths, us=times))
    size = 6 * 2**20
    copy, launch, fixed, route, cpu = prefetch_rates(row, size, max_rows=max_rows, hybrid=hybrid)
    assert fixed == 0.0
    assert fixed + max_rows * 8 * route == pytest.approx(measured_us)
    assert fixed + max_rows * 4 * route == pytest.approx(measured_us / 2)
    assert copy == pytest.approx(size / ((16.0 if hybrid else 24.0) * 1000))
    assert cpu == pytest.approx(size / 32000 if hybrid else 0.0)
    for window in (0.0, 3.0, 800.0, 3200.0):
        count = prefetch_count(window, copy, launch, 256)
        if count:
            assert launch + count * copy <= window
        if window >= launch:
            assert count == 256 or launch + (count + 1) * copy > window
    assert prefetch_count(3200.0, copy, launch, 2) == 2
    assert prefetch_count(3200.0, copy, launch, 0) == 0
    assert prefetch_count(launch, copy, launch, 256, round_up=True) == 0
    assert prefetch_count(launch + copy / 4, copy, launch, 256, round_up=True) == 1
    assert prefetch_count(launch + 2.5 * copy, copy, launch, 2, round_up=True) == 2
    assert prefetch_rates({k: v for k, v in row.items() if k != "gpu_moe"}, size, max_rows=max_rows) is None
    assert prefetch_rates({**row, "pcie_gather_gbs": 0}, size, max_rows=max_rows) is None
    assert prefetch_rates(row, size, max_rows=widths[-1] + 1) is None
    assert prefetch_rates({**row, "gpu_moe": {**row["gpu_moe"], "version": 1}}, size, max_rows=max_rows) is None


@pytest.mark.parametrize("old_version,expected_rows", [(1, [16, 68]), (2, [4, 16, 17, 68])])
def test_prefetch_calibration_retains_other_maximum_widths(tmp_path, old_version, expected_rows):
    from freetoken.moe.benchbw import _merge_previous

    path = tmp_path / "profile.json"
    old = dict(version=old_version, rows=[4, 16, 17], us=[50.0, 99.0, 220.0], method="bf16_grouped_decode_max_width")
    profile = dict(version=PROFILE_VERSION, gpu=dict(uuid="card"),
                   layer_kinds={"bf16": dict(sources=["model"], gpu_moe=old)})
    path.write_text(json.dumps(profile))
    probe = dict(version=2, rows=[16, 68], us=[180.0, 600.0], method="bf16_grouped_decode_max_width")
    result = {**profile, "layer_kinds": {"bf16": dict(sources=["model"], gpu_moe=probe)}}
    _merge_previous(result, str(path))
    assert probe["rows"] == expected_rows
    expected = {4: 50.0, 17: 220.0, 16: 180.0, 68: 600.0}
    assert probe["us"] == [expected[width] for width in expected_rows]


@pytest.mark.parametrize("cpu,queued", [(False, 0), (True, 0), (True, 3)])
@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("round_up", [False, True])
def test_prefetch_device_budget_accounts_for_the_remaining_cpu_window(cpu, queued, graph, round_up):
    import torch
    from freetoken.moe.speculative_gpu import _prefetch_budget
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    weights = torch.tensor([0.5, 0, 0.3, 0, 0, 0.2, 0, 0], device="cuda")
    ids = torch.tensor([-1, 2, -1, 2, 3, -1, 4, 5], dtype=torch.int32, device="cuda") if cpu else None
    copies = torch.tensor([queued], dtype=torch.int32, device="cuda")
    budget = torch.zeros(1, dtype=torch.int32, device="cuda")
    tail_us = torch.zeros(1, device="cuda") if round_up else None
    launch = lambda: _prefetch_budget[(1,)](weights, ids, copies, budget,
        8, 8, 8, 8, 10.0, 2.0, 5.0, 4.0, 20.0, 10.0, 8, ROUND_UP=round_up, tail_us=tail_us)
    launch()
    if graph:
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):
            launch()
        captured.replay()
    gpu_time = 5 + 3 * 4
    cpu_time = max(0, 4 * 20 - queued * 10 - 2) if cpu else 0
    rounding = math.ceil if round_up else math.floor
    assert budget.item() == rounding((max(gpu_time, cpu_time) - 2) / 10)
    if tail_us is not None:
        tail_us.fill_(6.0)
        if graph:
            captured.replay()
        else:
            launch()
        assert budget.item() == min(8, math.ceil((max(gpu_time, cpu_time) + 6 - 2) / 10))


@pytest.mark.parametrize("rows,fraction,cap,capacity", [
    (1, 0.5, 0, 6), (5, 0.398, 1, 6), (17, 0.398, 1, 20), (68, 0.398, 1, 6),
    (68, 1.0, 1, 6), (5, 0.0, 0, 6), (5, 0.0, 1, 6), (17, 0.5, 1, 6),
])
@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("ragged", [False, True])
def test_speculative_hybrid_bandwidth_partition_preserves_routes(rows, fraction, cap, capacity, graph, ragged):
    import torch
    import triton

    from freetoken.moe.speculative_hybrid import _partition

    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    experts, topk, layer = 16, 4, 1
    valid_count = max(1, rows - 1)
    host_ids = torch.arange(rows * topk).reshape(rows, topk).remainder(experts).int()
    host_weights = torch.linspace(0.1, 0.9, rows * topk).reshape(rows, topk)
    host_active = torch.arange(rows) < valid_count
    if ragged:
        host_active &= torch.arange(rows) % 3 != 1
    counts = torch.bincount(host_ids[host_active].flatten().long(), minlength=experts)
    hits = {0, 1} & set(host_ids[host_active].flatten().tolist())
    missing = sorted((e for e in range(experts) if counts[e] and e not in hits), key=lambda e: (-int(counts[e]), e))
    available = capacity - len(hits) - 1
    if fraction:
        f = round(fraction * 65536) / 65536
        fetch = min(range(len(missing) + 1), key=lambda q: max(q * (1 - f), (len(missing) - q) * f))
    else:
        fetch = cap
    expected_fetch = min(fetch, len(missing), available)
    expected_gpu = hits | set(missing[:expected_fetch])
    host_mapping = torch.full((2 * experts,), -1, dtype=torch.int32)
    host_mapping[experts:experts + 2] = torch.arange(2, dtype=torch.int32)
    host_mapping[2] = 2
    host_owners = torch.full((capacity,), -1, dtype=torch.int32)
    host_owners[:3] = torch.tensor([experts, experts + 1, 2])
    host_pending = torch.zeros(capacity, dtype=torch.int32)
    host_pending[-1] = 1
    mapping, owners, pending = (t.cuda() for t in (host_mapping, host_owners, host_pending))
    usage = torch.zeros(capacity, dtype=torch.int64, device="cuda")
    clock = torch.zeros(1, dtype=torch.int64, device="cuda")
    refs = torch.zeros(2 * experts, dtype=torch.int32, device="cuda")
    refs[2] = 1
    ids, weights = host_ids.cuda(), host_weights.cuda()
    cpu_ids, cpu_weights = torch.empty_like(ids), torch.empty_like(weights)
    gpu_slots = torch.empty_like(ids)
    demand = counts.int().cuda()
    plans = [torch.empty(experts, dtype=torch.int32, device="cuda") for _ in range(3)]
    plan_count = torch.zeros(1, dtype=torch.int32, device="cuda")
    stats = torch.zeros(31, dtype=torch.int64, device="cuda")
    valid_rows = torch.tensor([valid_count], dtype=torch.int32, device="cuda")
    conflict = torch.zeros_like(plan_count)
    row_mask = host_active.cuda() if ragged else None
    launch = lambda: _partition[(1,)](mapping, owners, usage, clock, refs, pending, ids, weights,
        cpu_ids, cpu_weights, gpu_slots, demand, *plans, plan_count, stats,
        layer, experts, capacity, rows, topk, rows * topk, cap, round(fraction * 65536), 0,
        experts, triton.next_power_of_2(capacity), triton.next_power_of_2(rows * topk),
        True, valid_rows, conflict, row_mask)
    launch()
    if graph:
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):
            launch()
    mapping.copy_(host_mapping)
    owners.copy_(host_owners)
    pending.copy_(host_pending)
    demand.copy_(counts.int())
    weights.copy_(host_weights)
    stats.zero_()
    conflict.zero_()
    captured.replay() if graph else launch()
    assert plan_count.item() == expected_fetch
    assert plans[2][:expected_fetch].tolist() == missing[:expected_fetch]
    assert owners[-1].item() == host_owners[-1].item() and pending[-1].item() == 1
    active = host_active[:, None]
    gpu = active & torch.tensor([[e in expected_gpu for e in row] for row in host_ids.tolist()])
    cpu = active & ~gpu
    torch.testing.assert_close(weights.cpu(), torch.where(gpu, host_weights, 0))
    torch.testing.assert_close(cpu_weights.cpu(), torch.where(cpu, host_weights, 0))
    torch.testing.assert_close(cpu_ids.cpu(), torch.where(cpu, host_ids, -1))
    resolved = mapping[experts:][host_ids.cuda().long()].cpu()
    torch.testing.assert_close(gpu_slots.cpu()[gpu], resolved[gpu])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_buffered_window_counts_only_committed_top_four_inputs():
    from freetoken.moe.speculative_gpu import _decide

    rows = torch.tensor([[0, 2, 3, 4, 5], [2, 3, 4, 1, 6], [7, 5, 6, 2, 4]], device="cuda", dtype=torch.int32)
    history = torch.stack((rows, rows.flip(0))).view(2, 1, 3, 5)
    widths = torch.full((2, 1), 3, device="cuda", dtype=torch.int32)
    refs = torch.zeros((1, 8), device="cuda", dtype=torch.int32)
    prefix = torch.full_like(refs, 2147483647)
    queue = prefix.clone()
    for loop, accepted in enumerate((2, 1)):
        _decide[(1,)](refs, history, widths, queue, accepted, loop, 1, 8, 5, 8,
                      INNER_ROWS=3, PROTECT_TOP_K=4, prefix_queue=prefix, PREFETCH_TOP_K=4, BUFFERED=True)
    expected = torch.cat((rows[:2, :4], rows[2:, :4])).flatten()
    assert torch.equal(refs[0], torch.bincount(expected.long(), minlength=8))
    assert prefix.tolist() == [[0, 3, 0, 1, 2, 1, 2, 0]]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("rows,topk,renormalize,retain_routes,request_rows,prefetch_top_k,native_prefetch", [
    (4, 3, False, False, 4, 0, False), (4, 8, True, True, 4, 0, False),
    (96, 8, False, True, 24, 0, False), (96, 3, True, True, 4, 0, False),
    (4, 8, True, True, 4, 6, False), (96, 8, False, True, 24, 5, False),
    (8, 8, False, True, 4, 5, True),
])
def test_preverify_route_rank_and_prefetch_priority_match_cpu(
    rows, topk, renormalize, retain_routes, request_rows, prefetch_top_k, native_prefetch,
):
    import triton
    from freetoken.moe.speculative_gpu import _plan

    device, layers, experts, layer = torch.device("cuda"), 2, 64, 1
    capacity = rows + 4
    ids = torch.arange(rows * topk).reshape(rows, topk).remainder(experts).int()
    candidates = (ids + experts // 2).remainder(experts) if native_prefetch else ids
    weights = (torch.arange(rows * topk).reshape(rows, topk).remainder(5) + 1).float()
    active = (torch.arange(rows) < rows - 1) & (torch.arange(rows) % 3 != 1)
    depths = torch.arange(request_rows)
    depths[3] = 1
    positions = (100 * torch.arange(rows // request_rows)[:, None] + depths).flatten().int()
    expected_keep = torch.zeros(rows, topk, dtype=torch.bool)
    for row in range(rows):
        order = sorted(range(topk), key=lambda col: (-float(weights[row, col]), col))
        for col in range(topk):
            expected_keep[row, col] = bool(active[row]) and (order.index(col) < 2 or ids[row, col] == 1)
    expected_weights = torch.where(expected_keep, weights, 0)
    if renormalize:
        expected_weights /= expected_weights.sum(1, keepdim=True).clamp_min(1)
    kept_counts = torch.bincount(ids[expected_keep].long(), minlength=experts)
    expected_queue = torch.full((experts,), 2147483647, dtype=torch.int32)
    for row in range(rows):
        for col in range(topk):
            expert = int(candidates[row, col])
            if active[row] and expert not in (1, 5) and col < (prefetch_top_k or topk):
                position = int(positions[row] - positions[row // request_rows * request_rows])
                priority = (position * layers + layer) * topk + col
                expected_queue[expert] = min(int(expected_queue[expert]), priority)
    mapping = torch.full((layers, experts), -1, dtype=torch.int32, device=device)
    mapping[layer, 1] = 0
    mapping[layer, 5] = 1
    pending = torch.tensor([0, 1], dtype=torch.int32, device=device)
    refs = torch.zeros_like(mapping)
    history = torch.full((1, layers, capacity, topk), -1, dtype=torch.int32, device=device)
    ready_history = torch.zeros_like(history, dtype=torch.bool)
    widths = torch.zeros(1, layers, dtype=torch.int32, device=device)
    final = torch.full((layers, capacity, topk), -1, dtype=torch.int32, device=device)
    queue = torch.full_like(mapping, 2147483647)
    demand = torch.zeros(experts, dtype=torch.int32, device=device)
    output_ids, output_weights = torch.empty_like(ids, device=device), torch.empty_like(weights, device=device)
    cursor = torch.zeros(1, dtype=torch.int32, device=device)
    stats = torch.zeros(32, dtype=torch.int64, device=device)
    flags = [torch.zeros_like(mapping, dtype=torch.bool) for _ in range(3)]
    error = torch.zeros(1, dtype=torch.int32, device=device)
    _plan[(1,)](ids.cuda(), weights.cuda(), mapping, pending, refs, history, ready_history, widths, final,
        queue, demand, output_ids, output_weights, cursor, stats, *flags,
        layer, layers, experts, rows, topk, capacity, True,
        triton.next_power_of_2(capacity * topk), experts, error, False,
        torch.empty_like(history, dtype=torch.float32), torch.empty_like(ready_history),
        True, renormalize, False, capacity, torch.tensor([rows - 1], dtype=torch.int32, device=device),
        RETAIN_TOPK=2, RETAIN_ROUTES=retain_routes, row_mask=active.cuda(),
        ROWS_PER_REQUEST=request_rows, row_positions=positions.cuda(), PREFETCH_TOP_K=prefetch_top_k,
        prefetch_ids=candidates.cuda() if native_prefetch else None)
    torch.testing.assert_close(output_weights.cpu(), expected_weights, rtol=0, atol=1e-7)
    torch.testing.assert_close(demand.cpu(), kept_counts.int(), rtol=0, atol=0)
    torch.testing.assert_close(queue[layer].cpu(), expected_queue, rtol=0, atol=0)
    torch.testing.assert_close(history[0, layer, :rows].cpu(), torch.where(active[:, None], ids, -1))
    expected_refs = torch.bincount(ids[active].flatten().long(), minlength=experts).int()
    torch.testing.assert_close(refs[layer].cpu(), expected_refs if retain_routes else torch.zeros_like(expected_refs))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("prefetch_top_k,protect_top_k,expected", [
    (0, 0, [[0, 2]]), (1, 0, [[1, 1]]), (1, 1, [[0, 1]]),
])
def test_gap_prefetch_priority(prefetch_top_k, protect_top_k, expected):
    from freetoken.moe.speculative_gpu import _gap_routes, _limit_gap_candidates

    device = torch.device("cuda")
    routes = torch.tensor([[[0, 2], [1, 2], [0, 2], [1, 2]],
                           [[0, 2], [0, 2], [1, 2], [-1, -1]]], dtype=torch.int32, device=device)
    mapping = torch.tensor([[0, -1, -1], [0, -1, -1]], dtype=torch.int32, device=device)
    refs = torch.zeros_like(mapping)
    queue = torch.full_like(mapping, torch.iinfo(torch.int32).max)
    budget = torch.ones(1, dtype=torch.int32, device=device)
    _gap_routes[(2,)](routes, refs, queue, 2, 8, 2, 2, 3, 8, 4,
                     PREFETCH_TOP_K=prefetch_top_k, PROTECT_TOP_K=protect_top_k)
    _limit_gap_candidates[(1,)](queue, mapping, budget, 6, 8)

    assert refs.tolist() == ([[2, 2, 0], [2, 1, 0]] if protect_top_k else [[2, 2, 4], [2, 1, 3]])
    chosen = (mapping.lt(0) & queue.lt(torch.iinfo(torch.int32).max)).nonzero().tolist()
    assert chosen == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("quota", [1, 2])
@pytest.mark.parametrize("cutoff", [-1, 1])
def test_preverify_prefetch_uses_accepted_routes_before_current_guesses(quota, cutoff):
    from freetoken.moe.offload_cache import OffloadMoeCache
    from freetoken.moe.speculative_gpu import _admit_optimized

    device = torch.device("cuda")
    cache = OffloadMoeCache(num_layers=2, num_experts=2, cache_size=3, device=device)
    owners, usage = cache.pool_state(0)
    mapping = cache.slot_for_id
    refs = torch.zeros_like(mapping)
    pending = torch.zeros_like(owners)
    demand = torch.zeros(2, dtype=torch.int32, device=device)
    inf = torch.iinfo(torch.int32).max
    queue = torch.tensor([[inf, 0], [1, inf]], dtype=torch.int32, device=device)
    prefix_queue = torch.tensor([[inf, inf], [inf, 3]], dtype=torch.int32, device=device)
    inflight = torch.zeros_like(mapping, dtype=torch.bool)
    prefetched = torch.zeros_like(inflight)
    plan = [torch.empty_like(owners) for _ in range(3)]
    count = torch.zeros(1, dtype=torch.int64, device=device)
    error = torch.zeros(1, dtype=torch.int32, device=device)
    stats = torch.zeros(32, dtype=torch.int64, device=device)

    _admit_optimized[(1,)](mapping, owners, usage, cache.step, refs, pending, demand, queue,
        *plan, count, error, stats, prefetched, 0, 2, 3, 4, True, quota, True, 4, 4,
        PREVERIFY=True, REF_ADMISSION=False, PREFETCH_CUTOFF=cutoff,
        prefix_queue=prefix_queue, prefix_inflight=inflight)
    expected = [3, 1][:quota] if cutoff < 0 else [1]
    expected_count = len(expected)
    assert count.item() == expected_count
    assert plan[0][:expected_count].tolist() == expected
    assert (pending.sum().item(), inflight.sum().item(), stats[9].item(), stats[10].item()) == (
        expected_count, expected_count, expected_count, 0)
    assert mapping.tolist() == [[-1, -1], [-1, -1]]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("cutoff,victim_slot", [(-1, 1), (2, 2)])
def test_distant_verify_prefetch_preserves_current_demand_and_shallow_predictions(cutoff, victim_slot):
    from freetoken.moe.offload_cache import OffloadMoeCache
    from freetoken.moe.speculative_gpu import _admit_optimized

    device = torch.device("cuda")
    cache = OffloadMoeCache(num_layers=3, num_experts=2, cache_size=3, device=device)
    owners, usage = cache.pool_state(0)
    mapping = cache.slot_for_id
    owners.copy_(torch.tensor([0, 2, 4], device=device))
    mapping[:, 0] = torch.arange(3, device=device)
    refs = torch.tensor([[0, 0], [1, 0], [2, 3]], dtype=torch.int32, device=device)
    demand = torch.tensor([1, 0], dtype=torch.int32, device=device)
    pending = torch.zeros_like(owners)
    queue = torch.full_like(mapping, torch.iinfo(torch.int32).max)
    prefetched = torch.zeros_like(mapping, dtype=torch.bool)
    plan = [torch.empty_like(owners) for _ in range(3)]
    count = torch.zeros(1, dtype=torch.int64, device=device)
    error = torch.zeros(1, dtype=torch.int32, device=device)
    stats = torch.zeros(32, dtype=torch.int64, device=device)
    ready = torch.zeros(3, dtype=torch.int32, device=device)

    _admit_optimized[(1,)](mapping, owners, usage, cache.step, refs, pending, demand, queue,
        *plan, count, error, stats, prefetched, 2, 2, 3, 6, True, 1, False, 4, 2,
        VERIFY_PREFETCH=True, CURRENT_LAYER=0, verify_ready=ready, PREFETCH_CUTOFF=cutoff)
    assert count.item() == 1
    assert (plan[0][0].item(), plan[1][0].item()) == (5, victim_slot)
    assert mapping[0, 0].item() == 0
    assert mapping[victim_slot, 0].item() == -1
    assert pending.tolist() == [int(slot == victim_slot) for slot in range(3)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("completion", ["early", "late", "aborted"])
@pytest.mark.parametrize("filter_routes", [False, True])
def test_verify_prefetch_publishes_completed_slots_without_clobbering_demand(completion, filter_routes):
    from freetoken.moe.offload_cache import OffloadMoeCache
    from freetoken.moe.speculative_gpu import _admit_optimized, _publish_verify_prefetch, _ready, _signal_verify_prefetch

    device = torch.device("cuda")
    cache = OffloadMoeCache(num_layers=2, num_experts=2, cache_size=4, device=device,
                           pool_of_layer=[0, 1], pool_sizes=[2, 2])
    owners, usage = cache.pool_state(1)
    mapping = cache.slot_for_id
    pending = torch.zeros_like(cache.id_of_slot)
    local_pending = pending[2:]
    refs = torch.tensor([[0, 0], [3 if filter_routes else 1, 2]], dtype=torch.int32, device=device)
    expert = int(completion != "aborted")
    demand = torch.tensor([1 - expert, expert], dtype=torch.int32, device=device)
    queue = torch.full_like(mapping, torch.iinfo(torch.int32).max)
    queue[1, 1] = 0
    prefetch = [torch.empty_like(mapping) for _ in range(3)]
    copies = [torch.empty_like(owners) for _ in range(3)]
    counts = torch.zeros(2, dtype=torch.int64, device=device)
    needed = torch.zeros(1, dtype=torch.int64, device=device)
    ready = torch.zeros_like(counts, dtype=torch.int32)
    offsets = torch.tensor([0, 2], dtype=torch.int32, device=device)
    error = torch.zeros(1, dtype=torch.int32, device=device)
    stats = torch.zeros(32, dtype=torch.int64, device=device)
    prefetched, verify_prefetched = [torch.zeros_like(mapping, dtype=torch.bool) for _ in range(2)]

    _admit_optimized[(1,)](mapping, owners, usage, cache.step, refs, local_pending, demand, queue,
        *(a[1] for a in prefetch), counts[1:], error, stats, prefetched, 1, 2, 2, 4, True, 2, False, 2, 2,
        VERIFY_PREFETCH=True, CURRENT_LAYER=0, verify_ready=ready, DEMAND_RESERVE=1,
        FILTER_VERIFY_ROUTES=filter_routes)
    assert counts[1].item() == 1 and not mapping.ge(0).any().item()
    assert prefetch[0][1, 0].item() == 3
    reserved = prefetch[1][1, 0].item()
    if completion == "early":
        _signal_verify_prefetch[(1,)](ready, counts[1:], 1)
    _publish_verify_prefetch[(1,)](mapping, cache.id_of_slot, pending, prefetched, verify_prefetched,
        *prefetch[:2], counts, ready, offsets, 2, 2, 1)
    _admit_optimized[(1,)](mapping, owners, usage, cache.step, refs, local_pending, demand, queue,
        *copies, needed, error, stats, prefetched, 1, 2, 2, 4, False, 0, False, 2, 2)
    _ready[(1,)](local_pending, copies[1], needed, 2)
    demand_slot = mapping[1, expert].item()
    assert needed.item() == int(completion != "early")
    assert demand_slot == (reserved if completion == "early" else 1 - reserved)
    assert verify_prefetched[1, 1].item() == (completion == "early")

    if completion == "late":
        _signal_verify_prefetch[(1,)](ready, counts[1:], 1)
    _publish_verify_prefetch[(2,)](mapping, cache.id_of_slot, pending, prefetched, verify_prefetched,
        *prefetch[:2], counts, ready, offsets, 2, 2, 0, DRAIN=True)
    expected_owners = [-1] * 4
    expected_owners[2 + demand_slot] = 2 + expert
    assert cache.id_of_slot.tolist() == expected_owners
    assert mapping[1, expert].item() == demand_slot and mapping[1, 1 - expert].item() == -1
    assert (error.item(), pending.sum().item(), counts.sum().item()) == (0, 0, 0)
