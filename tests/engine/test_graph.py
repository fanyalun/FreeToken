"""GraphRunner capture: the forwards run on the dummy request's page, and the MoE offload cache stays warm from the eager run into the capture."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
import torch

import freetoken.core as core
from freetoken.core import Context, Req, get_global_ctx
from freetoken.distributed import set_tp_info, try_get_tp_info
from freetoken.engine.graph import GraphRunner


def test_capture_runs_on_the_dummy_page_with_a_warm_offload_cache(monkeypatch):
    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)
    ctx = Context(page_size=1)
    # row 0 is a live request holding slot 0, row 1 is the dummy request on the dummy page
    ctx.page_table = torch.tensor([[0], [9]], dtype=torch.int32)
    monkeypatch.setattr(core, "_GLOBAL_CTX", ctx)
    events = []

    @contextmanager
    def cuda_graph(graph, pool=None, stream=None):
        events.append("capture")
        yield
        events.append("captured")

    def forward():
        batch = get_global_ctx().batch
        events.append(batch.out_loc.tolist())
        return torch.zeros(batch.size, 3)

    def noop(*args, **kwargs):
        return None

    monkeypatch.setattr("torch.cuda.CUDAGraph", lambda: SimpleNamespace(pool=lambda: "pool"))
    monkeypatch.setattr("torch.cuda.graph", cuda_graph)
    for name in ("synchronize", "empty_cache", "reset_peak_memory_stats"):
        monkeypatch.setattr(f"torch.cuda.{name}", noop)
    monkeypatch.setattr("freetoken.engine.graph.get_free_memory", lambda device: 0)
    monkeypatch.setattr("freetoken.engine.graph._upload_graph", noop)

    dummy = Req(input_ids=torch.zeros(1, dtype=torch.int32), table_idx=1, cached_len=0, output_len=1, uid=-1,
                sampling_params=None, cache_handle=None)
    GraphRunner(stream=None, device=torch.device("cpu"), forward=forward,
                attn_backend=SimpleNamespace(init_capture_graph=noop, prepare_for_capture=noop),
                cuda_graph_bs=[2], cuda_graph_max_bs=None, free_memory=0, max_seq_len=1, dummy_req=dummy,
                moe_offload_cache=SimpleNamespace(reset=lambda: events.append("reset")))

    assert events == ["reset", [9, 9], "capture", [9, 9], "captured", "reset", "reset"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("widths", [None, [17], [1, 2, 4, 8, 16]])
@pytest.mark.parametrize("bs", [1, 2, 9])
def test_online_width_buckets_reuse_graph_and_refresh_padded_metadata(widths, bs):
    from freetoken.engine.qwen_online_batch import QwenBatchedOnlineRuntime

    with torch.cuda.stream(torch.cuda.Stream()):
        device = torch.device("cuda")
        pages = (bs + 1) * 20
        table = torch.arange(pages, dtype=torch.int32, device=device).reshape(bs + 1, 20).flip(1).contiguous()
        table[bs].fill_(pages)
        requests = [Req(torch.zeros(20, dtype=torch.int32), i, 0, 1, i, None, None) for i in range(bs + 1)]
        engine = SimpleNamespace(device=device, dtype=torch.float32, stream=torch.cuda.current_stream(),
            page_table=table, num_pages=pages, dummy_req=requests[bs], linear_state_pool=None, ctx=Context(page_size=1),
            config=SimpleNamespace(max_running_req=bs, speculative_max_input_tokens=16,
                speculative_max_output_tokens=4, speculative_graph_widths=widths,
                speculative_reference_math=False, speculative_preverify_token_map=False,
                model_config=SimpleNamespace(hidden_size=1, model_is_mrope=False)),
            model=SimpleNamespace(forward_host_ctx=lambda *args: nullcontext()))

        def target(batch, *, preverify=False):
            values = batch.input_ids + batch.positions + batch.out_loc
            return values, values[:, None].float()

        refs = torch.zeros(1, dtype=torch.int32, device=device)
        runner = SimpleNamespace(engine=engine, draft_width=3, tree=None, use_graph=True,
            prefetch_timings=SimpleNamespace(end=lambda sample: None),
            graph_captures={}, graph_replays={}, _target=target,
            three_level=SimpleNamespace(outer_width=17, inner_width=3, experts=SimpleNamespace(refs=refs)))
        runtime = QwenBatchedOnlineRuntime(runner)
        graphs = set()
        for iteration, width in enumerate((5, 7, 6, 1, 9, 5)):
            reqs = requests[:bs] if iteration % 2 else requests[:bs][::-1]
            starts = [iteration + i % 2 for i in range(bs)]
            lengths = [max(1, width - 2 * i) for i in range(bs)]
            tokens = torch.arange(bs * width, device=device, dtype=torch.int32).reshape(bs, width) + iteration
            predicted, hidden = runtime._call("verify", reqs, starts, tokens, lengths, route_hints=refs)
            physical = 1 << (width - 1).bit_length() if widths == [1, 2, 4, 8, 16] else 17
            entry = runtime.forwards["verify", bs, physical, False, False]
            graphs.add(id(entry.graph))
            expected_mask = torch.arange(physical)[None] < torch.tensor(lengths)[:, None]
            assert torch.equal(entry.batch.speculative_row_mask.cpu().view(bs, physical), expected_mask)
            expected_indices = []
            expected_indptr = [0]
            for req, start, count in zip(reqs, starts, lengths):
                for offset in range(physical):
                    row_indices = (table[req.table_idx, :start + offset + 1] if offset < count
                                   else torch.tensor([pages], dtype=torch.int32, device=device))
                    expected_indices.append(row_indices)
                    expected_indptr.append(expected_indptr[-1] + row_indices.numel())
            assert entry.batch.attn_metadata.indptr.cpu().tolist() == expected_indptr
            torch.testing.assert_close(entry.batch.attn_metadata.indices[:expected_indptr[-1]],
                                       torch.cat(expected_indices), rtol=0, atol=0)
            for i, (req, start, count) in enumerate(zip(reqs, starts, lengths)):
                locations = table[req.table_idx, start:start + count]
                expected = tokens[i, :count] + torch.arange(start, start + count, device=device, dtype=torch.int32) + locations
                torch.testing.assert_close(predicted[i, :count], expected, rtol=0, atol=0)
                torch.testing.assert_close(hidden[i, :count, 0], expected.float(), rtol=0, atol=0)
                assert entry.batch.out_loc.view(bs, physical)[i, count:].eq(pages).all()
                assert entry.ids.view(bs, physical)[i, width:].eq(0).all()
        assert len(graphs) == (3 if widths == [1, 2, 4, 8, 16] else 1)
        assert runner.graph_captures["verify"] == len(graphs)
        assert runtime._graph_width(3, private=True) == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_online_draft_chain_matches_serial_and_isolates_padding():
    from freetoken.engine.qwen_online_batch import QwenBatchedOnlineRuntime

    with torch.cuda.stream(torch.cuda.Stream()):
        device = torch.device("cuda")
        table = torch.arange(128, dtype=torch.int32, device=device).reshape(4, 32).flip(1).contiguous()
        table[3].fill_(128)
        requests = [Req(torch.zeros(24, dtype=torch.int32), i, 0, 8, i, None, None) for i in range(4)]
        kv = torch.full((129,), -999., device=device)
        expected_kv = kv.cpu()
        engine = SimpleNamespace(device=device, dtype=torch.float32, stream=torch.cuda.current_stream(),
            page_table=table, num_pages=128, dummy_req=requests[3], linear_state_pool=None, ctx=Context(page_size=1),
            config=SimpleNamespace(max_running_req=3, speculative_max_input_tokens=24,
                speculative_max_output_tokens=8, speculative_graph_widths=None,
                speculative_reference_math=False, speculative_preverify_token_map=False,
                model_config=SimpleNamespace(hidden_size=2, model_is_mrope=False)),
            model=SimpleNamespace(forward_host_ctx=lambda *args: nullcontext()))

        def draft(ids, hidden):
            batch = engine.ctx.batch
            value = hidden + ids[:, None] + batch.positions[:, None]
            kv[batch.out_loc.long()] = value[:, 0]
            return value

        engine.mtp = SimpleNamespace(forward=draft, greedy=lambda hidden: hidden[:, 0].to(torch.int32),
                                     map_tokens=lambda ids: (ids + 7) % 97)
        runner = SimpleNamespace(engine=engine, draft_width=5, tree=None, use_graph=True,
            prefetch_timings=SimpleNamespace(end=lambda sample: None), graph_captures={}, graph_replays={},
            three_level=SimpleNamespace(outer_width=17, inner_width=5,
                                        experts=SimpleNamespace(auto_gap=False)))
        runtime = QwenBatchedOnlineRuntime(runner)
        for iteration, (order, widths) in enumerate((([0, 1, 2], [5, 3, 1]),
                                                    ([2, 1, 0], [2, 4, 5]),
                                                    ([1, 2], [3, 2]),
                                                    ([0], [5]),
                                                    ([2, 0, 1], [1, 5, 3]))):
            reqs = [requests[i] for i in order]
            starts = [2 + iteration + i for i in order]
            seed_values = [11 + iteration + i for i in order]
            hidden_values = [[i + iteration, 2 * i + iteration] for i in order]
            seeds = torch.tensor(seed_values, dtype=torch.int32, device=device)
            hidden = torch.tensor(hidden_values, dtype=torch.float32, device=device)
            initial_seeds, initial_hidden = seeds.clone(), hidden.clone()
            expected = torch.zeros((len(reqs), 4), dtype=torch.int32)
            for row, (req, start, width, seed, previous) in enumerate(
                    zip(reqs, starts, widths, seed_values, hidden_values)):
                for step in range(width - 1):
                    expected[row, step] = seed
                    if step < width - 2:
                        previous = [value + seed + start + step for value in previous]
                        expected_kv[int(table[req.table_idx, start + step])] = previous[0]
                        seed = (previous[0] + 7) % 97
            actual, _ = runtime._call("draft", reqs, starts, seeds, widths, hidden=hidden, chain=True)
            torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
            torch.testing.assert_close(kv[:-1].cpu(), expected_kv[:-1], rtol=0, atol=0)
            torch.testing.assert_close(seeds, initial_seeds, rtol=0, atol=0)
            torch.testing.assert_close(hidden, initial_hidden, rtol=0, atol=0)
        assert set(runtime.draft_chains) == {1, 2, 3}
        assert runner.graph_captures["draft"] == 3
        assert runner.graph_replays["draft"] == 5
        runtime.close()
        assert not runtime.draft_chains


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("bs", [1, 2, 4, 8])
@pytest.mark.parametrize("masked", [False, True])
def test_tree_graph_refreshes_ancestry_and_padded_request_slots(bs, masked):
    from freetoken.engine.speculative_tree import tree_paths
    from freetoken.spec.mtp.tree_graph import TreeAttention
    from freetoken.spec.proposer import DraftContext

    with torch.cuda.stream(torch.cuda.Stream()):
        device, width, span = torch.device("cuda"), 7, 5
        pages = (bs + 1) * 32
        table = torch.arange(pages, dtype=torch.int32, device=device).reshape(bs + 1, 32).flip(1).contiguous()
        table[bs].fill_(pages)
        reqs = [Req(torch.zeros(24, dtype=torch.int32), i, 0, 8, i, None, None) for i in range(bs + 1)]
        ctx = DraftContext(table, pages, device, torch.cuda.current_stream(), reqs[-1], {})
        attention = TreeAttention(ctx, bs, width, span)
        paths = torch.zeros(bs, width, span, dtype=torch.long, device=device)
        depths = torch.zeros(bs, width, dtype=torch.long, device=device)
        slots = torch.arange(width, device=device)
        row_mask = torch.zeros(bs, width, dtype=torch.bool, device=device) if masked else None
        if masked:
            slots = slots.expand(bs, width).clone()
        attention.stage(paths, depths, slots, row_mask)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=ctx.stream):
            attention.stage(paths, depths, slots, row_mask)
        for iteration, parents in enumerate(([-1, 0, 0, 1, 2, 4, 5], [-1, 0, 1, 0, 3, 4, 3])):
            count = max(1, bs - iteration)
            live = reqs[:count][::-1]
            for i, req in enumerate(live):
                req.cached_len = 2 + i + iteration
            attention.set_requests(live)
            path, depth = tree_paths(torch.tensor(parents, device=device), span - 1)
            paths.copy_(path.expand_as(paths))
            depths.copy_(depth.expand_as(depths))
            if masked:
                for i in range(bs):
                    row_mask[i] = torch.arange(width, device=device) < width - (i + iteration) % 3
                    slots[i] = (torch.arange(width, device=device) + i + iteration) % width
            graph.replay()
            ptr = attention.metadata.indptr.cpu().tolist()
            for i in range(bs):
                for node in range(width):
                    row = i * width + node
                    got = attention.metadata.indices[ptr[row]:ptr[row + 1]]
                    if i < count and (not masked or row_mask[i, node]):
                        req = live[i]
                        ancestors = path[node, :int(depth[node]) + 1]
                        expected = torch.cat((table[req.table_idx, :req.cached_len],
                                              table[req.table_idx, req.cached_len + ancestors]))
                        assert int(attention.positions[row]) == expected.numel() - 1
                        slot = slots[i, node] if masked else slots[node]
                        assert attention.out_loc[row] == table[req.table_idx, req.cached_len + slot]
                    else:
                        expected = torch.tensor([pages], dtype=torch.int32, device=device)
                        assert attention.out_loc[row] == pages
                    torch.testing.assert_close(got, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_preverify_mtp_graph_packs_edges_from_distinct_requests_without_kv_collisions():
    from freetoken.engine.preverify_tree import PreverifyTreeRuntime
    from freetoken.kvcache.mha_pool import MHAKVCache

    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)
    with torch.cuda.stream(torch.cuda.Stream()):
        device, pages = torch.device("cuda"), 64
        table = torch.arange(pages, dtype=torch.int32, device=device).reshape(4, 16).flip(1).contiguous()
        table[3].fill_(pages)
        reqs = [Req(torch.zeros(16, dtype=torch.int32), i, 0, 8, i, None, None) for i in range(4)]
        kv = MHAKVCache(1, 2, 1, pages + 1, 1, torch.float32, device)
        kv._kv_buffer.copy_(torch.arange(kv._kv_buffer.numel(), device=device).reshape_as(kv._kv_buffer))
        values = kv._kv_buffer[0, -1, :, 0, 0, 0]
        ctx = Context(page_size=1)
        engine = SimpleNamespace(ctx=ctx, device=device, dtype=torch.float32, stream=torch.cuda.current_stream(),
            page_table=table, kv_cache=kv, num_pages=pages, dummy_req=reqs[-1],
            config=SimpleNamespace(max_running_req=4, speculative_num_draft_tokens=4,
                speculative_reference_math=False, model_config=SimpleNamespace(hidden_size=1, model_is_mrope=False)),
            model=SimpleNamespace(forward_host_ctx=lambda *args: nullcontext()))

        def forward(ids, hidden):
            batch = ctx.batch
            values[batch.out_loc.long()] = ids.float()
            meta = batch.attn_metadata
            col = torch.arange(20, device=device)[None]
            offsets = (meta.indptr[:-1, None] + col).clamp_max(meta.indices.numel() - 1)
            valid = col < (meta.indptr[1:] - meta.indptr[:-1])[:, None]
            locations = torch.where(valid, meta.indices[offsets.long()], pages).long()
            total = torch.where(valid, values[locations], 0).sum(1)
            return hidden + (total + batch.positions)[:, None]

        engine.mtp = SimpleNamespace(forward=forward, greedy=lambda h: h[:, 0].int() + 1, map_tokens=lambda x: x)
        runner = SimpleNamespace(use_graph=True, graph_captures={}, graph_replays={})
        runtime = PreverifyTreeRuntime(SimpleNamespace(engine=engine, runner=runner))
        host_table = table.cpu().tolist()
        untouched = kv._kv_buffer[:, :-1].clone()
        for iteration, count in enumerate((1, 6, 3, 7)):
            expected = values.cpu().tolist()
            events = []
            for j in range(count):
                req, slot, start = reqs[(j + iteration) % 3], j // 3, 2 + iteration
                path = [0, slot] if slot else [0]
                token = 100 + 10 * iteration + j
                events.append((req, start, path, len(path) - 1, slot,
                    torch.tensor([token], dtype=torch.int32, device=device),
                    torch.tensor([[j + 0.5]], device=device)))
                expected[host_table[req.table_idx][start + slot]] = token
            expected_hidden = []
            for j, (req, start, path, depth, slot, token, hidden) in enumerate(events):
                locations = host_table[req.table_idx][:start] + [host_table[req.table_idx][start + n] for n in path]
                expected_hidden.append(j + 0.5 + sum(expected[n] for n in locations) + start + depth)
            tokens, hidden = runtime._mtp(events, "draft" if iteration % 2 else "reconcile")
            oracle = torch.tensor(expected_hidden, device=device)
            torch.testing.assert_close(hidden[:, 0], oracle, rtol=0, atol=0)
            torch.testing.assert_close(tokens, oracle.int() + 1, rtol=0, atol=0)
            torch.testing.assert_close(values[:pages], torch.tensor(expected[:pages], device=device), rtol=0, atol=0)
            torch.testing.assert_close(kv._kv_buffer[:, :-1], untouched, rtol=0, atol=0)
        assert set(runtime.graphs.entries) == {("mtp", 1), ("mtp", 2)}
        assert runner.graph_captures == {"mtp": 2}
