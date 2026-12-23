"""Rejection sampler and verify-row sampling: greedy prefix match, per-row sampling params and per-row penalties."""

import pytest
import torch

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
VOCAB = 8


def test_evict_scores_prefixes_with_live_costs_and_output_limits():
    from freetoken.spec.evict import Evict

    policy = Evict(2, 2, [[1, 2, 3], [1, 1.2, 1.55]])
    p = torch.tensor([[0.6, 0.6], [0.95, 0.95]])
    # The first request scores 1.6/1.2 vs 1.96/1.55. Adding 0.6 instead
    # of the joint probability 0.36 would select the second draft too.
    assert policy.select(p, [2, 2], 2) == [1, 2]
    assert policy.select(p, [0, 1], 2) == [0, 1]
    assert policy.select(p[1:], [2], 1) == [0]


def test_tree_sampling_penalties_exclude_siblings_and_count_repeated_ancestors():
    from freetoken.engine.sample import BatchSamplingArgs, Sampler
    from freetoken.engine.speculative_tree import TreeProposal, tree_paths
    from freetoken.spec.mtp.tree import sample_tree

    torch.manual_seed(71)
    parents = torch.tensor([-1, 0, 0, 1, 2, 3, 4])
    paths, depths = tree_paths(parents, 3)
    trees = [TreeProposal(torch.tensor(0), torch.tensor(tokens), parents, paths, depths)
             for tokens in ([2, 3, 2, 4, 5, 3], [5, 2, 4, 2, 4, 5])]
    counts = torch.tensor([0, 0, 2, 0, 0, 1, 0, 0])
    logits = torch.randn(14, 8)
    args = BatchSamplingArgs(None, penalties=[(i, counts, 0.7, 0.4) for i in range(2)])
    actual = sample_tree(logits, args, trees, Sampler(torch.device("cpu"), 8))
    for i, tree in enumerate(trees):
        ids = tree.verify_inputs()
        for node in range(7):
            seen = counts.clone()
            parent = node
            while parent > 0:
                seen[ids[parent]] += 1
                parent = int(parents[parent])
            expected = logits[i * 7 + node] - 0.4 * seen - 0.7 * (seen > 0)
            assert actual[i, node] == expected.argmax()
    assert counts.tolist() == [0, 0, 2, 0, 0, 1, 0, 0]


@pytest.mark.parametrize("budget", [2, 7])
@pytest.mark.parametrize("bs", [1, 3])
@pytest.mark.parametrize("graphs", [False, pytest.param(True, marks=cuda)])
def test_mtp_tree_keeps_unexpanded_children_and_uses_cumulative_probability(budget, bs, graphs):
    from contextlib import nullcontext
    from freetoken.engine.speculative_tree import build_mtp_tree, build_mtp_trees

    device = torch.device("cuda" if graphs else "cpu")
    probability = torch.tensor([[0.6, 0.3, 0.1], [0.5, 0.4, 0.1], [0.7, 0.2, 0.1]], device=device)
    visited = []

    def forward(ids, hidden, paths, depths, slots):
        visited.append(ids)
        return ids[:, None].long()

    hidden = torch.arange(bs, device=device)[:, None]
    anchors = torch.full((bs,), 2, device=device)
    graph = torch.cuda.CUDAGraph() if graphs else None
    for capture in (False, True) if graphs else (False,):
        visited.clear()
        with torch.cuda.graph(graph) if capture else nullcontext():
            if bs == 1:
                actual = [build_mtp_tree(anchors[0], hidden, 3, 2, budget,
                           lambda h: probability[h[:, 0]].log(), lambda t: t, forward)]
            else:
                actual = build_mtp_trees(anchors, hidden, 3, 2, budget,
                           lambda h: probability[h[:, 0]].log(), lambda t: t, forward)
    if graphs:
        graph.replay()
    probability = probability.cpu()
    for request, tree in enumerate(actual):
        # Independent scalar beam search with all children retained for pruning.
        nodes = [(2, -1, 1.0)]
        beam = [0]
        for step in range(3):
            candidates = []
            for parent in beam:
                distribution = probability[request if parent == 0 else nodes[parent][0]].tolist()
                for token in sorted(range(3), key=lambda t: -distribution[t])[:2]:
                    candidates.append(len(nodes))
                    nodes.append((token, parent, nodes[parent][2] * distribution[token]))
            beam = sorted(candidates, key=lambda i: -nodes[i][2])[:2]
        selected = [0] + sorted(sorted(range(1, len(nodes)), key=lambda i: -nodes[i][2])[:budget - 1])
        assert tree.verify_inputs().tolist() == [nodes[i][0] for i in selected]
        assert tree.parents.tolist() == [-1] + [selected.index(nodes[i][1]) for i in selected[1:]]
    assert len(visited) == 2 and all(len(v) == bs * 2 for v in visited)


@pytest.mark.parametrize("remaining,eos", [(8, ()), (2, ()), (8, (6,))])
def test_tree_commit_follows_target_children_not_flattened_neighbors(remaining, eos):
    from freetoken.engine.speculative import VerifyResult
    from freetoken.engine.speculative_tree import TreeProposal, tree_paths, greedy_tree_commit

    # Two siblings predict the same token; only the selected parent's child is eligible.
    parents = torch.tensor([-1, 0, 0, 1, 2, 4, 4])
    ids = torch.tensor([0, 3, 5, 6, 6, 2, 7], dtype=torch.int32)
    predictions = torch.tensor([5, 6, 6, 2, 7, 1, 4], dtype=torch.int32)
    paths, depths = tree_paths(parents, 3)
    proposal = TreeProposal(ids[:1], ids[1:], parents, paths, depths)
    commit, path = greedy_tree_commit(proposal, VerifyResult(predictions, torch.empty(7, 0)),
                                      remaining=remaining, eos_ids=eos)
    want, visited, node = [], [], 0
    while len(want) < remaining:
        visited.append(node)
        token = int(predictions[node])
        want.append(token)
        children = [i for i, p in enumerate(parents.tolist()) if p == node and ids[i] == token]
        if token in eos or not children:
            break
        node = children[0]
    assert commit.tokens[:commit.input_count].tolist() == want
    assert path[:commit.input_count].tolist() == visited
    assert bool(commit.terminal) == (len(want) == remaining or want[-1] in eos)
    for i, depth in enumerate(depths.tolist()):
        chain, node = [], i
        while node >= 0:
            chain.insert(0, node)
            node = int(parents[node])
        assert paths[i, :depth + 1].tolist() == chain


def test_tree_budget_keeps_ancestors_when_path_scores_tie():
    from freetoken.engine.speculative_tree import select_tree

    parents = torch.tensor([0, 0, 1, 2, 3, 4])
    scores = torch.tensor([0.5, 0.5, 0.5, 0.25, 0.5, 0.125])
    result = select_tree(torch.tensor([99]), torch.arange(6), parents, scores, 5, 3)
    assert result.tokens.tolist() == [0, 1, 2, 4]
    assert result.parents.tolist() == [-1, 0, 0, 1, 3]
    assert result.paths[-1].tolist() == [0, 1, 3, 4]


def test_preverify_margin_tree_extends_alternative_in_the_next_loop():
    from freetoken.engine.preverify_tree import PreverifyTreeWindow
    from freetoken.engine.speculative import VerifyResult
    from freetoken.engine.speculative_tree import greedy_tree_commit

    window = PreverifyTreeWindow(0, 0, 12, 20)
    first = window.append_draft(0, 10)
    window.append_draft(first, 20)
    window.select([[10, 11, 0.49, -0.8, -1.29],
                   [20, 21, 0.5, -0.5, -1.0],
                   [30, 31, 0.1, -0.8, -0.9]])
    prefixes = {tuple(window.nodes[i].token for i in window.path(n)) for n in window.leaves()}
    assert prefixes == {(0, 10, 20, 30), (0, 11), (0, 10, 20, 31)}
    for leaf in window.leaves():
        window.append_draft(leaf, window.nodes[leaf].token + 1)
    rows = []
    for node in window.nodes:
        next_token = {0: 10, 10: 20, 20: 30}.get(node.token, node.token + 1)
        rows.append([next_token, 11 if node.token == 0 else 99,
                     0.49 if node.token == 0 else 1.0, -0.8, -1.29 if node.token == 0 else -1.8])
    window.select(rows)
    prefixes = {tuple(window.nodes[i].token for i in window.path(n)) for n in window.leaves()}
    assert (0, 11, 12, 13) in prefixes
    assert (0, 10, 20, 31, 32, 33) in prefixes
    assert (0, 10, 20, 30, 31, 32) in prefixes
    tree = window.proposal(torch.device("cpu"), len(window.nodes))
    predictions = torch.tensor([11 if n.token == 0 else n.token + 1 for n in window.nodes])
    commit, path = greedy_tree_commit(tree, VerifyResult(predictions, predictions[:, None]), remaining=20)
    assert commit.tokens[:commit.input_count].tolist() == [11, 12, 13, 14]
    assert [window.nodes[i].token for i in path[:commit.input_count]] == [0, 11, 12, 13]


@pytest.mark.parametrize("limit, expected", [(4, {(0,), (0, 10), (0, 10, 20), (0, 10, 20, 30)}),
                                           (5, {(0,), (0, 10), (0, 11), (0, 10, 20), (0, 10, 20, 30)})])
def test_preverify_margin_budget_preserves_primary_and_ranks_whole_paths(limit, expected):
    from freetoken.engine.preverify_tree import PreverifyTreeWindow

    window = PreverifyTreeWindow(0, 0, limit, 20)
    first = window.append_draft(0, 10)
    window.append_draft(first, 20)
    window.select([[10, 11, 0.1, -0.8, -0.9],
                   [20, 21, 0.1, -0.8, -0.9],
                   [30, 31, 0.1, -0.8, -0.9]])
    paths = {tuple(window.nodes[i].token for i in window.path(n)) for n in range(len(window.nodes))}
    assert paths == expected
    assert tuple(window.nodes[i].token for i in window.path(window.primary)) == (0, 10, 20, 30)


def test_preverify_tree_draft_extends_retained_leaves_and_relocates_mtp_kv():
    from contextlib import nullcontext
    from types import SimpleNamespace
    from freetoken.core import Context, Req
    from freetoken.distributed import set_tp_info, try_get_tp_info
    from freetoken.engine.preverify_tree import PreverifyTreeRuntime, PreverifyTreeWindow
    from freetoken.kvcache.mha_pool import MHAKVCache

    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)
    device = torch.device("cpu")
    kv = MHAKVCache(1, 2, 1, 65, 1, torch.float32, device)
    kv._kv_buffer.copy_(torch.arange(kv._kv_buffer.numel()).reshape_as(kv._kv_buffer))
    before = kv._kv_buffer.clone()
    table = torch.arange(64, dtype=torch.int32).reshape(2, 32).flip(1).contiguous()
    req = Req(torch.zeros(3, dtype=torch.int32), 0, 2, 20, 0, None, None)
    engine = SimpleNamespace(device=device, ctx=Context(page_size=1), page_table=table, kv_cache=kv,
        config=SimpleNamespace(speculative_num_draft_tokens=8, speculative_depth=2, speculative_reference_math=False,
                               model_config=SimpleNamespace(model_is_mrope=False)),
        model=SimpleNamespace(forward_host_ctx=lambda *args: nullcontext()),
        mtp=SimpleNamespace(forward=lambda ids, hidden: ids.float()[:, None],
                            greedy=lambda hidden: hidden[:, 0].to(torch.int32) + 1, map_tokens=lambda ids: ids))
    runtime = PreverifyTreeRuntime(SimpleNamespace(engine=engine, runner=None))
    window = PreverifyTreeWindow(0, 2, 8, 20, threshold=5.0)
    child = window.append_draft(0, 10)
    window.append_draft(child, 20)
    window.select([[10, 11, 4.99, -0.01, -5.0], [20, 21, 10.0, -0.00005, -10.00005],
                   [30, 31, 0.1, -0.8, -0.9]])
    for i, node in enumerate(window.nodes):
        window.mtp_hidden[i] = torch.tensor([[node.token]], dtype=torch.float32)
        window.seeds[i] = torch.tensor([node.token + 1], dtype=torch.int32)
    runtime.draft([req], [window])
    paths = {tuple(window.nodes[i].token for i in window.path(leaf)) for leaf in window.leaves()}
    assert paths == {(0, 10, 20, 30, 31, 32), (0, 10, 20, 31, 32)}
    assert window.secondary_draft_rows == 1
    assert len(window.nodes) == 8
    assert torch.equal(kv._kv_buffer[:, :-1], before[:, :-1])
    torch.testing.assert_close(kv._kv_buffer[:, -1:, table[0, 2:7].long()],
                               before[:, -1:, table[0, torch.tensor([2, 3, 5, 6, 7])].long()], rtol=0, atol=0)


def _sampler(device, vocab=VOCAB):
    from freetoken.engine.sample import Sampler

    return Sampler(device=device, vocab_size=vocab)


@cuda
def test_greedy_prefix_match_exact():
    from freetoken.spec.rejection import reject
    from freetoken.engine.sample import BatchSamplingArgs

    device = torch.device("cuda")
    k = 3
    # Target argmax sequence: [3, 1, 2, 0] over 4 positions.
    logits = torch.full((k + 1, VOCAB), -10.0, device=device)
    for pos, t in enumerate([3, 1, 2, 0]):
        logits[pos, t] = 10.0
    args = BatchSamplingArgs(temperatures=None)
    sampler = _sampler(device)

    cases = [
        ([3, 1, 2], 3, [3, 1, 2, 0]),   # all accepted + bonus
        ([3, 1, 7], 2, [3, 1, 2]),      # mismatch at pos 2 -> recovery = target argmax
        ([7, 1, 2], 0, [3]),            # first draft rejected
    ]
    for draft, want_emitted, want_tokens in cases:
        d = torch.tensor([draft], device=device)
        out, emitted = reject(logits, d, args, sampler)
        assert int(emitted[0]) == want_emitted
        assert out[0, : want_emitted + 1].tolist() == want_tokens


@cuda
def test_qwen_trispec_stops_only_on_committed_rows():
    from types import SimpleNamespace
    from freetoken.engine.trispec import accept_qwen

    reqs = [SimpleNamespace(sampling_params=SimpleNamespace(ignore_eos=i == 1)) for i in range(5)]
    states = [SimpleNamespace(loop_count=2 if i == 3 else 0) for i in range(5)]
    ids = torch.tensor([[0, 3, 7, 2], [0, 3, 1, 2], [0, 3, 7, 2], [0, 3, 1, 2], [0, 3, 1, 2]],
                       dtype=torch.int32, device="cuda")
    pred = torch.tensor([[3, 1, 2, 6, 9, 9]] * 5, dtype=torch.int32, device="cuda")[:, :4]
    pred[0, 1] = 7
    margins = torch.tensor([[1., .5, .1, 0., 0.]] * 5, device="cuda")
    # The third row rejects before the low margin. The last row has only one live position.
    result = accept_qwen(reqs, ids, pred, [4, 4, 4, 2, 1], [8, 8, 8, 8, 1], (7, 6),
                         states=states, margins=margins, stride=5, threshold=.5)
    tokens, counts, matches, stops, gaps = result
    assert tokens == [[3, 7], [3, 1, 2, 6], [3, 1], [3, 1], [3]]
    assert counts == [2, 4, 2, 2, 1]
    assert matches == [3, 3, 1, 1, 0]
    assert stops == [True, True, False, True, True]
    assert gaps == [.5, 0., .5, .5, 1.]
    assert accept_qwen(reqs, ids, pred, [4, 4, 4, 2, 1], [8, 8, 8, 8, 1], (6,))[3] == [
        True, False, False, False, True]


@cuda
def test_each_verify_row_counts_the_drafts_before_it_as_committed():
    """Row j penalizes the committed counts plus drafts d1..dj, frequency per occurrence and presence once per token; the counts stay as they were."""
    from freetoken.engine.sample import BatchSamplingArgs

    device = torch.device("cuda")
    torch.manual_seed(1)
    vocab, presence, frequency = 32, 0.7, 0.4
    drafts = torch.tensor([[5, 9, 5]], device=device)  # d3 repeats d1
    counts = torch.zeros(vocab, dtype=torch.int32, device=device)
    counts[9] = 2  # already committed, so presence must not apply to it again
    logits = torch.randn(drafts.shape[1] + 1, vocab, device=device)
    args = BatchSamplingArgs(temperatures=None, penalties=[(0, counts, presence, frequency)])

    sampler = _sampler(device, vocab)
    tokens = sampler.sample_verify(logits, args, drafts)
    sampled = BatchSamplingArgs(temperatures=torch.ones(1, device=device), penalties=args.penalties)
    probs = sampler.probs(logits, sampled, drafts)

    for j in range(drafts.shape[1] + 1):
        seen = counts.clone()
        for d in drafts[0, :j].tolist():
            seen[d] += 1
        expected = logits[j] - frequency * seen - presence * (seen > 0)
        assert int(tokens[j]) == int(expected.argmax()), f"row {j}"
        # the verify with draft probs reads the same penalized rows
        assert torch.allclose(probs[j], torch.softmax(expected, dim=-1), atol=1e-6), f"row {j}"
    assert counts[9] == 2 and counts.sum() == 2


@cuda
@pytest.mark.parametrize("tree", [False, True], ids=["chain", "tree"])
def test_each_verify_row_samples_with_its_requests_params(tree):
    """Request i's sampling params cover its k+1 verify rows: a top_k=1 request and a greedy one give the argmax on every row, a sampled one does not; the draft-probs verify reads each row's softmax at its request's temperature, renormalized over its top-k and then its top-p."""
    from freetoken.engine.sample import BatchSamplingArgs

    device = torch.device("cuda")
    torch.manual_seed(2)
    vocab, k, trials, bs = 32, 2, 16, 4
    args = BatchSamplingArgs(
        temperatures=torch.tensor([1.0, 1.3, 1.0, 0.7], device=device),
        top_k=torch.tensor([1, vocab, vocab, 6], dtype=torch.int32, device=device),
        top_p=torch.tensor([1.0, 0.9, 1.0, 0.8], device=device),
        greedy_mask=torch.tensor([False, False, True, False], device=device),
    )
    drafts = torch.zeros(bs, k, dtype=torch.int64, device=device)
    off_argmax = []
    for _ in range(trials):
        logits = 0.1 * torch.randn(bs * (k + 1), vocab, device=device)
        if tree:
            from freetoken.engine.speculative_tree import TreeProposal, tree_paths
            from freetoken.spec.mtp.tree import sample_tree

            parents = torch.tensor([-1, 0, 0], device=device)
            paths, depths = tree_paths(parents, 1)
            trees = [TreeProposal(torch.tensor(0, device=device), row, parents, paths, depths) for row in drafts]
            tokens = sample_tree(logits, args, trees, _sampler(device, vocab)).flatten()
        else:
            tokens = _sampler(device, vocab).sample_verify(logits, args, drafts)
        off_argmax.append((tokens != logits.argmax(dim=-1)).view(bs, k + 1))
    off_argmax = torch.stack(off_argmax)
    assert not off_argmax[:, 0].any() and not off_argmax[:, 2].any()
    assert off_argmax[:, 1].any(dim=0).all()

    logits = torch.randn(bs * (k + 1), vocab, device=device)
    probs = _sampler(device, vocab).probs(logits, args, drafts)
    for row, i in enumerate(torch.arange(bs).repeat_interleave(k + 1).tolist()):
        want = torch.softmax(logits[row] / args.temperatures[i], dim=-1)
        want = torch.where(want >= want.topk(int(args.top_k[i])).values[-1], want, 0.0)
        # top-p keeps the smallest best-first set whose mass reaches top_p
        p_sorted, order = (want / want.sum()).sort(descending=True)
        p_sorted = torch.where(p_sorted.cumsum(0) - p_sorted < args.top_p[i], p_sorted, 0.0)
        want = torch.zeros_like(want).scatter(0, order, p_sorted / p_sorted.sum())
        if args.greedy_mask[i]:
            want = torch.nn.functional.one_hot(logits[row].argmax(), vocab).float()
        torch.testing.assert_close(probs[row], want, atol=1e-6, rtol=1e-5, msg=f"row {row}")


@cuda
def test_reject_with_draft_probs_commits_the_target_distribution():
    """Drafts drawn from a q over K candidates per slot, in a batch that mixes rows trusting q, rows whose q is unusable and greedy rows: the token committed at each position still follows the target p on both sampled kinds, and a greedy row commits the argmax prefix (Monte Carlo, k=2, V=6, K=3)."""
    from freetoken.engine.sample import BatchSamplingArgs
    from freetoken.spec.rejection import reject_with_draft_probs

    device = torch.device("cuda")
    torch.manual_seed(2)
    vocab, K, k, n = 6, 3, 2, 6_000_000
    p = torch.softmax(torch.randn(k + 1, vocab, device=device) * 1.5, dim=-1)
    cand = torch.tensor([[0, 2, 5], [1, 2, 3]], device=device)
    q = torch.softmax(torch.randn(k, K, device=device), dim=-1)
    picks = torch.stack([torch.multinomial(q[j], n, replacement=True) for j in range(k)], dim=1)
    drafts = cand.gather(1, picks.T).T
    # rows cycle through: q trusted, q unusable (a NaN or a total of 2), greedy
    kind = torch.arange(n, device=device) % 3
    q_rows = q.expand(n, k, K).clone()
    unusable = (kind == 1).nonzero().squeeze(1)
    q_rows[unusable[::2], 0, 0] = float("nan")
    q_rows[unusable[1::2], 0] *= 2
    # softmax(log p) at T=1 hands the verify exactly p on every row
    logits = p.log().repeat(n, 1)
    args = BatchSamplingArgs(temperatures=torch.ones(n, device=device), greedy_mask=kind == 2)
    out, emitted = reject_with_draft_probs(logits, drafts, cand.expand(n, k, K).contiguous(), q_rows, args, _sampler(device, vocab))

    def marginal(tokens):
        return torch.bincount(tokens, minlength=vocab).float() / tokens.numel()

    for rows in (kind == 0, kind == 1):
        rows_out, rows_emitted = out[rows], emitted[rows]
        accepted_first = rows_emitted >= 1
        assert int(accepted_first.sum()) > 100_000
        assert (marginal(rows_out[:, 0]) - p[0]).abs().max() < 5e-3
        assert (marginal(rows_out[accepted_first, 1]) - p[1]).abs().max() < 5e-3
    # both kinds draw the bonus token from p itself; a row that does not trust q rarely accepts every draft
    accepted_all = (kind < 2) & (emitted == k)
    assert int(accepted_all.sum()) > 100_000
    assert (marginal(out[accepted_all, k]) - p[k]).abs().max() < 5e-3
    greedy = kind == 2
    argmax = logits[: k + 1].argmax(dim=-1)
    assert torch.equal(emitted[greedy], (drafts[greedy] == argmax[:k]).cumprod(dim=1).sum(dim=1))
    committed = torch.arange(k + 1, device=device) <= emitted[greedy].unsqueeze(1)
    assert torch.equal(out[greedy][committed], argmax.expand(int(greedy.sum()), -1)[committed])


@pytest.mark.parametrize("skip_last", [False, True])
@pytest.mark.parametrize(("algorithm", "prefetch"), [("eagle3", False), ("mtp", False), ("mtp", True)])
def test_external_three_level_restarts_at_the_corrected_anchor(skip_last, algorithm, prefetch):
    from types import SimpleNamespace as NS
    from freetoken.core import Batch, Req
    from freetoken.spec.runner import SpecRunner

    # One request accepts both drafts, the other rejects its first. Starting the
    # next round at the raw Draft tail would leak the rejected token into Full Verify.
    runner = object.__new__(SpecRunner)
    queues = []
    runner.experts = NS(cache=NS(num_layers=1), top_k=3, gap_capacity=0, refs=torch.zeros(1),
                        hint_history=torch.empty(1, 1, 6, 3, dtype=torch.int32), join_gap=lambda: None,
                        set_phase=lambda phase: None, queue_preverify_prefix=lambda x, w: queues.append(x.clone())) if prefetch else None
    runner.config = NS(speculative_algorithm=algorithm, speculative_depth=2, speculative_max_loops=2,
                       speculative_preverify_top_h=1,
                       speculative_skip_last_preverify=skip_last)
    runner.k, runner.device = 6 - int(skip_last), torch.device("cpu")
    table = torch.arange(48, dtype=torch.int32).reshape(2, 24)
    reqs = [Req(torch.ones(4, dtype=torch.int32), i, 3, 12, i, None, None) for i in range(2)]
    batch = Batch(reqs, "verify", rows_per_req=runner.k+1)
    batch.input_ids = torch.tensor([[10]*(runner.k+1), [20]*(runner.k+1)], dtype=torch.int32).flatten()
    batch.active_table_idx = torch.tensor([0, 1])
    visited = []
    def chain(row, pos, token, n):
        visited.append((row, pos, int(token.item())))
        return token + torch.arange(1, n+1)
    def chains(rows, starts, tokens, n):
        assert len(rows) == 2
        visited.extend(zip(rows.tolist(), starts, tokens.tolist()))
        return tokens[:, None] + torch.arange(1, n+1)
    def logits(inner):
        assert inner.preverify_top_h == 1
        assert inner.size == (2 if algorithm == "mtp" else 1)
        expected = torch.cat([table[r.table_idx, r.cached_len:r.device_len] for r in inner.reqs])
        assert torch.equal(inner.out_loc, expected)
        if prefetch:
            runner.experts.hint_history[0, 0, :len(inner.input_ids)] = inner.input_ids[:, None]
        delta = torch.tensor([1 if r.table_idx == 0 else 4 for r in inner.reqs])
        next_ids = inner.input_ids + delta.repeat_interleave(inner.rows_per_req)
        return torch.nn.functional.one_hot(next_ids.long(), 64).float()
    runner.proposer = NS(chain=chain, chains=chains, feature_sink=lambda b: None, materialize=lambda b: None)
    runner.engine = NS(page_table=table, forward_logits=logits, attn_backend=NS(prepare_metadata=lambda b: None))
    runner._preverify(batch)
    if algorithm == "mtp":
        assert visited == [(0, 3, 10), (1, 3, 20), (0, 6, 13), (1, 4, 24)]
    else:
        assert visited == [(0, 3, 10), (0, 6, 13), (1, 3, 20), (1, 4, 24)]
    assert batch.speculative_draft_counts == ([5, 3] if skip_last else [6, 2])
    second = batch.input_ids.view(2,-1)[1, 1:1+batch.speculative_draft_counts[1]]
    assert second.tolist() == ([24, 25, 26] if skip_last else [24, 28])
    assert batch.preverify_top_h is None
    if prefetch:
        hints = queues[-1][0, :, 0].view(2, -1)
        expected = ([10, 11, 12], [20]) if skip_last else (list(range(10, 16)), [20, 24])
        for row, ids in zip(hints, expected):
            assert row.tolist() == ids + [-1] * (row.numel() - len(ids))


def test_eagle3_paged_prefix_and_rollback_match_full_attention(tmp_path):
    """Reusing a rejected slot must use its new target features and shifted token."""
    from types import SimpleNamespace as NS

    import torch.nn.functional as F
    from safetensors.torch import save_file
    from freetoken.models.qwen3_moe.eagle3 import Eagle3Draft
    from freetoken.spec.assistant import Eagle3Proposer

    g = torch.Generator().manual_seed(42)
    h, d, heads, kv, v, dv = 8, 4, 2, 1, 32, 16
    cfg = dict(architectures=["LlamaForCausalLMEagle3"], num_hidden_layers=1, hidden_act="silu",
               hidden_size=h, vocab_size=v, num_attention_heads=heads, num_key_value_heads=kv, head_dim=d,
               intermediate_size=12, draft_vocab_size=dv, rms_norm_eps=1e-6, rope_theta=10000)
    shapes = {"fc": (h, 3*h), "lm_head": (dv, h), "norm": (h,), "midlayer.hidden_norm": (h,),
              "midlayer.input_layernorm": (h,), "midlayer.post_attention_layernorm": (h,),
              "midlayer.self_attn.q_proj": (heads*d, 2*h), "midlayer.self_attn.k_proj": (kv*d, 2*h),
              "midlayer.self_attn.v_proj": (kv*d, 2*h), "midlayer.self_attn.o_proj": (h, heads*d),
              "midlayer.mlp.gate_proj": (12, h), "midlayer.mlp.up_proj": (12, h), "midlayer.mlp.down_proj": (h, 12)}
    weights = {key+".weight": torch.randn(shape, generator=g) for key, shape in shapes.items()}
    weights["d2t"] = torch.arange(dv)
    save_file(weights, str(tmp_path / "model.safetensors"))
    p = object.__new__(Eagle3Proposer)
    p.ctx = NS(page_table=torch.tensor([[7, 2, 5, 0, 4]]))
    p.hidden, p.kv = torch.full((8, h), torch.nan), torch.full((2, 8, kv, d), torch.nan)
    p.device = torch.device("cpu")
    embed = torch.nn.Embedding.from_pretrained(torch.randn(v, h, generator=g))
    p.draft = Eagle3Draft(str(tmp_path), cfg, NS(hidden_size=h, vocab_size=v, num_layers=12),
                          embed, p.device, torch.float32)
    p.taps = p.draft.taps
    tokens = torch.tensor([11, 4, 15, 3, 8])
    taps = [torch.randn(5, h, generator=g) for _ in p.taps]
    for start, end in [(0, 2), (2, 5), (3, 5)]:
        if start == 3:
            tokens[3:] = torch.tensor([18, 22])
            for x in taps:
                x[3:] = torch.randn(2, h, generator=g)
        slots = p.ctx.page_table[0, start:end]
        p.materialize(NS(input_ids=tokens[start:end], out_loc=slots,
                         features=NS(spans=[(0, start, end)], rows={i: x[start:end] for i, x in zip(p.taps, taps)})))
    linear = lambda x, key: F.linear(x, weights[key+".weight"])
    norm = lambda x, key: F.rms_norm(x, (h,), weights[key+".weight"], eps=cfg["rms_norm_eps"])
    positions = torch.arange(5).float()[:, None]
    angle = (positions * (10000 ** (-torch.arange(0,d,2).float()/d))).repeat(1, 2)[:, None]
    rotate = lambda x: x * angle.cos() + torch.cat((-x[...,d//2:], x[...,:d//2]), dim=-1) * angle.sin()
    hidden = linear(torch.cat(taps, dim=-1), "fc")
    pending = torch.tensor([9])
    x = torch.cat((norm(embed(torch.cat((tokens[1:], pending))), "midlayer.input_layernorm"),
                   norm(hidden, "midlayer.hidden_norm")), dim=-1)
    q = rotate(linear(x, "midlayer.self_attn.q_proj").reshape(-1, heads, d))[-1]
    k = rotate(linear(x, "midlayer.self_attn.k_proj").view(-1, kv, d)).expand(-1, heads, -1)
    val = linear(x, "midlayer.self_attn.v_proj").view(-1, kv, d).expand(-1, heads, -1)
    prob = ((q * k).sum(-1) / d**0.5).softmax(0)
    z = hidden[-1:] + linear((prob[...,None]*val).sum(0).reshape(1,-1), "midlayer.self_attn.o_proj")
    n = norm(z, "midlayer.post_attention_layernorm")
    z += linear(F.silu(linear(n, "midlayer.mlp.gate_proj"))*linear(n, "midlayer.mlp.up_proj"), "midlayer.mlp.down_proj")
    expected = 2*linear(norm(z, "norm"), "lm_head").argmax(-1)
    assert torch.equal(p.chain(0, 5, pending, 1), expected)


@pytest.mark.parametrize("retire", ["eos", "margin"])
def test_gemma_abort_returns_only_the_canceled_tail_and_keeps_survivor_anchors(retire):
    from types import SimpleNamespace as NS
    from freetoken.core import Batch, Req, SamplingParams
    from freetoken.scheduler.cache import CacheManager
    from freetoken.spec.gemma_online import GemmaOnlineRuntime, GemmaWindow

    table = torch.zeros(3, 24, dtype=torch.int32)
    cache = CacheManager(64, 1, table, "naive")
    reqs = [Req(torch.ones(n, dtype=torch.int32), row, 0, 12, uid, SamplingParams(), None)
            for uid, (row, n) in enumerate([(2, 3), (0, 6), (1, 4)])]
    cache.allocate_paged(reqs)
    for r in reqs:
        r.complete_one()
        r.widen_pending(6)
    cache.allocate_paged(reqs)
    batch = Batch(reqs, "verify", rows_per_req=7)
    batch.padded_reqs = reqs
    batch.active_table_idx = torch.tensor([r.table_idx for r in reqs])
    batch.positions = torch.cat([torch.arange(r.cached_len, r.device_len) for r in reqs])
    batch.out_loc = table[batch.active_table_idx.repeat_interleave(7), batch.positions]
    batch.input_ids = torch.tensor([10, 20, 30], dtype=torch.int32).repeat_interleave(7)
    runner = NS(device=table.device, k=6, experts=None,
                config=NS(speculative_depth=2, speculative_max_loops=2, speculative_preverify_top_h=1,
                          speculative_skip_last_preverify=False),
                engine=NS(page_table=table, attn_backend=NS(prepare_metadata=lambda b: None)),
                proposer=NS(chains=lambda rows, starts, tokens, n: tokens[:, None] + torch.arange(1, n+1),
                            feature_sink=lambda b: None, materialize=lambda b: None),
                _target_logits=lambda b, first: torch.nn.functional.one_hot(b.input_ids.long() + 1, 64))
    runtime = GemmaOnlineRuntime(runner)
    # Stop the last survivor at EOS or at a weak non-final position. Removing
    # the middle row must preserve its stopped state, anchor and Full mask.
    if retire == "margin":
        runner.trispec = NS(margin=0.5)
        confident = runner._target_logits
        runner._target_logits = lambda b, first: confident(b, first) * torch.where(
            b.input_ids[:, None] == 31, 0.25, 1.0)
    runtime.window = GemmaWindow(runner, batch, {31} if retire == "eos" else set())
    assert runtime.window.advance()
    before = set(cache.free_slots.tolist())
    dropped = set(table[0, 6:13].tolist())
    runtime.release(NS(cache_manager=cache), reqs[1])
    assert len(cache.free_slots) == len(before) + 7
    assert set(cache.free_slots.tolist()) == before | dropped
    table[0].fill_(-1)
    assert not runtime.window.advance()
    runtime.window.finish()
    assert batch.reqs == [reqs[0], reqs[2]]
    assert batch.active_table_idx.tolist() == [2, 1]
    assert torch.equal(batch.out_loc, torch.cat((table[2, 3:10], table[1, 4:11])))
    retained = 1 if retire == "eos" else 3
    assert runtime.window.rounds == [2, 1]
    assert batch.speculative_draft_counts == [6, retained]
    assert batch.input_ids[:8+retained].tolist() == list(range(10, 17)) + list(range(30, 31+retained))
    assert batch.speculative_row_mask.tolist() == [True] * (8+retained) + [False] * (6-retained)


def test_gemma_assistant_reads_last_live_window_of_its_own_row(monkeypatch):
    from types import SimpleNamespace as NS
    from freetoken.spec import assistant

    # Shared prefix and a rejected suffix whose SWA slots were recycled for another row.
    full = torch.arange(12).view(12, 1, 1, 1).float()
    swa = (torch.arange(9) + 40).view(9, 1, 1, 1).float()
    mapping = torch.tensor([0, 0, 1, 5, 2, 4, 8, 6, 3, 7, 0, 0])
    pool = NS(translate_loc_from_full_to_swa=lambda s: mapping[s],
              k_cache=lambda layer: swa if layer == 2 else full,
              v_cache=lambda layer: 10*(swa if layer == 2 else full))
    monkeypatch.setattr(assistant, "get_global_ctx", lambda: NS(kv_cache=pool))
    p = object.__new__(assistant.GemmaMTPProposer)
    p.window, p.layers = 3, {True: 2, False: 3}
    kv = p.shared_kv(torch.tensor([1, 2, 9, 4, 7, 6]))
    for i, factor in enumerate((1, 10)):
        assert torch.equal(kv["full_attention"][i].flatten(), factor*torch.tensor([1,2,9,4,7,6]))
        assert torch.equal(kv["sliding_attention"][i].flatten(), factor*torch.tensor([42,46,48]))


def test_adaptive_assistant_never_restores_a_suffix_after_low_confidence():
    from types import SimpleNamespace as NS
    from freetoken.core import Batch
    from freetoken.engine.sample import draft_confidence
    from freetoken.spec.gemma_online import GemmaWindow

    # Extra low-ranked tokens make the full-softmax probability fall below
    # the threshold even when the top-ten probability is above it.
    logits = torch.zeros(2, 3, 32)
    logits[:, :, 0] = torch.tensor([[3., 0., 3.], [0., 3., 3.]])
    scores = draft_confidence(logits)
    draft = torch.tensor([[10, 11, 12], [13, 14, 15]])
    runner = NS(k=3, device=torch.device("cpu"), experts=None,
                proposer=NS(draft_p_min=0.60, chains=lambda *args: (draft, scores)),
                config=NS(speculative_depth=3, speculative_skip_last_preverify=True, speculative_max_loops=1),
                engine=NS(attn_backend=NS(prepare_metadata=lambda batch: None)))
    batch = Batch([NS(max_device_len=10, cached_len=1) for _ in range(2)], "verify", rows_per_req=4)
    batch.active_table_idx = torch.arange(2)
    batch.input_ids = torch.tensor([1, 0, 0, 0, 2, 0, 0, 0])
    window = GemmaWindow(runner, batch, set())
    assert not window.advance()
    window.finish()
    assert batch.input_ids.tolist() == [1, 10, 0, 0, 2, 0, 0, 0]
    assert batch.speculative_row_mask.tolist() == [True, True, False, False, True, False, False, False]


def test_gemma_assistant_graph_uses_only_live_pages_and_one_kv_snapshot():
    from types import SimpleNamespace as NS
    from freetoken.spec.gemma_graph import GemmaDraftGraph

    reads = []

    def shared(slots):
        reads.append(slots.tolist())
        return {"full_attention": slots}

    def model(*, inputs_embeds, attention_mask, position_ids, shared_kv_states, use_cache):
        assert position_ids.tolist() == [[2], [4]] and not use_cache
        assert attention_mask["full_attention"].flatten().tolist() == [-torch.inf, -torch.inf, 0, 0, 0, 0, 0, 0]
        return NS(last_hidden_state=inputs_embeds)

    p = NS(device="cpu", window=4, ctx=NS(page_table=torch.tensor([[1, 2, 3, 4], [3, 1, -1, 999]])),
           hidden=torch.arange(5).float()[:, None], shared_kv=shared, embed=NS(forward=lambda t: t.float()),
           draft=NS(model=model, pre_projection=lambda x: x, post_projection=lambda x: x[..., -1:],
                    config=NS(use_ordered_embeddings=False), lm_head=lambda x: x))
    graph = GemmaDraftGraph(p, 2)
    graph.row.copy_(torch.tensor([1, 0]))
    graph.length.copy_(torch.tensor([2, 4]))
    graph.token.zero_()
    assert graph._chain(p, 2).tolist() == [[1, 0], [1, 1]]
    assert reads == [[[3, 3, 3, 1], [1, 2, 3, 4]]]


@pytest.mark.parametrize(("first", "cutoff", "defer"), [(True, 2, True), (False, 1, True), (False, 2, False)])
def test_gemma_assistant_graph_joins_only_active_preverify_streams(first, cutoff, defer):
    from types import SimpleNamespace as NS
    from freetoken.spec.runner import SpecRunner

    runner = object.__new__(SpecRunner)
    runner.engine = None
    runner.experts = NS(phase="preverify", layer_quotas=(0, 1), prefetch_cutoff=cutoff)
    runner._gemma_graphs = {(False, first, 2, 5): NS(forward=lambda engine, batch: batch)}
    batch = runner._target_logits(NS(rows_per_req=5, size=2), first=first)
    assert getattr(batch, "defer_preverify_prefetch", False) is defer


def test_gemma_assistant_graph_shutdown_releases_paged_draft_and_target(monkeypatch):
    from types import SimpleNamespace as NS
    from freetoken.engine import engine
    from freetoken.spec.assistant import GemmaMTPProposer
    from freetoken.spec.runner import SpecRunner

    calls = []
    monkeypatch.setattr(torch.distributed, "destroy_process_group", lambda: None)
    monkeypatch.setattr(engine, "destroy_distributed", lambda: None)
    spec = object.__new__(SpecRunner)
    spec.proposer = object.__new__(GemmaMTPProposer)
    spec.proposer.hidden = spec.proposer.draft_graph = spec.proposer.ctx = object()
    spec._gemma_graphs, spec.tree_captures = {"full": object()}, {}
    spec.experts = NS(close=lambda *, abort: calls.append(abort))
    target = NS(spec=spec, config=NS(speculative_mode="three_level_gpu", speculative_prefetch=True),
                cpu_moe_executor=None, graph_runner=NS(destroy_cuda_graphs=lambda: None))
    engine.Engine.shutdown(target)
    assert calls == [True] and target.spec is None
    assert spec.experts is spec._gemma_graphs is None
    assert spec.proposer.hidden is spec.proposer.draft_graph is spec.proposer.ctx is None


def test_gemma_assistant_graph_replay_masks_only_padding_after_shorter_and_longer_drafts():
    from types import SimpleNamespace as NS
    from freetoken.spec.gemma_graph import GemmaVerifyGraph

    graph = object.__new__(GemmaVerifyGraph)
    graph.buffer = NS(copy_from=lambda batch: None)
    graph.backend = NS(prepare_for_replay=lambda batch: None)
    graph.mask = torch.empty(16, dtype=torch.bool)
    snapshot = graph.mask
    graph.hidden = graph.logits = None
    graph.graph = NS(replay=lambda: None)
    from freetoken.spec.gemma_online import _row_mask

    for drafts in ([7, 0], [2, 5], [6, 3]):
        mask = _row_mask([n + 1 for n in drafts], 8, torch.device("cpu"))
        batch = NS(speculative_row_mask=mask, features=NS(final_hidden=lambda hidden: None))
        graph.forward(None, batch)
        assert torch.equal(snapshot.view(2, 8), torch.arange(8) <= torch.tensor(drafts)[:, None])


@pytest.mark.parametrize(("arch", "method", "prefetch", "graph"), [
    ("Gemma4ForConditionalGeneration", "mtp", False, None),
    ("Gemma4ForConditionalGeneration", "mtp", True, None),
    ("Gemma4ForConditionalGeneration", "mtp", None, None),
    ("Gemma4ForConditionalGeneration", "mtp", True, "full"),
    ("Gemma4ForConditionalGeneration", "mtp", False, "full"),
    ("Qwen3MoeForCausalLM", "eagle3", False, None),
])
def test_three_level_worker_config_preserves_window_when_assigned_a_gpu(monkeypatch, tmp_path, arch, method, prefetch, graph):
    from dataclasses import replace
    from types import SimpleNamespace
    from freetoken.distributed import DistributedInfo
    from freetoken.engine.config import EngineConfig
    from freetoken.models.register import get_model_spec
    from freetoken.server.args import ServerArgs

    monkeypatch.setattr(EngineConfig, "model_spec", get_model_spec(arch))
    monkeypatch.setattr(EngineConfig, "model_config", SimpleNamespace(num_experts_per_tok=8, num_moe_layers=30))
    args = ServerArgs(model_path=str(tmp_path), dtype=torch.bfloat16, tp_info=DistributedInfo(0, 1),
                      speculative_mode="three_level_gpu", speculative_draft_model_path=str(tmp_path),
                      speculative_max_loops=3, speculative_depth=2, speculative_submit_tokens=8,
                      speculative_prefetch=prefetch, moe_cache_scope="per-layer-buffered",
                      speculative_graph=graph, max_running_req=1, attention_backend="triton",
                      max_seq_len_override=32)
    worker = replace(replace(args, gpu_assigned=("test-gpu",)), tp_info=DistributedInfo(0, 1))
    assert worker.speculative_algorithm == method and worker.decode_rows_per_req == 8
    assert worker.speculative_graph == (graph or "eager")
    enabled = method == "mtp" if prefetch is None else prefetch
    assert worker.speculative_prefetch is enabled
    assert worker.speculative_prefetch_top_k == (3 if enabled else None)
    if graph == "full":
        concurrent = replace(worker, max_running_req=8)
        assert concurrent.max_running_req == 8 and concurrent.decode_rows_per_req == 8
        with pytest.raises(ValueError, match="triton"):
            replace(concurrent, attention_backend="flashinfer")
    if method == "eagle3":
        with pytest.raises(ValueError, match="Gemma MTP"):
            replace(worker, speculative_graph="full")
