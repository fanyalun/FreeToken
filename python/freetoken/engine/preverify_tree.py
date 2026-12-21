"""Three-level trees whose branches are chosen by Pre-Verify, not Draft."""

from copy import copy
from collections import OrderedDict
from dataclasses import dataclass

import torch

from freetoken.attention.linear import build_fla_metadata, gdn_slot
from freetoken.core import Batch
from freetoken.scheduler.mm import decode_mrope_positions
from .speculative_tree import TreeProposal, tree_attention_metadata, tree_paths


@dataclass(frozen=True)
class PreverifyTop2:
    token_ids: torch.Tensor
    margin: torch.Tensor
    log_probs: torch.Tensor

    def rows(self):
        return torch.cat((self.token_ids.double(), self.margin[:, None].double(),
                          self.log_probs.double()), dim=1).cpu().tolist()


@dataclass(frozen=True)
class MarginNode:
    token: int
    parent: int
    depth: int
    score: float = 0.0
    source: int = -1
    prediction: tuple | None = None


class PreverifyTreeWindow:
    def __init__(self, anchor, start, limit, remaining, threshold=0.5, eos_ids=()):
        if limit < 2 or remaining < 1:
            raise ValueError("a Pre-Verify tree needs at least two slots and positive remaining output")
        self.start, self.limit, self.remaining = start, limit, remaining
        self.threshold, self.eos_ids = threshold, frozenset(eos_ids)
        self.nodes = [MarginNode(anchor, -1, 0)]
        self.primary = 0
        self.loops = []
        self.mtp_hidden, self.seeds = {}, {}
        self.routes = None
        self.drafted = 0
        self.secondary_draft_rows = 0
        self.pruned_for_draft = 0
        self.parent_sources = []

    def path(self, node):
        result = []
        while node >= 0:
            result.append(node)
            node = self.nodes[node].parent
        return result[::-1]

    def leaves(self):
        parents = {n.parent for n in self.nodes}
        leaves = [i for i in range(len(self.nodes)) if i not in parents]
        return sorted(leaves, key=lambda i: (i != self.primary, -self.nodes[i].score, i))

    def can_extend(self, node):
        return self.nodes[node].depth < self.remaining - 1 and self.nodes[node].token not in self.eos_ids

    def append_draft(self, parent, token):
        if len(self.nodes) >= self.limit or not self.can_extend(parent):
            raise ValueError("Draft exceeds the tree or output budget")
        node = self.nodes[parent]
        self.nodes.append(MarginNode(token, parent, node.depth + 1, node.score))
        index = len(self.nodes) - 1
        if parent == self.primary:
            self.primary = index
        else:
            self.secondary_draft_rows += 1
        self.drafted += 1
        return index

    def prepare_draft(self):
        keep = set(self.path(self.primary))
        for leaf in self.leaves():
            candidate = keep | set(self.path(leaf))
            parents = {self.nodes[i].parent for i in candidate}
            growing = sum(self.can_extend(i) for i in candidate if i not in parents)
            if len(candidate) + growing <= self.limit:
                keep = candidate
        selected = sorted(keep)
        remap = {old: new for new, old in enumerate(selected)}
        self.pruned_for_draft += len(self.nodes) - len(selected)
        self.nodes = [MarginNode(self.nodes[i].token, remap.get(self.nodes[i].parent, -1),
                                self.nodes[i].depth, self.nodes[i].score, self.nodes[i].source,
                                self.nodes[i].prediction)
                      for i in selected]
        self.primary = remap[self.primary]
        self.mtp_hidden = {remap[i]: h for i, h in self.mtp_hidden.items() if i in remap}
        self.seeds = {remap[i]: h for i, h in self.seeds.items() if i in remap}
        if self.routes is not None:
            routes = torch.full_like(self.routes, -1)
            routes[:, :len(selected)].copy_(self.routes[:, selected])
            self.routes = routes
        return selected

    def select(self, rows):
        if len(rows) != len(self.nodes):
            raise ValueError("Pre-Verify needs one top-two prediction per tree node")
        children = {(node.parent, node.token): i for i, node in enumerate(self.nodes) if i}
        candidates = [MarginNode(self.nodes[0].token, -1, 0, source=0,
                                  prediction=self.nodes[0].prediction or tuple(rows[0]))]
        primary = [True]
        forks = 0
        cursor = 0
        while cursor < len(candidates):
            node = candidates[cursor]
            if (node.source >= 0 and node.depth < self.remaining - 1
                    and node.token not in self.eos_ids):
                first, second, margin, lp1, lp2 = node.prediction
                ranks = 2 if margin < self.threshold else 1
                if self.nodes[node.source].prediction is None:
                    forks += ranks - 1
                for rank, (token, log_probability) in enumerate(((first, lp1), (second, lp2))[:ranks]):
                    token = int(token)
                    source = children.get((node.source, token), -1)
                    prediction = (self.nodes[source].prediction or tuple(rows[source])) if source >= 0 else None
                    candidates.append(MarginNode(token, cursor, node.depth + 1,
                        node.score + log_probability, source, prediction))
                    primary.append(primary[cursor] and rank == 0)
            cursor += 1
        protected = [i for i, main in enumerate(primary) if main][:self.limit]
        others = sorted((i for i in range(len(candidates)) if not primary[i]),
                        key=lambda i: (-candidates[i].score, i))
        selected = sorted(protected + others[:self.limit - len(protected)])
        remap = {old: new for new, old in enumerate(selected)}
        self.parent_sources = [candidates[candidates[i].parent].source for i in selected[1:]]
        self.nodes = [MarginNode(candidates[i].token, remap.get(candidates[i].parent, -1),
                                candidates[i].depth, candidates[i].score, candidates[i].source,
                                candidates[i].prediction)
                      for i in selected]
        self.primary = remap[protected[-1]]
        self.mtp_hidden.clear()
        self.seeds.clear()
        self.loops.append(dict(branch_points=forks, retained_nodes=len(selected),
                               pruned_nodes=len(candidates) - len(selected), leaves=len(self.leaves())))

    def proposal(self, device, width):
        tokens = torch.tensor([n.token for n in self.nodes] + [0] * (width - len(self.nodes)),
                              dtype=torch.int32, device=device)
        parents = torch.tensor([n.parent for n in self.nodes] + [-1] * (width - len(self.nodes)),
                               dtype=torch.long, device=device)
        paths, depths = tree_paths(parents, self.limit - 1)
        paths[len(self.nodes):, :1].zero_()
        return TreeProposal(tokens[0], tokens[1:], parents, paths, depths)

    def done(self, loops):
        node = self.nodes[self.primary]
        return (len(self.loops) >= loops or node.depth >= min(self.remaining, self.limit) - 1
                or node.token in self.eos_ids)

    def metrics(self):
        return dict(tree_strategy="preverify_margin", loop_count=len(self.loops),
                    tree_nodes=len(self.nodes), branch_points=sum(r.get("branch_points", 0) for r in self.loops),
                    draft_rows=self.drafted, secondary_draft_rows=self.secondary_draft_rows,
                    pruned_for_draft=self.pruned_for_draft, loops=list(self.loops))


class PreverifyTreeRuntime:
    def __init__(self, coordinator):
        self.coordinator, self.runner, self.engine = coordinator, coordinator.runner, coordinator.engine
        self.limit = self.engine.config.speculative_num_draft_tokens
        self.epoch = 0
        self.last_windows = OrderedDict()
        self.graphs = None
        if getattr(self.runner, "use_graph", False):
            from .preverify_tree_graph import PreverifyTreeGraphs

            self.graphs = PreverifyTreeGraphs(self)

    def close(self):
        if self.graphs is not None:
            self.graphs.close()

    def window(self, anchor, start, remaining, hidden, seed, eos_ids):
        window = PreverifyTreeWindow(int(anchor.item()), start, self.limit, remaining,
            self.engine.config.speculative_preverify_branch_threshold, eos_ids)
        window.mtp_hidden[0], window.seeds[0] = hidden, seed
        return window

    def _mtp(self, events, phase):
        if self.graphs is not None:
            return self.graphs.mtp(events, phase)
        engine, device = self.engine, self.engine.device
        views, prefixes, locations, paths, depths, outputs = [], [], [], [], [], []
        for req, start, path, depth, slot, token, previous in events:
            view = copy(req)
            view.cached_len, view.device_len = start + depth, start + depth + 1
            views.append(view)
            table = engine.page_table[req.table_idx]
            prefixes.append(table[:start])
            locations.append(table[start:])
            paths.append(torch.tensor([path], dtype=torch.long, device=device))
            depths.append(torch.tensor([depth], dtype=torch.long, device=device))
            outputs.append(table[start + slot:start + slot + 1])
        batch = Batch(views, "decode", rows_per_req=1)
        batch.padded_reqs = views
        batch.three_level_runtime, batch.online_spec_stage = True, phase
        batch.speculative_reference_math = engine.config.speculative_reference_math
        batch.input_ids = torch.cat([event[5].reshape(1) for event in events]).to(torch.int32)
        batch.attn_metadata = tree_attention_metadata(prefixes, locations, paths, depths)
        batch.positions, batch.out_loc = batch.attn_metadata.q_positions, torch.cat(outputs)
        if engine.config.model_config.model_is_mrope:
            deltas = torch.tensor([r.mrope_delta for r in views], dtype=torch.int32, device=device)
            batch.mrope_positions = decode_mrope_positions(batch.positions, deltas)
        with engine.ctx.forward_batch(batch), engine.model.forward_host_ctx(batch, False):
            value = engine.mtp.forward(batch.input_ids, torch.cat([event[6] for event in events]))
            logits_hidden, hidden = value if isinstance(value, tuple) else (value, value)
            seeds = engine.mtp.map_tokens(engine.mtp.greedy(logits_hidden)).to(torch.int32)
        return seeds, hidden

    def draft(self, reqs, windows):
        for req, window in zip(reqs, windows):
            selected = window.prepare_draft()
            table = self.engine.page_table[req.table_idx]
            source = table[window.start + torch.tensor(selected, device=table.device)].long()
            target = table[window.start:window.start + len(selected)].long()
            kv = self.engine.kv_cache._kv_buffer[:, -1:]
            kv[:, :, target] = kv.index_select(2, source)
        active = [window.leaves() for window in windows]
        for step in range(self.engine.config.speculative_depth):
            choices, tokens = [], []
            for i, (window, leaves) in enumerate(zip(windows, active)):
                room = window.limit - len(window.nodes)
                for node in [n for n in leaves if window.can_extend(n)][:room]:
                    choices.append((i, node))
                    tokens.append(window.seeds[node].reshape(1))
            if not choices:
                break
            ids = torch.cat(tokens)
            next_active = [[] for _ in windows]
            events, owners = [], []
            for (i, parent), token, value in zip(choices, ids.split(1), ids.cpu().tolist()):
                window = windows[i]
                node = window.append_draft(parent, value)
                next_active[i].append(node)
                if step < self.engine.config.speculative_depth - 1 and window.can_extend(node):
                    events.append((reqs[i], window.start, window.path(node)[1:],
                        window.nodes[node].depth - 1, node, token, window.mtp_hidden[parent]))
                    owners.append((i, node))
            if events:
                seeds, hidden = self._mtp(events, "draft")
                for j, (i, node) in enumerate(owners):
                    windows[i].seeds[node] = seeds[j:j + 1].clone()
                    windows[i].mtp_hidden[node] = hidden[j:j + 1].clone()
            active = next_active

    def _target(self, reqs, windows, *, preverify):
        from freetoken.kvcache.linear_state_pool import LinearVerifyScratch
        from freetoken.spec.mtp.tree import _BatchedTreeState

        engine, pool, device = self.engine, self.engine.linear_state_pool, self.engine.device
        if pool is not None and pool.verify_scratch is None:
            pool.verify_scratch = LinearVerifyScratch(pool, engine.config.max_running_req, self.limit)
        width = self.limit
        trees = [w.proposal(device, width) for w in windows]
        if self.graphs is None:
            views, locations, prefixes = [], [], []
            for req, window in zip(reqs, windows):
                view = copy(req)
                view.cached_len, view.device_len = window.start, window.start + width
                views.append(view)
                table = engine.page_table[req.table_idx]
                loc = table[window.start:window.start + width].clone()
                loc[len(window.nodes):].fill_(engine.num_pages)
                locations.append(loc)
                prefixes.append(table[:window.start])
            batch = Batch(views, "verify", rows_per_req=width)
            batch.padded_reqs = views
            batch.three_level_runtime = True
            batch.online_spec_stage = "preverify" if preverify else "verify"
            batch.speculative_reference_math = engine.config.speculative_reference_math
            batch.speculative_row_mask = torch.tensor([j < len(w.nodes) for w in windows for j in range(width)],
                                                     dtype=torch.bool, device=device)
            batch.input_ids = torch.cat([t.verify_inputs() for t in trees])
            batch.attn_metadata = tree_attention_metadata(prefixes, locations,
                                                         [t.paths for t in trees], [t.depths for t in trees])
            batch.positions, batch.out_loc = batch.attn_metadata.q_positions, torch.cat(locations)
            if engine.config.model_config.model_is_mrope:
                deltas = torch.tensor([r.mrope_delta for r in views], dtype=torch.int32, device=device)
                batch.mrope_positions = decode_mrope_positions(batch.positions, deltas)
            batch.fla_metadata = build_fla_metadata(batch, device, pool) if pool is not None else None
            state = _BatchedTreeState(pool, views, trees) if pool is not None else None
            batch.gdn_verify_state = state
        experts = self.coordinator.experts
        self.epoch += 1
        experts.begin(self.epoch)
        experts.set_phase("preverify" if preverify else "verify")
        experts.retain_routes = not preverify
        experts.loop_count, experts.verify_rows = 0, len(reqs) * width
        refs = None
        if getattr(experts, "buffered", False):
            retained = [w.routes for w in windows if w.routes is not None]
            if retained:
                queue = experts.prefix_queue if preverify and experts.prefetch else experts.queue
                experts.queue_gap_routes(torch.cat(retained, dim=1), width, queue=queue)
            refs = experts.refs.clone() if not preverify and self.graphs is not None else None
        elif not preverify:
            refs = torch.zeros_like(experts.refs).view(experts.cache.num_layers, -1)
            for window in windows:
                if window.routes is not None:
                    ids = window.routes.flatten(1)
                    refs.scatter_add_(1, ids.clamp_min(0).long(), (ids >= 0).to(refs.dtype))
            experts.refs.copy_(refs.view_as(experts.refs))
        try:
            if self.graphs is not None:
                predicted, hidden, state = self.graphs.target(reqs, windows, trees,
                    preverify=preverify, hints=refs.view_as(experts.refs) if refs is not None else None)
            else:
                with engine.model.forward_host_ctx(batch, False):
                    predicted, hidden = self.runner._target(batch, preverify=preverify, top2=preverify)
            experts.check_error()
            history = experts.hint_history if getattr(experts, "buffered", False) else experts.history
            routes = history[0, :, :len(reqs) * width].clone() if preverify else None
        finally:
            experts.close()
        return trees, predicted, hidden.view(len(reqs), width, -1), state, routes

    def preverify(self, reqs, windows):
        roots = [(w.mtp_hidden[0], w.seeds[0]) for w in windows]
        trees, predicted, hidden, state, routes = self._target(reqs, windows, preverify=True)
        width = trees[0].parents.numel()
        rows = predicted.rows()
        events, owners = [], []
        for i, (req, window) in enumerate(zip(reqs, windows)):
            window.select(rows[i * width:i * width + len(window.nodes)])
            window.routes = torch.full((routes.shape[0], window.limit, routes.shape[-1]), -1,
                                       dtype=routes.dtype, device=routes.device)
            for node, data in enumerate(window.nodes):
                if data.source >= 0:
                    window.routes[:, node].copy_(routes[:, i * width + data.source])
            window.mtp_hidden[0], window.seeds[0] = roots[i]
            for node, source in enumerate(window.parent_sources, 1):
                events.append((req, window.start, window.path(node)[1:], window.nodes[node].depth - 1,
                    node, hidden.new_tensor([window.nodes[node].token], dtype=torch.int32),
                    hidden[i, source:source + 1]))
                owners.append((i, node))
        if events:
            seeds, draft_hidden = self._mtp(events, "reconcile")
            for j, (i, node) in enumerate(owners):
                windows[i].seeds[node] = seeds[j:j + 1].clone()
                windows[i].mtp_hidden[node] = draft_hidden[j:j + 1].clone()

    def verify(self, reqs, windows, eos_ids):
        from .speculative_tree import accept_batched_trees

        trees, predicted, hidden, state, _ = self._target(reqs, windows, preverify=False)
        width = trees[0].parents.numel()
        result = accept_batched_trees(self.engine, reqs, trees, predicted.view(len(reqs), width), hidden,
            state, [w.start for w in windows], [w.remaining for w in windows], eos_ids)
        tokens, hidden, output, counts, accepted, terminal, paths = result
        pool = self.engine.linear_state_pool
        if pool is not None:
            pool.verify_scratch.commit(pool, [gdn_slot(r) for r in reqs], counts)
        experts = self.coordinator.experts
        if getattr(experts, "buffered", False):
            experts.commit_heat(counts, width, paths)
        events, owners = [], []
        for i, (req, window, count, ended) in enumerate(zip(reqs, windows, counts, terminal)):
            if ended:
                continue
            for row in range(count):
                events.append((req, window.start, list(range(row + 1)), row, row,
                               tokens[i, row:row + 1], hidden[i, row:row + 1]))
                owners.append((i, row == count - 1))
        seeds = {}
        if events:
            next_tokens, draft_hidden = self._mtp(events, "reconcile")
            for j, (i, last) in enumerate(owners):
                if last:
                    seeds[i] = next_tokens[j:j + 1].clone(), draft_hidden[j:j + 1].clone()
        for i, (req, window, count) in enumerate(zip(reqs, windows, counts)):
            previous = self.last_windows.pop(req.uid, {})
            metrics = window.metrics()
            metrics["request_branch_points"] = previous.get("request_branch_points", 0) + metrics["branch_points"]
            metrics["request_secondary_draft_rows"] = (previous.get("request_secondary_draft_rows", 0)
                                                       + metrics["secondary_draft_rows"])
            primary = window.path(window.primary)
            selected = paths[i, :count].cpu().tolist()
            metrics["full_verify_secondary"] = any(a != b for a, b in zip(selected, primary))
            self.last_windows[req.uid] = metrics
        while len(self.last_windows) > max(16, 2 * self.engine.config.max_running_req):
            self.last_windows.popitem(last=False)
        return output, counts, accepted, seeds

    def online_decode(self, runtime, scheduler, reqs, mixed):
        windows = []
        for req in reqs:
            state = runtime.requests[req.uid]
            if state.margin_window is None:
                eos = () if req.sampling_params.ignore_eos else scheduler.eos_token_ids
                state.margin_window = self.window(state.anchor, state.frontier.target_valid_len,
                    req.max_device_len - req.input_ids.numel(), state.hidden, state.seed, eos)
            window = state.margin_window
            runtime._reserve_req(scheduler, req, window.start + self.limit)
            windows.append(window)
        mixed = mixed or any(w.done(self.engine.config.speculative_max_loops) for w in windows)
        tail = self.engine.config.speculative_skip_last_preverify and any(
            len(w.loops) == self.engine.config.speculative_max_loops - 1 for w in windows)
        if not mixed:
            self.draft(reqs, windows)
            if tail:
                for window in windows:
                    window.loops.append(dict(draft_only=True, retained_nodes=len(window.nodes)))
            else:
                self.preverify(reqs, windows)
        if not (mixed or tail or any(w.done(self.engine.config.speculative_max_loops) for w in windows)):
            return {}
        output, counts, accepted, seeds = self.verify(reqs, windows, scheduler.eos_token_ids)
        result = {}
        for i, (req, window, tokens, count, matched) in enumerate(zip(reqs, windows, output, counts, accepted)):
            state = runtime.requests[req.uid]
            state.frontier.target_valid_len += count
            state.frontier.draft_valid_len = state.frontier.target_valid_len
            state.frontier.allocated_len = state.reserved
            state.anchor = torch.tensor(tokens[-1:], dtype=torch.int32, device=self.engine.device)
            if i in seeds:
                state.seed, state.hidden = seeds[i]
            state.margin_window = None
            result[req.uid] = tokens, len(window.nodes) - 1, matched
        return result

    def offline_step(self, anchor, remaining, eos_ids, cancelled):
        runner = self.runner
        req = runner._req(runner.frontier.target_valid_len, runner.frontier.target_valid_len + 1)
        window = self.window(anchor, runner.frontier.target_valid_len, remaining,
                             runner.last_draft_hidden, runner.next_draft, eos_ids)
        end = runner._reserve(window.start + self.limit)
        runner.frontier.allocated_len = end
        while not window.done(self.engine.config.speculative_max_loops) and not cancelled():
            self.draft([req], [window])
            if (self.engine.config.speculative_skip_last_preverify
                    and len(window.loops) == self.engine.config.speculative_max_loops - 1):
                window.loops.append(dict(draft_only=True, retained_nodes=len(window.nodes)))
                break
            self.preverify([req], [window])
        if cancelled():
            return [], anchor, dict(cancelled=True)
        output, counts, accepted, seeds = self.verify([req], [window], eos_ids)
        count = counts[0]
        if 0 in seeds:
            runner.next_draft, runner.last_draft_hidden = seeds[0]
        runner.frontier.target_valid_len += count
        runner.frontier.draft_valid_len = runner.frontier.target_valid_len
        runner.frontier.check()
        runner.anchor_buffer.copy_(torch.tensor(output[0][-1:], dtype=torch.int32, device=self.engine.device))
        runner.last_event = runner.reader_event
        runner.last_event.record(self.engine.stream)
        row = dict(window.metrics(), drafted=len(window.nodes) - 1, accepted=accepted[0],
                   returned=count, submit_rows=len(window.nodes))
        return output[0], runner.anchor_buffer, row
