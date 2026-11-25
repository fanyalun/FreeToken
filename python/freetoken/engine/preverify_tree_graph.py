"""Maximum-width graph forwards shared by all Pre-Verify tree topologies."""

from copy import copy
from dataclasses import dataclass

import torch

from freetoken.attention.linear import FLAMetadata
from freetoken.core import Batch
from freetoken.scheduler.mm import decode_mrope_positions
from freetoken.spec.mtp.tree_graph import TreeAttention, TreeVerifyCapture


@dataclass
class _Forward:
    batch: Batch
    attention: object
    mask: torch.Tensor
    paths: torch.Tensor | None = None
    depths: torch.Tensor | None = None
    slots: torch.Tensor | None = None
    hidden: torch.Tensor | None = None
    hints: torch.Tensor | None = None
    graph: object = None
    output: object = None
    commit: object = None


class _TreeCommit:
    def __init__(self, owner, state, bs, width):
        self.owner, self.state = owner, state
        self.paths = torch.zeros(bs, width, dtype=torch.long, device=owner.engine.device)
        self.graph = None

    def stage_commit(self, paths):
        if self.graph is None:
            # This stages scratch only; canonical replay still uses the accepted count.
            self.state.stage_commit(self.paths)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.owner.engine.stream, pool=self.owner.pool):
                self.state.stage_commit(self.paths)
            self.owner.pool = self.graph.pool()
            self.owner.record("graph_captures", "tree_commit")
        self.paths.zero_()
        self.paths[:paths.shape[0]].copy_(paths)
        self.graph.replay()
        self.owner.record("graph_replays", "tree_commit")


class PreverifyTreeGraphs:
    def __init__(self, runtime):
        self.runtime, self.engine, self.runner = runtime, runtime.engine, runtime.runner
        self.width = runtime.limit
        self.entries, self.pool = {}, None

    def bucket(self, count):
        maximum = self.engine.config.max_running_req
        if not 1 <= count <= maximum:
            raise ValueError("Pre-Verify tree graph batch exceeds its initialized capacity")
        return min(1 << (count - 1).bit_length(), maximum)

    def record(self, name, phase):
        counters = getattr(self.runner, name)
        counters[phase] = counters.get(phase, 0) + 1

    def capture(self, entry, phase, forward):
        with self.engine.model.forward_host_ctx(entry.batch, True):
            forward()
            entry.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(entry.graph, stream=self.engine.stream, pool=self.pool):
                entry.output = forward()
            self.pool = entry.graph.pool()
        self.record("graph_captures", phase)

    def target(self, reqs, windows, trees, *, preverify, hints=None):
        from .preverify_tree import PreverifyTop2

        engine, width = self.engine, self.width
        bs, phase = self.bucket(len(reqs)), "preverify" if preverify else "verify"
        key = phase, bs
        if key not in self.entries:
            views = [copy(engine.dummy_req) for _ in range(bs)]
            batch = Batch(views, "verify", rows_per_req=width)
            batch.padded_reqs = views
            batch.input_ids = torch.zeros(bs * width, dtype=torch.int32, device=engine.device)
            batch.three_level_runtime, batch.online_spec_stage = True, phase
            batch.speculative_reference_math = engine.config.speculative_reference_math
            batch.speculative_row_mask = torch.zeros(bs * width, dtype=torch.bool, device=engine.device)
            attention = TreeVerifyCapture(engine, batch, width - 1, row_mask=batch.speculative_row_mask)
            if engine.config.model_config.model_is_mrope:
                batch.mrope_positions = torch.zeros(3, bs * width, dtype=torch.int32, device=engine.device)
            if engine.linear_state_pool is not None:
                batch.fla_metadata = FLAMetadata(torch.arange(bs + 1, dtype=torch.int32,
                    device=engine.device) * width, attention.cache_indices,
                    verify_scratch=engine.linear_state_pool.verify_scratch)
            entry = _Forward(batch, attention, batch.speculative_row_mask,
                hints=torch.zeros_like(self.runtime.coordinator.experts.refs) if not preverify else None)

            def forward():
                if entry.hints is not None:
                    self.runtime.coordinator.experts.refs.copy_(entry.hints)
                return self.runner._target(batch, preverify=preverify, top2=preverify)

            self.capture(entry, phase, forward)
            if attention.state is not None and not preverify:
                entry.commit = _TreeCommit(self, attention.state, bs, width)
            self.entries[key] = entry
        entry = self.entries[key]
        views = [copy(r) for r in reqs]
        for view, window in zip(views, windows):
            view.cached_len = window.start
        entry.batch.input_ids.zero_()
        entry.batch.input_ids[:len(reqs) * width].copy_(torch.cat([t.verify_inputs() for t in trees]))
        entry.mask.zero_()
        for i, window in enumerate(windows):
            entry.mask[i * width:i * width + len(window.nodes)].fill_(True)
        entry.attention.stage(views, trees)
        if entry.batch.mrope_positions is not None:
            entry.batch.mrope_positions.copy_(decode_mrope_positions(
                entry.batch.positions, entry.attention.attention.params[:, 2]))
        if entry.hints is not None:
            entry.hints.copy_(hints)
        with engine.model.forward_host_ctx(entry.batch, True):
            entry.graph.replay()
        self.record("graph_replays", phase)
        predicted, hidden = entry.output
        size = len(reqs) * width
        # Later stages reuse the graph pool while callers retain these rows.
        if preverify:
            predicted = PreverifyTop2(*(t[:size].clone() for t in
                (predicted.token_ids, predicted.margin, predicted.log_probs)))
        else:
            predicted = predicted[:size].clone()
        return predicted, hidden[:size].clone(), entry.commit

    def mtp(self, events, phase):
        engine, width = self.engine, self.width
        bs = self.bucket((len(events) + width - 1) // width)
        rows = bs * width
        key = "mtp", bs
        if key not in self.entries:
            attention = TreeAttention(engine, rows, 1, width)
            batch = attention.batch([engine.dummy_req] * rows, mrope=engine.config.model_config.model_is_mrope)
            batch.phase = "decode"
            batch.three_level_runtime, batch.online_spec_stage = True, "draft"
            batch.speculative_reference_math = engine.config.speculative_reference_math
            batch.input_ids = torch.zeros(rows, dtype=torch.int32, device=engine.device)
            batch.speculative_row_mask = torch.zeros(rows, dtype=torch.bool, device=engine.device)
            entry = _Forward(batch, attention, batch.speculative_row_mask,
                paths=torch.zeros(rows, 1, width, dtype=torch.long, device=engine.device),
                depths=torch.zeros(rows, 1, dtype=torch.long, device=engine.device),
                slots=torch.zeros(rows, 1, dtype=torch.long, device=engine.device),
                hidden=torch.zeros(rows, engine.config.model_config.hidden_size,
                                   dtype=engine.dtype, device=engine.device))
            attention.stage(entry.paths, entry.depths, entry.slots, entry.mask)

            def forward():
                with engine.ctx.forward_batch(batch):
                    value = engine.mtp.forward(batch.input_ids, entry.hidden)
                    logits_hidden, hidden = value if isinstance(value, tuple) else (value, value)
                    return engine.mtp.map_tokens(engine.mtp.greedy(logits_hidden)).to(torch.int32), hidden

            self.capture(entry, "mtp", forward)
            self.entries[key] = entry
        entry = self.entries[key]
        views = []
        for req, start, path, depth, slot, token, previous in events:
            view = copy(req)
            view.cached_len = start
            views.append(view)
        entry.attention.set_requests(views)
        entry.batch.input_ids.zero_()
        entry.batch.input_ids[:len(events)].copy_(torch.cat([e[5].reshape(1) for e in events]))
        entry.hidden.zero_()
        entry.hidden[:len(events)].copy_(torch.cat([e[6] for e in events]))
        paths = [e[2] + [0] * (width - len(e[2])) for e in events]
        paths += [[0] * width] * (rows - len(events))
        entry.paths.copy_(torch.tensor(paths, dtype=torch.long, pin_memory=True).view_as(entry.paths), non_blocking=True)
        meta = torch.tensor([[e[3] for e in events] + [0] * (rows - len(events)),
                             [e[4] for e in events] + [0] * (rows - len(events))],
                            dtype=torch.long, pin_memory=True)
        entry.depths.copy_(meta[0].view_as(entry.depths), non_blocking=True)
        entry.slots.copy_(meta[1].view_as(entry.slots), non_blocking=True)
        entry.mask.zero_()
        entry.mask[:len(events)].fill_(True)
        entry.attention.stage(entry.paths, entry.depths, entry.slots, entry.mask)
        if entry.batch.mrope_positions is not None:
            entry.batch.mrope_positions.copy_(decode_mrope_positions(entry.batch.positions, entry.attention.params[:, 2]))
        with engine.model.forward_host_ctx(entry.batch, True):
            entry.graph.replay()
        self.record("graph_replays", phase)
        return tuple(t[:len(events)].clone() for t in entry.output)

    def close(self):
        self.entries.clear()
        self.pool = None
