"""Fixed-width MTP trees; request slots and ancestry change between replays."""

import torch
import triton
import triton.language as tl

from freetoken.attention.linear import gdn_slot
from freetoken.attention.triton import TritonMetadata
from freetoken.core import Batch
from freetoken.engine.speculative_tree import TreeProposal, build_mtp_trees
from freetoken.spec.proposer import SpecProposal


@triton.jit
def _gather_tree(request_meta, table, paths, indptr, indices, out_loc, slots,
                 TABLE_STRIDE: tl.constexpr, WIDTH: tl.constexpr, SPAN: tl.constexpr,
                 DUMMY: tl.constexpr, DUMMY_ROW: tl.constexpr,
                 SCRATCH: tl.constexpr, SCRATCH_WIDTH: tl.constexpr, BLOCK: tl.constexpr,
                 row_mask=None, ROW_SLOTS: tl.constexpr = False):
    row = tl.program_id(0)
    req, node = row // WIDTH, row % WIDTH
    table_row = tl.load(request_meta + req * 4)
    start = tl.load(request_meta + req * 4 + 1)
    active = table_row != DUMMY_ROW
    if row_mask is not None:
        active &= tl.load(row_mask + row)
    begin, end = tl.load(indptr + row), tl.load(indptr + row + 1)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    valid = col < end - begin
    prefix = col < start
    ancestor = tl.load(paths + row * SPAN + col - start, valid & ~prefix & active, 0)
    if SCRATCH:
        tail = DUMMY + 1 + req * SCRATCH_WIDTH + ancestor
        loc = tl.load(table + table_row * TABLE_STRIDE + col, valid & prefix & active, DUMMY)
        loc = tl.where(prefix, loc, tail)
    else:
        pos = tl.where(prefix, col, start + ancestor)
        loc = tl.load(table + table_row * TABLE_STRIDE + pos, valid & active, DUMMY)
    tl.store(indices + begin + col, tl.where(active, loc, DUMMY), valid)
    if tl.program_id(1) == 0:
        slot = tl.load(slots + (row if ROW_SLOTS else node))
        if SCRATCH:
            out = DUMMY + 1 + req * SCRATCH_WIDTH + slot
        else:
            out = tl.load(table + table_row * TABLE_STRIDE + start + slot, active, DUMMY)
        tl.store(out_loc + row, tl.where(active, out, DUMMY))


class TreeAttention:
    def __init__(self, ctx, bs, width, span, *, scratch_width=0):
        self.ctx, self.bs, self.width, self.span = ctx, bs, width, span
        self.scratch_width = scratch_width
        device = ctx.device
        dummy = ctx.dummy_req
        # table row, committed prefix length, mrope delta, GDN slot
        self.params = torch.tensor([[dummy.table_idx, 0, 0, gdn_slot(dummy)]] * bs,
                                   dtype=torch.int32, device=device)
        self.positions = torch.zeros(bs * width, dtype=torch.int32, device=device)
        self.out_loc = torch.full_like(self.positions, ctx.num_pages)
        self.capacity = ctx.page_table.shape[1] + span
        cu = torch.arange(bs * width + 1, dtype=torch.int32, device=device)
        self.metadata = TritonMetadata(cu, torch.zeros_like(cu),
            torch.empty(bs * width * self.capacity, dtype=torch.int32, device=device),
            cu[:-1], self.positions, True, self.positions, 1)

    def set_requests(self, reqs):
        dummy = self.ctx.dummy_req
        values = [[r.table_idx, r.cached_len, getattr(r, "mrope_delta", 0), gdn_slot(r)] for r in reqs]
        values += [[dummy.table_idx, 0, 0, gdn_slot(dummy)]] * (self.bs - len(reqs))
        self.params.copy_(torch.tensor(values, dtype=torch.int32, pin_memory=True), non_blocking=True)

    def stage(self, paths, depths, slots, row_mask=None):
        active = self.params[:, :1] != self.ctx.dummy_req.table_idx
        if row_mask is not None:
            active = active & row_mask.view(self.bs, self.width)
        self.positions.copy_(torch.where(active, self.params[:, 1:2] + depths, 0).flatten())
        self.metadata.indptr[1:] = (self.positions + 1).cumsum(0)
        _gather_tree[(self.bs * self.width, triton.cdiv(self.capacity, 256))](
            self.params, self.ctx.page_table, paths, self.metadata.indptr, self.metadata.indices,
            self.out_loc, slots, self.ctx.page_table.shape[1], self.width, self.span,
            self.ctx.num_pages, self.ctx.dummy_req.table_idx, bool(self.scratch_width),
            self.scratch_width, 256, row_mask, slots.ndim == 2)

    def batch(self, reqs, *, mrope=False):
        batch = Batch(reqs=reqs, phase="verify", rows_per_req=self.width)
        batch.padded_reqs = reqs
        batch.positions, batch.out_loc = self.positions, self.out_loc
        batch.attn_metadata = self.metadata
        if mrope:
            batch.mrope_positions = torch.zeros(3, self.bs * self.width, dtype=torch.int32, device=self.ctx.device)
        return batch


class TreeDraftGraphs:
    def __init__(self, proposer, bs_list, pool):
        self.p, self.entries, self.graphs = proposer, {}, {}
        ctx = proposer.ctx
        for bs in sorted(bs_list, reverse=True):
            attention = TreeAttention(ctx, bs, proposer.topk, proposer.depth,
                                      scratch_width=proposer.scratch_per_req)
            anchors = torch.zeros(bs, dtype=torch.int32, device=ctx.device)
            hidden = torch.zeros(bs, proposer.relay.hidden.shape[-1], dtype=proposer.dtype, device=ctx.device)
            batch = attention.batch([ctx.dummy_req] * bs, mrope=proposer.mrope)

            def forward(ids, previous, paths, depths, slots):
                attention.stage(torch.stack(paths), torch.stack(depths), slots)
                batch.input_ids = ids
                if batch.mrope_positions is not None:
                    batch.mrope_positions.copy_((attention.positions.view(bs, -1)
                        + attention.params[:, 2:3]).flatten().expand(3, -1))
                return proposer._forward(batch, proposer.chain_backend,
                                         proposer.draft.embed_tokens.forward(ids), previous)

            def run():
                return build_mtp_trees(anchors, hidden, proposer.depth, proposer.topk, proposer.k + 1,
                    lambda h: proposer.lm_head.logits(proposer.draft.head_input(h)),
                    lambda t: t if proposer.hot_ids is None else proposer.hot_ids[t], forward)

            run()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool, stream=ctx.stream):
                trees = run()
                outputs = tuple(torch.stack([getattr(t, field) for t in trees])
                                for field in ("anchor", "tokens", "parents", "paths", "depths"))
            if pool is None:
                pool = graph.pool()
            self.graphs[bs] = graph
            # Replays write to the batch's preallocated mRoPE buffer.
            self.entries[bs] = attention, anchors, hidden, outputs, batch

    def replay(self, reqs, rows, pending):
        bs = len(reqs)
        padded = next((n for n in sorted(self.graphs) if n >= bs), None)
        if padded is None:
            return None
        attention, anchors, hidden, outputs, _ = self.entries[padded]
        attention.set_requests(reqs)
        anchors.zero_()
        anchors[:bs].copy_(pending)
        hidden.zero_()
        hidden[:bs].copy_(self.p.relay.hidden[rows])
        self.graphs[padded].replay()
        # Verify and reconcile reuse the graph pool before sampling reads these nodes.
        outputs = tuple(t[:bs].clone() for t in outputs)
        trees = tuple(TreeProposal(*(t[i] for t in outputs)) for i in range(bs))
        return SpecProposal(outputs[1], trees=trees)


class TreeVerifyCapture:
    def __init__(self, engine, batch, depth, *, row_mask=None):
        from .tree import _BatchedTreeState

        bs, width, device = batch.size, batch.rows_per_req, engine.device
        self.attention = TreeAttention(engine, bs, width, depth + 1)
        self.row_mask = row_mask
        self.paths = torch.full((bs, width, depth + 1), -1, dtype=torch.long, device=device)
        self.paths[:, :, 0] = 0
        self.depths = torch.zeros(bs, width, dtype=torch.long, device=device)
        self.parents = torch.zeros(bs, width, dtype=torch.long, device=device)
        self.slots = torch.arange(width, device=device)
        self.cache_indices = torch.full((bs,), gdn_slot(engine.dummy_req), dtype=torch.int32, device=device)
        trees = [TreeProposal(torch.zeros((), dtype=torch.int32, device=device),
                             torch.zeros(width - 1, dtype=torch.int32, device=device), self.parents[i],
                             self.paths[i], self.depths[i]) for i in range(bs)]
        self.state = (_BatchedTreeState(engine.linear_state_pool, batch.reqs, trees,
                                       cache_indices=self.cache_indices)
                      if engine.linear_state_pool is not None else None)
        if self.state is not None:
            for i, state in enumerate(self.state.states):
                state.parents = self.parents[i:i + 1]
        batch.attn_metadata = self.attention.metadata
        batch.positions, batch.out_loc = self.attention.positions, self.attention.out_loc
        batch.gdn_verify_state = self.state
        self.stage([], [])

    def stage(self, reqs, trees):
        self.attention.set_requests(reqs)
        self.paths.fill_(-1)
        self.paths[:, :, 0] = 0
        self.depths.zero_()
        if trees:
            self.paths[:len(trees)].copy_(torch.stack([t.paths for t in trees]))
            self.depths[:len(trees)].copy_(torch.stack([t.depths for t in trees]))
        self.cache_indices.copy_(self.attention.params[:, 3])
        self.attention.stage(self.paths, self.depths, self.slots, self.row_mask)
        self.parents.copy_(self.paths.gather(2, (self.depths - 1).clamp_min(0)[:, :, None]).squeeze(-1))
