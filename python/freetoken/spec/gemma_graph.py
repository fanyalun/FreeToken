"""BS1 Gemma verification with the paged scheduler and GPU expert controller."""
from __future__ import annotations

from copy import copy

import torch

from freetoken.engine.graph import GraphCaptureBuffer


class GemmaVerifyGraph:
    def __init__(self, engine, width, full):
        self.buffer = GraphCaptureBuffer.init(1, engine.device, 0, rows_per_req=width)
        # Each width owns its query offsets, SWA page-table snapshot and split scratch.
        self.backend = copy(engine.attn_backend)
        self.backend.init_capture_graph(engine.page_table.shape[1], [1], rows_per_req=width)
        self.mask = torch.empty(width, device=engine.device, dtype=torch.bool) if full else None
        self.graph = None

    def forward(self, engine, batch):
        self.buffer.copy_from(batch)
        self.backend.prepare_for_replay(batch)
        if self.mask is not None:
            # Fixed GEMM shapes, but neither expert loads nor eviction for the padded suffix.
            n = batch.speculative_draft_counts[0] + 1
            self.mask[:n].fill_(True)
            self.mask[n:].fill_(False)
        if self.graph is None:
            fixed = copy(batch)
            self.buffer.set_batch(fixed)
            fixed.speculative_row_mask = self.mask
            # The first real forward warms up JITs. Capture records but must not replay
            # that request twice, or the expert cache and counters advance twice.
            initial = engine.forward_logits(fixed)
            hidden = fixed.features.rows[None]
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=engine.stream):
                self.logits = engine.forward_logits(fixed)
                self.hidden = fixed.features.rows[None]
            self.graph = graph
            batch.features.final_hidden(hidden)
            return initial
        self.graph.replay()
        batch.features.final_hidden(self.hidden)
        return self.logits


class GemmaDraftGraph:
    """Reuse one target KV snapshot for every step in a short assistant chain."""

    def __init__(self, proposer):
        device = proposer.device
        self.row = torch.empty(1, device=device, dtype=torch.long)
        self.length = torch.empty(1, device=device, dtype=torch.long)
        self.token = torch.empty(1, device=device, dtype=torch.long)
        capacity = min(proposer.ctx.page_table.shape[1], proposer.window)
        self.indices = torch.arange(capacity, device=device)
        self.graph = None

    def _chain(self, proposer, depth):
        # Clamp padded indices before gathering. Unallocated slots can hold stale
        # mappings or NaNs, which a zero attention weight alone would not remove.
        columns = self.indices.minimum(self.length - 1)
        slots = proposer.ctx.page_table[self.row, columns].long()
        hidden = proposer.hidden.index_select(0, slots[-1:]).unsqueeze(0)
        kv = proposer.shared_kv(slots)
        mask = hidden.new_zeros(self.indices.shape).masked_fill_(self.indices >= self.length, -torch.inf)
        masks = dict.fromkeys(kv, mask.view(1, 1, 1, -1))
        token = self.token
        draft = proposer.draft
        result = []
        for _ in range(depth):
            x = proposer.embed.forward(token).reshape(1, 1, -1)
            x = draft.pre_projection(torch.cat((x, hidden), dim=-1))
            out = draft.model(inputs_embeds=x, attention_mask=masks, position_ids=self.length.view(1, 1),
                              shared_kv_states=kv, use_cache=False)
            token = draft.lm_head(out.last_hidden_state).reshape(1, -1).argmax(dim=-1)
            result.append(token)
            hidden = draft.post_projection(out.last_hidden_state)
        return torch.cat(result)

    def forward(self, proposer, row, start, pending, depth):
        self.row.fill_(row)
        self.length.fill_(start)
        self.token.copy_(pending)
        if self.graph is None:
            initial = self._chain(proposer, depth)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=proposer.ctx.stream):
                self.output = self._chain(proposer, depth)
            self.graph = graph
            return initial
        self.graph.replay()
        return self.output
