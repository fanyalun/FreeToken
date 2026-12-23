"""Gemma assistant chains and target stage graphs for the paged scheduler."""
from __future__ import annotations

from copy import copy

import torch

from freetoken.engine.graph import GraphCaptureBuffer
from freetoken.engine.sample import draft_confidence
from .evict import confidence as evict_confidence


class GemmaGraphWorkspace:
    """Serial target and assistant passes share a graph pool. Keep live outputs outside it."""

    def __init__(self, engine, pool):
        self.pool = pool
        self.max_bs = engine.config.max_running_req
        self.max_rows = self.max_bs * engine.config.decode_rows_per_req
        self.inputs = {}
        self.outputs = None
        self.layer_input = None
        self.hits = None

    def inputs_for(self, engine, width, bs):
        if width not in self.inputs:
            backend = copy(engine.attn_backend)
            backend.init_capture_graph(engine.page_table.shape[1], list(range(1, self.max_bs + 1)),
                                       rows_per_req=width)
            buf = GraphCaptureBuffer.init(self.max_bs, engine.device, 0, rows_per_req=width)
            mask = torch.empty(self.max_bs * width, device=engine.device, dtype=torch.bool)
            self.inputs[width] = buf, backend, mask
        buf, backend, mask = self.inputs[width]
        return buf, backend, mask[:bs * width]

    def save(self, logits, hidden):
        if self.outputs is None:
            self.outputs = tuple(t.new_empty((self.max_rows, *t.shape[1:])) for t in (logits, hidden))
        n = logits.shape[0]
        out, features = self.outputs
        out[:n].copy_(logits)
        features[:n].copy_(hidden)
        return out[:n], features[:n]


class GemmaVerifyGraph:
    replays = 0

    def __init__(self, engine, width, bs, workspace):
        self.workspace = workspace
        self.buffer, self.backend, self.mask = workspace.inputs_for(engine, width, bs)
        self.graph = None
        self.layers = {}

    def prepare(self, batch):
        self.buffer.copy_from(batch)
        self.backend.prepare_for_replay(batch)
        self.mask.copy_(batch.speculative_row_mask)

    def forward(self, engine, batch):
        self.prepare(batch)
        if self.graph is None:
            fixed = copy(batch)
            self.buffer.set_batch(fixed)
            fixed.speculative_row_mask = self.mask

            def run():
                logits = engine.forward_logits(fixed)
                return self.workspace.save(logits, fixed.features.rows.pop(None))

            # Execute this window exactly once. Capturing records GPU work without running it.
            self.logits, self.hidden = run()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=engine.stream, pool=self.workspace.pool):
                run()
            self.graph = graph
        else:
            self.graph.replay()
            self.replays += 1
        batch.features.final_hidden(self.hidden)
        return self.logits

    def paired(self, engine, ctrl, batch):
        from freetoken.engine.shared_prefill import paired_forward

        self.prepare(batch)
        fixed = copy(batch)
        self.buffer.set_batch(fixed)
        fixed.speculative_row_mask = self.mask
        replay = bool(self.layers)
        result = paired_forward(engine, ctrl, fixed, batch.joint_prefill, qwen=False, verify_graph=self)
        ctrl.retire_verify()
        self.replays += int(replay)
        return result

    def layer(self, layer, pair, model, batch):
        # Keep Full's activation live across variable-length prompt layers.
        # Include the embedding in the first graph and the output head in the last.
        from freetoken.models.blocks import embed_input_ids

        li = pair.layer.layer_id
        ws = self.workspace
        if ws.hits is None:
            ws.hits = torch.empty_like(pair.hits)
        ws.hits.copy_(pair.hits)
        pair.hits = ws.hits
        if li in self.layers:
            graph, pair.next_layer, pair.ctrl.verify_inflight = self.layers[li]
            graph.replay()
            return

        def run():
            if li == 0:
                x = embed_input_ids(model.model.embed_tokens, batch.input_ids, batch)
                if ws.layer_input is None:
                    ws.layer_input = x.new_empty((ws.max_rows, x.shape[-1]))
            else:
                x = ws.layer_input[:batch.input_ids.numel()]
            y = layer.forward(x)
            if li + 1 == pair.ctrl.cache.num_layers:
                logits = model.project(model.model.norm.forward(y))
                self.logits, self.hidden = ws.save(logits, batch.features.rows.pop(None))
            else:
                ws.layer_input[:y.shape[0]].copy_(y)

        graph = torch.cuda.CUDAGraph()
        inflight = pair.ctrl.verify_inflight
        run()
        pair.ctrl.verify_inflight = inflight
        pair.next_layer = None
        with torch.cuda.graph(graph, stream=pair.ctrl.stream, pool=ws.pool):
            run()
        self.layers[li] = graph, pair.next_layer, pair.ctrl.verify_inflight


def draft_chain(proposer, rows, lengths, pending, depth, indices):
    """One shared KV snapshot per request, at a fixed position for the entire chain."""
    bs = rows.numel()
    # Left alignment of the padding makes the last window the live SWA tail for
    # every length. Never gather stale page-table entries, even behind a mask.
    columns = lengths[:, None] - indices.numel() + indices
    slots = proposer.ctx.page_table[rows[:, None], columns.clamp_min(0)].long()
    hidden = proposer.hidden.index_select(0, slots[:, -1]).unsqueeze(1)
    kv = proposer.shared_kv(slots)
    mask = hidden.new_zeros(columns.shape).masked_fill_(columns < 0, -torch.inf)[:, None, None, :]
    masks = {"full_attention": mask, "sliding_attention": mask[..., -proposer.window:]}
    token = pending
    draft = proposer.draft
    result = []
    evict = getattr(proposer, "evict", None)
    scores = [] if evict is not None or getattr(proposer, "draft_p_min", None) is not None else None
    for _ in range(depth):
        x = proposer.embed.forward(token).reshape(bs, 1, -1)
        x = draft.pre_projection(torch.cat((x, hidden), dim=-1))
        out = draft.model(inputs_embeds=x, attention_mask=masks, position_ids=lengths[:, None],
                          shared_kv_states=kv, use_cache=False)
        if draft.config.use_ordered_embeddings:
            logits = draft.masked_embedding(out.last_hidden_state, draft.lm_head.weight)
        else:
            logits = draft.lm_head(out.last_hidden_state)
        token = logits.reshape(bs, -1).argmax(dim=-1)
        if scores is not None:
            score = evict_confidence if evict is not None else draft_confidence
            scores.append(score(logits.reshape(bs, -1)))
        result.append(token)
        hidden = draft.post_projection(out.last_hidden_state)
    tokens = torch.stack(result, dim=1)
    return tokens if scores is None else (tokens, torch.stack(scores, dim=1))


class GemmaDraftGraph:
    def __init__(self, proposer, bs=1):
        device = proposer.device
        self.row = torch.empty(bs, device=device, dtype=torch.long)
        self.length = torch.empty_like(self.row)
        self.token = torch.empty_like(self.row)
        capacity = min(proposer.ctx.page_table.shape[1], proposer.window)
        self.indices = torch.arange(capacity, device=device)
        self.graph = None

    def _chain(self, proposer, depth):
        return draft_chain(proposer, self.row, self.length, self.token, depth, self.indices)

    def forward(self, proposer, rows, starts, pending, depth):
        self.row.copy_(rows)
        self.length.copy_(starts)
        self.token.copy_(pending)
        if self.graph is None:
            initial = self._chain(proposer, depth)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=getattr(proposer, "trispec_pool", None), stream=proposer.ctx.stream):
                self.output = self._chain(proposer, depth)
            self.graph = graph
            return initial
        self.graph.replay()
        return self.output
