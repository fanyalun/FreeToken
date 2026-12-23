"""Batched Gemma MTP. A scheduler tick advances at most one provisional round."""
from __future__ import annotations

from copy import copy

import torch

from freetoken.core import Batch
from freetoken.engine.sample import make_device_tensor


def _row_mask(counts, width, device):
    lengths = make_device_tensor(counts, torch.int32, device)
    return (torch.arange(width, device=device) < lengths[:, None]).flatten()


def narrow_verify(batch, backend):
    """Keep the scheduler's full reservation for rollback, but launch only the chosen width."""
    width = max(batch.speculative_draft_counts) + 1
    if width == batch.rows_per_req:
        return batch
    view = copy(batch)
    view.rows_per_req = width
    view.reqs = view.padded_reqs = [copy(r) for r in batch.reqs]
    for r in view.reqs:
        r.device_len = r.cached_len + width
    for name in ("input_ids", "positions", "out_loc", "speculative_row_mask"):
        rows = getattr(batch, name).view(batch.size, -1)
        setattr(view, name, rows[:, :width].flatten())
    backend.prepare_metadata(view)
    return view


class GemmaWindow:
    """Own only the uncommitted suffix. Full rewrites it before the normal verify drain."""

    def __init__(self, runner, batch, eos_ids):
        self.runner = runner
        self.batch = batch
        self.eos_ids = eos_ids
        self.round = 0
        self.counts = [0] * batch.size
        self.rounds = [0] * batch.size
        # Leave the final output position for Full's correction or bonus token.
        self.limits = [min(runner.k, r.max_device_len - r.cached_len - 2) for r in batch.reqs]
        self.routes = None
        experts = runner.experts
        if experts is not None:
            self.routes = experts.hint_history.new_full(
                (experts.cache.num_layers, batch.size, batch.rows_per_req, experts.top_k), -1)

    def discard(self, req):
        # Aborts arrive between ticks. Compact every tensor in the same UID order
        # before the table row can be assigned to an unrelated prompt.
        batch = self.batch
        i = batch.reqs.index(req)
        indices = [j for j in range(batch.size) if j != i]
        keep = make_device_tensor(indices, torch.long, self.runner.device)
        for name in ("input_ids", "positions", "out_loc"):
            values = getattr(batch, name).view(batch.size, -1)
            setattr(batch, name, values.index_select(0, keep).flatten())
        batch.active_table_idx = batch.active_table_idx.index_select(0, keep)
        batch.reqs = batch.padded_reqs = [batch.reqs[j] for j in indices]
        self.counts.pop(i)
        self.rounds.pop(i)
        self.limits.pop(i)
        if self.routes is not None:
            self.routes = self.routes.index_select(1, keep)

    def _queue_prefix(self):
        experts = self.runner.experts
        experts.refs.zero_()
        experts.queue_preverify_prefix(self.routes.flatten(1, 2), self.batch.rows_per_req)

    def advance(self):
        """Return True if another round is possible after polling for new work."""
        runner, batch = self.runner, self.batch
        cfg, proposer, experts = runner.config, runner.proposer, runner.experts
        active = [i for i, n in enumerate(self.counts) if n < self.limits[i]]
        if not active:
            return False
        tokens = batch.input_ids.view(batch.size, -1)
        offsets = [self.counts[i] for i in active]
        starts = [batch.reqs[i].cached_len + self.counts[i] for i in active]
        rooms = [self.limits[i] - self.counts[i] for i in active]
        rows = make_device_tensor(active, torch.long, runner.device)
        anchors = tokens[rows, make_device_tensor(offsets, torch.long, runner.device)]
        tables = batch.active_table_idx.index_select(0, rows)
        # The same projection shape for all active requests, bounded by each
        # reserved suffix. A short output allowance never expands a reservation.
        depth = min(cfg.speculative_depth, runner.k - max(offsets))
        if experts is not None and self.round:
            self._queue_prefix()
            if experts.gap_capacity > 1:
                experts.queue.copy_(experts.prefix_queue)
                experts._plan_gap()
                experts.gap_planned = True
                experts.finish_loop(True)
        draft = proposer.chains(tables, starts, anchors, depth)
        if experts is not None:
            experts.join_gap()
        self.round += 1
        if cfg.speculative_skip_last_preverify and self.round == cfg.speculative_max_loops:
            p_min = getattr(proposer, "draft_p_min", None)
            evict = getattr(proposer, "evict", None)
            if evict is not None:
                draft, scores = draft
                rooms = evict.select(scores, rooms, batch.size)
            elif p_min is not None:
                # Fixed-width assistant graphs retain only the confident prefix.
                draft, scores = draft
                lengths = (scores >= p_min).cumprod(1).sum(1).tolist()
                rooms = [min(room, length) for room, length in zip(rooms, lengths)]
            for j, i in enumerate(active):
                n = min(depth, rooms[j])
                tokens[i, offsets[j]+1:offsets[j]+1+n] = draft[j, :n]
                self.counts[i] += n
            return False

        if getattr(runner, "_gemma_graphs", None) is not None:
            # Pre can overwrite the assistant graph pool before the draft comparison.
            draft = draft.clone()
        width = depth + 1
        views = []
        for i, start in zip(active, starts):
            view = copy(batch.reqs[i])
            view.cached_len, view.device_len = start, start + width
            views.append(view)
        inner = Batch(views, "verify", rows_per_req=width)
        inner.padded_reqs = views
        inner.active_table_idx = tables
        inner.input_ids = torch.cat((anchors[:, None], draft.to(anchors.dtype)), dim=1).flatten()
        base = make_device_tensor(starts, torch.int32, runner.device)
        positions = base[:, None] + torch.arange(width, dtype=torch.int32, device=runner.device)
        inner.positions = positions.flatten()
        inner.out_loc = runner.engine.page_table[tables[:, None], positions.long()].flatten()
        inner.preverify_top_h = cfg.speculative_preverify_top_h
        inner.speculative_row_mask = _row_mask(rooms, width, runner.device)
        inner.features = proposer.feature_sink(inner)
        runner.engine.attn_backend.prepare_metadata(inner)
        policy = getattr(runner, "trispec", None)
        if policy is not None and self.round == 1:
            # No retained prefixes exist in the first round.
            inner.preverify_prefix_routes = None
            inner.defer_preverify_prefetch = True
        logits = runner._target_logits(inner, first=self.round == 1)
        predicted = logits.argmax(-1).view(len(active), width)
        proposer.materialize(inner)

        # One host read for the whole round. A matching draft contributes one
        # position, and the first disagreement contributes the corrected token.
        accepted = (draft == predicted[:, :-1]).cumprod(1).sum(1)
        take = (accepted + 1).minimum(make_device_tensor(rooms, torch.long, runner.device))
        stop = torch.zeros_like(predicted, dtype=torch.bool)
        for token in self.eos_ids:
            stop |= predicted == token
        first_eos = torch.where(stop, torch.arange(1, width + 1, device=runner.device), width + 1).amin(1)
        if policy is None:
            decisions = torch.stack((take, first_eos), dim=1).tolist()
        else:
            best = logits.view(len(active), width, -1).topk(2, dim=-1).values.float()
            visible = take.minimum(first_eos)
            unused = torch.arange(width, device=runner.device)[None, :] >= visible[:, None]
            gaps = (best[..., 0] - best[..., 1]).masked_fill(unused, float("inf"))
            decisions = torch.stack((take, first_eos, gaps.amin(1)), dim=1).tolist()
        for j, i in enumerate(active):
            self.rounds[i] += 1
            n, eos = map(int, decisions[j][:2])
            if policy is not None and decisions[j][2] < policy.margin:
                self.limits[i] = offsets[j] + n
            if eos <= n and not batch.reqs[i].sampling_params.ignore_eos:
                n = eos
                self.limits[i] = offsets[j] + n
            start = offsets[j]
            tokens[i, start+1:start+1+n] = predicted[j, :n]
            if experts is not None:
                self.routes[:, i, start:start+n].copy_(experts.hint_history[0, :, j*width:j*width+n])
            self.counts[i] += n
        return self.round < cfg.speculative_max_loops and any(
            n < limit for n, limit in zip(self.counts, self.limits))

    def finish(self):
        batch = self.batch
        if getattr(self.runner, "observe_two_level", None) is not None:
            self.runner.observe_two_level(dict(old=[r.uid for r in batch.reqs], proposed=list(self.counts)))
        batch.speculative_draft_counts = self.counts
        batch.speculative_row_mask = _row_mask([n + 1 for n in self.counts], batch.rows_per_req, self.runner.device)
        if self.runner.experts is not None:
            self._queue_prefix()
            self.runner.experts.set_phase("verify")
        # Inner forwards can replace the attention plan. An abort can also
        # change the surviving batch's size and page-table rows.
        self.runner.engine.attn_backend.prepare_metadata(batch)


class GemmaOnlineRuntime:
    trispec = None
    def __init__(self, runner):
        self.runner = runner
        self.window = self.item = None

    def _reset(self):
        if self.runner.experts is not None:
            self.runner.experts.close(abort=True)
        self.runner._proposal = None
        self.window = self.item = None

    def release(self, scheduler, req):
        if self.window is None or req not in self.window.batch.reqs:
            return
        scheduler.cache_manager.rollback_tail(req, req.cached_len, req.device_len)
        req.device_len = req.cached_len + 1
        if self.window.batch.size == 1:
            self._reset()
        else:
            self.window.discard(req)

    def step(self, scheduler):
        try:
            self._step(scheduler)
        except BaseException:
            self._reset()
            raise

    def _step(self, scheduler):
        defer = (self.trispec is not None and self.trispec.defer_prefill
                 and (self.window is not None or scheduler.decode_manager.runnable))
        prefill = None if defer else scheduler.prefill_manager.schedule_next_batch(scheduler.prefill_budget)
        prompt_item = None
        if self.window is None and scheduler.decode_manager.runnable:
            self.item = scheduler._prepare_batch(scheduler.decode_manager.schedule_next_batch())
            scheduler._bind_input(self.item)
            self.runner.begin_experts()
            self.window = GemmaWindow(self.runner, self.item.batch, scheduler.eos_token_ids)
        if self.window is not None:
            if prefill is None and self.window.advance():
                return
            if defer:
                prefill = scheduler.prefill_manager.schedule_next_batch(scheduler.prefill_budget)
            item = self.item
            if self.trispec is not None:
                self.trispec.window(item.batch.reqs, self.window.rounds, self.window.counts, prefill)
                if self.trispec.share_prefill and prefill is not None:
                    prompt_item = scheduler._prepare_batch(prefill)
                    scheduler._bind_input(prompt_item)
                    prefill.features = self.runner.feature_sink(prefill)
                    item.batch.joint_prefill = prefill
            self.window.finish()
            output = self.runner.verify_step(item.batch, item.sample_args)
            self.window = self.item = None
            scheduler._process_last_data((item, output))
        if prefill is not None:
            item = prompt_item if prompt_item is not None else scheduler._prepare_batch(prefill)
            scheduler._report_prompt_admissions(prefill)
            scheduler._process_last_data((item, scheduler._forward(item)))
