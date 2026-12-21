from __future__ import annotations

from types import SimpleNamespace

import torch

from freetoken.moe.speculative_cache import SpeculativeExpertCache
from .candidate_runner import CandidateRunner
from .speculative import Proposal, SpeculativeFrontier, VerifyResult
from .speculative_window import SpeculativeWindow, WindowBudget


def route_metrics(records, loops, experts, valid_rows=None):
    predicted, actual, predicted_union, actual_union = {}, {}, set(), set()
    for record in records:
        li = record["layer"]
        if record["phase"] == "preverify":
            loop = loops[record["loop"]]
            for index, ids in enumerate(record["ids"][:loop["returned"]]):
                predicted[li, loop["offset"] + index] = set(ids)
        else:
            for index, ids in enumerate(record["ids"]):
                actual[li, index] = set(ids)
    matched, denominator, unknown = 0, 0, 0
    valid_matches, valid_compared = 0, 0
    by_loop = [{"matches": 0, "compared": 0} for _ in loops]
    for key, ids in actual.items():
        li, _ = key
        actual_union.update(li * experts + expert for expert in ids)
        if key in predicted:
            matched += len(ids & predicted[key])
            denominator += len(ids)
            if valid_rows is None or key[1] < valid_rows:
                valid_matches += len(ids & predicted[key])
                valid_compared += len(ids)
            for number, loop in enumerate(loops):
                if loop["offset"] <= key[1] < loop["offset"] + loop["returned"]:
                    by_loop[number]["matches"] += len(ids & predicted[key])
                    by_loop[number]["compared"] += len(ids)
                    break
        else:
            unknown += len(ids)
    for (li, _), ids in predicted.items():
        predicted_union.update(li * experts + expert for expert in ids)
    overlap = len(predicted_union & actual_union)
    return {"route_matches": matched, "route_compared": denominator, "routes_without_prediction": unknown,
            "route_recall": matched / denominator if denominator else None,
            "accepted_input_route_matches": valid_matches, "accepted_input_route_compared": valid_compared,
            "by_loop": by_loop,
            "predicted_unique_experts": len(predicted_union), "target_unique_experts": len(actual_union),
            "expert_intersection": overlap,
            "expert_precision": overlap / len(predicted_union) if predicted_union else None,
            "expert_recall": overlap / len(actual_union) if actual_union else None}


class ThreeLevelCoordinator:
    def __init__(self, runner):
        if runner.active or getattr(runner, "coarse_graphs", None) is not None:
            raise RuntimeError("coordinator replacement requires an idle runner without captured coarse/full graphs")
        self.runner, self.engine = runner, runner.engine
        self.candidate_runner = CandidateRunner(runner)
        engine = self.engine
        cache = engine.moe_offload_cache
        resident = getattr(engine.config, "moe_strategy", "offload") == "fused"
        if (cache is None and not resident) or engine.mtp is None or runner.reference_ar:
            raise ValueError("three-level decoding requires a Draft and a resident or offload expert backend")
        mc = engine.config.model_config
        from freetoken.moe.preverify_policy import PreverifyPolicy
        policy = PreverifyPolicy.from_config(engine.config, layers=mc.num_moe_layers,
                                             model_path=getattr(engine.config, "model_path", ""))
        if resident:
            from freetoken.moe.speculative_resident import ResidentExpertController
            cache = SimpleNamespace(cache_size=mc.num_moe_layers * mc.num_experts,
                                    num_experts=mc.num_experts)
        hybrid = getattr(engine.config, "moe_strategy", "offload") == "hybrid" and engine.config.speculative_expert_scheduler == "gpu"
        hybrid_phases = tuple(engine.config.speculative_hybrid_phases) if hybrid else ()
        self.draft_width = runner.draft_width
        coarse = getattr(engine.config, "speculative_graph_implementation", "reference") in ("coarse", "full")
        self.budget = WindowBudget.resolve(cache.cache_size, mc.num_moe_layers, mc.num_experts_per_tok,
                                           cache.num_experts, min(engine.config.speculative_submit_tokens or
                                               engine.config.speculative_max_output_tokens,
                                               engine.config.speculative_max_output_tokens),
                                           engine.config.speculative_max_loops, engine.config.speculative_mtp_depth,
                                           skip_last_preverify=engine.config.speculative_skip_last_preverify,
                                           cpu_fallback=resident or "preverify" in hybrid_phases,
                                           runtime_admission=(not resident
                                               and getattr(engine.config, "speculative_expert_scheduler", "host") == "gpu"
                                               and getattr(engine.config, "speculative_execution_implementation", "reference") == "optimized"))
        self.inner_width, self.outer_width = self.budget.reachable_widths(engine.config.speculative_mtp_depth)
        margin_tree = engine.config.speculative_tree_strategy == "preverify_margin"
        if margin_tree:
            self.inner_width = self.outer_width = engine.config.speculative_num_draft_tokens
        batch_factor = engine.config.max_running_req if runner.online else 1
        if coarse and max(self.draft_width, self.budget.submit_rows) > engine.max_seq_len:
            raise ValueError("speculative graph width exceeds context capacity")
        if resident:
            self.experts = ResidentExpertController(engine, policy, audit=engine.config.speculative_audit,
                                                     max_rows=self.outer_width)
        elif getattr(engine.config, "speculative_expert_scheduler", "host") == "gpu":
            from freetoken.moe.speculative_gpu import GPUExpertCache
            self.experts = GPUExpertCache.from_engine(engine,
                max_loops=self.budget.max_loops, max_rows=batch_factor * self.outer_width,
                inner_rows=batch_factor * max(1, self.inner_width, runner.tree.budget if runner.tree else 0), use_graph=runner.use_graph,
                preverify_policy=policy)
        else:
            self.experts = SpeculativeExpertCache(cache, engine.stream,
                prefetch=engine.config.speculative_prefetch, use_graph=runner.use_graph,
                audit=engine.config.speculative_audit,
                layer_quota=engine.config.speculative_prefetch_layer_experts,
                gap_capacity=engine.config.speculative_prefetch_gap_capacity,
                preverify_policy=policy)
        if getattr(self.experts, "optimize_admission", False):
            self.experts.eos_mask = runner.eos_mask
        if hybrid_phases:
            self.experts.prepare_hybrid()
        self.verify_prefetch_signature = self._verify_prefetch_signature()
        self.compact_control = getattr(self.experts, "compact_control", False)
        self.private_pool = None if runner.online or margin_tree else runner.state_adapter.private_pool()
        runner.max_verify_width = self.outer_width
        self.private_states = {}
        if not coarse and not runner.online and not margin_tree:
            workspace = runner._gdn_workspace(runner.max_verify_width, runner.state_adapter.layers)
            self.private_states = runner.state_adapter.states(max(1, self.inner_width),
                pool=self.private_pool, private=True, workspace=workspace)
        device = engine.device
        self.inputs = torch.empty(runner.max_verify_width, dtype=torch.int32, device=device)
        self.first_anchor = torch.empty(1, dtype=torch.int32, device=device)
        self.current = torch.empty_like(self.first_anchor)
        self.candidates = torch.empty(self.budget.candidates, dtype=torch.int32, device=device)
        self.candidate_host = torch.empty(self.budget.candidates, dtype=torch.int32,
                                          pin_memory=device.type == "cuda")
        self.epoch = 0
        self.margin_tree = None
        if margin_tree:
            from .preverify_tree import PreverifyTreeRuntime

            self.margin_tree = PreverifyTreeRuntime(self)


    def _verify_prefetch_signature(self):
        c = self.engine.config
        fixed_prefetch = (getattr(c, "speculative_graph_implementation", "reference") != "reference"
                          or getattr(c, "speculative_verify_prefetch_layer_experts", 0)
                          or any(getattr(c, "speculative_verify_prefetch_layer_quotas", None) or ())
                          or getattr(self.experts, "verify_prefetch_enabled", False))
        # Reference GPU forwards key their graphs by prefetch; host admission is eager.
        prefetch = (getattr(c, "speculative_prefetch", True), getattr(self.experts, "prefetch", True))
        return (getattr(c, "speculative_verify_prefetch_layer_experts", 0),
                tuple(getattr(c, "speculative_verify_prefetch_layer_quotas", None) or ()),
                getattr(c, "speculative_prefetch_cutoff", None),
                getattr(self.experts, "prefetch_cutoff", None),
                prefetch if fixed_prefetch else None,
                getattr(self.experts, "verify_layer_quotas", None),
                getattr(self.experts, "verify_prefetch_enabled", False),
                tuple(getattr(c, "speculative_hybrid_phases", ())),
                getattr(c, "moe_hybrid_max_fetch", -1),
                getattr(self.experts, "hybrid_phases", ()), getattr(self.experts, "hybrid_max_fetch", -1),
                getattr(self.experts, "hybrid_fetch_fraction", ()))

    def _forward(self, inputs, start, state):
        if getattr(self.experts, "auto_gap", False) and not torch.cuda.is_current_stream_capturing():
            self.experts.update_gap_budget(self.runner.prefetch_timings.window(
                self.inner_width, max(0, self.engine.config.speculative_depth - 1)))
        if self._verify_prefetch_signature() != self.verify_prefetch_signature:
            raise RuntimeError("verify prefetch configuration changed; rebuild the idle runner")
        runner = self.runner
        if getattr(self.experts, "gpu_schedule", False):
            phase = f"three_level_{self.experts.phase}_{int(self.experts.prefetch)}"
            if self.compact_control:
                phase += "_compact"
            phase += f"_{self.experts.implementation}_{id(self)}"
            return self.candidate_runner.forward(inputs, start, state, experts=self.experts,
                phase=phase, check_error=not self.compact_control)
        # Host route admission splits the target forward; only expert compute is graphed.
        batch = runner._batch(inputs, start, state=state)
        runner.graph_fallbacks["target_host_schedule"] = runner.graph_fallbacks.get("target_host_schedule", 0) + 1
        profile = getattr(self.experts, "profiler", None)
        if profile is not None and self.experts.phase == "preverify":
            profile.verify_start(self.experts.loop, len(inputs), self.engine.stream)
        with self.engine.model.forward_host_ctx(batch, False):
            result = runner._target(batch, preverify=self.experts.phase == "preverify")
        if profile is not None and self.experts.phase == "preverify":
            profile.verify_end(self.experts.loop, len(inputs), self.engine.stream)
        return result

    def _candidate_tokens(self, candidates, anchor):
        if getattr(self.experts, "stage_candidates", False):
            return self.experts.candidate_buffer[:len(candidates)]
        for row, token in enumerate(candidates):
            self.candidate_host[row] = token
        self.candidates[:len(candidates)].copy_(self.candidate_host[:len(candidates)], non_blocking=True)
        return self.candidates[:len(candidates)]

    def step(self, anchor, remaining, eos_ids, cancelled):
        if self.margin_tree is not None:
            return self.margin_tree.offline_step(anchor, remaining, eos_ids, cancelled)
        runner, engine = self.runner, self.engine
        coarse = getattr(runner, "coarse_graphs", None)
        if coarse is not None:
            coarse.seed.copy_(runner.next_draft)
            coarse.seed_hidden.copy_(runner.last_draft_hidden)
        exact = runner.frontier
        start = exact.target_valid_len
        self.epoch += 1
        window = SpeculativeWindow(self.epoch, start, min(self.budget.candidates, remaining - 1),
                                   skip_last_preverify=self.budget.skip_last_preverify)
        private = SpeculativeFrontier(exact.page_size, start, start, exact.allocated_len)
        self.first_anchor.copy_(anchor)
        self.current.copy_(anchor)
        first_anchor, current = self.first_anchor, self.current
        self.experts.begin(self.epoch)
        row = None
        completed = False
        graph_start = self.experts.graph_replays
        flush_reason = "output_or_submit_limit"
        cache_conflict = False
        depth = engine.config.speculative_mtp_depth
        width = window.next_width(depth, remaining)
        capacity = (dict(protected_experts=0, blocked_slots=0, available_slots=self.budget.cache_slots)
                    if self.compact_control else self.experts.ledger.capacity())
        stop_reason = (None if window.tail_count(depth, self.budget.max_loops) else
                       self.budget.before_loop(0, capacity["protected_experts"], width, capacity["blocked_slots"]))
        initial_admission = {**capacity, "verify_rows": width, "required_slots": width * self.budget.routes_per_row,
                             "stop_reason": stop_reason}
        try:
            while width > 0 and not stop_reason and not cancelled():
                tail_count = window.tail_count(depth, self.budget.max_loops)
                if tail_count:
                    window.append_tail(tail_count)
                    flush_reason = ("loop_limit" if len(window.loops) == self.budget.max_loops - 1
                                    else "output_or_submit_limit")
                    if coarse is None:
                        runner.frontier = private
                        proposal = self.candidate_runner.prepare(current, tail_count + 1, tree=False)
                        offset = window.tail_draft["offset"]
                        self.candidates[offset:offset + tail_count].copy_(proposal.tokens)
                        private.in_flight = False
                        private.check()
                    break
                if not window.loops:
                    runner.state_adapter.fork(self.private_pool)
                previous_experts = capacity["protected_experts"]
                runner.frontier = private
                if coarse is None:
                    proposal = self.candidate_runner.prepare(current, width)
                    if runner.tree is None:
                        inputs = self.inputs[:width]
                        inputs[:1].copy_(proposal.anchor)
                        inputs[1:].copy_(proposal.tokens)
                    else:
                        inputs = proposal.verify_inputs()
                else:
                    end = runner._reserve(private.reserve_end(width))
                    private.begin(end, width)
                self.experts.input_offset = len(window.candidates)
                self.experts.set_phase("preverify", len(window.loops))
                if coarse is None:
                    tokens, hidden, commit = self.candidate_runner.verify(proposal, inputs,
                        forward=self._forward, state=self.private_states[width], remaining=width, eos_ids=eos_ids)
                else:
                    tokens, hidden, commit, control = coarse.body(current, inner=True,
                        start=private.target_valid_len, rows=width, loop=len(window.loops),
                        candidates=len(window.candidates), limit=window.candidate_limit, remaining=remaining)
                if self.compact_control:
                    if coarse is None:
                        control = self.experts.read_control(tokens, commit, loop=len(window.loops),
                            candidates=len(window.candidates), candidate_limit=window.candidate_limit,
                            remaining=remaining, depth=engine.config.speculative_mtp_depth)
                    if control[4] == 3:
                        cache_conflict = True
                        flush_reason = "cache_conflict"
                        private.in_flight = False
                        private.check()
                        break
                    count, accepted = control[:2]
                    drained = control[8:]
                    # Invalid forwards must never update private or canonical GDN state.
                    if coarse is None:
                        self.private_states[width].commit(commit.input_count)
                else:
                    self.private_states[width].commit(commit.input_count)
                    drained = torch.cat((tokens, commit.input_count.reshape(1), commit.accepted_drafts.reshape(1),
                                         commit.terminal.reshape(1))).tolist()
                    count, accepted = drained[-3:-1]
                    self.experts.decide(len(window.loops), count)
                tree_rows = proposal.tokens.numel() + 1 if coarse is None else width
                loop = {"drafted": tree_rows - 1, "accepted": accepted,
                        "accepted_before_stop": min(accepted, count - 1),
                        "previous_unique_experts": previous_experts, "verify_rows": tree_rows,
                        "blocked_slots": capacity["blocked_slots"],
                        "worst_case_experts": previous_experts + tree_rows * self.budget.routes_per_row}
                window.append(drained[:count], loop)
                if self.compact_control:
                    width = control[5]
                    capacity = dict(protected_experts=control[6], blocked_slots=control[7],
                                    available_slots=self.budget.cache_slots - control[6] - control[7])
                    stop_reason = (None, "loop_limit", "cache_pressure")[control[4]]
                    cache_conflict |= getattr(self.experts, "last_cache_conflict", False)
                else:
                    width = window.next_width(engine.config.speculative_mtp_depth, remaining)
                    capacity = self.experts.ledger.capacity()
                    stop_reason = self.budget.before_loop(len(window.loops), capacity["protected_experts"], width,
                                                          capacity["blocked_slots"])
                window.loops[-1].update(next_admission={**capacity, "verify_rows": width,
                                                       "required_slots": width * self.budget.routes_per_row,
                                                       "stop_reason": stop_reason}, stop_after_loop=stop_reason)
                self.current.copy_(tokens[count - 1:count])
                current = self.current
                inner_eos = drained[count - 1] in eos_ids
                reconcile_inner = not inner_eos and not stop_reason and width > 0 and not cancelled()
                if coarse is not None:
                    coarse.tail(True, reconcile_inner)
                else:
                    self.experts.finish_loop(reconcile_inner)
                    if reconcile_inner:
                        runner.coordinator.proposer.reconcile(hidden, commit)
                private.commit_target(count)
                if reconcile_inner:
                    private.reconcile_done()
                else:
                    private.in_flight = False
                    private.check()
                if stop_reason:
                    flush_reason = stop_reason
                if inner_eos or stop_reason:
                    break
            if stop_reason:
                flush_reason = stop_reason
            runner.frontier = exact
            if cancelled():
                return [], anchor, {"cancelled": True}
            verify_rows = window.candidate_count + 1
            if coarse is None:
                candidates = self._candidate_tokens(window.candidates, anchor)
                if window.tail_draft is not None:
                    self.candidates[:len(window.candidates)].copy_(candidates)
                    candidates = self.candidates[:window.candidate_count]
                proposal = Proposal(first_anchor, candidates)
                inputs = self.inputs[:verify_rows]
                inputs[:1].copy_(proposal.anchor)
                inputs[1:].copy_(proposal.tokens)
            end = runner._reserve(exact.reserve_end(verify_rows))
            exact.begin(end, verify_rows)
            self.experts.set_phase("verify")
            if getattr(self.experts, "gpu_schedule", False):
                self.experts.loop_count = len(window.loops)
                self.experts.verify_rows = verify_rows
            if coarse is None:
                state = runner.states[verify_rows]
                tokens, hidden = self._forward(inputs, start, state)
                verified = VerifyResult(tokens, hidden)
                commit = runner._accept(proposal, verified, remaining, eos_ids)
            else:
                if window.tail_draft is not None:
                    tokens, hidden, commit, control = coarse.draft_then_verify(first_anchor, current,
                        start=start, prefix_rows=len(window.candidates),
                        draft_count=window.tail_draft["drafted"], remaining=remaining)
                else:
                    tokens, hidden, commit, control = coarse.body(first_anchor, inner=False,
                        start=start, rows=verify_rows, remaining=remaining)
            if self.compact_control:
                if coarse is None:
                    control = self.experts.read_control(tokens, commit)
                count, accepted, terminal = control[:3]
                drained = control[8:]
                if coarse is None:
                    runner._commit_state(state, commit.input_count)
            else:
                runner._commit_state(state, commit.input_count)
                drained = torch.cat((tokens, commit.input_count.reshape(1), commit.accepted_drafts.reshape(1),
                                     commit.terminal.reshape(1))).tolist()
                count, accepted, terminal = drained[-3:]
            reconcile = not terminal and not cancelled()
            if coarse is not None:
                coarse.tail(False, reconcile)
            elif reconcile:
                runner.coordinator.proposer.reconcile(hidden, commit)
            runner.last_event = runner.reader_event
            runner.last_event.record(engine.stream)
            from .qwen_mtp import _EARLY_COMMIT
            if not _EARLY_COMMIT:
                runner.last_event.synchronize()
            # Inner rounds can reserve beyond the outer accepted prefix.
            exact.allocated_len = runner._reserved_len
            runner.coordinator.drain(exact, count, reconciled=reconcile, retain_reservation=True)
            if getattr(self.experts, "buffered", False):
                self.experts.commit_heat([count], verify_rows)
            collect_stats = not self.compact_control or self.experts.audit
            if getattr(self.experts, "gpu_schedule", False) and collect_stats:
                self.experts.export_records()
            row = {"drafted": window.candidate_count, "accepted": accepted, "returned": count,
                   "submit_rows": verify_rows, "submit_row_limit": self.budget.submit_rows,
                   "max_loops": self.budget.max_loops, "cache_slots": self.budget.cache_slots,
                   "skip_last_preverify": self.budget.skip_last_preverify,
                   "target_reserve_slots": 0, "initial_admission": initial_admission,
                   "loop_count": len(window.loops),
                   "draft_loop_count": len(window.loops) + int(window.tail_draft is not None),
                   "draft_tail": window.tail_survival(min(accepted, count)),
                   "cache_conflict": cache_conflict,
                   "loops": window.survival(min(accepted, count)), "epoch": self.epoch,
                   "flush_reason": "provisional_eos" if window.candidates and window.candidates[-1] in eos_ids else
                                   "single_row_submit" if not window.candidate_limit else flush_reason}
            if collect_stats:
                row["route_metrics"] = route_metrics(self.experts.records, window.loops,
                                                     self.experts.cache.num_experts, count)
            if self.experts.audit:
                row["routes"] = self.experts.records
            completed = True
            runner.anchor_buffer.copy_(tokens[count - 1:count])
            return drained[:count], runner.anchor_buffer, row
        finally:
            runner.frontier = exact
            if self.compact_control:
                self.experts.close(abort=not completed)
            else:
                self.experts.close()
            if row is not None and (not self.compact_control or self.experts.audit):
                row["cache_stats"] = dict(self.experts.stats)
                row["expert_graph_replays"] = self.experts.graph_replays - graph_start
                row["prefetched_unique_experts"] = len(self.experts.prefetched)
                row["unused_prefetched_unique_experts"] = len(self.experts.prefetched - self.experts.used_prefetch)
                if self.experts.audit:
                    row["transfer_audit"] = self.experts.transfer_audit()

    def invalidate(self):
        if self.experts.active:
            raise RuntimeError("cannot invalidate an active three-level window")
        if self.margin_tree is not None:
            self.margin_tree.close()
        self.experts.graphs.clear()
        self.private_states.clear()
        self.private_pool = None
