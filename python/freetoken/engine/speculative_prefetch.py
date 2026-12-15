from __future__ import annotations


def uses_accepted_prefix(config):
    return (getattr(config, "speculative_mode", None) == "three_level_gpu"
            and (getattr(config, "speculative_tree_strategy", "draft") == "draft"
                 or getattr(config, "moe_cache_scope", None) == "per-layer-buffered"))


def prepare_prefetch(config):
    active = (config.speculative_prefetch and config.moe_strategy != "fused"
              and config.speculative_mode == "three_level_gpu" and not config._speculative_legacy)
    auto_verify = active and (not uses_accepted_prefix(config)
                              or getattr(config, "speculative_prefetch_cutoff", None) is not None)
    for name, automatic in (("speculative_prefetch_layer_experts", active),
                            ("speculative_verify_prefetch_layer_experts", auto_verify),
                            ("speculative_prefetch_gap_capacity", active)):
        if not automatic and getattr(config, name) is None:
            object.__setattr__(config, name, 0)


def validate_prefetch(config):
    top_k = config.speculative_prefetch_top_k
    limit = config.model_config.num_experts_per_tok
    if uses_accepted_prefix(config):
        limit = min(4, limit)
    if top_k is not None and (type(top_k) is not int or not 1 <= top_k <= limit):
        raise ValueError(f"speculative_prefetch_top_k must be between 1 and {limit}")
    for name in ("speculative_prefetch_layer_experts", "speculative_verify_prefetch_layer_experts",
                 "speculative_prefetch_gap_capacity"):
        value = getattr(config, name)
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError(f"{name} must be a nonnegative integer")
    layers = config.model_config.num_moe_layers
    cutoff = getattr(config, "speculative_prefetch_cutoff", None)
    if cutoff is not None and (type(cutoff) is not int or not 0 <= cutoff <= layers):
        raise ValueError(f"speculative_prefetch_cutoff must be between 0 and {layers} MoE layers")
    for name in ("speculative_prefetch_layer_quotas", "speculative_verify_prefetch_layer_quotas"):
        values = getattr(config, name)
        if values is not None and (len(values) != layers or any(type(q) is not int or q < 0 for q in values)):
            raise ValueError(f"{name} must have one nonnegative integer per MoE layer")
    verify = config.speculative_verify_prefetch_layer_quotas
    if verify is not None and verify[0] != 0:
        raise ValueError("Full Verify prefetch must start with zero")


def resolve_prefetch_rates(engine, *, preverify_rows, verify_rows):
    from freetoken.moe.bench_profile import layer_kind_key, load_layer_kinds, prefetch_rates
    from freetoken.utils import init_logger
    from .engine import _profile_gpu, offload_layer_methods

    cache, config = engine.moe_offload_cache, engine.config
    methods = offload_layer_methods(engine.model)
    gpu_name, gpu_uuid = _profile_gpu(engine.device.index)
    rows = load_layer_kinds(gpu_name=gpu_name, gpu_uuid=gpu_uuid) or {}
    phases, missing = [], set()
    for phase, max_rows in (("preverify", preverify_rows), ("verify", verify_rows)):
        if max_rows is None:
            phases.append((None,) * len(methods))
            continue
        values = []
        for li, method in enumerate(methods):
            fmt, opts = method.cpu_spec()
            c = method.cfg
            threads = cache.cpu_executor.num_threads if cache.cpu_executor is not None else config.moe_cpu_threads
            key = layer_kind_key(fmt, opts, c.hidden, c.local_intermediate, c.top_k, threads)
            row = rows.get(key)
            if row is None and cache.cpu_executor is None:
                prefix = key.rsplit(":t", 1)[0] + ":t"
                matches = [v for k, v in rows.items() if k.startswith(prefix)]
                row = max(matches, key=lambda v: v.get("measured_at", ""), default=None)
            size = sum(bank[0].numel() * bank.element_size() for bank in cache.pool_bank_views(li))
            rates = prefetch_rates(row, size, max_rows=max_rows, hybrid=phase in config.speculative_hybrid_phases
                                   and cache.decode_target == "hybrid")
            if rates is None:
                missing.add(max_rows)
            values.append(rates)
        phases.append(tuple(values))
    if missing:
        init_logger(__name__).warning_rank0(
            "Automatic prefetch needs maximum-width GPU/PCIe probes for %s rows; "
            "rerun `ft bench bw --model <checkpoint> --max-running-requests %s` "
            "with the serving speculative depth/loop settings. Unmeasured layers use zero automatic prefetch.",
            sorted(missing), config.max_running_req)
    return tuple(phases)


class DraftTimings:
    """Bounded GPU stage timings collected with nonblocking event queries."""

    def __init__(self):
        self.events = {}
        self.pending = {}
        self.us_per_row = {}

    def _collect(self, stage):
        entry = self.pending.get(stage)
        if entry is not None:
            start, end, rows = entry
            if end.query():
                value = start.elapsed_time(end) * 1000 / rows
                previous = self.us_per_row.get(stage, value)
                self.us_per_row[stage] = previous * 0.75 + value * 0.25
                del self.pending[stage]

    def begin(self, stage, rows, stream):
        import torch
        if torch.cuda.is_current_stream_capturing():
            return None
        self._collect(stage)
        if stage in self.pending:
            return None
        if stage not in self.events:
            self.events[stage] = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start, end = self.events[stage]
        start.record(stream)
        return stage, start, end, rows, stream

    def end(self, sample):
        if sample is not None:
            stage, start, end, rows, stream = sample
            end.record(stream)
            self.pending[stage] = start, end, rows

    def estimate(self, stage):
        self._collect(stage)
        return self.us_per_row.get(stage, 0.0)

    def window(self, reconcile_rows, draft_rows):
        return self.estimate("reconcile") * reconcile_rows + self.estimate("draft") * draft_rows
