"""Benchmark-only Pre-Verify timing, I/O and compiler instrumentation."""

from __future__ import annotations

import json
import os
from pathlib import Path
import threading
import time

import torch
from triton import knobs

from workload import write_json


class Probe:
    def __init__(self):
        self.controller = None
        self.active = None

    def begin(self, label):
        if self.active is not None or self.controller is None:
            raise RuntimeError("The Pre-Verify probe needs an idle, warmed runtime")
        self.before = self.controller.request_metrics()
        self.calls = []
        self.windows = []
        self.active = label

    def end(self, label):
        if self.active != label:
            raise RuntimeError(f"Unexpected probe stop for {label}")
        self.active = None
        values = self.controller.request_metrics()
        counters = {key: value - self.before[key] for key, value in values.items() if type(value) is int}
        calls = [
            dict(widths=widths, stream_ms=begin.elapsed_time(end), host_ms=host_ms)
            for widths, begin, end, host_ms in self.calls
        ]
        return dict(counters=counters, preverify=calls, windows=self.windows)


def native_libraries():
    return {
        str(file): file.stat().st_mtime_ns
        for variable in ("TVM_FFI_CACHE_DIR", "FLASHINFER_WORKSPACE_BASE")
        if os.environ.get(variable)
        for file in Path(os.environ[variable]).rglob("*.so")
    }


class CounterGuard:
    def __init__(self, out, probe):
        self.out = out
        self.probe = probe
        self.engine = None
        self.lock = threading.Lock()
        self.counts = dict(triton_first_uses=0, triton_compilations=0, graph_captures=0)
        self.active_engine = False

    def compiled(self, **event):
        if self.active_engine:
            with self.lock:
                self.counts["triton_first_uses"] += 1
                self.counts["triton_compilations"] += not event["cache_hit"]

    def snapshot(self, command):
        with torch.cuda.device(self.engine.device), torch.inference_mode():
            torch.cuda.synchronize()
            action = command["action"]
            if action == "start":
                self.probe.begin(command["label"])
            elif action == "stop":
                return self.probe.end(command["label"])
            elif action == "reset":
                cache = self.engine.moe_offload_cache
                if self.probe.active is not None or cache.speculative_controller is not None:
                    raise RuntimeError("Cannot reset expert cache while an expert controller is active")
                with torch.cuda.stream(self.engine.stream):
                    cache.reset()
                    if cache.slot_for_id.ge(0).any().item():
                        raise RuntimeError("Could not reset to a cold expert cache")
            elif action != "counts":
                raise ValueError(f"Unknown probe action {action}")

    def serve(self):
        cmd_path = self.out / "guard.command.json"
        res_path = self.out / "guard.response.json"
        previous = None
        while True:
            if cmd_path.exists():
                command = json.loads(cmd_path.read_text())
                if command["id"] != previous:
                    try:
                        telemetry = self.snapshot(command)
                        with self.lock:
                            response = dict(counts=dict(self.counts), native_libraries=native_libraries())
                        if telemetry is not None:
                            response["telemetry"] = telemetry
                    except (ValueError, RuntimeError) as error:
                        response = dict(error=str(error))
                    write_json(res_path, dict(id=command["id"], **response))
                    previous = command["id"]
            time.sleep(.025)


def install(out, baseline_free):
    from freetoken.engine.engine import Engine
    from freetoken.engine.qwen_online_batch import QwenBatchedOnlineRuntime
    from freetoken.moe.speculative_gpu import GPUExpertCache

    probe = Probe()
    guard = CounterGuard(out, probe)
    previous_listener = knobs.compilation.listener
    capture = torch.cuda.CUDAGraph.capture_begin
    sync_memory = Engine._sync_get_memory
    initialize = Engine.__init__
    target = QwenBatchedOnlineRuntime._target_batch
    verify = QwenBatchedOnlineRuntime._full_verify
    make_experts = GPUExpertCache.from_engine.__func__

    def compiled(**event):
        if previous_listener is not None:
            previous_listener(**event)
        guard.compiled(**event)

    def capture_begin(graph, *args, **kwargs):
        if guard.active_engine:
            with guard.lock:
                guard.counts["graph_captures"] += 1
        return capture(graph, *args, **kwargs)

    def fixed_memory(engine):
        free_min, free_max = sync_memory(engine)
        if not hasattr(engine, "_physical_baseline_free"):
            if free_min < baseline_free:
                raise RuntimeError(f"Benchmark needs {baseline_free} free GPU bytes, only {free_min} available")
            if free_min > baseline_free:
                total = torch.cuda.mem_get_info(engine.device)[1]
                object.__setattr__(engine.config, "gpu_memory_budget_bytes", total - free_min + baseline_free)
        return free_min, free_max

    def init(engine, *args, **kwargs):
        guard.active_engine = True
        initialize(engine, *args, **kwargs)
        guard.engine = engine
        config = engine.config
        write_json(out / "runtime.json", dict(
            backend=config.moe_strategy, concurrency=config.max_running_req,
            cuda_graph_max_bs=config.cuda_graph_max_bs, graph=config.speculative_graph,
            depth=config.speculative_depth, loops=config.speculative_max_loops,
            policy=config.speculative_preverify_policy, top_h=config.speculative_preverify_top_h,
            moe_spec_budget=config.speculative_moe_spec_budget,
            moe_spec_keep_hits=config.speculative_moe_spec_keep_hits,
            replacement=config.speculative_preverify_replacement,
            layers=config.model_config.num_moe_layers,
            native_top_k=config.model_config.num_experts_per_tok,
            cpu_threads=getattr(getattr(engine, "cpu_moe_executor", None), "num_threads", 0),
            visible_gpu=str(torch.cuda.get_device_properties(engine.device).uuid),
            memory_plan=engine.baseline_sd_memory_plan.as_dict(),
        ))
        threading.Thread(target=guard.serve, daemon=True).start()

    def experts(cls, *args, **kwargs):
        cache = make_experts(cls, *args, **kwargs)
        write_json(out / "prefetch_runtime.json", dict(
            prefetch=cache.prefetch, preverify_rows=cache.inner_rows, verify_rows=cache.max_rows,
            hybrid_phases=cache.hybrid_phases, gap_capacity=cache.gap_capacity,
            layer_quotas=cache.layer_quotas, verify_layer_quotas=cache.verify_layer_quotas,
        ))
        if not (cache.prefetch and cache.gap_capacity and any(cache.layer_quotas)
                and any(cache.verify_layer_quotas)):
            raise RuntimeError("The prefetch profile did not enable all three prefetch paths")
        return cache

    def target_batch(runtime, reqs, starts, inputs, widths, private, *args, **kwargs):
        probe.controller = runtime.coordinator.experts
        if probe.active is None or not private:
            return target(runtime, reqs, starts, inputs, widths, private, *args, **kwargs)
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        stream = runtime.engine.stream
        started = time.perf_counter_ns()
        begin.record(stream)
        result = target(runtime, reqs, starts, inputs, widths, private, *args, **kwargs)
        end.record(stream)
        probe.calls.append((tuple(widths), begin, end, (time.perf_counter_ns() - started) / 1e6))
        return result

    def full_verify(runtime, scheduler, reqs, remaining, eos_ids):
        if probe.active is None or not reqs:
            return verify(runtime, scheduler, reqs, remaining, eos_ids)
        windows = {
            req.uid: (list(runtime.requests[req.uid].window.candidates), list(runtime.requests[req.uid].window.loops))
            for req in reqs
        }
        result = verify(runtime, scheduler, reqs, remaining, eos_ids)
        for req in reqs:
            output, drafted, accepted = result[req.uid]
            candidates, loops = windows[req.uid]
            probe.windows.append(dict(uid=str(req.uid), candidates=candidates, loops=loops,
                                      output=list(output), drafted=drafted, accepted=accepted))
        return result

    knobs.compilation.listener = compiled
    torch.cuda.CUDAGraph.capture_begin = capture_begin
    Engine._sync_get_memory = fixed_memory
    Engine.__init__ = init
    GPUExpertCache.from_engine = classmethod(experts)
    QwenBatchedOnlineRuntime._target_batch = target_batch
    QwenBatchedOnlineRuntime._full_verify = full_verify
