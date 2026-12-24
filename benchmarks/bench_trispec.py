"""Measure one offline continuous queue. See docs/speculative_execution.md."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from freetoken.trispec import ADDITIONAL_TASKS, METHODS, MODELS, PREFETCH, PREFILL, TASKS, Profile


def arguments():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--target", type=Path)
    p.add_argument("--assistant", type=Path, help="Gemma 4 assistant for MTP methods")
    p.add_argument("--inputs", type=Path, help="JSON mapping task names to arrays of prompt token IDs")
    p.add_argument("--image-root", type=Path, help="MMSpec image directory, default: images beside --inputs")
    p.add_argument("--private-slots", type=int, help="Private expert slots per layer at BF16 BS16/32")
    p.add_argument("--output", type=Path, help="New JSON result file")
    p.add_argument("--dry-run", action="store_true", help="Print the resolved profile without loading weights")
    p.add_argument("--task", choices=TASKS, default="mtbench")
    p.add_argument("--bs", type=int, choices=PREFILL, default=8)
    p.add_argument("--method", choices=METHODS, default="tri")
    p.add_argument("--draft-depth", type=int, help="Override the MTP-EVICT cap or SpecMoE chain length")
    p.add_argument("--specmoe-pool", choices=("resident", "hot"),
                   help="Route over all resident experts (default) or the eight hot experts")
    p.add_argument("--evict-costs", type=Path, help="Reuse the cost table from a matching MTP-EVICT result")
    p.add_argument("--evict-samples", type=int, help="Clean samples per live batch and width (default 2)")
    p.add_argument("--limit", type=int, default=64, help="First N prompts from the task")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--prefetch", choices=PREFETCH, help="TriSpec prefetch placement or off")
    p.add_argument("--gpu-budget-gib", type=int, choices=(40, 80), help="122B FP8 GPU budget before the 0.90 ratio")
    p.add_argument("--prefetch-limits", type=int, nargs=4, metavar=("TOP_K", "PRE", "FULL", "GAP_CAPACITY"),
                   help="122B FP8 TriSpec override. Gap can load at most capacity minus one experts.")
    p.add_argument("--adaptive-rounds", action=argparse.BooleanOptionalAction)
    p.add_argument("--share-prefill", action=argparse.BooleanOptionalAction)
    p.add_argument("--defer-prefill", action=argparse.BooleanOptionalAction)
    args = p.parse_args()
    if args.limit < 1 or not 1 <= args.max_tokens <= 256:
        p.error("expected a positive prompt count and 1..256 output tokens")
    if not args.dry_run and not (args.target and args.inputs and args.output):
        p.error("running requires --target, --inputs and --output")
    if args.evict_samples is not None or args.evict_costs is not None:
        if args.method != "mtp-evict" or (args.evict_samples is not None and
                                         (args.evict_costs or args.evict_samples < 1)):
            p.error("mtp-evict accepts either --evict-costs or a positive --evict-samples")
    try:
        profile = Profile(args.model, args.task, args.bs, args.method, args.prefetch,
                          args.adaptive_rounds, args.share_prefill, args.defer_prefill,
                          gpu_budget_gib=args.gpu_budget_gib, draft_depth=args.draft_depth,
                          specmoe_pool=args.specmoe_pool, private_slots=args.private_slots,
                          prefetch_limits=tuple(args.prefetch_limits) if args.prefetch_limits else None)
        assistant = args.assistant
        if args.dry_run and profile.model == "g4" and profile.method not in ("ar", "specmoe") and not assistant:
            assistant = "<assistant>"
        options = profile.engine_options(assistant)
    except ValueError as exc:
        p.error(str(exc))
    if args.image_root and args.task != "mmspec":
        p.error("--image-root requires --task mmspec")
    if args.task in ADDITIONAL_TASKS and args.bs >= 16 and (args.limit != 64 or args.max_tokens != 256):
        p.error("The BS16/32 panels use 64 requests and a 256-token output cap")
    return args, profile, options


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def reset_queue(cache, ctrl):
    cache.reset()
    cache.reset_stats()
    if ctrl is not None:
        ctrl.reset_request_metrics()
        for name in ("heat", "heat_history", "gap_cursor", "unused_prefetch"):
            tensor = getattr(ctrl, name, None)
            if tensor is not None:
                tensor.zero_()
        ctrl.heat_index = 0
    prompt = cache.trispec_prefill
    prompt.prompt_counts.zero_()
    prompt.prompt_layers = 0


def target_replays(runtime):
    if runtime is None:
        return {}
    runner = runtime.runner
    if hasattr(runtime, "coordinator"):
        return {key: runner.graph_replays.get(key, 0) for key in ("preverify", "verify", "joint")}
    counts = dict(preverify=0, verify=0, joint=0)
    for key, graph in runner._gemma_graphs.items():
        stage = "joint" if key[-1] == "joint" else "verify" if key[0] else "preverify"
        counts[stage] += graph.replays
    return counts


def metrics(cache, ctrl, profile, windows):
    from flashlib.kernels.slot_cache import Stat

    prompt = cache.trispec_prefill
    cold, local = prompt.prompt_counts.tolist()
    size = sum(bank[0].numel() * bank.element_size() for _, bank in cache.banks)
    if not prompt.prompt_layers or prompt.prompt_layers % cache.num_layers or not cold + local:
        raise RuntimeError("Incomplete routed prompt transfers")
    if ctrl is None:
        misses = cache.lru_stats[:, Stat.MISS].tolist()
        result = dict(misses=misses, logical_total_bytes=sum(misses) * size)
    else:
        result = ctrl.request_metrics()
        rows = sum(sum(w["proposed"]) + len(w["old"]) for w in windows)
        if not (result["verify_native_routes"] == result["verify_retained_routes"] == rows * 8 * cache.num_layers):
            raise RuntimeError("Missing native Full routes")
        if profile.method != "tri" and (result["preverify_native_routes"] or
                any(max(w["proposed"]) > profile.depth for w in windows)):
            raise RuntimeError("Two-level baseline used Pre or exceeded its depth")
        if profile.prefetch == "off" and result["prefetch_loads"]:
            raise RuntimeError("Unexpected speculative transfer with prefetch off")
        if profile.method == "specmoe":
            drafted = sum(sum(w["proposed"]) for w in windows)
            if (result["specmoe_draft_routes"] != drafted * 8 * cache.num_layers or
                    result["specmoe_layer_refreshes"] != (len(windows) + 1) * cache.num_layers):
                raise RuntimeError("Missing serial draft routes or HotTemporal refreshes")
        if profile.method == "tri":
            joint = sum(w["shared"] for w in windows)
            if result["shared_layers"] != joint * cache.num_layers or (joint and not profile.share_prefill):
                raise RuntimeError("Joint Full accounting mismatch")
        if profile.prefetch in ("priority", "staged"):
            used = sum(result[f"stage_{p}_used"] for p in ("pre", "gap", "verify"))
            expired = result["stage_expired"] + result["stage_flush"] + result["stage_remaining"]
            consumed = result["buffered_prefetch_first_used_pre"] + result["buffered_prefetch_first_used_full"]
            if result["invalid_stage"] or used != consumed or used + expired != result["prefetch_loads"]:
                raise RuntimeError("Staged copy accounting mismatch")
    result.update(routed_prefill_layers=prompt.prompt_layers, routed_prefill_loads=cold,
                  routed_prefill_hits=local, routed_prefill_bytes=cold * size)
    return result


def calibrate_evict(policy, runtime, generate, prompts, samples, compiled, captures):
    """Force each budget on real decoding steps, including draft and state repair."""
    import torch
    from freetoken.core import SamplingParams

    depth, step = policy.depth, runtime.step
    times = []
    selected = None

    def force(probabilities, limits, live_bs):
        nonlocal selected
        if live_bs == bs and len(limits) == bs and min(limits) >= depth and todo:
            selected = todo[0]
            return [selected] * bs
        return limits

    def timed(scheduler):
        nonlocal selected
        selected = None
        before = len(compiled), len(captures)
        torch.cuda.synchronize()
        start = time.perf_counter()
        step(scheduler)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        if selected is not None:
            if selected in warm and before == (len(compiled), len(captures)):
                row[selected].append(elapsed)
                todo.pop(0)
            else:
                warm.add(selected)
                todo.append(todo.pop(0))

    with patch.object(policy, "select", force), patch.object(runtime, "step", timed):
        for bs in range(1, policy.max_bs + 1):
            row = [[] for _ in range(depth + 1)]
            warm = set()
            todo = list(range(depth + 1)) * samples
            # Fit every prompt into the same prefill so calibration sees a
            # fixed live batch, even for a queue shorter than max_running_req.
            batch = [prompts[i % len(prompts)][:128] for i in range(bs)]
            for _ in range(samples + 4):
                n = min(256, 2 + depth + sum(d + 1 for d in todo) +
                        sum(d + 1 for d in set(todo) - warm))
                generate(batch, SamplingParams(max_tokens=n, ignore_eos=True))
                if not todo:
                    break
            if todo:
                raise RuntimeError(f"Incomplete EVICT profile at BS{bs}, missing depths {todo}")
            times.append(row)
            print("EVICT calibration", bs, row, flush=True)
    policy.set_costs([[sum(values) / len(values) for values in row] for row in times])
    return times


def measure(llm, profile, prompts, max_tokens, *, evict_costs=None, evict_samples=2, vision=None):
    import torch
    import triton
    from freetoken.core import SamplingParams

    windows, timings = [], {}
    cache = llm.engine.moe_offload_cache
    evict = None
    if profile.method == "mtp-evict":
        from freetoken.spec.evict import Evict
        evict = Evict(profile.bs, profile.depth, evict_costs)
    ctrl = profile.install(llm, windows.append, evict=evict)
    llm.status_reporter.moe_stats = None
    send = llm.send_result

    def record(messages):
        for msg in messages:
            if getattr(msg, "timings", None):
                timings[msg.uid] = msg.timings
        send(messages)

    llm.send_result = record
    stream = llm.stream if ctrl is None else llm.engine.stream

    live = []
    if profile.method == "ar" and profile.task in ADDITIONAL_TASKS:
        schedule = llm.decode_manager.schedule_next_batch

        def observed_schedule():
            batch = schedule()
            if batch is not None:
                live.append(len(batch.reqs))
            return batch

        llm.decode_manager.schedule_next_batch = observed_schedule

    def generate(batch, params, *, calibrating=False):
        live.clear()
        windows.clear()
        timings.clear()
        reset_queue(cache, ctrl)
        images = None
        if vision is not None:
            if llm.engine.encoder_cache._entries:
                raise RuntimeError("Vision cache leaked across queue boundaries")
            vision.encodes.clear()
            llm.engine.mm_joints = 0
            if not calibrating:
                images = vision.images[:len(batch)]
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.cuda.stream(stream):
            result = llm.generate(batch, params, images=images)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if vision is not None:
            if llm.engine.encoder_cache._entries:
                raise RuntimeError("Vision cache leaked across queue boundaries")
            if sorted(vision.encodes) != sorted(vision.hashes[:len(images) if images else 0]):
                raise RuntimeError("Expected one vision encoder call per request")
        return result, elapsed

    compiled, captures, excluded = [], [], []
    begin = torch.cuda.CUDAGraph.capture_begin

    def capture(*args, **kwargs):
        captures.append(1)
        return begin(*args, **kwargs)

    def listen(**event):
        if not event["cache_hit"]:
            compiled.append(event["src"].name)

    calibration = {}
    with patch.object(torch.cuda.CUDAGraph, "capture_begin", capture), \
            patch.object(triton.knobs.compilation, "listener", listen):
        if evict is not None:
            if evict.costs is None:
                calibration["samples_ms"] = calibrate_evict(
                    evict, llm.online_spec, lambda b, s: generate(b, s, calibrating=True),
                    prompts if vision is None else vision.questions, evict_samples, compiled, captures)
            calibration["costs_ms"] = evict.costs.tolist()
        # Exercise shrinking batches and refills outside measurement.
        warm_limit = 32 if profile.task in ADDITIONAL_TASKS and profile.bs >= 16 else 16
        warm = prompts[:min(warm_limit, profile.bs * 2 + 2)]
        lengths = (6, 11, 14, 18, 20, 24, 27, 32, 17, 21, 23, 26, 32, 42, 44, 52)
        generate(warm, [SamplingParams(max_tokens=n, ignore_eos=True) for n in (lengths * 2)[:len(warm)]])
        for _ in range(6):
            compiled.clear()
            captures.clear()
            initial = target_replays(llm.online_spec)
            runner = getattr(llm.online_spec, "runner", None)
            before = dict(getattr(runner, "graph_replays", {}))
            outputs, wall = generate(prompts, SamplingParams(max_tokens=max_tokens))
            if not compiled and not captures:
                break
            excluded.append(dict(compiled=list(compiled), captures=len(captures)))
            print("Excluded warmup", excluded[-1], flush=True)
        else:
            raise RuntimeError("No measurement free of JIT and graph capture")
    llm.cache_manager.check_integrity()
    if (llm.table_manager.available_size != profile.bs or llm.decode_manager.runnable
            or llm.prefill_manager.runnable or getattr(ctrl, "active", False)):
        raise RuntimeError("Queue did not drain")
    tokens = [r["token_ids"] for r in outputs]
    if set(timings) != set(range(len(prompts))) or any(len(row) > max_tokens for row in tokens):
        raise RuntimeError("Incomplete request accounting")
    counts = metrics(cache, ctrl, profile, windows)
    if profile.method == "tri":
        counts["effective_prefetch"] = dict(enabled=ctrl.prefetch, top_k=ctrl.prefetch_top_k,
                                            pre=ctrl.layer_quota, full=ctrl.verify_layer_quotas,
                                            gap_capacity=ctrl.gap_capacity, staged=ctrl.staged_prefetch,
                                            priority=ctrl.overlap.priority)
    replays = {k: v - initial[k] for k, v in target_replays(llm.online_spec).items()}
    if ctrl is not None and profile.method != "specmoe":
        joint = sum(w.get("shared", False) for w in windows)
        expected = dict(preverify=sum(max(w.get("rounds", [0])) for w in windows),
                        verify=len(windows) - joint)
        expected["joint"] = joint if profile.model in ("g4", "q35_122b_fp8") else 0
        if replays != expected:
            raise RuntimeError(f"Target graph replays {replays} differ from scheduled calls {expected}")
    total = sum(map(len, tokens))
    after_first = sum(max(0, len(row) - 1) for row in tokens)
    stage_replays = {k: n - before.get(k, 0) for k, n in getattr(runner, "graph_replays", {}).items()}
    expert_bytes = counts["logical_total_bytes"] + counts["routed_prefill_bytes"]
    prefetch_bytes = sum(counts.get(k + "_prefetch_loads_bytes", 0) for k in ("layer", "gap", "verify"))
    demand_bytes = counts["logical_total_bytes"] - prefetch_bytes
    if ctrl is not None and demand_bytes != counts["preverify_demand_loads_bytes"] + counts["verify_demand_loads_bytes"]:
        raise RuntimeError("Expert demand and prefetch transfers do not sum to decode IO")
    if profile.method != "ar":
        live = [len(w["old"]) for w in windows]
    if (profile.task in ADDITIONAL_TASKS and max_tokens > 1 and len(prompts) >= profile.bs
            and max(live, default=0) != profile.bs):
        raise RuntimeError(f"Requested BS{profile.bs} but decode peaked at {max(live, default=0)}")
    tpot = [timings[i]["predicted_ms"] / (len(row) - 1) for i, row in enumerate(tokens) if len(row) > 1]
    return dict(**({"decode_live": live} if profile.task in ADDITIONAL_TASKS else {}),
                mean_request_tpot_ms=mean(tpot) if tpot else None, valid_tpot_requests=len(tpot),
                expert_h2d_bytes=expert_bytes, tokens=tokens, stats=[timings[i] for i in range(len(prompts))],
                **({"evict": calibration} if evict else {}),
                windows=windows, metrics=counts, target_replays=replays, excluded=excluded, wall_seconds=wall,
                stage_replays=stage_replays, expert_h2d_bytes_per_token=expert_bytes / total,
                decode_demand_bytes_per_token=demand_bytes / total,
                prefetch_bytes_per_token=prefetch_bytes / total,
                prefill_bytes_per_token=counts["routed_prefill_bytes"] / total,
                tokens_per_second=total / wall, visible_tokens=total,
                tpot_ms=sum(t["predicted_ms"] for t in timings.values()) / after_first if after_first else None)


def main():
    args, profile, options = arguments()
    meta = dict(profile=asdict(profile), depth=profile.depth, margin=profile.margin, p_min=profile.p_min,
                slots=profile.slots, engine_options=options, limit=args.limit, max_tokens=args.max_tokens,
                rounds=3 if profile.method == "tri" else int(profile.method != "ar"),
                dtype="bfloat16", temperature=0, ignore_eos=False, target=str(args.target) if args.target else None)
    if profile.private_slots is None:
        meta["profile"].pop("private_slots")
    if profile.specmoe_pool is None:
        meta["profile"].pop("specmoe_pool")
    if profile.draft_depth is None:
        meta["profile"].pop("draft_depth")
    print(json.dumps(meta, indent=2), flush=True)
    if args.dry_run:
        return
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    prompts = json.loads(args.inputs.read_bytes())[profile.task][:args.limit]
    if len(prompts) != args.limit or any(not isinstance(row, list) or not 1 <= len(row) <= profile.max_input
                                         or any(type(t) is not int or t < 0 for t in row) for row in prompts):
        raise ValueError(f"Expected {args.limit} pretokenized prompts of 1..{profile.max_input} tokens each")
    if profile.task in ADDITIONAL_TASKS and profile.bs >= 16:
        required = sum(sorted(map(len, prompts))[-profile.bs:]) + profile.bs * (args.max_tokens + 16)
        if options["num_token_override"] < required or options["max_extend_tokens"] < profile.bs * 128:
            raise ValueError("Insufficient KV capacity or calibration prefill budget")
    import torch
    import triton
    import freetoken
    from freetoken.llm import LLM
    from freetoken.mm.config import ENCODER_KINDS, MultimodalConfig

    root = Path(freetoken.__file__).parent
    meta.update(torch=torch.__version__, triton=triton.__version__,
                inputs_sha256=digest(args.inputs), target_config_sha256=digest(args.target / "config.json"),
                script_sha256=digest(Path(__file__)),
                source={str(p.relative_to(root)): digest(p) for p in sorted(root.rglob("*.py"))})
    if args.assistant:
        meta["assistant_config_sha256"] = digest(args.assistant / "config.json")
    costs = None
    if args.evict_costs:
        from freetoken.spec.evict import Evict
        prior = json.loads(args.evict_costs.read_bytes())
        saved = prior.get("meta", {})
        keys = ("depth", "slots", "engine_options", "target_config_sha256", "assistant_config_sha256")
        if saved.get("profile", {}).get("method") != "mtp-evict" or any(
                meta.get(k) != saved.get(k) for k in keys):
            raise ValueError("EVICT cost profile does not match the engine or model")
        costs = Evict(profile.bs, profile.depth, prior["evict"]["costs_ms"]).costs
        meta["evict_costs_sha256"] = digest(args.evict_costs)
    visual = profile.task == "mmspec"
    panel = args.inputs.with_name(profile.task + ".json")
    if profile.task in ADDITIONAL_TASKS and (visual or panel.exists()):
        meta["panel_sha256"] = digest(panel)
    if visual:
        from trispec_vision import VisionInput, vision_config

        image_root = args.image_root or args.inputs.parent / "images"
        mm = vision_config()
        meta["vision_script_sha256"] = digest(Path(__file__).with_name("trispec_vision.py"))
    else:
        mm = MultimodalConfig(disabled_encoders=frozenset(ENCODER_KINDS))
    meta["mm"] = repr(mm)
    llm = LLM(str(args.target), dtype=torch.bfloat16, mm=mm, **options)
    try:
        with torch.inference_mode(), torch.cuda.stream(llm.engine.stream):
            # Querying the device name earlier would initialize CUDA before Engine binds its GPU.
            meta["gpu"] = torch.cuda.get_device_name()
            cache = llm.engine.moe_offload_cache
            meta.update(slots=cache.cache_size, expert_format=cache.quant_format)
            plan = llm.engine.baseline_sd_memory_plan
            if plan is not None:
                meta["memory_plan"] = plan.as_dict()
            if costs is not None and meta["gpu"] != saved.get("gpu"):
                raise ValueError("EVICT cost profile does not match the GPU")
            meta.update(pools=list(cache.pool_sizes), buffers=cache.buffer_slots, pages=llm.engine.num_pages,
                        swa_pages=getattr(llm.engine.kv_cache, "swa_num_tokens", None))
            context = VisionInput(llm, panel, image_root, profile.model, prompts) if visual else nullcontext()
            with context as vision:
                result = measure(llm, profile, prompts if vision is None else vision.tokens, args.max_tokens,
                                 evict_costs=costs, evict_samples=args.evict_samples or 2, vision=vision)
                if vision is not None:
                    result["vision"] = dict(encodes=vision.encodes, image_joint=llm.engine.mm_joints)
            meta.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        peak_reserved_bytes=torch.cuda.max_memory_reserved())
        with args.output.open("x") as file:
            json.dump(dict(meta=meta, inputs=prompts, **result), file)
        print(args.output, result["visible_tokens"], "tokens", result["tokens_per_second"], "tok/s")
    finally:
        llm.shutdown()


if __name__ == "__main__":
    main()
