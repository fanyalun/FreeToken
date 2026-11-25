"""Calibrate decode-only Pre-Verify routing with a BF16 Offload target."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
import torch


TRACE_FIELDS = ("logits", "ids", "weights")
MAX_INPUT_TOKENS = 4096
IMAGE_MAX_TOKENS = 1024


def read_json(path):
    return json.loads(Path(path).read_text())


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_npz(path, **values):
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez_compressed(stream, **values)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def model_identity(model):
    index = model / "model.safetensors.index.json"
    shards = sorted(set(read_json(index)["weight_map"].values()))
    shard_stats = {}
    for name in shards:
        if Path(name).name != name:
            raise ValueError(f"Expected a checkpoint-relative shard filename, got {name!r}")
        stat = (model / name).stat()
        shard_stats[name] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    return {
        "status": "validated",
        "model_config_sha256": sha256(model / "config.json"),
        "weight_index_sha256": sha256(index),
        "weight_shard_stat": shard_stats,
        "dtype": "bfloat16",
        "score_dtype": "float32",
        "top_k": 8,
    }


def write_modes_asset(importance_path, out_path, tau, *, selection=None):
    """Write the runtime asset for a trial or a measured threshold."""
    from freetoken.moe.preverify_policy import PreverifyPolicy

    source = read_json(importance_path)
    if source["status"] != "validated":
        raise ValueError("MoDES importance has not been validated")
    tau = float(tau)
    PreverifyPolicy(
        "modes", importance=tuple(source["importance"]), tau=tau, replacement=source["replacement"]
    )
    asset = {**source, "tau": tau}
    if selection is not None:
        asset["threshold_selection"] = selection
    write_json(out_path, asset)
    return asset


def balanced_subset(samples, maximum):
    if not samples:
        raise ValueError("Calibration manifest is empty")
    groups = defaultdict(list)
    for sample in samples:
        groups[sample["dataset"]].append(sample)
    limit = len(samples) if maximum is None else min(maximum, len(samples))
    ordered = [
        group[index]
        for index in range(max(map(len, groups.values())))
        for group in groups.values()
        if index < len(group)
    ]
    return ordered[:limit]


class RouterTrace:
    def __init__(self, engine, rows):
        config = engine.config.model_config
        layers, experts, top_k = config.num_moe_layers, config.num_experts, config.num_experts_per_tok
        self.tensors = {
            "logits": torch.empty((layers, rows, experts), dtype=torch.float32, device=engine.device),
            "ids": torch.empty((layers, rows, top_k), dtype=torch.int32, device=engine.device),
            "weights": torch.empty((layers, rows, top_k), dtype=torch.float32, device=engine.device),
        }
        self.seen_logits = [0] * layers
        self.seen_routes = [0] * layers
        self.rows = rows

    def record_logits(self, layer, logits):
        start = self.seen_logits[layer]
        stop = start + len(logits)
        self.tensors["logits"][layer, start:stop].copy_(logits)
        self.seen_logits[layer] = stop

    def record_routes(self, layer, ids, weights):
        start = self.seen_routes[layer]
        stop = start + len(ids)
        self.tensors["ids"][layer, start:stop].copy_(ids)
        self.tensors["weights"][layer, start:stop].copy_(weights)
        self.seen_routes[layer] = stop

    def finish(self):
        if any(n != self.rows for n in (*self.seen_logits, *self.seen_routes)):
            raise RuntimeError("Incomplete exact decode trace")
        values = {key: tensor.cpu().numpy() for key, tensor in self.tensors.items()}
        if not np.isfinite(values["logits"]).all() or not np.isfinite(values["weights"]).all():
            raise RuntimeError("Non-finite exact router trace")
        experts = values["logits"].shape[-1]
        if np.any((values["ids"] < 0) | (values["ids"] >= experts)):
            raise RuntimeError("Exact router selected an invalid expert")
        return values


@contextmanager
def observe_decode(*, trace=None, ablate_layer=None):
    from freetoken.layers.moe import OffloadMoELayer

    decode_routed = OffloadMoELayer._decode_routed

    def select(layer, hidden, topk_weights, topk_ids, *, router_logits=None):
        if layer.layer_id == ablate_layer:
            return torch.zeros_like(hidden)
        if trace is not None:
            if router_logits is None:
                raise RuntimeError("Calibration requires the full native router logits")
            trace.record_logits(layer.layer_id, router_logits)
            trace.record_routes(layer.layer_id, topk_ids, topk_weights)
        return decode_routed(layer, hidden, topk_weights, topk_ids, router_logits=router_logits)

    OffloadMoELayer._decode_routed = select
    try:
        yield
    finally:
        OffloadMoELayer._decode_routed = decode_routed


@contextmanager
def prefilled_request(runner, tokenizer, sample, chunk_size):
    from freetoken.scheduler.mm import mm_rows_after
    from workload import messages

    engine = runner.engine
    image = sample.get("image")
    formatted = tokenizer.apply_chat_template(
        messages(sample, http=False), tokenize=False,
        add_generation_prompt=True, enable_thinking=False,
    )
    ids = torch.tensor(tokenizer.encode(formatted, add_special_tokens=False), dtype=torch.int32)
    mm_input = None
    if image is not None:
        if engine.mm_processor is None:
            raise RuntimeError("Calibration image requires an active vision tower")
        mm_input = engine.mm_processor.apply(ids, [Path(image).read_bytes()])
        ids = mm_input.input_ids
    if not 0 < ids.numel() <= engine.config.speculative_max_input_tokens:
        raise ValueError(f"{sample['id']}: expanded prompt has {ids.numel()} tokens")
    if sample.get("prompt_tokens", ids.numel()) != ids.numel():
        raise ValueError(f"{sample['id']}: calibration tokenization differs from the frozen workload")
    cache = engine.moe_offload_cache
    runner.state_adapter.reset()
    runner._reset_request_mapping()
    cache.reset()
    runner._mm_input = mm_input
    runner.mrope_delta = 0 if mm_input is None else mm_input.mrope_delta
    try:
        if mm_input is not None:
            for item in mm_input.mm_items:
                engine.encoder_cache.register(item.hash, 0, mm_rows_after(item, 0))
        anchor = runner._prefill(ids, chunk_size)
        yield ids.numel(), anchor, runner.mrope_delta
    finally:
        engine.stream.synchronize()
        if mm_input is not None:
            engine.encoder_cache.release(0, [item.hash for item in mm_input.mm_items])
        runner._mm_input = None
        runner.mrope_delta = 0
        runner.next_draft = runner.last_draft_hidden = None
        runner._reset_request_mapping()


def target_step(runner, states, ids, start, *, logits):
    width = ids.numel()
    runner._reserve(start + width)
    state = states[width]
    batch = runner._batch(ids, start, state=state)
    predicted, hidden = runner._execute("calibration_target", batch, need_logits=logits)
    count = torch.full((1,), width, dtype=torch.int32, device=ids.device)
    state.commit(count)
    return predicted, hidden


def generate_teacher(runner, states, start, anchor, eos_ids, max_tokens):
    tokens = []
    for offset in range(max_tokens):
        token = int(anchor.item())
        if token in eos_ids:
            break
        tokens.append(token)
        anchor, _ = target_step(runner, states, anchor, start + offset, logits=True)
    if not tokens:
        raise ValueError("Teacher stopped before the first decode row")
    return torch.tensor(tokens, dtype=torch.int32, device=anchor.device)


def replay(runner, states, snapshot, start, tokens, chunk_size, *, trace=None, ablation=None):
    runner.state_adapter.restore(snapshot)
    # Each replay writes only the continuation; the prompt's KV pages remain intact.
    runner.engine.moe_offload_cache.reset()
    outputs = []
    with observe_decode(trace=trace, ablate_layer=ablation):
        for offset in range(0, len(tokens), chunk_size):
            ids = tokens[offset:offset + chunk_size]
            _, hidden = target_step(runner, states, ids, start + offset, logits=False)
            outputs.append(hidden.clone())
    return torch.cat(outputs)


def output_log_probs(head, hidden, chunk_size):
    return torch.cat([head.logits(rows).float().log_softmax(-1) for rows in hidden.split(chunk_size)])


def calibrate_sample(engine, states, tokenizer, eos_ids, sample, args):
    runner = engine.speculative_runner
    head = engine.model.lm_head
    chunk = args.decode_chunk_size
    with prefilled_request(runner, tokenizer, sample, args.prefill_chunk_size) as (start, anchor, mrope_delta):
        snapshot = runner.state_adapter.snapshot()
        tokens = generate_teacher(runner, states, start, anchor, eos_ids, args.decode_tokens)
        trace = RouterTrace(engine, len(tokens))
        exact = replay(runner, states, snapshot, start, tokens, chunk, trace=trace)
        repeated = replay(runner, states, snapshot, start, tokens, chunk)
        if not torch.equal(exact, repeated):
            raise RuntimeError(f"{sample['id']}: exact target replay did not reproduce its hidden states")
        distributions = output_log_probs(head, exact, chunk)
        probabilities = distributions.exp()
        losses = []
        for layer in range(engine.config.model_config.num_moe_layers):
            ablated = replay(runner, states, snapshot, start, tokens, chunk, ablation=layer)
            test = output_log_probs(head, ablated, chunk)
            value = float((probabilities * (distributions - test)).sum(dtype=torch.float64))
            if not math.isfinite(value) or value < -1e-4:
                raise RuntimeError(f"{sample['id']}: invalid KL divergence at layer {layer}: {value}")
            losses.append(max(0., value))
        return {
            **trace.finish(),
            "layer_kl": np.asarray(losses, dtype=np.float64),
            "tokens": tokens.cpu().numpy(),
            "prompt_tokens": np.asarray(start),
            "mrope_delta": np.asarray(mrope_delta),
        }


def summarize(out, samples, values, identity):
    trace = {field: np.concatenate([value[field] for value in values], axis=1) for field in TRACE_FIELDS}
    rows = [len(value["tokens"]) for value in values]
    layer_kl = np.stack([value["layer_kl"] for value in values]).sum(0)
    if not np.isfinite(layer_kl).all() or layer_kl.sum() <= 0:
        raise RuntimeError("Calibrated layers must have a finite positive total KL")
    logit_ranges = np.ptp(trace["logits"], axis=-1).mean(axis=1, dtype=np.float64)
    if not np.isfinite(logit_ranges).all():
        raise RuntimeError("Exact logits contain non-finite layer ranges")
    ids = [sample["id"] for sample in samples]
    provenance = {
        "calibration_samples": len(samples),
        "sample_ids": ids,
        "decode_rows": sum(rows),
        "calibration_arithmetic": "exact BF16 Offload, teacher-forced with fixed replay widths",
        "trace_cache": "native Offload expert cache reset before each sample replay",
    }
    write_json(out / "importance.json", {
        **identity, **provenance, "replacement": "zero",
        "importance": (layer_kl / layer_kl.sum()).tolist(),
        "layer_kl_per_decode_row": (layer_kl / sum(rows)).tolist(),
    })
    write_json(out / "cache_prior.json", {
        **identity, **provenance, "logit_ranges": logit_ranges.tolist(),
    })
    write_npz(
        out / "router_trace.npz", **trace,
        sample_ids=np.asarray(ids), sample_offsets=np.cumsum([0, *rows]),
    )


@torch.inference_mode()
def estimate(args):
    from freetoken.distributed import DistributedInfo
    from freetoken.engine import Engine, EngineConfig
    from freetoken.gpu_select import assign_gpu
    from freetoken.mm.config import MultimodalConfig
    from freetoken.utils.hf import load_eos_token_ids, load_tokenizer
    from workload import load_workload

    if read_json(args.workload).get("split") != "calibration":
        raise ValueError("Layer importance requires a calibration manifest")
    samples = balanced_subset(load_workload(args.workload), args.max_samples)
    model = args.model.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    identity = model_identity(model)
    settings = {
        "model": str(model),
        "workload_sha256": sha256(args.workload),
        "samples": [sample["id"] for sample in samples],
        "decode_tokens": args.decode_tokens,
        "decode_chunk_size": args.decode_chunk_size,
        "prefill_chunk_size": args.prefill_chunk_size,
        "max_input_tokens": args.max_input_tokens,
        "image_max_tokens": args.image_max_tokens,
        "encoder_weights": args.encoder_weights,
        "memory_ratio": args.memory_ratio,
        "gpu_memory_budget_bytes": args.gpu_memory_budget_bytes,
        "identity": identity,
    }
    settings_path = out / "settings.json"
    if settings_path.exists() and read_json(settings_path) != settings:
        raise ValueError("Existing calibration has different inputs or settings. Use another output directory.")
    write_json(settings_path, settings)
    sample_dir = out / "samples"
    sample_dir.mkdir(exist_ok=True)

    @dataclass(frozen=True)
    class CalibrationConfig(EngineConfig):
        rendezvous_file: str = ""

        @property
        def distributed_addr(self):
            return f"file://{self.rendezvous_file}"

    tokenizer = load_tokenizer(str(model))
    eos_ids = load_eos_token_ids(str(model), tokenizer)
    assign_gpu(args.gpu)
    values = []
    with TemporaryDirectory(dir=out) as rendezvous:
        config = CalibrationConfig(
            model_path=str(model), tp_info=DistributedInfo(0, 1), dtype=torch.bfloat16,
            rendezvous_file=str(Path(rendezvous) / "dist"), max_running_req=1,
            moe_strategy="offload", attention_backend="triton", page_size=1,
            memory_ratio=args.memory_ratio, gpu_memory_budget_bytes=args.gpu_memory_budget_bytes,
            speculative_mode="three_level_gpu", speculative_graph="eager", speculative_prefetch=False,
            speculative_eagle_topk=1, speculative_depth=3, speculative_max_loops=5,
            speculative_preverify_top_h=8, speculative_max_input_tokens=args.max_input_tokens,
            speculative_max_output_tokens=256, max_seq_len_override=args.max_input_tokens + 256,
            mm=MultimodalConfig(image_max_tokens=args.image_max_tokens, encoder_weights=args.encoder_weights),
        )
        engine = Engine(config)
        try:
            if engine.config.model_config.num_experts_per_tok != identity["top_k"]:
                raise ValueError("Expected native Qwen top-8 routing")
            if engine.speculative_runner.online or engine.speculative_runner.use_graph:
                raise RuntimeError("Calibration requires an offline eager speculative runner")
            with torch.cuda.stream(engine.stream):
                states = engine.speculative_runner.state_adapter.states(args.decode_chunk_size)
                for index, sample in enumerate(samples):
                    path = sample_dir / f"{index:04}.npz"
                    if path.exists():
                        with np.load(path, allow_pickle=False) as archive:
                            value = {key: archive[key] for key in archive.files}
                    else:
                        value = calibrate_sample(engine, states, tokenizer, eos_ids, sample, args)
                        write_npz(path, **value)
                    values.append(value)
                    print(f"{index + 1}/{len(samples)} {sample['id']}: {len(value['tokens'])} decode rows", flush=True)
        finally:
            engine.shutdown()
    summarize(out, samples, values, identity)


def estimate_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--workload", type=Path, required=True, help="Prepared calibration.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", help="GPU UUID or index (default first visible GPU)")
    parser.add_argument("--max-samples", type=int, help="Limit calibration with dataset-balanced ordering")
    parser.add_argument("--decode-tokens", type=int, default=8)
    parser.add_argument("--decode-chunk-size", type=int, default=4)
    parser.add_argument("--prefill-chunk-size", type=int)
    parser.add_argument("--max-input-tokens", type=int, default=MAX_INPUT_TOKENS)
    parser.add_argument("--image-max-tokens", type=int, default=IMAGE_MAX_TOKENS)
    parser.add_argument("--encoder-weights", choices=("host", "gpu"), default="host")
    parser.add_argument("--memory-ratio", type=float, default=.90)
    parser.add_argument("--gpu-memory-budget-bytes", type=int)
    args = parser.parse_args(argv)
    limits = (args.max_samples, args.prefill_chunk_size, args.max_input_tokens, args.image_max_tokens,
              args.gpu_memory_budget_bytes)
    if any(value is not None and value <= 0 for value in limits):
        parser.error("Provided sample, input, image, prefill and memory limits must be positive")
    if not 1 <= args.decode_chunk_size <= min(args.decode_tokens, 21) or args.decode_tokens > 256:
        parser.error("Decode chunk must fit the target window and decode tokens must be in [1, 256]")
    if not 0 < args.memory_ratio < 1:
        parser.error("--memory-ratio must be between 0 and 1")
    return args


def main():
    argv = sys.argv[1:]
    if argv[:1] != ["asset"]:
        estimate(estimate_args(argv))
        return
    parser = argparse.ArgumentParser(description="Build a runtime MoDES asset from calibrated importance.")
    parser.add_argument("--importance", type=Path, required=True)
    parser.add_argument("--tau", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv[1:])
    write_modes_asset(args.importance, args.out, args.tau)


if __name__ == "__main__":
    main()
