"""Measure one Pre-Verify policy on a fixed, serial Offload workload."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import uuid

from report import summarize
from workload import (
    IMAGE_MAX_TOKENS, MAX_INPUT_TOKENS, MAX_OUTPUT_TOKENS, load_workload, messages,
    read_manifest, sha256, write_json,
)


DRAFT_DEPTH = 3
LOOP_CAP = 5
KV_PAGES = 32_768
STATIC_BYTES = 22_498_246_656
RESERVE_BYTES = 2_499_805_184


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prefetch-profile", type=Path, required=True)
    parser.add_argument("--policy", choices=("fixed_topk", "modes", "cache_prior", "moe_spec"), required=True)
    parser.add_argument("--top-h", type=int, choices=range(9), default=1)
    parser.add_argument("--modes-calibration", type=Path)
    parser.add_argument("--cache-prior-strength", type=float, default=0.0)
    parser.add_argument("--cache-prior-protected", type=int, default=1)
    parser.add_argument("--cache-prior-calibration", type=Path)
    parser.add_argument("--moe-spec-budget", type=int)
    parser.add_argument("--moe-spec-keep-hits", action="store_true")
    parser.add_argument("--request-limit", type=int, help="Override request count for calibration or a pilot")
    parser.add_argument("--output-limit", type=int, default=MAX_OUTPUT_TOKENS)
    parser.add_argument("--static-budget-bytes", type=int, default=STATIC_BYTES)
    parser.add_argument("--runtime-reserve-bytes", type=int, default=RESERVE_BYTES)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--serve", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 1 <= args.output_limit <= MAX_OUTPUT_TOKENS:
        parser.error(f"--output-limit must be between 1 and {MAX_OUTPUT_TOKENS}")
    if args.request_limit is not None and args.request_limit <= 0:
        parser.error("--request-limit must be positive")
    if min(args.static_budget_bytes, args.runtime_reserve_bytes, args.max_attempts) <= 0:
        parser.error("Memory sizes and --max-attempts must be positive")
    if (args.policy == "modes") != bool(args.modes_calibration):
        parser.error("MoDES requires --modes-calibration")
    if args.policy != "cache_prior" and (args.cache_prior_strength or args.cache_prior_calibration):
        parser.error("Cache-Prior settings require the cache_prior policy")
    if args.policy == "cache_prior" and args.cache_prior_strength and args.cache_prior_calibration is None:
        parser.error("Nonzero Cache-Prior strength requires --cache-prior-calibration")
    if (args.policy == "moe_spec") != (args.moe_spec_budget is not None):
        parser.error("--moe-spec-budget is required with the moe_spec policy")
    if args.moe_spec_keep_hits and args.policy != "moe_spec":
        parser.error("--moe-spec-keep-hits requires the moe_spec policy")
    for option in ("model", "workload", "out", "prefetch_profile", "modes_calibration", "cache_prior_calibration"):
        value = getattr(args, option)
        if value is not None:
            setattr(args, option, value.resolve())
    return args


def request_json(origin, route, *, method="GET", timeout=12):
    with urlopen(Request(origin + route, method=method), timeout=timeout) as response:
        return json.load(response)


def guard(out, process, action, label):
    command = dict(id=uuid.uuid4().hex, action=action, label=label)
    write_json(out / "guard.command.json", command)
    response_file = out / "guard.response.json"
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Server exited while waiting for {action}: {process.returncode}")
        if response_file.exists():
            response = json.loads(response_file.read_text())
            if response["id"] == command["id"]:
                if "error" in response:
                    raise RuntimeError(response["error"])
                return response
        time.sleep(.025)
    raise TimeoutError(f"Probe timed out for {action}: {label}")


def stream_chat(origin, model, job, max_tokens, *, warmup=False):
    body = dict(
        model=model, messages=messages(job), temperature=0.0, top_p=1.0, top_k=-1,
        max_tokens=max_tokens, stream=True, stream_options={"include_usage": True},
        chat_template_kwargs={"enable_thinking": False},
    )
    if warmup:
        body["ignore_eos"] = True
    request = Request(origin + "/v1/chat/completions", data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    content = []
    reasoning = []
    usage = timings = finish = first = None
    started = time.perf_counter()
    try:
        with urlopen(request, timeout=180) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                chunk = json.loads(data)
                if "error" in chunk:
                    raise RuntimeError(chunk["error"])
                usage = chunk.get("usage") or usage
                timings = chunk.get("timings") or timings
                for choice in chunk.get("choices", []):
                    finish = choice.get("finish_reason") or finish
                    delta = choice.get("delta", {})
                    text = delta.get("content")
                    thought = delta.get("reasoning_content")
                    if text or thought:
                        if first is None:
                            first = time.perf_counter()
                        content.append(text or "")
                        reasoning.append(thought or "")
    except HTTPError as error:
        raise RuntimeError(f"{job['id']}: the API returned {error.code}: {error.read().decode(errors='replace')}") from error
    elapsed = time.perf_counter() - started
    if usage is None or timings is None or finish not in ("stop", "length"):
        raise RuntimeError(f"Incomplete streaming response for {job['id']}: {finish=}")
    if usage["completion_tokens"] > max_tokens or usage["prompt_tokens"] != job["prompt_tokens"]:
        raise RuntimeError(f"Tokenization or output limit diverged from the manifest for {job['id']}: {usage}")
    return dict(
        id=job["id"], dataset=job["dataset"], image_tokens=job["image_tokens"],
        usage=usage, timings=timings, finish_reason=finish, latency_seconds=elapsed,
        ttft_seconds=first - started if first is not None else None,
        content="".join(content), reasoning_content="".join(reasoning),
    )


def _delta(before, after):
    delta = {key: after["counts"][key] - value for key, value in before["counts"].items()}
    delta["native_compilations"] = sum(
        before["native_libraries"].get(path) != modified for path, modified in after["native_libraries"].items()
    )
    return delta


def serve(args):
    from freetoken.server import launch_server

    memory_ratio = math.nextafter(
        args.static_budget_bytes / (args.static_budget_bytes + args.runtime_reserve_bytes), math.inf,
    )
    argv = [
        "--model", str(args.model), "--host", "127.0.0.1", "--port", str(args.serve),
        "--moe-strategy", "offload", "--moe-cpu-threads", "12", "--dtype", "bfloat16",
        "--max-running-requests", "1", "--cuda-graph-max-bs", "1", "--attention-backend", "triton",
        "--memory-ratio", str(memory_ratio), "--num-tokens", str(KV_PAGES),
        "--max-seq-len-override", "8192", "--max-output-tokens", str(MAX_OUTPUT_TOKENS),
        "--page-size", "1", "--speculative-eagle-topk", "1", "--enable-timings-report",
        "--moe-collect-stats", "--moe-cache-auto", "--speculative-mode", "three_level_gpu",
        "--speculative-depth", str(DRAFT_DEPTH), "--speculative-max-loops", str(LOOP_CAP),
        "--speculative-graph", "full", "--speculative-max-input-tokens", str(MAX_INPUT_TOKENS),
        "--speculative-max-output-tokens", str(MAX_OUTPUT_TOKENS),
        "--image-max-tokens", str(IMAGE_MAX_TOKENS), "--mm-encoder-weights", "host",
        "--speculative-preverify-policy", args.policy, "--speculative-preverify-top-h", str(args.top_h),
        "--speculative-preverify-replacement", "zero",
    ]
    if args.policy == "modes":
        argv += ["--speculative-modes-calibration", str(args.modes_calibration)]
    if args.policy == "cache_prior":
        argv += [
            "--speculative-cache-prior-strength", str(args.cache_prior_strength),
            "--speculative-cache-prior-protected", str(args.cache_prior_protected),
        ]
        if args.cache_prior_calibration is not None:
            argv += ["--speculative-cache-prior-calibration", str(args.cache_prior_calibration)]
    if args.moe_spec_budget is not None:
        argv += ["--speculative-moe-spec-budget", str(args.moe_spec_budget)]
    if args.moe_spec_keep_hits:
        argv.append("--speculative-moe-spec-keep-hits")
    write_json(args.out / "server_argv.json", argv)
    launch_server(argv=argv)


def run(args):
    manifest = read_manifest(args.workload)
    if (manifest["max_input_tokens"], manifest["image_max_tokens"], manifest["max_output_tokens"]) != (
        MAX_INPUT_TOKENS, IMAGE_MAX_TOKENS, MAX_OUTPUT_TOKENS
    ):
        raise ValueError("Workload budgets do not match the serving contract")
    jobs = load_workload(args.workload)[:args.request_limit]
    warm_jobs = load_workload(args.workload, key="warmup")
    if not (any(job.get("image") for job in warm_jobs) and any(not job.get("image") for job in warm_jobs)):
        raise ValueError("Warmup requires text and image requests")
    args.out.mkdir(parents=True, exist_ok=False)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    origin = f"http://127.0.0.1:{port}"
    server = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--serve", str(port)]
    env = dict(os.environ, PYTHONUNBUFFERED="1", FREETOKEN_BENCHBW_PATH=str(args.prefetch_profile))
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    write_json(args.out / "command.json", dict(command=server, cwd=os.getcwd(), cache_dirs={
        key: env.get(key) for key in ("CUDA_VISIBLE_DEVICES", "TRITON_CACHE_DIR", "TVM_FFI_CACHE_DIR",
                                     "FLASHINFER_WORKSPACE_BASE", "PYTHONPATH")
    }))
    with (args.out / "server.log").open("w") as log:
        process = subprocess.Popen(server, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        write_json(args.out / "active_server.json", dict(pid=process.pid))
        try:
            return _measure(args, origin, process, jobs, warm_jobs)
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=10)
            (args.out / "active_server.json").unlink(missing_ok=True)


def _measure(args, origin, process, jobs, warm_jobs):
    deadline = time.monotonic() + 1200
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Server exited with code {process.returncode}, see {args.out / 'server.log'}")
        try:
            if request_json(origin, "/health").get("maintenance") == "serving":
                break
        except URLError:
            pass
        time.sleep(1)
    else:
        raise TimeoutError("Server did not become ready")

    runtime = json.loads((args.out / "runtime.json").read_text())
    plan = runtime["memory_plan"]
    expected = ("offload", 1, 1, "full", DRAFT_DEPTH, LOOP_CAP, args.policy, 0)
    actual = tuple(runtime[key] for key in (
        "backend", "concurrency", "cuda_graph_max_bs", "graph", "depth", "loops", "policy", "cpu_threads"
    ))
    if (actual != expected or runtime["moe_spec_budget"] != args.moe_spec_budget
            or runtime["moe_spec_keep_hits"] != args.moe_spec_keep_hits
            or plan["budget_bytes"] != args.static_budget_bytes
            or plan["runtime_reserve_bytes"] != args.runtime_reserve_bytes or plan["kv_pages"] != KV_PAGES):
        raise RuntimeError(f"Unexpected serving configuration: {runtime}")
    prefetch = json.loads((args.out / "prefetch_runtime.json").read_text())
    if (prefetch["preverify_rows"], prefetch["verify_rows"]) != (DRAFT_DEPTH + 1, (DRAFT_DEPTH + 1) * LOOP_CAP + 1):
        raise RuntimeError(f"Unexpected speculation widths: {prefetch}")
    modes_calibration = args.modes_calibration.read_bytes() if args.modes_calibration else None
    modes_asset = json.loads(modes_calibration) if modes_calibration else {}
    config = dict(
        **runtime, requests=len(jobs), max_output_tokens=args.output_limit,
        workload_sha256=sha256(args.workload.read_bytes()),
        budget_bytes=plan["budget_bytes"], kv_pages=plan["kv_pages"], expert_slots=plan["final_slots"],
        cache_prior_strength=args.cache_prior_strength, cache_prior_protected=args.cache_prior_protected,
        cache_prior_calibration_sha256=(sha256(args.cache_prior_calibration.read_bytes())
                                        if args.cache_prior_calibration else None),
        modes_calibration_sha256=sha256(modes_calibration) if modes_calibration else None,
        modes_tau=modes_asset.get("tau"),
        modes_target_h=modes_asset.get("threshold_selection", {}).get("h"),
    )
    model = request_json(origin, "/v1/models")["data"][0]["id"]
    for job in warm_jobs:
        stream_chat(origin, model, job, 24, warmup=True)
    print("Warmup completed for text and image requests", flush=True)

    attempts = []
    for attempt in range(1, args.max_attempts + 1):
        result = request_json(origin, "/v1/cache/flush?timeout=60", method="POST", timeout=90)
        if result.get("status") != "ok":
            raise RuntimeError(f"Prefix cache did not flush: {result}")
        guard(args.out, process, "reset", f"attempt{attempt}")
        before = guard(args.out, process, "counts", f"attempt{attempt}")
        stats_before = request_json(origin, "/v1/stats")
        results = []
        with (args.out / f"attempt{attempt}.jsonl").open("w") as stream:
            for index, job in enumerate(jobs):
                label = f"attempt{attempt}/request{index + 1}"
                guard(args.out, process, "start", label)
                item = stream_chat(origin, model, job, args.output_limit)
                item["telemetry"] = guard(args.out, process, "stop", label)["telemetry"]
                results.append(item)
                stream.write(json.dumps(item, separators=(",", ":"), ensure_ascii=False) + "\n")
                stream.flush()
                print(f"{label}: {job['id']} {item['usage']['completion_tokens']} tokens in "
                      f"{item['latency_seconds']:.2f}s", flush=True)
        after = guard(args.out, process, "counts", f"attempt{attempt}")
        stats_after = request_json(origin, "/v1/stats")
        delta = _delta(before, after)
        invalid = any(delta[key] for key in ("triton_compilations", "graph_captures", "native_compilations"))
        attempts.append(dict(attempt=attempt, valid=not invalid, compilation_delta=delta,
                             counts_before=before["counts"], counts_after=after["counts"]))
        write_json(args.out / "compile_audit.json", attempts)
        if invalid:
            print(f"Discarded attempt {attempt}: {delta}", flush=True)
            continue
        if after["counts"]["graph_captures"] == 0:
            raise RuntimeError("No serving CUDA Graph capture was observed")
        request_delta = stats_after["requests"]["completed"] - stats_before["requests"]["completed"]
        completion_delta = (stats_after["requests"]["completion_tokens_total"]
                            - stats_before["requests"]["completion_tokens_total"])
        if request_delta != len(jobs) or completion_delta != sum(r["usage"]["completion_tokens"] for r in results):
            raise RuntimeError("Server and client request or token counters disagreed")
        if any(result["timings"]["cache_n"] != 0 for result in results):
            raise RuntimeError("A measured request hit the prefix cache")
        summary = dict(config=config, accepted_attempt=attempt, compilation_delta=delta,
                       **summarize(results, config))
        write_json(args.out / "summary.json", summary)
        print(json.dumps(summary["overall"], indent=2), flush=True)
        return summary
    raise RuntimeError(f"No compilation-free batch in {args.max_attempts} attempts")


def terminate(_signum, _frame):
    raise KeyboardInterrupt


if sys.argv[1:].count("--serve"):
    from probe import install

    worker_args = parse_args()
    install(worker_args.out, worker_args.static_budget_bytes + worker_args.runtime_reserve_bytes)


if __name__ == "__main__":
    args = parse_args()
    if args.serve is None:
        signal.signal(signal.SIGTERM, terminate)
        run(args)
    else:
        serve(args)
