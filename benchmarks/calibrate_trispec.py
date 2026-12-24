"""Calibrate Qwen3.5-122B-A10B-FP8 TriSpec on a dedicated set of tokenized prompts."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import freetoken
from bench_trispec import digest
from freetoken.trispec import FP8_TASKS as TASKS


def candidates(bs):
    # Keep the original policy first. Order is top-k, Pre, Full, gap capacity.
    if bs in (1, 2):
        return [
            "priority:4:1:1:9", "priority:4:1:2:9", "priority:4:2:2:17", "off",
            "direct:4:1:1:9", "staged:4:1:1:9", "priority:2:1:1:9",
            "priority:4:0:1:1", "priority:4:1:1:17", "priority:4:2:1:9",
        ]
    return [
        "direct:4:1:1:9", "direct:4:1:4:9", "direct:4:1:2:9", "direct:4:1:8:9",
        "off", "priority:4:1:1:9", "staged:4:1:1:9", "direct:2:1:1:9",
        "direct:4:2:1:9", "direct:4:1:1:17", "direct:4:2:4:17",
    ]


def flags(spec):
    mode, *limits = spec.split(":")
    return ["--prefetch", mode] + (["--prefetch-limits", *limits] if limits else [])


def split(path, bs):
    data = json.loads(path.read_bytes())
    # TriSpec depth is task independent. Interleave all three tasks in one queue.
    screen, confirm = (6, 6) if bs == 16 else (3, 4)
    n = screen + confirm
    rows = [row for group in zip(*(data[k][:n] for k in TASKS)) for row in group]
    if any(not isinstance(r, list) or not 1 <= len(r) <= 450 or
           any(type(t) is not int or t < 0 for t in r) for r in rows):
        raise ValueError("Expected 1..450 nonnegative token IDs per calibration prompt")
    if len(set(map(tuple, rows))) != n * len(TASKS):
        raise ValueError(f"Provide at least {n} distinct calibration prompts per task")
    return rows[:screen * len(TASKS)], rows[screen * len(TASKS):]


def measure(args, phase, rows, length, spec):
    root = args.output_dir / phase
    root.mkdir(parents=True, exist_ok=True)
    name = f"g{args.gpu_budget_gib}_bs{args.bs}_{spec.replace(':', '_')}"
    result = root / f"{name}.json"
    inputs = root / f"inputs_g{args.gpu_budget_gib}_bs{args.bs}.json"
    encoded = json.dumps({TASKS[0]: rows})
    if inputs.exists():
        if inputs.read_text() != encoded:
            raise ValueError(f"Different prompts in {inputs}, choose a new output directory")
    else:
        inputs.write_text(encoded)
    driver = Path(__file__).with_name("bench_trispec.py")
    cmd = [sys.executable, "-u", str(driver), "--model", "q35_122b_fp8", "--target", str(args.target),
           "--inputs", str(inputs), "--output", str(result), "--limit", str(len(rows)),
           "--max-tokens", str(length), "--gpu-budget-gib", str(args.gpu_budget_gib),
           "--bs", str(args.bs), *flags(spec)]
    if result.exists() and not args.resume:
        raise FileExistsError(result)
    if not result.exists():
        print(phase, name, flush=True)
        with result.with_suffix(".log").open("a" if args.resume else "x") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    run = json.loads(result.read_bytes())
    meta, metrics = run["meta"], run["metrics"]
    live = metrics["effective_prefetch"]
    mode, *limits = spec.split(":")
    top, pre, full, gap = map(int, limits) if limits else (4, 0, 0, 0)
    expected = dict(enabled=mode != "off", top_k=top, pre=pre, full=[0] + [full] * 47,
                    gap_capacity=gap, staged=mode in ("staged", "priority"), priority=mode == "priority")
    if (live != expected or meta["inputs_sha256"] != digest(inputs) or run["inputs"] != rows
            or meta["profile"]["model"] != "q35_122b_fp8" or meta["profile"]["method"] != "tri"
            or meta["target_config_sha256"] != digest(args.target / "config.json")
            or meta["target"] != str(args.target) or meta["script_sha256"] != digest(driver)
            or meta["source"] != args.source or meta["profile"]["prefetch"] != mode
            or meta["max_tokens"] != length or meta["profile"]["bs"] != args.bs
            or meta["engine_options"]["gpu_memory_budget_bytes"] != args.gpu_budget_gib * 2**30):
        raise ValueError(f"Unexpected calibration configuration in {result}")
    print(phase, spec, round(run["tokens_per_second"], 3), "tok/s", flush=True)
    return run


def pooled(runs):
    tokens = sum(r["visible_tokens"] for r in runs)
    traffic = sum(r["metrics"]["logical_total_bytes"] + r["metrics"]["routed_prefill_bytes"] for r in runs)
    submitted = sum(s["draft_n"] for r in runs for s in r["stats"])
    accepted = sum(s["draft_n_accepted"] for r in runs for s in r["stats"])
    if not submitted:
        raise ValueError("No proposals reached Full verification on these calibration prompts")
    return dict(tokens_per_second=tokens / sum(r["wall_seconds"] for r in runs),
                bytes_per_token=traffic / tokens, outer_acceptance=accepted / submitted)


def eligible(row, ref):
    return (row["bytes_per_token"] <= 1.02 * ref["bytes_per_token"]
            and row["outer_acceptance"] >= ref["outer_acceptance"] - 0.02)


def calibrate(args):
    root = Path(freetoken.__file__).parent
    args.source = {str(p.relative_to(root)): digest(p) for p in root.rglob("*.py")}
    screen, confirm = split(args.inputs, args.bs)
    specs = candidates(args.bs)
    base = specs[0]
    scores = {s: pooled([measure(args, "screen", screen, 64, s)]) for s in specs}
    # Off is a control. Recheck the best live alternative against the original,
    # reversing their order to reduce sensitivity to clock and load drift.
    valid = [s for s in specs[1:] if s != "off" and eligible(scores[s], scores[base])]
    best = max(valid, key=lambda s: scores[s]["tokens_per_second"], default=base)
    finalists = list(dict.fromkeys([base, best]))
    trials = {s: [] for s in finalists}
    for i, order in enumerate((finalists, reversed(finalists))):
        for s in order:
            trials[s].append(measure(args, f"confirm{i}", confirm, 96, s))
    final = {s: pooled(runs) for s, runs in trials.items()}
    ref, row = final[base], final[best]
    wins = all(r["tokens_per_second"] > b["tokens_per_second"] for r, b in zip(trials[best], trials[base]))
    promote = wins and eligible(row, ref) and row["tokens_per_second"] >= 1.02 * ref["tokens_per_second"]
    selected = best if promote else base
    summary = dict(bs=args.bs, gpu_budget_gib=args.gpu_budget_gib, screen=scores, confirmation=final,
                   selected=selected, arguments=flags(selected))
    out = args.output_dir / f"g{args.gpu_budget_gib}_bs{args.bs}_selection.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(out, " ".join(flags(selected)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True, help="Calibration-only JSON in bench_trispec format")
    parser.add_argument("--bs", type=int, choices=(1, 2, 4, 8, 16), required=True)
    parser.add_argument("--gpu-budget-gib", type=int, choices=(40, 80), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted run on the same hardware and code")
    args = parser.parse_args()
    tmp = args.output_dir.resolve() / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    os.environ.update(TMPDIR=str(tmp), TEMP=str(tmp), TMP=str(tmp))
    calibrate(args)


if __name__ == "__main__":
    main()
