"""Audit and aggregate the Pre-Verify policy measurements."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics

from workload import DATASETS, write_json


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _mean(values):
    return statistics.mean(values) if values else None


def _p95(values):
    if len(values) < 2:
        return values[0] if values else None
    return statistics.quantiles(values, n=20, method="inclusive")[-1]


def _verify_counts(result, *, config):
    telemetry = result["telemetry"]
    counters = telemetry["counters"]
    calls = telemetry["preverify"]
    windows = telemetry["windows"]
    rows = sum(sum(call["widths"]) for call in calls)
    native = counters["preverify_native_routes"]
    retained = counters["preverify_retained_routes"]
    threshold = counters["preverify_threshold_retained_routes"]
    hits = counters["preverify_extra_hit_routes"]
    total_native = rows * config["layers"] * config["native_top_k"]
    if native != total_native or not threshold <= retained <= native or retained != threshold + hits:
        raise RuntimeError(f"Pre-Verify route counters disagree with valid rows for {result['id']}")
    if config["policy"] == "fixed_topk" and threshold != rows * config["layers"] * config["top_h"]:
        raise RuntimeError(f"Wrong fixed top-h route count for {result['id']}")
    if config["policy"] == "moe_spec":
        layers = len(calls) * config["layers"]
        keep_hits = config.get("moe_spec_keep_hits", False)
        budgeted = counters["moe_spec_cold_experts" if keep_hits else "moe_spec_unique_experts"]
        if ((not keep_hits and retained != native) or counters["moe_spec_layer_calls"] != layers
                or counters["moe_spec_budget_violations"]
                or not 0 <= budgeted <= layers * config["moe_spec_budget"]):
            raise RuntimeError(f"MoE-Spec routing exceeded its budget or missed a layer for {result['id']}")
    if config["policy"] == "cache_prior":
        cce_native = counters.get("cce_native_routes", 0)
        cce_replaced = counters.get("cce_replaced_routes", 0)
        cce_ready = counters.get("cce_ready_routes", 0)
        if retained != native or not 0 <= cce_replaced <= cce_native <= native or not 0 <= cce_ready <= cce_native:
            raise RuntimeError(f"Invalid Cache-Prior counters for {result['id']}")
        if config["cache_prior_strength"] and cce_native != native:
            raise RuntimeError(f"Cache-Prior did not record all native routes for {result['id']}")
        if not config["cache_prior_strength"] and cce_replaced:
            raise RuntimeError(f"Zero-strength Cache-Prior replaced experts for {result['id']}")

    drafted = sum(window["drafted"] for window in windows)
    accepted = sum(min(window["accepted"], len(window["output"])) for window in windows)
    timings = result["timings"]
    if (drafted, accepted) != (timings["draft_n"], timings["draft_n_accepted"]):
        raise RuntimeError(f"Full Verify counters disagree with timings for {result['id']}")
    if len({window["uid"] for window in windows}) > 1:
        raise RuntimeError(f"Non-serial trace for {result['id']}")

    overlap = inner_bonus_count = inner_bonus_survived = 0
    nonempty_windows = [window for window in windows if window["drafted"]]
    for window in nonempty_windows:
        candidate, output, loops = window["candidates"], window["output"], window["loops"]
        if window["drafted"] != len(candidate) or len(loops) > config["loops"]:
            raise RuntimeError(f"Invalid Full Verify window for {result['id']}")
        if any(inner["drafted"] > config["depth"] for inner in loops):
            raise RuntimeError(f"Invalid inner Draft width for {result['id']}")
        prefix = next((index for index, (a, b) in enumerate(zip(candidate, output)) if a != b),
                      min(len(candidate), len(output)))
        if prefix != min(window["accepted"], len(output)):
            raise RuntimeError(f"Token IDs disagree with the accepted prefix for {result['id']}")
        overlap += prefix
        for inner in loops:
            if inner["returned"] > inner["accepted"]:
                inner_bonus_count += 1
                inner_bonus_survived += inner["offset"] + inner["accepted"] < prefix
    return dict(
        rows=rows, drafted=drafted, accepted=accepted, overlap=overlap,
        windows=len(windows), nonempty_windows=len(nonempty_windows),
        full_returned=sum(len(window["output"]) for window in nonempty_windows),
        inner_loops=sum(len(window["loops"]) for window in nonempty_windows),
        inner_bonus_count=inner_bonus_count, inner_bonus_survived=inner_bonus_survived,
    )


def summarize(results, config):
    totals = [_verify_counts(r, config=config) for r in results]

    def metrics(indices):
        part = [results[i] for i in indices]
        checks = [totals[i] for i in indices]
        preverify = [call for r in part for call in r["telemetry"]["preverify"]]
        stream = [call["stream_ms"] for call in preverify]
        host = [call["host_ms"] for call in preverify]

        def counter(key):
            return sum(r["telemetry"]["counters"].get(key, 0) for r in part)

        def total(key):
            return sum(check[key] for check in checks)

        rows = total("rows")
        native = counter("preverify_native_routes")
        retained = counter("preverify_retained_routes")
        threshold_retained = counter("preverify_threshold_retained_routes")
        demand = counter("preverify_demand_loads_bytes")
        layer = counter("layer_prefetch_loads_bytes")
        gap = counter("gap_prefetch_loads_bytes")
        cce_native = counter("cce_native_routes")
        cce_replaced = counter("cce_replaced_routes")
        cce_ready = counter("cce_ready_routes")
        accepted = total("accepted")
        drafted = total("drafted")
        nonempty = total("nonempty_windows")
        completion_tokens = sum(r["usage"]["completion_tokens"] for r in part)
        wall = sum(r["latency_seconds"] for r in part)
        mib = 1 << 20
        return dict(
            requests=len(part),
            prompt_tokens=sum(r["usage"]["prompt_tokens"] for r in part),
            completion_tokens=completion_tokens, wall_seconds=wall,
            tokens_per_second=_ratio(completion_tokens, wall),
            ttft_seconds=_mean([r["ttft_seconds"] for r in part if r["ttft_seconds"] is not None]),
            skip_before_hit=_ratio(native - threshold_retained, native),
            actual_skip=_ratio(native - retained, native),
            native_routes=native, threshold_retained_routes=threshold_retained, retained_routes=retained,
            extra_hit_routes=counter("preverify_extra_hit_routes"),
            cce_native_routes=cce_native, cce_replaced_routes=cce_replaced, cce_ready_routes=cce_ready,
            cce_replacement_rate=_ratio(cce_replaced, cce_native),
            moe_spec_unique_experts_per_layer=_ratio(counter("moe_spec_unique_experts"), counter("moe_spec_layer_calls")),
            moe_spec_cold_experts_per_layer=_ratio(counter("moe_spec_cold_experts"), counter("moe_spec_layer_calls")),
            preverify_valid_rows=rows, preverify_calls=len(preverify),
            preverify_gpu_ms_per_call=_mean(stream),
            preverify_gpu_p50_ms=statistics.median(stream) if stream else None,
            preverify_gpu_p95_ms=_p95(stream), preverify_host_ms_per_call=_mean(host),
            preverify_gpu_ms_per_valid_row=_ratio(sum(stream), rows),
            preverify_demand_bytes=demand, preverify_layer_prefetch_bytes=layer,
            gap_prefetch_bytes=gap, preverify_total_bytes=demand + layer + gap,
            preverify_direct_mib_per_valid_row=_ratio((demand + layer) / mib, rows),
            preverify_mib_per_valid_row=_ratio((demand + layer + gap) / mib, rows),
            decode_expert_h2d_bytes=counter("logical_total_bytes"),
            full_drafted=drafted, full_accepted=accepted, full_acceptance=_ratio(accepted, drafted),
            full_verify_windows=total("windows"), nonempty_full_verify_windows=nonempty,
            full_accepted_per_nonempty_window=_ratio(accepted, nonempty),
            actual_loops_per_nonempty_window=_ratio(total("inner_loops"), nonempty),
            provisional_full_prefix_overlap=_ratio(total("overlap"), total("full_returned")),
            preverify_bonus_survival=_ratio(total("inner_bonus_survived"), total("inner_bonus_count")),
        )

    per_dataset = {
        dataset: metrics(indices)
        for dataset in DATASETS
        if (indices := [i for i, result in enumerate(results) if result["dataset"] == dataset])
    }
    return dict(overall=metrics(range(len(results))), datasets=per_dataset)


OBJECTIVES = ("preverify_mib_per_valid_row", "preverify_gpu_ms_per_valid_row", "full_acceptance")


def pareto_front(rows):
    def dominates(left, right):
        io, latency, acceptance = OBJECTIVES
        return (left[io] <= right[io] and left[latency] <= right[latency]
                and left[acceptance] >= right[acceptance]
                and any(left[key] != right[key] for key in OBJECTIVES))

    active = [row for row in rows if all(row[key] is not None for key in OBJECTIVES)]
    return [row for row in active if not any(dominates(other, row) for other in active)]


def _write_csv(path, rows):
    with path.open("w", newline="") as stream:
        fields = dict.fromkeys(key for row in rows for key in row)
        writer = csv.DictWriter(stream, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def _plot(path, rows, frontier):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    io, latency, acceptance = OBJECTIVES
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), layout="constrained")
    colors = {"fixed_topk": "#0072b2", "modes": "#00855a", "cache_prior": "#c25200", "moe_spec": "#7044a1"}
    labels = {"fixed_topk": "Top-h + hit", "modes": "MoDES + hit", "cache_prior": "Cache-Prior", "moe_spec": "MoE-Spec"}
    colors["moe_spec_hits"] = "#8e44ad"
    labels["moe_spec_hits"] = "MoE-Spec + hit"
    for ax, key, x_label in zip(
        axes, (io, latency), ("Expert H2D (MiB per valid row)", "Pre-Verify latency (ms per valid row)"),
        strict=True,
    ):
        points = sorted((row[key], -row[acceptance] * 100) for row in rows
                        if row[key] is not None and row[acceptance] is not None)
        envelope = []
        for cost, negative_acceptance in points:
            if not envelope or -negative_acceptance > envelope[-1][1]:
                envelope.append((cost, -negative_acceptance))
        if envelope:
            costs, accuracy = zip(*envelope)
            ax.step((*costs, points[-1][0]), (*accuracy, accuracy[-1]), where="post",
                    color="#4e4e4e", alpha=.55, linewidth=1.2, zorder=1)
        used_labels = set()
        for row in rows:
            if row[key] is None or row[acceptance] is None:
                continue
            policy = row["policy"]
            if row["moe_spec_keep_hits"]:
                policy = "moe_spec_hits"
            ax.scatter(row[key], row[acceptance] * 100, color=colors[policy],
                       label=labels[policy] if policy not in used_labels else None,
                       s=67 if row in frontier else 32,
                       edgecolors="#171717" if row in frontier else "none")
            if row["moe_spec_budget"] is not None:
                label = f"B={row['moe_spec_budget']}"
            elif row["matched_h"] is not None:
                label = "0 (shared)" if row["shared_with"] else str(row["matched_h"])
            else:
                label = None
            if label is not None:
                ax.annotate(label, (row[key], row[acceptance] * 100),
                            xytext=(4, 4), textcoords="offset points", fontsize=8, color=colors[policy])
            used_labels.add(policy)
        ax.set_xlabel(x_label)
        ax.set_ylabel("Full Verify acceptance (%)")
        ax.grid(alpha=.2)
        ax.legend(frameon=False)
    fig.suptitle("Pre-Verify policy comparison | Offload BS1 | Draft 3 and loop cap 5\n"
                 "Lines show each projected frontier. Outlined points are on the three-metric frontier.")
    fig.savefig(path, dpi=185, facecolor="white")


def compare(case_dirs, out, *, plot=False):
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    identity = None
    for directory in case_dirs:
        summary = json.loads((directory / "summary.json").read_text())
        config = summary["config"]
        comparable = tuple(config[key] for key in ("workload_sha256", "requests", "max_output_tokens",
                                                   "budget_bytes", "kv_pages", "expert_slots"))
        if identity is None:
            identity = comparable
        if comparable != identity:
            raise ValueError(f"Differing workload or GPU capacity in {directory}")
        matched_h = {"fixed_topk": config["top_h"], "modes": config.get("modes_target_h"),
                     "cache_prior": config["cache_prior_protected"], "moe_spec": None}[config["policy"]]
        setting = dict(case=directory.name, policy=config["policy"], matched_h=matched_h,
                       shared_with="modes" if config["policy"] == "fixed_topk" and matched_h == 0 else None,
                       moe_spec_budget=config.get("moe_spec_budget"),
                       moe_spec_keep_hits=config.get("moe_spec_keep_hits", False),
                       cache_prior_strength=config["cache_prior_strength"],
                       cache_prior_protected=config["cache_prior_protected"],
                       modes_calibration_sha256=config["modes_calibration_sha256"],
                       modes_tau=config["modes_tau"])
        rows.append(dict(**setting, dataset="overall", **summary["overall"]))
        rows.extend(dict(**setting, dataset=dataset, **metrics)
                    for dataset, metrics in summary["datasets"].items())
    for row in rows:
        row.setdefault("moe_spec_unique_experts_per_layer", None)
        row.setdefault("moe_spec_cold_experts_per_layer", None)
    overall = [row for row in rows if row["dataset"] == "overall"]
    frontier = pareto_front(overall)
    _write_csv(out / "comparison.csv", rows)
    if frontier:
        _write_csv(out / "pareto.csv", frontier)
    write_json(out / "comparison.json", dict(rows=rows, frontier=frontier))
    if plot:
        _plot(out / "preverify_pareto.png", overall, frontier)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plot", action="store_true", help="Render a PNG using matplotlib")
    parser.add_argument("cases", type=Path, nargs="+")
    args = parser.parse_args()
    compare(args.cases, args.out, plot=args.plot)
