# benchmarks

Run from the repo root with `PYTHONPATH=python:.`, pinned to one GPU
(`CUDA_VISIBLE_DEVICES=0`). Each script's `--help` / docstring has the details.

**`bench_trispec.py`** runs the [Qwen and Gemma 4 offline profiles](../docs/speculative_execution.md#offline-continuous-trispec-with-shared-prefill).
Preview the main configuration with `python benchmarks/bench_trispec.py --model q36 --dry-run`.
Select `--model q35_122b_fp8` for Qwen3.5-122B-A10B-FP8 on one 80 GiB GPU with a memory ratio of 0.90.
This profile also supports `--gpu-budget-gib 40` and `--bs 16`.
On Qwen3.6 and Gemma 4, choose `--method ar|fixed|adaptive|mtp-evict|specmoe|tri`.
The default SpecMoE variant uses four serial drafts over resident experts.

**`prepare_trispec.py`** builds the 64-request CNN/DailyMail, MMLU-Pro and
MMSpec panels from local test splits. See the [BS1 through BS32 sweep](../docs/speculative_execution.md#cnndailymail-mmlu-pro-and-mmspec)
for model paths, supported methods, image handling and output metrics.

**`calibrate_trispec.py`** compares prefetch policies and quotas on separate screening
and confirmation prompts. See [122B FP8 prefetch calibration](../docs/speculative_execution.md#122b-fp8-prefetch-calibration)
for the input format, selection criteria and a reproduction command.

**`bench_decode_moe.py`** — bs=1 decode tok/s of a served MoE model. Spawns `ft serve`
per backend and times token arrivals over streamed `/v1/chat/completions`, so numbers
include the full serving path. AIME-25 prompt, checkpoint-recommended sampling.

```bash
python benchmarks/bench_decode_moe.py --model /path/to/model --backend offload,cpu,hybrid
```

**`bench_load_weight_generic.py`** — expert-bank load time: serial vs parallel O_DIRECT
vs pre-repacked FTW, each mode in its own subprocess. Linux-only; stages the FTW under
`/var/tmp` (`--ftw-dir` overrides; roughly checkpoint-sized).

```bash
python benchmarks/bench_load_weight_generic.py --model /path/to/model
```

**`bench_offload_cache_copy.py`** — synthetic (no checkpoint): per-layer decode expert
copy cost (`ensure_experts` + `copy_missing`), swept over bank layout x cache slots x
batch size x miss rate.

```bash
python benchmarks/bench_offload_cache_copy.py
```

For host RAM vs PCIe bandwidth and the offload/hybrid backend pick, use `ft bench bw`
instead — it writes the JSON profile the engine reads.
