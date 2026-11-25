# Three-level Pre-Verify policy comparison

This benchmark compares fixed top-h plus ready hits, MoDES plus ready hits, and
Cache-Prior on Qwen3.6-35B-A3B BF16. Runs use Offload, server concurrency 1,
native MTP draft depth 3, a loop cap of 5, full CUDA Graphs, and at most 256
generated tokens per request. Use the same GPU, checkpoint, vision settings,
and static memory budget for every case.

## Prepare the workload and calibration

Run the commands from the checkout with the FreeToken Python environment
active and CUDA 13 available on `PATH`. Set `model` to the local BF16 checkpoint
and `out` to a new directory. The workload builder uses PyArrow to read the
local GSM8K data. It reads the local HumanEval copy and downloads images from
the pinned MMSpec revision.

```bash
export PYTHONPATH="$PWD/python"
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$PWD/.venv/bin:$CUDA_HOME/bin:$PATH"

python benchmarks/preverify_policy/workload.py --model "$model" --out "$out/workload"
python -m freetoken.moe.benchbw --model "$model" --cpu-threads 12 \
  --max-running-requests 1 --speculative-depth 3 --speculative-max-loops 5 \
  -o "$out/prefetch.json"
python benchmarks/preverify_policy/calibrate.py --model "$model" \
  --workload "$out/workload/calibration.json" --out "$out/calibration" \
  --max-samples 12 --decode-tokens 8
```

The evaluation manifest has 16 requests each from GSM8K, HumanEval, and
MMSpec. The calibration manifest uses disjoint IDs. The calibration command
replays exact teacher tokens with one routed layer ablated at a time, records
its KL contribution, and saves the native router trace and per-layer logit
ranges. The 12 calibration samples are balanced across the three datasets.

For each `h`, fit one global MoDES cutoff to skip `(8-h)/8` of the native
routes in the teacher trace. Score every native route with its router weight
times the layer's importance. During serving, keep routes above or at the
cutoff and any ready native expert hits. The evaluation reports skip rates
both before and after retaining those hits.
At `h=0` both policies retain only ready hits. The fixed `h=0` case measures
this shared behavior and requires no MoDES calibration.

```bash
python benchmarks/preverify_policy/plan_points.py --calibration "$out/calibration" \
  --cache-prior-strength 0.5 --out "$out/points"
```

Cache-Prior protects the top native `h` experts and adds a bias to ready
experts among the remaining candidates. It fills the `8-h` open slots by
reranking those candidates. The settings share the same bias strength.
The benchmark reports measured H2D and the rate of native route substitution.

## Measure and report

```bash
python benchmarks/preverify_policy/run_matrix.py --model "$model" \
  --workload "$out/workload/evaluation.json" --prefetch-profile "$out/prefetch.json" \
  --plan "$out/points/matrix.json" --out "$out/evaluation"
```

The default matrix has 14 settings and 48 requests per setting. Pass `--h 0`
to `plan_points.py` to generate only the two `h=0` cases. Reuse the same command
and output directory to resume completed settings. `status.json` points to
the accepted case directories. Pass those directories to
`python benchmarks/preverify_policy/report.py --out "$out/report"`.
Add `--plot` from a Python environment with matplotlib to render the
three-objective Pareto projections.

The report includes total expert H2D and H2D per valid Pre-Verify input row,
per-batch Pre-Verify CUDA-event time, Full Verify accepted/submitted tokens
and accepted tokens per nonempty window. It provides pooled and per-dataset
metrics.

To compare MoE-Spec, add cases such as
`{"id":"moe-spec-b16","policy":"moe_spec","moe_spec_budget":16}` to a matrix
plan. The report labels these points by their per-layer expert budget and
audits each layer invocation. The Qwen3.6 checkpoint uses eight routed experts
per token and supports a budget of 8 to 256.
Add `"moe_spec_keep_hits":true` to include ready cache experts after selecting
the top `B`. This variant supports `B=0` and reports both total and non-ready
unique experts per layer invocation.
