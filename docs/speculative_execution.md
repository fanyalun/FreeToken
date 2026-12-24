# GPU three-level speculative decoding

For Qwen3.5-122B-A10B-FP8, Qwen3.6 and Gemma 4 TriSpec, use the
[offline continuous benchmark](#offline-continuous-trispec-with-shared-prefill).
The server examples below use separate defaults.

This downstream branch ports the GPU three-level runtime onto FreeToken
`v0.2.2` (`5a73685b1a836f523c692c77b70152c01698ed8e`) and includes the complete
upstream [MTP token-map change, #892](https://github.com/FlashML-org/FreeToken/pull/892)
(`96dbe1dd1437581910fe7cb9fb9dafcdc1e0e686`). #892 is an optional draft-head
optimization, not an MTP correctness fix. The Graph capture dummy-page fix
[#877](https://github.com/FlashML-org/FreeToken/pull/877) is already in v0.2.2.

The migration checkout is `/home/fanya/FreeToken_gpu_three_level`. The
`gpu_three_level_v022` branch records the migration work, and `main` is the
publication branch in the downstream `fanyalun/FreeToken` fork. Validation
snapshots pin their source manifests separately from Git branch names.
The original `/home/fanya/FreeToken` checkout is retained for comparison.
This is a downstream migration under validation, not an upstream stable release
of three-level decoding.

## Supported execution scope

### Gemma 4 MTP and Qwen3 MoE EAGLE3

| Target | Two-level draft method | Matching assistant |
| --- | --- | --- |
| `google/gemma-4-26B-A4B-it` | `mtp` | [google/gemma-4-26B-A4B-it-assistant](https://huggingface.co/google/gemma-4-26B-A4B-it-assistant) |
| `Qwen/Qwen3-30B-A3B` | `eagle3` | [AngelSlim/Qwen3-a3B_eagle3](https://huggingface.co/AngelSlim/Qwen3-a3B_eagle3) |

Use the local target and draft directories or their HF IDs. For ordinary two-level
decoding, choose the matching pair and run

```sh
ft serve --model "$TARGET" --speculative-algorithm "$METHOD" \
    --speculative-draft-model-path "$DRAFT" --speculative-num-steps 3
```

For GPU three-level decoding with either pair, run

```sh
ft serve --model "$TARGET" --speculative-mode three_level_gpu \
    --speculative-draft-model-path "$DRAFT" \
    --moe-strategy offload --moe-cache-scope per-layer-buffered --moe-cache-split equal
```

The scheduler selects the draft method from the target architecture in three-level
mode. Gemma's assistant reads the target's last hidden state and its global and
sliding-window KV. EAGLE3 reads three Qwen decoder outputs and maps the draft
vocabulary back to target token IDs. Both default to eager chains with TP1.
Two-level decoding uses the target sampler. Three-level decoding requires BF16,
page size 1 and greedy requests without penalties. Specify `temperature=0` in
the request. Pre-Verify keeps the highest-ranked `top_h` experts and any routed
expert already in the cache. Full Verify uses all native routes. With a buffered
per-layer cache, Gemma prefetches from retained Pre-Verify rows by default.
`--speculative-prefetch-top-k 3` uses the first three native router IDs, before
Gemma applies its learned expert output scales. Copies can overlap the next
assistant draft, Pre-Verify, and Full Verify. The Qwen3 EAGLE3 assistant has no
explicit prefetch. Neither assistant needs a token map. Use `ft serve`, `LLM.generate`, or
`Engine.generate_speculative` on a standalone engine. The standalone method
uses the same paged scheduler and accepts token IDs, an output limit, EOS IDs,
and an optional prefill chunk size.

#### Gemma 4 continuous batching

Set `--max-running-requests` to the number of live requests the KV pool can
support. Gemma batches the assistant across requests with different prefix
lengths. Each request reads its own last hidden state, full KV and most recent
sliding-window KV. In three-level mode the scheduler batches Pre-Verify over
the active requests and keeps a separate corrected prefix for each one.
Full Verify checks all surviving requests together. The standalone
`Engine.generate_speculative` API still accepts one request at a time.

The scheduler polls between rounds. When a prefill chunk is admitted, it
verifies the current candidates immediately, then runs prefill in a separate
forward. A pending request that cannot fit yet leaves the current window
running. Cancellation releases the uncommitted pages before the request's
table row can be reused. Only Full Verify publishes decode tokens.

For example, enable stage graphs with buffered prefetch and up to eight
concurrent requests using

```sh
ft serve --model "$TARGET" --speculative-mode three_level_gpu \
    --speculative-draft-model-path "$DRAFT" --max-running-requests 8 \
    --moe-strategy offload --moe-cache-scope per-layer-buffered --moe-cache-split equal \
    --attention-backend triton --speculative-graph full
```

Graphs are specialized by active batch size. Pre-Verify captures a separate
first round with no prefix to prefetch. Each replay refreshes the page tables
and routing mask for each request. The anchor and every actual Full Verify
row use all native routes. One assistant graph runs the entire chain over
a fixed KV snapshot per request. Batches containing prefixes beyond the
assistant sliding window, shortened chains and ordered-embedding heads
use batched eager drafting.
The padded assistant attention and changed expert cache contents can alter
drafts and subsequent greedy output in BF16. Graphs are captured on first
use and released on pool rebuild. Warm each stage before measuring latency.
Choose `--speculative-graph eager` for the same scheduling without graph capture.

The default three-level window (depth 3, four loops, top-h 2) matched native
greedy AR on all five Gemma requests and all four Qwen requests tested on a
24 GiB RTX 3090 with BF16 weights and `per-layer-buffered` expert offload.
Both sets included two concurrent requests sharing a prefix and a later radix
cache hit. Gemma also generated eight tokens after a 1,088-token prompt,
beyond its 1,024-token sliding window. In two-level mode and with a shorter
three-level window (depth 2, two loops), one request per model diverged from
default AR at its third generated token.

For greedy output comparisons, run an AR control with the same prefill budget,
cache settings and scheduling. Speculation uses the non-overlapping scheduler.
Set `FREETOKEN_DISABLE_OVERLAP_SCHEDULING=1` on the AR control to match it.
MoE prefill double buffering has a separate setting.
On an RTX 3090, two concurrent Qwen requests with a shared prefix produced
different third tokens for the second request under overlapped and
non-overlapped AR. The first decode read different copies of the prefix KV,
which had been prefilled at different chunk boundaries. The 4-row EAGLE3
verify matched single-token target logits exactly on identical committed KV
in this test. A 17-row verify used different BF16 attention and linear
projection shapes and could select a different token even on identical KV.
Gemma also showed shape-dependent logits. At widths 4, 7 and 17, changing
later draft tokens left the earlier logits unchanged. Replaying its attention
and linear projections with single-token decode shapes reproduced the AR
logits at those positions. These modes do not guarantee bitwise parity across
schedules or verify widths.

### Offline continuous TriSpec with shared prefill

[Profile](../python/freetoken/trispec.py) defines the offline configurations.
[bench_trispec.py](../benchmarks/bench_trispec.py) runs one method and one queue
per process. The default is **absolute prefetch priority at BS1 and BS2**
and **direct placement at BS4 and above**. The configured concurrency selects
the policy once, before graph capture. An eight-slot queue draining to one
active request keeps direct placement. Ordinary LLM and server defaults
are unchanged.

Run from the repository root with one GPU visible. For the original tasks, use the matching
model's pretokenized input JSON, an object whose keys are `mtbench`, `gsm8k` and
`humaneval`. Each value is an array of prompt token ID arrays in dataset order.
Supply first-turn prompts with thinking disabled. Use a fresh output path.

```bash
export PYTHONPATH=python
python benchmarks/bench_trispec.py --model q36 --dry-run
python benchmarks/bench_trispec.py --model q36 --target "$QWEN" \
    --inputs "$QWEN_INPUTS" --output "$OUT/q36-main.json"
python benchmarks/bench_trispec.py --model q35_122b_fp8 --target "$QWEN_FP8" \
    --bs 2 --inputs "$QWEN_FP8_INPUTS" --output "$OUT/q35_122b_fp8.json"
python benchmarks/bench_trispec.py --model g4 --target "$GEMMA" --assistant "$ASSISTANT" \
    --inputs "$GEMMA_INPUTS" --output "$OUT/g4-main.json"
```

The default queue is `--task mtbench --bs 8 --limit 64 --max-tokens 256`.
Use `--limit 16` for every arm of the BS8 ablation, including its control.
Each queue uses BF16 activations, TP1, greedy decoding, natural EOS, naive paged KV
and 768 positions per slot for these three tasks. All methods use equally
split per-layer caches, two shared buffers and demand-only routed prefill.
AR can spend the memory freed by removing the draft on more experts.

The Qwen3.5-122B-A10B-FP8 profile (`q35_122b_fp8`) sets an 80 GiB GPU
budget and `memory_ratio=0.90`. Use `--gpu-budget-gib 40` to change the
budget before applying that ratio. Its BS16 configuration uses a
3072-token prefill budget. The engine takes 90% of the available
startup memory, subtracts model weights, KV, recurrent state and workspace,
then uses the balance for experts. The rest of the device budget provides
runtime headroom. The dry run shows `slots: null` until the model is loaded.
The result records the actual slots and peak PyTorch allocation and reservation.
The experts stay in block FP8. Each projection transfers both the weights
and their BF16 scales before the cold routes begin computing.
For TriSpec on this profile, the gate/up projection applies SiLU and
multiplies by the up projection before storing each live route. The
kernel rounds both inputs to BF16 at the original activation boundary.
Pre and Full compute the accepted prefix and EOS cutoff on the GPU.
Pre returns the minimum top-two margin over the accepted prefix and
the stop decision in the same transfer. The scheduler still commits
the accepted lengths and selects the next active requests on the host.

| Method | Qwen3.6-35B-A3B and Qwen3.5-122B-A10B-FP8 | Gemma 4 26B-A4B-it |
| --- | --- | --- |
| `--method tri` (default) | Native MTP, four drafts per round | Assistant, four drafts per round |
| `--method ar` | Target only | Target only, omit `--assistant` |
| `--method fixed` | Depth 2 / 5 / 12 | Depth 3 / 6 / 7 |
| `--method adaptive` | Cap 5 / 5 / 12, stop drafting per request | Cap 3 / 6 / 7, mask low-confidence suffix |
| `--method mtp-evict` | Qwen3.6 only, native MTP, cap 5 / 5 / 12 | Assistant, cap 3 / 6 / 7 |
| `--method specmoe` | Qwen3.6 only, target only, 4 serial draws | Target only, 4 serial draws, omit `--assistant` |

Depths follow MT-Bench, GSM8K and HumanEval order. The adaptive two-level
policy keeps the longest prefix with top-10 normalized greedy probability
at least 0.60 at every position. Every two-level method uses one draft
chain followed by native Full verification. The Qwen MTP engine reserves
extra scratch for depths above eight.
The JSON records effective depth and rounds separately from constructor
settings. AR and all two-level baselines use immediate admission, separate
prompt execution and no predictive expert prefetch.

```bash
python benchmarks/bench_trispec.py --model q36 --method mtp-evict --bs 2 \
    --target "$QWEN" --inputs "$QWEN_INPUTS" --output "$OUT/q36-evict.json"
python benchmarks/bench_trispec.py --model g4 --method specmoe --bs 4 \
    --target "$GEMMA" --inputs "$GEMMA_INPUTS" --output "$OUT/g4-specmoe.json"
```

**MTP-EVICT** adapts [EVICT, Eq. 10](https://aclanthology.org/2026.findings-emnlp.380.pdf#page=4)
to a single draft chain. For each request, choose the prefix length `d`
maximizing `(1 + sum(cumprod(p[:d]))) / C[b,d]`. Probabilities use the full
draft vocabulary. The anchor alone is legal. The cost table uses live batch
size `b`, including draining batches. Full runs at the longest selected
width in the batch and masks shorter rows out of expert demand. This
approximates mixed-width costs with homogeneous batches.

The driver first measures whole decode steps at every live batch size and
width, including drafting, Full and state repair. It uses up to 128 input
tokens per calibration prompt from the supplied queue, cycling if needed.
Warmup, JIT and graph capture are excluded. `--evict-samples` defaults to
two clean samples per cell. For a held-out calibration, use a separate input
file for the first run and pass its result as `--evict-costs FILE` on the
evaluation run. In Python, pass
`profile.install(llm, evict=Evict(profile.bs, profile.depth, costs_ms))`
with `Evict` from `freetoken.spec.evict`. The result field `evict.costs_ms`
has one row per live batch size starting at one and columns `0..depth`.

**SpecMoE** adapts the serial self-draft in [Bang et al., Sec. III](https://arxiv.org/pdf/2604.10152#page=6).
The first routed prefill seeds eight hot experts per layer. After each Full
pass, HotTemporal refreshes these eight from the frequencies of all valid
rows, including rejected suffixes. Hot overflow rows are copied on device
before the next layer reuses the buffer.

The default `--specmoe-pool resident` is a variant. Each draft row selects
the router's top eight among all valid experts in that layer's private
cache. The candidate count varies with occupancy. Use `--specmoe-pool hot`
for the fixed N=K=8 subset. Both paths renormalize scores over the chosen
eight and apply Gemma's expert scale after softmax. Drafting runs eagerly
with the target weights and needs no host loads, affinity table, MTP head
or sparse Pre phase. Full retains the unrestricted target router.

SpecMoE accepts `--draft-depth` from 1 to 16 (default 4). MTP-EVICT
accepts 1 to 12 for Qwen and 1 to 8 for Gemma. Both methods support
`--bs 1|2|4|8` on the original tasks and also BS16 and BS32 on the three
additional tasks below. Greedy Full evaluates the original top-8 target.
Only the matching prefix and one target correction or bonus can be
committed, subject to EOS and remaining length. Full overwrites provisional
KV, rejected rows are released, and Qwen self-drafting uses private GDN
state. Different batch shapes can change BF16 argmaxes near ties.

The original 24 GiB Qwen3.6 and Gemma profiles keep these fixed allocations.

| Total expert slots including both buffers | BS1 | BS2 | BS4 | BS8 |
| --- | ---: | ---: | ---: | ---: |
| Qwen AR | 2952 | 2960 | 2939 | 2898 |
| Qwen Fixed / Adaptive / SpecMoE depth up to 8 | 2552 | 2676 | 2625 | 2524 |
| Qwen Fixed / Adaptive / SpecMoE depth above 8 | 2552 | 2661 | 2596 | 2465 |
| Qwen MTP-EVICT depth 5 | 2552 | 2676 | 2625 | 2380 |
| Qwen MTP-EVICT depth 12 | 2552 | 2649 | 2428 | 1985 |
| Qwen TriSpec | 2552 | 2669 | 2611 | 2496 |
| Gemma AR | 1467 | 1422 | 1337 | 1115 |
| Gemma two-level and TriSpec | 1396 | 1371 | 1283 | 1053 |
| Prefill token budget for all methods | 384 | 768 | 1024 | 1536 |

For Qwen MTP-EVICT, each extra live-batch and width combination above
24 needs room for Full and reconcile graphs. The 24 GiB profile sets
aside six 6 MiB expert slots per extra combination. The two staging
buffers remain intact and each layer still gets an equal share.

The 24 GiB profiles pin observed slot counts, including cases originally sized
automatically. Every TriSpec variant keeps the same allocation policy, overlap
and overflow reuse. Sparse Pre uses top-1 plus ready hits. Each request
stops after at most three rounds or when the minimum retained logit margin
is below 0.50. Full always uses native top-8. Disabling adaptive rounds
sets the margin to zero and preserves EOS and length limits.

| Comparison | Extra TriSpec flags |
| --- | --- |
| Main, selected by maximum concurrency | None |
| Fixed rounds only | `--no-adaptive-rounds` |
| No predictive transfers X | `--prefetch off` |
| No prompt sharing | `--no-share-prefill` |
| Immediate admission | `--no-defer-prefill` |
| No joint scheduling | `--no-share-prefill --no-defer-prefill` |
| Adaptive only C | `--prefetch off --no-share-prefill --no-defer-prefill` |
| Fixed control A | `--no-adaptive-rounds --prefetch off --no-share-prefill --no-defer-prefill` |
| Absolute priority in buffer B | `--prefetch priority` |
| Direct placement D | `--prefetch direct` |
| Dynamic competition in buffer B, H | `--prefetch staged` |

Combine flags freely for TriSpec. The original BS8 ablations P, S and L
use direct placement with no joint scheduling, immediate admission and
no prompt sharing, respectively. The P label in that scheduling study is
independent of the absolute-priority policy. Keep each policy in a fresh
process. A change to prefetch alters captured operations. The constructor
allocates a controller even for X, then `Profile.install` disables Pre,
gap and Full predictions before capture. Use the resolved `profile` field
to identify the active policy.

The original Qwen profile uses four route hints and Gemma uses three. The limits are one per Pre
layer with a prefix, eight across the gap (capacity nine), and one for the
next ordinary Full layer.

- `priority` and `staged` keep predictions in the second buffer alongside
  archived overflow. Both take empty rows first, followed by redundant
  copies of private experts. Absolute priority can then replace the lowest
  ranked archived row regardless of score. Dynamic competition requires a
  strict win on reference count and four-window heat, in that order. Both
  protect unused predictions, preserve overflow reuse, and populate private
  slots only on demand. Joint Full uses both buffers for prompt work and
  skips prediction.
- `direct` writes to private cache slots. Ready predictions can affect
  sparse Pre visibility and generated tokens. Joint Full can also prefetch.
  To reproduce the previous all-direct table, force `--prefetch direct` at
  every batch size. Keep the earlier BS1/2 measurements labeled separately.

#### CNN/DailyMail, MMLU-Pro and MMSpec

The BF16 sweep uses Qwen3.6-35B-A3B (`q36`) and Gemma 4 26B-A4B-it (`g4`).
Each combination of model, task and concurrency runs five separate continuous
queues. Each queue receives the same 64 requests in the same order with
natural EOS and a 256-token output cap.

| Method | Qwen3.6 | Gemma 4 |
| --- | --- | --- |
| `ar` | Target only | Target only |
| `fixed` | MTP depth 2 | Assistant depth 3 |
| `mtp-evict` | MTP cap 5 | Assistant cap 3 |
| `specmoe` | Resident pool, depth 4 | Resident pool, depth 4 |
| `tri` | MTP depth 4, up to 3 rounds | Assistant depth 4, up to 3 rounds |

[Prepare the inputs](../benchmarks/prepare_trispec.py) on CPU with PyArrow
and the models' tokenizers and vision processors. Supply the CNN/DailyMail
3.0.0 test Parquet file, the MMLU-Pro test Parquet file, and the MMSpec test
JSONL with `id`, `topic`, `image` and `turns` fields. Image paths are relative
to `MMSPEC_IMAGES`. Use a fresh directory for `PANEL`.

```bash
export PYTHONPATH=python
python benchmarks/prepare_trispec.py --q36 "$QWEN" --g4 "$GEMMA" \
    --cnn "$CNN_PARQUET" --mmlu "$MMLU_PARQUET" --mmspec "$MMSPEC_JSONL" \
    --image-root "$MMSPEC_IMAGES" --output-dir "$PANEL"
```

Seed 1844 determines the order within article-length quartiles, subject
categories and image topics. The sampler excludes the pilot draws (32
per text dataset and 13 images per topic). It checks both models before
accepting a prompt, with limits of 1728 tokens for `cnn` and 450 tokens
for `mmlu` and `mmspec` including expanded vision tokens. Keep the three
task manifests beside `q36-input.json` and `g4-input.json`.

Preview a profile with `python benchmarks/bench_trispec.py --model q36 --task cnn --bs 32 --method mtp-evict --dry-run`.
The following Bash loop runs all 180 queues sequentially on one visible
GPU. Set `QWEN`, `GEMMA` and `ASSISTANT` to local checkpoints and `OUT` to
a fresh results directory. Each command writes one JSON file.

```bash
set -e
for model in q36 g4; do
    target="$QWEN"
    if [[ $model == g4 ]]; then target="$GEMMA"; fi
    for task in cnn mmlu mmspec; do
        for bs in 1 2 4 8 16 32; do
            for method in ar fixed mtp-evict specmoe tri; do
                extra=()
                if [[ $task == mmspec ]]; then extra+=(--image-root "$MMSPEC_IMAGES"); fi
                if [[ $model == g4 && $method != ar && $method != specmoe ]]; then
                    extra+=(--assistant "$ASSISTANT")
                fi
                if [[ $method == specmoe ]]; then extra+=(--draft-depth 4 --specmoe-pool resident); fi
                python benchmarks/bench_trispec.py --model "$model" --target "$target" \
                    --task "$task" --bs "$bs" --method "$method" "${extra[@]}" \
                    --inputs "$PANEL/$model-input.json" --output "$OUT/$model-$task-$bs-$method.json"
            done
        done
    done
done
```

The BS16 and BS32 profiles use 2048 and 4096 prefill tokens respectively.
The driver checks KV capacity against the longest concurrent prompts
before loading weights. See `PRIVATE` in [Profile](../python/freetoken/trispec.py)
for the per-layer expert budgets on a 24 GiB device. If memory is tight,
`--private-slots N` reduces this count at BS16 or BS32. Record the effective
count when comparing runs. Two shared staging buffers remain allocated.

MMSpec verifies image hashes and reuses CPU preprocessing. Each timed
request runs the GPU vision encoder once, including during joint prefill.
MTP-EVICT uses text-only questions for its untimed calibration. Warmup,
graph capture and compilation are excluded from all reported queues.

- `tokens_per_second` divides visible output tokens by queue wall time.
- `mean_request_tpot_ms` averages each request's decode milliseconds per
  token after the first. `valid_tpot_requests` counts requests with at
  least two tokens. `tpot_ms` weights by tokens after the first.
- `expert_h2d_bytes` sums expert loads for prefill and decode including
  prefetch. Divide `expert_h2d_bytes_per_token` by 1048576 for MiB per
  output token.
- `decode_live` records active requests at each decode step. The benchmark
  checks that the requested concurrency was reached.

#### 122B FP8 prefetch calibration

For the 80 GiB A100 PCIe profile, BS2 and BS4 use two Pre predictions per
eligible layer. The other configurations keep one. Set `--prefetch-limits 4 1 1 9`
to reproduce the original Qwen quotas. The Full router still uses all eight experts.

Set aside a calibration JSON with the same three task keys as the benchmark
and no prompts in common with the evaluation set. Keep the GPU, NUMA node,
memory budget, concurrency and checkpoint fixed for each comparison.

```bash
export PYTHONPATH=python
export CUDA_VISIBLE_DEVICES=0
export TMPDIR="$OUT/tmp"
mkdir -p "$TMPDIR"
python benchmarks/calibrate_trispec.py --target "$QWEN_FP8" \
    --inputs "$CALIBRATION_INPUTS" --bs 8 --gpu-budget-gib 80 \
    --output-dir "$OUT/calibration"
```

The script interleaves tasks in dataset order because TriSpec uses the same
depth for all three. For BS1 through BS8, the first three prompts per task
screen candidates at 64 output tokens and the next four confirm at 96.
BS16 uses six prompts per task for each phase so the queue can fill all slots.
Each candidate runs in a fresh benchmark process. Use `--resume` only for the
same machine, environment, code, checkpoint and prompts.

The search covers placement, top-k and Pre, Full and gap quotas. It measures
`off` as a control. A candidate can increase logical expert bytes per token
by at most 2% and reduce outer acceptance by at most two percentage points
relative to the original policy. The fastest eligible alternative and the
original run in both orders on the confirmation set. Promotion requires
both wins, at least 2% higher pooled throughput and the same IO and acceptance
checks. Direct placement may change generated tokens. Check outputs and
measure the selected policy on held-out prompts.

The selection JSON contains an `arguments` list for `bench_trispec.py`.
For example, `--prefetch direct --prefetch-limits 4 1 2 9` selects four
route hints, one prediction per eligible Pre layer, two for the next Full
layer and a gap capacity of nine (up to eight copies). Staging is also
bounded by the layer's share of the second buffer. `metrics.effective_prefetch`
reports live controller settings after installation.

For each method, `decode_demand_bytes_per_token`, `prefetch_bytes_per_token`
and `prefill_bytes_per_token` sum to `expert_h2d_bytes_per_token`. All four
use visible output tokens including the first token. Add the prefill and
decode demand fields for all demand traffic. The raw byte counters include
repeated loads and exclude device copies and PCIe protocol overhead.

The runner resets expert state between queues, warms up, discards attempts
with new Triton compilations or CUDA Graph captures, then checks routed
transfers and native Full coverage. Throughput includes prefill, scheduling,
generation, detokenization and final synchronization. It excludes model
loading and tokenization. The result contains per-request output IDs and
timings, speculative windows, counters and source hashes. Run under an
exclusive device reservation for performance comparisons.

For direct use with an existing offline harness, install the resolved
profile before the first call to `generate`.

```python
from freetoken.core import SamplingParams
from freetoken.llm import LLM
from freetoken.mm.config import ENCODER_KINDS, MultimodalConfig
from freetoken.trispec import Profile

profile = Profile("q36", task="gsm8k", bs=8)
options = profile.engine_options()  # Pass the assistant path for Gemma MTP.
llm = LLM(target_path, mm=MultimodalConfig(disabled_encoders=frozenset(ENCODER_KINDS)), **options)
try:
    ctrl = profile.install(llm)
    outputs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=256))
finally:
    llm.shutdown()
```

#### Low-level scheduling controls

The lower-level `freetoken.engine.trispec.enable_trispec` returns live controls
for a manually configured engine. Use it only if skipping `Profile.install`.

Submit more prompts than active slots in a single call to exercise refill.
The scheduler always admits immediately when no decode requests remain.
The `defer_prefill` option controls when a queued chunk can join active work.

- With `defer_prefill=False`, the scheduler checks for admissible chunks between
  Draft/Pre rounds. Admission closes the window early. A free slot just
  after a Full can trigger another Full with only the survivors' anchors.
- By default (`defer_prefill=True`), existing requests finish
  their normal adaptive rounds. Just before Full, the scheduler admits as
  many waiting requests as the available slots, KV space and prefill budget
  allow. Until then they remain queued without an early reservation. Slots
  freed by this Full become available at the next admission opportunity.
  Each subsequent chunk also waits for a Full while decode work remains.

Both policies verify the pending anchors and all retained candidates,
including rows that stopped extending earlier. With `share_prefill=True`,
the admitted chunk and Full share expert weights within each layer. A new
request joins decode only after its final chunk. Its loop count and those
of the survivors start at zero. Deferral can increase the time to first
token. To change the policy between idle generate calls, set
`defer_prefill` on the live controls returned by `enable_trispec`.

All profiles route each prompt chunk before loading its experts. The default
applies to initial batches, singleton arrivals and multi-request refills,
independently of the Qwen-only `speculative_routed_prefill` length setting.
Each layer deduplicates the selected expert IDs. Private hits are copied
on device and cold weights come from pinned host memory. The two stages
alternate by layer. Transfers overlap the current layer's shared MLP.
To reproduce the complete-layer pipeline with next-layer lookahead, pass
`routed_prefill=False` when enabling TriSpec.

The two batches retain separate attention, KV and output processing.
During a joint layer, Full uses private hits and reuses rows already loaded
for the prompt. Missing Full routes are loaded separately. Direct mode can also
prefetch during a joint Full. Full reads the physical slots after admission, including
overflow, so a sparse prompt never limits the native Full routes. The next
prompt layer starts after both consumers finish. Normal Draft/Pre and Full
retain prefetch, second-buffer reuse, and ready/cold overlap. On Qwen the
initial prompt can borrow idle verification scratch. On Gemma the assistant and target share a CUDA Graph pool when
`speculative_graph="full"`. The generic decode graph runner can stay disabled.
Ordinary Pre and Full replay complete target forwards. With routed prefill,
Qwen3.5-122B-A10B-FP8 and Gemma replay joint Full one layer at a time,
after each prompt layer stages its experts. The benchmark counts one
`joint` replay per complete Full pass. Qwen3.6 BF16 keeps eager joint
verification. The first and last Full
graphs include the embedding and the output head respectively. Prompt
computation and admission remain eager for joint batches. The optional whole-layer
streaming path uses eager joint verification. Use `speculative_graph="eager"`
to leave target verification eager in this profile.

For a two-level Gemma chain, set `speculative_max_loops=1`,
`speculative_skip_last_preverify=True`, `speculative_prefetch=False`
and `speculative_graph="full"` with the same buffered cache and Triton
attention. Omit prefetch quota options and skip `enable_trispec`.
This captures the assistant and Full, without a Pre stage or joint admission.

With a naive cache and a context no longer than the sliding window, this
graph mode bounds the per-request sliding-window reservation by the context
plus the verify tail and padding. It preserves the configured context
length and full KV page count. To compare the same expert capacity across
modes, pin the expert slot count. Warm all active sizes including smaller
batches during drain, later Pre rounds and any joint refills before timing.

Set `share_prefill = False` on the live controls between calls to run separate Full and
prefill passes with the same admission rules. The joint path can delay the
next update to existing requests because they wait for the prompt pass.
For window diagnostics supply `observe=events.append` to `enable_trispec`.
For routed prefill, add `routed_prefill_bytes` to the controller's
`request_metrics()["logical_total_bytes"]` for total logical expert host
traffic. The benchmark divides this sum by the number of visible output
tokens for `expert_h2d_bytes_per_token`, including first tokens. The
decode counter includes demand loads and speculative prefetch. It excludes
device copies and PCIe protocol overhead. `routed_prefill_hits` and
`shared_cache_writes` count device copies. For complete-layer mode, account
for every prompt layer once at its full payload instead.

### Qwen3.5 / Qwen3.6 tree MTP

Both ordinary two-level MTP and the three-level runtime accept
`speculative_eagle_topk` and `speculative_num_draft_tokens`. Their meaning follows
SGLang's [EAGLE/NEXTN tree builder](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/speculative/eagle_worker_v2.py)
and [candidate selection](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/speculative/spec_utils.py):

| Parameter | Meaning |
| --- | --- |
| `speculative_eagle_topk` | K children per expanded node and K active beams per depth. MTP defaults to 2; set 1 for chain decoding. |
| `speculative_num_draft_tokens` | Total verification nodes, **including the pending anchor**. Tree default 8, capped by available candidates. |
| `speculative_num_steps` | Tree expansion depth for ordinary `speculative_algorithm="mtp"`. |
| `speculative_depth` | Tree expansion depth inside three-level Draft/Pre-Verify rounds. |

These token branching parameters are independent of `speculative_preverify_top_h`,
which controls the number of experts used by Pre-Verify.

For ordinary MTP, add:

```sh
--speculative-algorithm mtp --speculative-num-steps 3 \
--speculative-eagle-topk 4 --speculative-num-draft-tokens 8 \
--max-running-requests 8 --cuda-graph-max-bs 8
```

For three-level MTP, add:

```sh
--speculative-mode three_level_gpu --speculative-depth 3 \
--speculative-eagle-topk 4 --speculative-num-draft-tokens 8 \
--speculative-graph eager
```

The implementation retains all K-squared children from each expansion, ranks
nodes by cumulative path probability, and keeps the selected nodes in ancestor
order. Verification uses each node's depth for RoPE and only its prefix and
ancestors for attention. GDN uses the SGLang/EAGLE parent-state recurrence;
temporary node states are reused across layers. Accepted KV, hidden rows, GDN
replay inputs, and Pre-Verify expert references follow the selected path.
Rejected sibling states are discarded. In three-level mode the selected path
joins the provisional window, and Full Verify remains the final authority.
The optional last round without Pre-Verify retains its chain proposal.

Tree execution uses Triton attention, TP1 and page size 1 on
Qwen3.5/3.6. Ordinary MTP captures the complete draft tree and target verification
at the configured maximum node width for each CUDA Graph batch size. Short output
limits reuse that width; request reordering and padding update the page-table rows,
ancestry and recurrent-state slots before replay. Set `--cuda-graph-max-bs 0` to
use eager execution. Ordinary MTP batches both draft beams and target verification and supports the existing
temperature/top-k/top-p sampler, including penalties computed only along each
node's ancestry; it requires FP32 recurrent states. Draft beams use separate
temporary KV arenas outside the target's pages. Three-level MTP retains its
BF16 and greedy decoding constraints. Three-level Draft trees still use
eager execution; its CUDA Graphs require K=1. This does not reproduce SGLang's complete scheduling,
graph execution, or speculative rejection sampler, so speedups must be measured
on the intended workload.

Tree validation on 2026-11-13 used Qwen3.6-35B-A3B BF16 on an RTX 4090 24 GiB,
TP1, with a 22 GiB engine budget. The targeted GPU suite passed 44 tests,
including bitwise FP32/BF16 GDN output and commit comparisons, ancestry attention,
and per-request sampling. The real-checkpoint online isolation test also passed:
isolated/interleaved outputs, arrival-triggered Full Verify, cancellation, slot
reuse, and cache integrity. Both ordinary and three-level tree MTP ran with
Offload and Hybrid. The offline three-level path also ran with a two-node budget
and `speculative_skip_last_preverify=True`.

Each online model configuration generated three 48-token greedy samples and
checked output limits 1/2/5. These are functional checks, not a formal throughput
benchmark. In the short Offload runs, ordinary chain/tree MTP measured 16.94/8.01
tokens/s and three-level chain/tree measured 5.59/6.26 tokens/s, including prefill.
The tree settings were K=4, depth=3, eight nodes. Tree execution is not a general
speedup at these settings; these measurements predate ordinary tree CUDA Graphs.

Strict AR token equality is not guaranteed across batch shapes. Ordinary K=1
and the two-node tree matched all three AR samples; the eight-node tree differed
on two, and three-level tree differed on one. A full-model diagnostic compared
96 tree nodes with independently evaluated ancestor chains from the same
committed state. With equal 24-row batch widths, every vocabulary logit matched
bitwise. Natural chain widths 1-4 produced one argmax difference, at a tied
prediction, demonstrating batch-shape sensitivity in BF16. Hybrid arithmetic
also changes token results. Commands, token arrays, diagnostics, and source
snapshots are recorded in `/output/exports/mtp_tree_20261113/`.

### Pre-Verify margin trees

Three-level decoding has an opt-in tree strategy that keeps Draft greedy on every
retained path and branches only at uncertain Pre-Verify predictions:

```sh
--speculative-mode three_level_gpu --speculative-tree-strategy preverify_margin \
--speculative-depth 3 --speculative-max-loops 4 \
--speculative-num-draft-tokens 17 --speculative-preverify-branch-threshold 0.5 \
--speculative-graph full
```

The margin is `top1_logit - top2_logit`, before softmax. A margin strictly below
the threshold retains a second child; equality does not branch. Draft generates
one greedy continuation for each surviving nonterminal leaf in the next loop.
`speculative_eagle_topk` defaults to 1 in this strategy, and larger values are
rejected. With a token-map Pre-Verify head, the two candidates are mapped back to
target token IDs before they enter the tree.

`speculative_num_draft_tokens` bounds the entire provisional tree, including the
pending anchor and every branch. Its default is the ordinary three-level window
bound: `max_loops * (depth + 1) + 1`, or one less when skipping the last Pre-Verify.
The primary top-1 path is protected. Other nodes rank by cumulative Pre-Verify log
probability, with ancestors retained. Before another Draft round, lower-ranked
branches are removed as needed to reserve at least one continuation per retained
nonterminal leaf. Further Draft steps fit within the same node budget.

Each Pre-Verify re-evaluates the retained tree from the canonical state at the
window's start. Existing nodes retain their first Pre-Verify prediction and branch
decision; only newly evaluated nodes can add another branch. It reads per-node
ancestry without committing GDN or target KV to the request. MTP edge KV follows
the shifted Draft positions and is remapped when
nodes are pruned. Full Verify evaluates the whole surviving tree with the full
Target and commits its selected path. Arrival-triggered verification, cancellation,
EOS, short output limits and the optional last Draft-only round use the same
request lifecycle. Both online scheduling and `Engine.generate_speculative` use
this strategy.

`speculative_graph="full"` captures Pre-Verify, Full Verify and GDN accepted-path
preparation at the maximum node width. Request counts use power-of-two batch
buckets, capped at `max_running_req`; intermediate counts pad to the next bucket.
Draft and Reconcile share MTP graphs with capacity `bucket * node_budget` and
pack their active edges into those rows. Graphs are captured on first use and
reused across loops, tree shapes, output limits and request-slot changes. No
graphs are added for smaller node widths. `speculative_graph_widths` must be
omitted or contain only the maximum node budget.

Topology, valid-node masks, page-table rows and GDN slots are staged before each
replay. Padding writes to the dummy KV page and contributes no expert routes.
Captured forwards leave canonical GDN state unchanged; the selected path is
prepared into scratch and then committed with its actual accepted count. Branch
selection, budget pruning and output stopping stay outside the graphs. Set
`speculative_graph="eager"` for the reference execution path.

### Three-level runtime

Set `speculative_mode="three_level_gpu"` for Qwen3.5/3.6 MoE native MTP with
BF16 execution, TP1, greedy decoding, Triton attention, and page size 1. The
runtime accepts text and image prompts on checkpoints that include the vision
tower. Offload and Hybrid share the image prefill path. The input token limit
counts expanded image tokens. Use `--image-max-tokens` to set a per-image budget
and `--text-model-only` to serve text alone.

During prefill, the draft builds its KV using the Target hidden state at each
position and the next token's embedding, including the encoded image rows. The
generated tokens inherit the request's mRoPE offset in every decoding stage.

The HTTP APIs use their regular image content parts. `LLM.generate` and the
single-request `Engine.generate_speculative` API accept raw image bytes in
placeholder order through `images=`. `LLM.generate` takes one list per prompt.

| Capability | Behavior |
| --- | --- |
| Offload three-level decoding | GPU expert execution with host-to-GPU expert fetches, repeated Draft/Pre-Verify rounds, and one whole-window Full Verify. |
| Hybrid three-level decoding | CPU/GPU expert partitioning within configured Pre-Verify and Full Verify phases. The full Target remains the authority for final acceptance. |
| Configurable Pre-Verify | Fixed top-h plus ready cache hits, MoDES plus ready hits, Cache-Prior reranking, or MoE-Spec expert budgeting. Fixed top-h and MoDES use zero or identity replacement for omitted routes. |
| Three-level prefetch | Separate Pre-Verify layer quotas, Full Verify layer quotas, and gap capacity, with prediction references and demand protection. |
| Three-level CUDA Graphs | Online chain verification/reconciliation default to each stage's maximum width, with persistent buffers and commit graphs. Offline execution retains exact inner/outer widths. Terminal Draft plus Full Verify graphs are captured only when skipping the last Pre-Verify is explicitly enabled. Eager execution remains selectable. |

CPU Async is excluded: there is no CPU-authoritative full Target worker,
CPU-prefix/GPU-suffix split verifier, asynchronous candidate pipeline, or its
installation/recovery protocol. Hybrid still requires the CPU expert executor,
its grouped tasks and synchronization. All Hybrid paths use the upstream
`ft bench bw` profile to resolve each layer's PCIe fetch fraction. There is no
per-batch-width cost calibration or profile file. Missing bandwidth rows use the
upstream fixed fetch cap of one expert per layer forward; `moe_hybrid_max_fetch` retains
its explicit fixed-cap override.

The HTTP scheduler and LLM.generate batch active requests at every model stage:
each Draft depth, Pre-Verify, Full Verify, and MTP reconciliation. A scheduling
turn advances one Draft/Pre-Verify loop for the decoding batch. Each request
keeps its own candidate window, output limit and EOS policy. Variable windows
use valid row counts; padded queries write the reserved dummy KV page and never
extend another request's prefix.

When prefill and decode are both scheduled, all decoding requests perform one
batched Full Verify, clear their windows (loop count 0), and then the prefill
batch runs. Surviving requests resume their loops on subsequent turns. Provisional
loop outputs are published only after Full Verify.

Canonical and provisional GDN states occupy separate pools indexed by request
slot. Batched verification stashes recurrence inputs and commits each request's
accepted prefix independently. Expert leases end at phase boundaries. Accepted
routing predictions are retained with the request's window for loop-gap and
Full Verify prefetch, independently of cache-slot ownership. KV, GDN,
expert-routing and Hybrid CPU workspace budgets scale with max_running_req.

Online chain MTP supports eager execution or CUDA Graphs keyed by stage, batch
size, width and state pool. Replay stages the allocator-owned page-table rows,
prefix positions, valid lengths and state slots into persistent buffers. The
graphs cover Draft, Pre-Verify, Full Verify, state commit and reconciliation;
prefill and scheduling stay outside the graph. Capture uses the dummy KV page
and state slot, so preparing a new batch shape cannot overwrite a live request.
Output lengths may differ, including natural EOS and a per-request maximum.
Tree MTP (K>1) batches model forwards in eager mode. Greedy sampling without
frequency/presence penalties is required.

Online chain Graphs default to the maximum reachable verification and
reconciliation width of each stage. For a 17-row Full Verify window, all actual
widths from 1 through 17 use the 17-row graph. No width configuration is needed.
Request positions, page mappings and valid lengths remain replay inputs. Padded
rows use the dummy KV page, have no MoE routes, and cannot be accepted or
committed. Returned tensors are sliced back to the logical width. Consecutive
Draft forwards are captured together in one maximum-depth graph per batch size,
with width 1 per forward. Each request supplies its effective proposal width;
inactive steps use the dummy KV page and state slot, and contribute no candidates.
The first candidate comes from the saved seed. Proposals needing no further Draft
forward bypass the graph. Commit Graphs depend only on batch size and state pool.

An explicit `--speculative-graph-widths` list overrides the maximum-only default.
Each stage adds its own maximum and ignores entries above that maximum. The list
controls widths per request, not total batch tokens. Batch sizes are still exact;
there is no batch-size bucketing in this online runner. Graphs are captured on
first use, so each new stage/batch-size/state-pool combination still has a
first-use capture cost. Maximum-width padding reduces graph variants at the
expense of additional padded model computation.
Changing the padded matrix shape can change BF16 rounding and the selected token
when logits are close; exact token parity across bucket configurations is not
guaranteed.

For example:

```bash
ft serve --model-path /path/to/Qwen3.6-35B-A3B --moe-strategy offload \
  --speculative-mode three_level_gpu --speculative-graph full \
  --speculative-depth 3 --speculative-max-loops 4 --speculative-eagle-topk 1 \
  --max-running-requests 4 \
  --speculative-max-input-tokens 4096 --speculative-max-output-tokens 4096
```

The online regression uses a real checkpoint to compare isolated and interleaved
requests, inject a chunked prefill during active loops, and check cancellation
and slot reuse. Its chain cases compare Full Graph output against eager execution
with Offload and Hybrid, and cover the optional last round without Pre-Verify:

```bash
FREETOKEN_QWEN36_MODEL=/path/to/Qwen3.6-35B-A3B \
FREETOKEN_TEST_MODEL=/path/to/Qwen3.6-35B-A3B \
uv run pytest tests/spec/test_verify_contract.py::test_online_three_level_arrival_flush_and_request_isolation -q
```

The native runtime is separate from the upstream `speculative_algorithm` runner.
The ordinary engine batch entry point remains guarded; the scheduler uses the
native online runtime. Upstream ordinary decoding and
`speculative_algorithm="mtp"` remain separate configurations; do not enable
both APIs on the same Engine. External draft models and EAGLE3 are outside this
port's scope. BF16 execution alone is not evidence that every quantized
checkpoint or every Qwen-family architecture has been validated.

## Flow and state ownership

A window starts from the committed Target prefix. The runner copies the committed
GDN/conv state into a private state pool, performs MTP Draft and lossy Pre-Verify
rounds there, and reconciles the MTP state before starting another inner round.
The final planned round also executes Pre-Verify by default. An explicit
`speculative_skip_last_preverify=True` instead contributes a raw Draft tail.
The full Target then verifies the complete candidate window with the original
expert routing and commits only the accepted prefix.

Private Pre-Verify state and committed Target state have separate storage.
Verification normally stashes recurrence inputs and convolution history, then
replays the accepted prefix; it does not retain a complete SSM state for every
candidate token. Inner and outer verification share a maximum-width scratch
allocation. Full per-token SSM snapshots are a reference-test facility.

The offline three-level runner owns its fixed token-to-KV mapping exclusively. Its Graph
preparation occurs before request prefill and may write those dedicated KV slots;
the scratch writes are replaced by subsequent prefill. It does not share a live
prefix cache with the ordinary scheduler. Runtime cache/Graph resizing is
rejected: construct a new Engine in a fresh process for a different capacity or
captured configuration. The upstream GraphRunner retains its separate dummy-page
capture behavior.

## Defaults and configuration

| Setting | Default or rule |
| --- | --- |
| `speculative_depth` | 3 draft tokens per inner proposal; accepted range 1 through 8. |
| `speculative_preverify_top_h` | 1 for native Qwen with `per-layer-buffered`, otherwise 2. Fixed top-h adds ready hits. |
| `speculative_max_loops` | 4 Draft/Pre-Verify rounds, unless EOS, cancellation or capacity ends the window earlier. |
| `speculative_skip_last_preverify` | `False`; the last planned round keeps Pre-Verify. `True` explicitly restores the raw Draft tail. |
| `speculative_submit_tokens` | 0 selects the loop/depth window bound. Depth 3 and four loops allow up to 17 Full Verify rows, including the anchor (16 rows when skipping the last Pre-Verify). |
| `speculative_preverify_policy` | `"fixed_topk"` by default. `"modes"` requires `speculative_modes_calibration`. `"cache_prior"` reselects experts using ready cache slots. `"moe_spec"` requires `speculative_moe_spec_budget`. |
| `speculative_preverify_replacement` | `"zero"`; `"identity"` is also available. |
| `speculative_graph` | Tree MTP defaults to `"eager"`. With K=1, defaults to `"full"` unless CUDA Graphs are disabled. |
| `speculative_graph_widths` | `None`: online chain verification/reconciliation use only the stage maximum. A positive integer list explicitly overrides this with custom buckets; the stage maximum is always included. |
| `speculative_hybrid_phases` | `("preverify", "verify")`; configurable by phase. |
| `moe_hybrid_max_fetch` | `-1` uses `ft bench bw`; a missing row falls back to one fetch per layer call. Nonnegative values set a fixed cap per call. |
| `speculative_max_input_tokens` / `speculative_max_output_tokens` | 4096 / 1024; determine initialized request capacity. |
| `speculative_token_map` | `None`, disabled. |
| `speculative_preverify_token_map` | `False`; opt in to sharing the Draft token map with Pre-Verify. |

Select the policy with `--speculative-preverify-policy`. Fixed top-h uses
`--speculative-preverify-top-h`, where zero keeps only ready cache hits.
MoDES uses a checkpoint-bound JSON asset
passed via `--speculative-modes-calibration`. It thresholds the product of a
route weight and its layer importance, then includes ready cache hits.
The policy benchmark fits the threshold on all native routes before applying
the cache hit rule. For example, `h=4` targets 50% threshold-only skipping.

Cache-Prior uses `--speculative-cache-prior-strength` to scale a per-layer
logit range from `--speculative-cache-prior-calibration`. It preserves the
number of native top experts given by `--speculative-cache-prior-protected`
and biases ready experts when selecting the rest. The selected expert
weights use the original logits. A strength of zero
uses native routing. Full Verify always uses the native router.

MoE-Spec uses `--speculative-moe-spec-budget` to cap the number of distinct
routed experts in one layer of a Pre-Verify forward. It sums full router
softmax probabilities across valid rows, selects the top `B` experts, and
routes each row to its top `k` within that set with normalized weights.
This implements the router-based substitution variant. Use `k <= B <= N`,
where `k` is the native per-token width and `N` is the expert count. The
expert cache serves hits for the selected experts. Draft, prefill, and Full
Verify use native routing. [MoE-Spec paper](https://arxiv.org/html/2602.16052#S3.SS3)

Add `--speculative-moe-spec-keep-hits` to include every ready cache expert in
the shortlist after ranking. The resulting set can contain at most `B`
non-ready experts. The budget can start at zero. Each token uses up to its
native `k` routes and renormalizes the available weights. An empty shortlist
contributes zero from the routed experts.

Prefetch quotas default to automatic estimates from the same `ft bench bw`
profile used by Hybrid. The BF16 probe measures only the maximum flattened
Pre-Verify and Full Verify widths, plus empty and single-expert copy latency.
With depth 3 and four loops, one request measures 4/17 rows and four requests
measure 16/68 rows. Run `ft bench bw --model <checkpoint> --max-running-requests 4`
with the serving depth and loop settings. CPU and PCIe overlap bandwidths remain
the Hybrid inputs. The same concurrency flag sets one CPU probe batch, shared by
MTP and three-level execution; intermediate execution widths are not scanned.
The CPU probe retains the upstream direct executor timing, so GPU/CPU handshake
and result merging are not included in its bandwidth estimate.

Native Qwen with `moe_cache_scope="per-layer-buffered"` uses equal private
pools with `moe_cache_split="equal"` and two shared prefill stages with
`moe_prefill_overlap=True` and sufficient capacity. Each target forward
deduplicates mandatory demand across requests. Full Verify runs the complete
native route. Demand that exceeds private capacity uses the first shared stage
for that layer's GEMM. Neither staging area holds persistent predictions.

Optional copies use the highest four native router choices of retained
Pre-Verify input rows. Requests sharing an expert contribute separate references
to one copy. Within each layer, candidates are ordered by live reference count,
then by frequency in the previous four committed Full Verify batches, then by
best router rank and expert ID. Hotness counts committed inputs from all
requests in each batch, including only the selected path for a tree.
Private slots are filled first. At capacity the allocator prefers the lowest
reference count, lowest hotness, then oldest use. A speculative replacement
requires a strict improvement in reference count or, on a tie, hotness.
Current demand and in-flight slots are protected. Layers share a gap budget
round-robin. A two-level MTP request has no Pre-Verify route candidates.

For a native Qwen draft chain with up to three inner rounds, run

```sh
ft serve --model "$TARGET" --speculative-mode three_level_gpu \
    --speculative-eagle-topk 1 --speculative-depth 3 --speculative-max-loops 3 \
    --moe-strategy offload --moe-cache-scope per-layer-buffered --moe-cache-split equal \
    --speculative-preverify-top-h 1 --speculative-prefetch-top-k 4
```

For a single-request online Qwen3.5/3.6 MTP chain, the following options can
be enabled independently. They default to off. Use `--speculative-eagle-topk 1`.

* `--speculative-routed-prefill 384` loads only the distinct experts used by
  each prefill chunk of at most 384 rows. The GPU copies weights from pinned
  host memory into a shared stage while the compute stream runs the shared
  expert. The routed GEMM waits for the copy. Larger chunks, multiple
  requests, prefill hit D2D and unsupported kernels use ordinary prefill.
* `--speculative-seed-experts` copies the most frequent prompt experts
  from each shared stage into private decode slots before reuse. This applies
  only to the first chunk starting from zero with an empty cache. A warm
  cache is left intact. The changed hits can affect Pre-Verify and the
  resulting draft. Both expert options require `per-layer-buffered` offload
  and prefill overlap.
* `--speculative-prompt-lookup 10` searches the last 4096 committed text
  tokens for an earlier match of the final 10 tokens. At a fresh window,
  the most recent match with at least six following tokens (or the remaining
  candidate budget if smaller) proposes a continuation directly to Full
  Verify. Full Verify still determines the accepted prefix, correction and
  state updates. A miss follows the normal MTP and Pre-Verify path. This
  is useful when the output repeats part of the prompt, such as a function
  signature. It does not use other requests or rejected tokens.

With the other GPU cache scopes, Draft chains and trees use the native top-four route for prefetch and cache
protection. The first Pre-Verify assumes the first two input rows per request
will be retained, counting the anchor. Later rounds queue the inputs retained by
earlier Pre-Verify rounds. Each queue serves earlier MoE layers first, then
earlier inputs in the same layer. The Pre-Verify allocator takes empty slots
first and then replaces experts outside the protected set. A demand conflict
discards that round and sends the previous candidate prefix to Full Verify.
Captured forwards finish their replay before the flush.
Automatic prefetch runs during Draft, reconciliation and Pre-Verify. An
explicit Full Verify quota or layer cutoff enables Full Verify lookahead.

Each phase uses its exact maximum-width timing, scaled by its effective expert
route count. Missing maximum-width measurements disable automatic prefetch for
that phase instead of extrapolating from another width. Older probes still serve
Hybrid bandwidth splitting but need recalibration for prefetch.

Each layer computes its prefetch budget on the GPU from the estimated remaining
GPU/CPU work, demand copies already issued, and the destination expert's copy
time. Pre-Verify rounds a positive fractional budget up within the backbone.
The GPU Draft policy rounds down at the last layer and reserves 5% of its
estimated overlap window. Copies start after the current layer's demand copies
and can overlap the next layer's demand. When enabled, Full Verify rounds down
and starts prefetch at the second layer. A Verify layer uses completed
prefetches immediately and handles still-pending experts through normal demand.
In-flight copies reserve their own
slots, and the forward drains remaining copies after the final MoE layer.

Gap prefetch uses two bounded, nonblocking CUDA event pairs to observe normal
MTP Draft and reconciliation work. It starts with zero budget until an observation
is available. The GPU Draft policy budgets whole copies within 95% of the
estimated gap. Online gap copies overlap
reconciliation and the next Draft and join before the following target forward.
Prefill, cancellation and shutdown also drain them. Timing observations stay in
memory.

With three-level GPU offload, `--speculative-prefetch-cutoff L` restricts
Pre-Verify and gap prefetch to the first `L` MoE layers. Full Verify starts
prefetching at the first MoE layer for destinations `max(1, L)` layers ahead.
It protects predicted shallow slots from prefetch eviction until their layers
are reached. Omit the option to use the regular prefetch schedule.

Explicit scalar or per-layer quotas take precedence. The corresponding fields
are `speculative_prefetch_layer_experts`, `speculative_prefetch_layer_quotas`,
`speculative_verify_prefetch_layer_experts`,
`speculative_verify_prefetch_layer_quotas`, and `speculative_prefetch_gap_capacity`.
An explicit gap capacity of N permits at most N-1 expert loads.
Set `speculative_prefetch=False` to disable all phase prefetch. A missing or old
bandwidth row without the GPU/copy probes gives zero automatic prefetch; explicit
quotas remain usable. Re-run `ft bench bw --model /path/to/model --cpu-threads N`
once to add the probes. Existing bandwidth rows remain valid for Hybrid splitting.

## Programmatic example

Run this from the checkout's Python environment with `PYTHONPATH=python` and the
intended GPU selected before Python starts. Initialize one Engine before any
other CUDA work in that process. The caller supplies token IDs produced with the
checkpoint's normal tokenizer/chat template and its intended EOS IDs.

The migration validation reused `/home/fanya/FreeToken/.venv/bin/python` with
`PYTHONPATH=/home/fanya/FreeToken_gpu_three_level/python`; it did not change that
environment's installed packages. Native extensions were built in the new
checkout with `CUDA_HOME=/usr/local/cuda-13.0` and that toolkit's `bin` first in
`PATH`. Set `TMPDIR`, `TRITON_CACHE_DIR`, `TORCH_EXTENSIONS_DIR`, and any result
paths to persistent directories in this checkout when reproducing the checks.

```python
import torch

from freetoken.distributed import DistributedInfo
from freetoken.engine import Engine, EngineConfig
from freetoken.mm.config import MultimodalConfig


def generate(model_path, prompt_ids, eos_ids):
    config = EngineConfig(
        model_path=model_path,
        tp_info=DistributedInfo(0, 1),
        dtype=torch.bfloat16,
        max_running_req=1,
        attention_backend="triton",
        page_size=1,
        moe_strategy="offload",
        gpu_memory_budget_bytes=32 * 2**30,
        speculative_mode="three_level_gpu",
        speculative_depth=3,
        speculative_preverify_top_h=2,
        speculative_max_loops=4,
        speculative_graph="eager",
        speculative_max_input_tokens=4096,
        speculative_max_output_tokens=1024,
        mm=MultimodalConfig(disabled_encoders=frozenset(("vision", "audio"))),
    )
    engine = Engine(config)
    try:
        result = engine.generate_speculative(
            prompt_ids, max_tokens=128, eos_ids=tuple(eos_ids)
        )
        return result.token_ids, result.metrics
    finally:
        engine.shutdown()
```

The 32 GiB value is an explicit example budget. Keep it, the resolved expert slot
count, KV capacity, and runtime reserve in any comparison's record. Switching to
`moe_strategy="hybrid"` enables Hybrid expert execution. Prepare its bandwidth profile
with `ft bench bw --model /path/to/model` using the intended CPU worker count.
Changing concurrency requires measuring the new maximum widths. Switching
to `speculative_graph="full"` selects the dedicated Graph family. Recreate the
Engine in a new process when changing these settings.

Native MTP, Pre-Verify and Full Verify use the same bandwidth fetch fraction and
integer rounding rule. Cache hits stay on the GPU; the fraction selects how many
missing experts to fetch, and the CPU computes the rest. Pre-Verify applies its
route filter first. The three-level path retains grouped CPU execution, cache
protection, prefetch and its dedicated CUDA Graphs, without startup window-cost
calibration.

Run `ft bench bw --model /path/to/model --cpu-threads 23 --gpu 0
--max-running-requests 4` with the same CPU worker count and concurrency as
inference. Profiles are stored under
`$XDG_CACHE_HOME/freetoken/benchbw/<gpu-uuid>.json` (default `~/.cache`). Set
`FREETOKEN_BENCHBW_PATH` to select a shared persistent profile when an experiment
uses a separate cache directory. The old `speculative_hybrid_profile` option and
window-cost table have been removed. An explicit `moe_hybrid_max_fetch` cap applies
to the whole layer forward; the automatic bandwidth split scales with actual
missing experts, excluding graph padding.

CPU expert workers prefer physical cores on the GPU's PCIe NUMA node. With 23
workers on a 24-core node, the flag coordinator uses the remaining physical
core. This pins the worker pool and coordinator; process memory placement is
controlled separately, for example with `numactl --cpunodebind=N --membind=N`.
The upstream `speculative_num_steps` option is rejected in this mode; use
`speculative_depth` for the inner Draft depth.

`GenerationResult` also exposes wall/TTFT timing, per-window `rounds`, and
`graph_replays`, `graph_fallbacks`, and `graph_captures`. A successful request or
zero Graph fallbacks does not establish strict autoregressive parity or a
performance improvement.

## Optional MTP token map

The imported #892 implementation retains its default-off behavior. Its format,
supported heads, and upstream CLI flag are documented in [CLI reference](cli.md).
The existing [token-map generator](../scripts/make_token_map.py) accepts a model
path, `--strategy low-id|topk`, optional `--text`, `--size`, and `-o/--out`.
For example, from this checkout:

```bash
mkdir -p .review_validation/token_map
PYTHONPATH=python python scripts/make_token_map.py /path/to/model \
  --strategy low-id --size 106496 \
  -o .review_validation/token_map/draft_vocab.bin
```

Pass the resulting path as `EngineConfig(speculative_token_map=...)` alongside
the three-level settings. By default the map changes the draft head only.
Set `speculative_preverify_token_map=True` to let Pre-Verify share the same
selected head rows and token map, in online chain and tree execution as well as
offline eager and Full Graph execution. The server flag is
`--speculative-preverify-token-map`; it is disabled by default.
Draft and Pre-Verify row IDs are mapped back to full vocabulary IDs before
acceptance. Prefill and Full Verify keep the full target vocabulary.
Startup copies the selected head rows once before weight
finalization, so this option consumes additional GPU memory and can reduce the
expert cache capacity; enabling Pre-Verify reuses that copy. Keep it disabled for comparisons that aim to preserve
the existing full-vocabulary draft protocol. Its benefit requires a separate
measurement at the same absolute memory budget.

## Keep-last default validation

The revised default was checked on 2026-11-12 using Qwen3.6-35B-A3B BF16,
A100 80 GB, TP1, a 32 GiB GPU budget, depth 3, top-h 4 and four maximum loops.
The existing Pre1 / Full2 / gap10 model defaults were reused. The resolved inner
and outer widths are 4 and 17, with 3734 expert slots (3731 with the token map).

| Configuration | Functional result |
| --- | --- |
| Offload eager and Full Graph | Both reached four Pre-Verify rounds with no raw Draft tail. Full Graph captured 63 graphs with zero fallback. |
| Hybrid eager and Full Graph | Both reached four Pre-Verify rounds with no raw Draft tail; CPU and GPU expert work were observed. Full Graph captured 63 graphs with zero fallback. |
| Offload Full Graph with #892 token map | Draft head 4224 rows, Target head 248320 rows; mapping and four-round execution passed, with 63 graphs and zero fallback. |
| Explicit `speculative_skip_last_preverify=True`, Offload Full Graph | Retained the 16-row bound, three Pre-Verify rounds plus a raw Draft tail, and 102 graphs with zero fallback. |
| CPU cache/window budget checks | 34 tests passed, including complete acceptance and a short tail sharing protected experts. |

Each real-model configuration ran two 32-token requests, output caps
1/2/3/7/16/17/31, first-token EOS, pre-request cancellation and request reuse.
These are functional checks, not a formal throughput or strict AR parity result.
The two repeated Offload outputs differed in eager, Full Graph and token-map
checks; the Hybrid pairs matched on this prompt. General determinism remains
unestablished. Evidence, commands and source snapshots are under
`.review_validation/keep_final_preverify/`, with the consolidated result in
`summary.json`. The original checkout remains unchanged.

## Original migration validation (skip-last)

The migration results below used the earlier skip-last-Pre-Verify configuration.
They do not validate the revised keep-last default. With depth 3 and four loops,
the revised full-width Graph set has 63 captures (inner widths 1-4 and outer
widths 1-17, three graphs per width), with no terminal Draft/Full Verify graphs.

Validation uses an A100 80 GB, the BF16 Qwen3.6-35B-A3B checkpoint, TP1, a
32 GiB absolute GPU budget, 23 CPU threads, input/output capacity 128/32, and
the fixed prompt `The capital of France is`. These are short functional checks,
not a formal throughput benchmark or the historical 1024-token protocol.

| Check | Result |
| --- | --- |
| Native extensions in the new directory | Build succeeded with CUDA 13.0. |
| GDN replay, private-state commit and Graph prefix counts | 18 GPU tests passed, including FP32/BF16 SSM and zero/partial/full acceptance. |
| GPU/CPU expert kernels, cache, prefetch, Hybrid partition and failure drain | 123 targeted GPU tests passed. |
| Upstream configuration, cache budget, scheduler and token-head regression subset | 50 passed, 49 skipped with CUDA hidden. |
| Normal upstream AR and MTP scheduler paths | Both generated 32 tokens successfully. |
| Offload three-level eager | Generated twice; both outputs equal the normal MTP result on this prompt. |
| Offload three-level Full Graph | 102 captures, nine requests with zero Graph fallback; output caps 1/2/3/7/16/31 and EOS passed. |
| Hybrid three-level eager | Two 32-token requests, EOS, six output caps, a pre-cancelled request and subsequent request reuse passed. |
| Hybrid three-level Full Graph | 102 captures, two 32-token requests, EOS, six output caps, a pre-cancelled request and subsequent request reuse passed; zero Graph fallback. |
| Token map plus Offload three-level Full Graph | 4110 unique IDs, 4224 padded Draft rows, 248320 Target rows; mapping, 32/2-token requests and EOS passed with zero Graph fallback. |

The new Full Graph run was also compared with the preserved old source. Both
32-token requests match their corresponding old-source requests exactly. Actual
expert slots differ (old 3740, new 3734; 3731 with the test token map), so these
are not controlled performance measurements.

Strict AR parity and request-to-request token determinism are not established.
On this prompt the normal upstream MTP path and three-level eager both diverge
from AR at output token 8. In both old and new Full Graph runtimes, the first and
second requests diverge at token 17; the corresponding old/new outputs match.
This establishes that the observed repetition difference predates this port,
but does not establish its numerical cause. The token map used here is a
functional regression asset, not a calibrated performance recommendation.

Full logs, commands, identities, and token arrays are in `.review_validation/`.
The old-budget-test audit also records one legacy test whose small-cache
constructor expectation differs from the stable release's early rejection;
that case is not counted as passing. Keep the old runtime and its frozen
experiments as the control. This port is not certified for strict parity or
formal performance publication by the checks above.
