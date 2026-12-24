"""Reproducible offline continuous batching profiles for a single GPU."""
from __future__ import annotations

from dataclasses import dataclass

FP8_TASKS = ("mtbench", "gsm8k", "humaneval")
ADDITIONAL_TASKS = ("cnn", "mmlu", "mmspec")
TASKS = FP8_TASKS + ADDITIONAL_TASKS
MODELS = ("q36", "q35_122b_fp8", "g4")
PREFILL = {1: 384, 2: 768, 4: 1024, 8: 1536, 16: 3072, 32: 4096}
METHODS = ("tri", "ar", "fixed", "adaptive", "mtp-evict", "specmoe")
PREFETCH = ("priority", "direct", "staged", "off")


def default_prefetch(max_running_req):
    """Resolve once at setup. A shrinking batch must reuse the same graphs."""
    return "priority" if max_running_req in (1, 2) else "direct"

# Total physical slots including both prompt buffers, in BS 1/2/4/8 order.
_SLOTS = {
    "q36": {"tri": (2552, 2669, 2611, 2496), "ar": (2952, 2960, 2939, 2898),
            "two": (2552, 2676, 2625, 2524), "long": (2552, 2661, 2596, 2465)},
    "g4": {"tri": (1396, 1371, 1283, 1053), "ar": (1467, 1422, 1337, 1115)},
}
_DEPTH = {"q36": (2, 5, 12), "g4": (3, 6, 7)}


# Private slots per layer on the 24 GiB boards. Columns are AR, Fixed,
# EVICT, SpecMoE and TriSpec. Buffer slots are additional. EVICT keeps
# graphs for all widths at each live batch size on Qwen.
LARGE_METHODS = ("ar", "fixed", "mtp-evict", "specmoe", "tri")
PRIVATE = {
    ("q36", 16, "mmlu"):   (52, 39, 32, 39, 37),
    ("q36", 16, "mmspec"): (48, 36, 29, 36, 34),
    ("q36", 16, "cnn"):    (49, 37, 30, 37, 35),
    ("q36", 32, "mmlu"):   (46, 26, 16, 26, 21),
    ("q36", 32, "mmspec"): (43, 24, 14, 24, 19),
    ("q36", 32, "cnn"):    (42, 22, 13, 22, 18),
    ("g4", 16, "mmlu"):    (33, 29, 28, 29, 27),
    ("g4", 16, "mmspec"):  (32, 28, 27, 28, 26),
    ("g4", 16, "cnn"):     (22, 18, 17, 18, 16),
    ("g4", 32, "mmlu"):    (27, 21, 20, 21, 17),
    ("g4", 32, "mmspec"):  (25, 19, 18, 19, 15),
    ("g4", 32, "cnn"):     (10,  8,  8,  8,  8),
}
# Sum of longest B expanded prompts plus B * (256 + 16), rounded
# up to 256 pages. The benchmark verifies these bounds before loading.
GEMMA_PAGES = {16: {"cnn": 26624, "mmlu": 9984, "mmspec": 9984},
               32: {"cnn": 46592, "mmlu": 17920, "mmspec": 18944}}


@dataclass(frozen=True)
class Profile:
    model: str
    task: str = "mtbench"
    bs: int = 8
    method: str = "tri"
    prefetch: str | None = None
    adaptive_rounds: bool | None = None
    share_prefill: bool | None = None
    defer_prefill: bool | None = None
    gpu_budget_gib: int | None = None
    prefetch_limits: tuple[int, int, int, int] | None = None
    draft_depth: int | None = None
    specmoe_pool: str | None = None
    private_slots: int | None = None

    def __post_init__(self):
        if self.model not in MODELS or self.task not in TASKS or self.method not in METHODS:
            raise ValueError("Unknown model, task or method")
        if type(self.bs) is not int or self.bs not in PREFILL:
            raise ValueError("Expected BS 1, 2, 4, 8, 16 or 32")
        fp8 = self.model == "q35_122b_fp8"
        if fp8 and (self.task not in FP8_TASKS or self.bs > 16):
            raise ValueError("122B FP8 supports MT-Bench, GSM8K and HumanEval up to BS16")
        if self.bs >= 16 and not fp8:
            if (self.model, self.bs, self.task) not in PRIVATE or self.method not in LARGE_METHODS:
                raise ValueError("BS16/32 on BF16 requires cnn, mmlu or mmspec and ar, fixed, mtp-evict, specmoe or tri")
            maximum = PRIVATE[self.model, self.bs, self.task][LARGE_METHODS.index(self.method)]
            minimum = 8 if self.method in ("ar", "specmoe") else 1
            if self.private_slots is None:
                object.__setattr__(self, "private_slots", maximum)
            if type(self.private_slots) is not int or not minimum <= self.private_slots <= maximum:
                raise ValueError("Invalid private expert count")
        elif self.private_slots is not None:
            raise ValueError("Private slot override only used by large batches")
        if self.model == "q35_122b_fp8" and self.method in ("mtp-evict", "specmoe"):
            raise ValueError("MTP-EVICT and SpecMoE require a BF16 q36 or g4 profile")
        if self.method == "specmoe":
            if self.specmoe_pool is None:
                object.__setattr__(self, "specmoe_pool", "resident")
            elif self.specmoe_pool not in ("resident", "hot"):
                raise ValueError("SpecMoE pool must be resident or hot")
        elif self.specmoe_pool is not None:
            raise ValueError("specmoe_pool only applies to specmoe")
        if self.draft_depth is not None:
            limit = 16 if self.method == "specmoe" else 12 if self.model == "q36" else 8
            if (self.method not in ("mtp-evict", "specmoe") or
                    type(self.draft_depth) is not int or not 1 <= self.draft_depth <= limit):
                raise ValueError(f"draft_depth needs mtp-evict or specmoe and a value in 1..{limit}")
        tri = self.method == "tri"
        if self.gpu_budget_gib is not None and (
            not fp8 or type(self.gpu_budget_gib) is not int or self.gpu_budget_gib not in (40, 80)
        ):
            raise ValueError("Only the 122B FP8 profile supports 40 or 80 GiB overrides")
        if self.prefetch_limits is not None:
            if not (tri and fp8) or self.prefetch == "off":
                raise ValueError("Prefetch limits require 122B FP8 TriSpec with prefetch enabled")
            top, pre, full, gap = self.prefetch_limits
            if not (all(type(n) is int for n in self.prefetch_limits) and
                    1 <= top <= 4 and 0 <= pre <= 4 and 1 <= full <= 8 and 1 <= gap <= 49):
                raise ValueError("Expected top-k 1..4, Pre 0..4, Full 1..8, gap capacity 1..49")
        if self.prefetch is not None and self.prefetch not in PREFETCH:
            raise ValueError("Unknown prefetch policy")
        for name in ("adaptive_rounds", "share_prefill", "defer_prefill", "prefetch"):
            value = getattr(self, name)
            default = (default_prefetch(self.bs) if tri else "off") if name == "prefetch" else tri
            if value is None:
                object.__setattr__(self, name, default)
            elif type(value) is not type(default) or (not tri and value != default):
                raise ValueError(f"Invalid {name} for {self.method}")

    @property
    def prefill_budget(self):
        if self.bs == 16 and self.model != "q35_122b_fp8":
            return 2048
        return PREFILL[self.bs]

    @property
    def max_input(self):
        return 1728 if self.task == "cnn" else 450

    @property
    def depth(self):
        if self.draft_depth is not None:
            return self.draft_depth
        if self.method == "specmoe":
            return 4
        if self.method == "ar":
            return 0
        if self.method == "tri":
            return 4
        if self.model != "g4" and self.method in ("adaptive", "mtp-evict") and (
                self.task == "mtbench" or self.task in ADDITIONAL_TASKS):
            return 5
        if self.task in ADDITIONAL_TASKS:
            return 3 if self.model == "g4" else 2
        return _DEPTH["g4" if self.model == "g4" else "q36"][TASKS.index(self.task)]

    @property
    def p_min(self):
        return 0.60 if self.method == "adaptive" else None

    @property
    def margin(self):
        return 0.50 if self.adaptive_rounds else 0.0

    @property
    def slots(self):
        if self.model == "q35_122b_fp8":
            return None  # Size from the measured baseline and all four expert banks.
        if self.bs >= 16:
            return (512 + 40 * self.private_slots if self.model == "q36" else 256 + 30 * self.private_slots)
        group = self.method
        if group in ("fixed", "adaptive", "mtp-evict", "specmoe"):
            group = "tri" if self.model == "g4" else "long" if self.depth > 8 else "two"
        slots = _SLOTS[self.model][group][tuple(PREFILL).index(self.bs)]
        if self.model == "q36" and self.method == "mtp-evict":
            # Qwen captures distinct Full and reconcile graphs for each (live BS, width).
            # Above the BS4 x 6 profile, reserve 36 MiB per extra pair on the 24 GiB card.
            slots -= 6 * max(0, self.bs * (self.depth + 1) - 24)
        if self.task == "mmspec":
            slots -= 256 if self.model == "q36" else 140
        if self.task == "cnn":
            reserve = (64, 96, 128, 224) if self.model == "q36" else (48, 80, 152, 288)
            slots -= reserve[tuple(PREFILL).index(self.bs)]
        return slots

    def engine_options(self, assistant=None):
        """Constructor settings. Call install before any speculative graph capture."""
        qwen = self.model != "g4"
        fp8 = self.model == "q35_122b_fp8"
        tri = self.method == "tri"
        ar = self.method == "ar"
        if bool(assistant) != (not qwen and not ar and self.method != "specmoe"):
            raise ValueError("Only Gemma 4 MTP methods require an assistant path")
        bs = self.bs
        options = dict(
            moe_strategy="offload", moe_cache_auto=self.slots is None, moe_cache_size=self.slots or 0,
            moe_cache_scope="per-layer-buffered", moe_cache_split="equal", moe_prefill_overlap=True,
            moe_prefill_hit_d2d=False, moe_cpu_threads=8, moe_collect_stats=True,
            expert_load="parallel" if self.model == "q36" else "serial", attention_backend="triton",
            cache_type="naive", page_size=1, max_running_req=bs, max_extend_tokens=self.prefill_budget,
            num_token_override=bs * 768, max_seq_len_override=768,
            memory_ratio=0.90 if fp8 else 0.96,
            gpu_memory_budget_bytes=(self.gpu_budget_gib or (80 if fp8 else 24)) * 1024**3,
            cuda_graph_max_bs=bs if qwen or ar else 0,
            cuda_graph_bs=sorted({1, bs}) if qwen or ar else [],
        )
        if self.task == "cnn":
            options.update(num_token_override=bs * 2048, max_seq_len_override=2048)
        if not qwen and bs >= 16:
            options.update(num_token_override=GEMMA_PAGES[bs][self.task])
        if ar:
            return options
        if self.method == "specmoe":
            options.update(speculative_algorithm="specmoe", speculative_num_steps=self.depth,
                           cuda_graph_max_bs=0, cuda_graph_bs=[])
            return options
        # F and M share the original scratch allocation. HumanEval needs 13
        # rows on Qwen, beyond the constructor's single-round depth limit.
        reserve = max(5, self.depth) if qwen and not tri else self.depth
        options.update(
            speculative_mode="three_level_gpu", speculative_graph="full", speculative_eagle_topk=1,
            speculative_depth=min(reserve, 8), speculative_max_loops=3 if tri or reserve > 8 else 1,
            speculative_skip_last_preverify=not tri, speculative_preverify_top_h=1,
            speculative_prefetch=tri, speculative_routed_prefill=0,
        )
        if qwen:
            options.update(speculative_max_input_tokens=self.max_input, speculative_max_output_tokens=256,
                           speculative_seed_experts=True, speculative_prompt_lookup=0)
            if self.method == "mtp-evict":
                options.update(speculative_graph_widths=list(range(1, self.depth + 2)))
        else:
            options.update(speculative_draft_model_path=str(assistant))
        if tri:
            # Only use calibrated quotas with the placement policy measured at this concurrency.
            calibrated = fp8 and self.prefetch == default_prefetch(bs) and self.gpu_budget_gib != 40
            pre = 2 if calibrated and bs in (2, 4) else 1
            top, pre, full, gap = self.prefetch_limits or (4 if qwen else 3, pre, 1, 9)
            options.update(speculative_prefetch_top_k=top, speculative_prefetch_layer_experts=pre,
                           speculative_prefetch_gap_capacity=gap, speculative_verify_prefetch_layer_experts=full)
        return options

    def install(self, llm, observe=None, *, evict=None):
        """Apply the execution policy once per fresh LLM, returning its live expert controller."""
        from freetoken.engine.trispec import enable_baseline, enable_trispec

        en = llm.engine
        cache = en.moe_offload_cache
        if (en.config.max_running_req != self.bs or cache is None or not cache.prefill_overlap
                or cache.num_experts != (128 if self.model == "g4" else 256)
                or cache.buffer_slots != 2 * cache.num_experts
                or sum(cache.pool_sizes) + cache.buffer_slots != (self.slots or en.config.moe_cache_size)
                or max(cache.pool_sizes) - min(cache.pool_sizes) > 1):
            raise ValueError("Engine does not match the requested batch and expert cache profile")
        if self.model == "q35_122b_fp8" and (cache.num_layers != 48 or cache.quant_format != "fp8_block"):
            raise ValueError("Expected Qwen3.5-122B-A10B with block-FP8 experts")
        llm.prefill_budget = self.prefill_budget
        if self.method == "mtp-evict":
            if evict is None or evict.depth != self.depth or evict.max_bs != self.bs:
                raise ValueError("Supply an EVICT policy matching the draft depth and concurrency")
        elif evict is not None:
            raise ValueError("EVICT costs only apply to mtp-evict")
        if self.method == "tri":
            return enable_trispec(llm, share_prefill=self.share_prefill, defer_prefill=self.defer_prefill,
                                  prefetch=self.prefetch, margin=self.margin, observe=observe).experts
        return enable_baseline(llm, depth=self.depth, p_min=self.p_min, observe=observe,
                               evict=evict, specmoe_pool=self.specmoe_pool)
