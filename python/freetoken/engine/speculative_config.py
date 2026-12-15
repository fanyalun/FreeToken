from __future__ import annotations

import math

import torch


def resolve_tree_shape(config, depth):
    topk = config.speculative_eagle_topk
    if type(topk) is not int or not 1 <= topk <= 32:
        raise ValueError("speculative_eagle_topk must be between 1 and 32")
    maximum = topk + (depth - 1) * topk * topk + 1
    nodes = config.speculative_num_draft_tokens
    if nodes is None:
        nodes = depth + 1 if topk == 1 else min(8, maximum)
    minimum = depth + 1 if topk == 1 else 2
    if type(nodes) is not int or not minimum <= nodes <= maximum:
        raise ValueError(f"speculative_num_draft_tokens must be in [{minimum}, {maximum}], including the anchor")
    return topk, nodes


def resolve_speculative_config(config):
    put = lambda name, value: object.__setattr__(config, name, value)
    cutoff = getattr(config, "speculative_prefetch_cutoff", None)
    if cutoff is not None and config.speculative_mode != "three_level_gpu":
        raise ValueError("speculative_prefetch_cutoff requires speculative_mode=three_level_gpu")
    strategy = config.speculative_tree_strategy
    if strategy not in ("draft", "preverify_margin"):
        raise ValueError("speculative_tree_strategy must be draft or preverify_margin")
    margin_tree = strategy == "preverify_margin"
    lookup = getattr(config, "speculative_prompt_lookup", 0)
    routed = getattr(config, "speculative_routed_prefill", 0)
    seed = getattr(config, "speculative_seed_experts", False)
    if type(seed) is not bool:
        raise ValueError("speculative_seed_experts must be boolean")
    if type(lookup) is not int or not 0 <= lookup < 4096 or type(routed) is not int or routed < 0:
        raise ValueError("expected a lookup length in [0, 4095] and a nonnegative routed prefill limit")
    if lookup or routed or seed:
        if (config.speculative_mode != "three_level_gpu" or config.speculative_draft_model_path
                or config.speculative_eagle_topk != 1 or margin_tree):
            raise ValueError("BS1 prompt optimizations require a native three-level MTP chain (topk=1)")
        if (routed or seed) and (config.moe_cache_scope != "per-layer-buffered" or not config.moe_prefill_overlap):
            raise ValueError("expert seeding and routed prefill require per-layer-buffered offload with prefill overlap")
    if margin_tree and config.speculative_mode != "three_level_gpu":
        raise ValueError("preverify_margin trees require speculative_mode=three_level_gpu")
    threshold = config.speculative_preverify_branch_threshold
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or threshold < 0:
        raise ValueError("speculative_preverify_branch_threshold must be finite and nonnegative")
    if config.gpu_memory_budget_bytes is not None and config.gpu_memory_budget_bytes <= 0:
        raise ValueError("gpu_memory_budget_bytes must be positive")
    if type(config.speculative_preverify_token_map) is not bool:
        raise ValueError("speculative_preverify_token_map must be boolean")
    if config.speculative_preverify_token_map and (
        config.speculative_mode != "three_level_gpu" or not config.speculative_token_map
    ):
        raise ValueError("Pre-Verify token mapping requires three_level_gpu and speculative_token_map")
    cache_prior = config.speculative_preverify_policy == "cache_prior"
    cache_prior_options = (config.speculative_cache_prior_strength != 0.0
                           or config.speculative_cache_prior_protected != 0
                           or config.speculative_cache_prior_calibration is not None)
    if cache_prior and config.speculative_mode != "three_level_gpu":
        raise ValueError("Cache-Prior requires speculative_mode=three_level_gpu")
    if cache_prior_options and not cache_prior:
        raise ValueError("Cache-Prior settings require the cache_prior policy")
    moe_spec = config.speculative_preverify_policy == "moe_spec"
    if moe_spec and config.speculative_mode != "three_level_gpu":
        raise ValueError("MoE-Spec requires speculative_mode=three_level_gpu")
    if (config.speculative_moe_spec_budget is not None or config.speculative_moe_spec_keep_hits) and not moe_spec:
        raise ValueError("MoE-Spec options require the moe_spec policy")
    if config.speculative_draft_model_path and (config.speculative_mode == "three_level_gpu"
                                                or config.speculative_algorithm in ("mtp", "eagle3")):
        methods = dict(config.model_spec.spec_proposers)
        if methods and (config.speculative_mode or config.speculative_algorithm in methods):
            if config.speculative_eagle_topk is None:
                put("speculative_eagle_topk", 1)
            if config.speculative_mode == "three_level_gpu":
                _resolve_assistant_three_level(config, next(iter(methods)), put)
                return
    if config.speculative_eagle_topk is None:
        mtp = config.speculative_algorithm == "mtp" or config.speculative_mode == "three_level_gpu"
        put("speculative_eagle_topk", 2 if mtp and not margin_tree else 1)
    if config.speculative_mode is None:
        if (config.speculative_eagle_topk != 1 or config.speculative_num_draft_tokens is not None) and config.speculative_algorithm != "mtp":
            raise ValueError("tree parameters require speculative_algorithm=mtp or speculative_mode=three_level_gpu")
        if config.speculative_mtp_depth or config.speculative_depth or config.speculative_three_level:
            raise ValueError("select speculative_mode=three_level_gpu for the GPU three-level runtime")
        put("speculative_mtp_depth", 0)
        return
    if config.speculative_mode != "three_level_gpu":
        raise ValueError("this branch supports speculative_mode=three_level_gpu; CPU Async is not integrated")
    if config.speculative_algorithm is not None:
        raise ValueError("three_level_gpu and the upstream speculative_algorithm runner are mutually exclusive")
    if config.speculative_num_steps != 0:
        raise ValueError("three_level_gpu uses speculative_depth; speculative_num_steps belongs to upstream MTP")
    if config.speculative_draft_method not in ("auto", "mtp") or config.speculative_draft_model:
        raise ValueError("three_level_gpu requires the checkpoint's native MTP draft")
    if config.speculative_draft_model_path:
        raise ValueError("three_level_gpu does not use an external draft model")
    put("_speculative_legacy", False)
    put("speculative_three_level", True)
    depth, legacy_depth = config.speculative_depth, config.speculative_mtp_depth
    if depth is not None and legacy_depth is not None and depth != legacy_depth:
        raise ValueError("speculative_depth conflicts with speculative_mtp_depth")
    depth = depth if depth is not None else legacy_depth if legacy_depth is not None else 3
    if type(depth) is not int or not 1 <= depth <= 8:
        raise ValueError("speculative_depth must be between 1 and 8")
    put("speculative_depth", depth)
    put("speculative_mtp_depth", depth)
    if margin_tree:
        from .speculative_window import three_level_max_rows

        if config.speculative_eagle_topk != 1:
            raise ValueError("preverify_margin trees require speculative_eagle_topk=1; Draft does not branch")
        if type(config.speculative_max_loops) is not int or config.speculative_max_loops < 1:
            raise ValueError("speculative_max_loops must be positive")
        topk = 1
        nodes = config.speculative_num_draft_tokens
        if nodes is None:
            nodes = config.speculative_submit_tokens or three_level_max_rows(
                depth, config.speculative_max_loops, config.speculative_skip_last_preverify)
        if type(nodes) is not int or not 2 <= nodes <= config.max_seq_len:
            raise ValueError("the Pre-Verify tree node budget must be between 2 and max_seq_len")
    else:
        topk, nodes = resolve_tree_shape(config, depth)
    put("speculative_num_draft_tokens", nodes)
    h, legacy_h = config.speculative_preverify_top_h, config.speculative_preverify_top_k
    if h is not None and legacy_h is not None and h != legacy_h:
        raise ValueError("speculative_preverify_top_h conflicts with speculative_preverify_top_k")
    if h is None:
        h = legacy_h
    if h is None:
        h = 1 if getattr(config, "moe_cache_scope", None) == "per-layer-buffered" else 2
    put("speculative_preverify_top_h", h)
    put("speculative_preverify_top_k", h)
    if config.tp_info.size != 1 or config.dtype != torch.bfloat16 or config.page_size != 1:
        raise ValueError("three_level_gpu requires TP1, BF16 and page_size=1")
    if margin_tree:
        from freetoken.kvcache.linear_state_pool import ssm_state_dtype

        if ssm_state_dtype() != torch.float32:
            raise ValueError("Pre-Verify margin trees require fp32 recurrent states")
    from .baseline_sd import is_online_sd
    online = is_online_sd(config)
    if (lookup or routed or seed) and not online:
        raise ValueError("BS1 prompt optimizations require the online three-level scheduler")
    if type(config.max_running_req) is not int or config.max_running_req < 1:
        raise ValueError("max_running_req must be positive")
    if not online:
        put("max_running_req", 1)
    if config.moe_strategy == "auto":
        put("moe_strategy", config.moe_backend or "offload")
        put("moe_backend", None)
    if config.moe_strategy not in ("offload", "hybrid") or config.moe_cpu_layers:
        raise ValueError("three_level_gpu requires Offload or Hybrid without moe_cpu_layers")
    if cutoff is not None and config.moe_strategy != "offload":
        raise ValueError("speculative_prefetch_cutoff requires moe_strategy=offload")
    if not (config.moe_cache_size or config.moe_cache_rate is not None or config.moe_cache_mem is not None):
        put("moe_cache_auto", True)
    if config.attention_backend == "auto":
        put("attention_backend", "triton")
    if config.attention_backend != "triton":
        raise ValueError("three_level_gpu requires Triton attention")
    graph = config.speculative_graph
    widths = config.speculative_graph_widths
    if widths is not None and (not widths or any(type(n) is not int or n < 1 for n in widths)):
        raise ValueError("speculative_graph_widths must contain positive integer widths")
    if graph is None:
        graph = "eager" if topk > 1 or config.cuda_graph_max_bs == 0 or config.cuda_graph_bs == [] else "full"
    if topk > 1 and graph != "eager":
        raise ValueError("tree MTP currently requires speculative_graph=eager")
    if graph not in ("eager", "full"):
        raise ValueError("speculative_graph must be eager or full")
    if graph == "full" and (config.cuda_graph_max_bs == 0 or config.cuda_graph_bs == []):
        raise ValueError("full graphs conflict with disabled CUDA graphs")
    if margin_tree and graph == "full" and widths is not None and widths != [nodes]:
        raise ValueError("preverify_margin captures only the maximum node width; omit speculative_graph_widths")
    put("speculative_graph", graph)
    put("speculative_graph_implementation", "full" if graph == "full" else "reference")
    put("speculative_expert_scheduler", "gpu")
    put("speculative_execution_implementation", "optimized")
    put("speculative_compact_control", True)
    if graph == "eager":
        put("cuda_graph_max_bs", 0)
        put("cuda_graph_bs", [])
    if config.speculative_prefetch is None:
        put("speculative_prefetch", True)
    if config.speculative_hybrid_phases is None:
        put("speculative_hybrid_phases", ("preverify", "verify"))
    phases = config.speculative_hybrid_phases
    if len(set(phases)) != len(phases) or any(p not in ("preverify", "verify") for p in phases):
        raise ValueError("speculative_hybrid_phases must contain distinct preverify/verify phases")
    for name, default in (("speculative_max_input_tokens", 4096), ("speculative_max_output_tokens", 1024)):
        if getattr(config, name) is None:
            put(name, default)
        if type(getattr(config, name)) is not int or getattr(config, name) < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(config.speculative_max_loops) is not int or config.speculative_max_loops < 1:
        raise ValueError("speculative_max_loops must be positive")
    if type(config.speculative_skip_last_preverify) is not bool:
        raise ValueError("speculative_skip_last_preverify must be boolean")
    if type(config.speculative_submit_tokens) is not int or config.speculative_submit_tokens < 0:
        raise ValueError("speculative_submit_tokens must be nonnegative")
    from freetoken.moe.preverify_policy import PreverifyPolicy, validate_cache_prior
    PreverifyPolicy(top_k=h, replacement=config.speculative_preverify_replacement)
    if config.speculative_preverify_policy not in ("fixed_topk", "modes", "cache_prior", "moe_spec"):
        raise ValueError("invalid Pre-Verify policy")
    if bool(config.speculative_modes_calibration) != (config.speculative_preverify_policy == "modes"):
        raise ValueError("MoDES policy requires a calibration asset")
    if cache_prior:
        validate_cache_prior(config.speculative_cache_prior_strength, config.speculative_cache_prior_protected,
                             config.speculative_preverify_replacement)
        if config.speculative_cache_prior_strength and not config.speculative_cache_prior_calibration:
            raise ValueError("Cache-Prior requires a calibration asset")
    if moe_spec:
        budget = config.speculative_moe_spec_budget
        if type(config.speculative_moe_spec_keep_hits) is not bool:
            raise ValueError("MoE-Spec keep-hits must be boolean")
        minimum = 0 if config.speculative_moe_spec_keep_hits else 1
        if type(budget) is not int or budget < minimum:
            raise ValueError("MoE-Spec needs a nonnegative budget with keep-hits or a positive budget otherwise")
        if config.speculative_preverify_replacement != "zero":
            raise ValueError("MoE-Spec requires zero replacement")
    for name in ("speculative_prefetch_layer_experts", "speculative_verify_prefetch_layer_experts",
                 "speculative_prefetch_gap_capacity"):
        value = getattr(config, name)
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError(f"{name} must be nonnegative")
    for name in ("speculative_prefetch_layer_quotas", "speculative_verify_prefetch_layer_quotas"):
        values = getattr(config, name)
        if values is not None and (not values or any(type(v) is not int or v < 0 for v in values)):
            raise ValueError(f"{name} must contain nonnegative quotas")
    if config.speculative_verify_prefetch_layer_quotas and config.speculative_verify_prefetch_layer_quotas[0] != 0:
        raise ValueError("Full Verify prefetch must start with quota zero")


def resolve_draft_method(config):
    if config.model_spec.spec_proposers:
        raise ValueError("three_level_gpu on this target requires its matching --speculative-draft-model-path")
    if config.model_config.model_type not in ("qwen3_5_moe", "qwen3_5_moe_text"):
        raise ValueError("three_level_gpu currently supports Qwen3.5/3.6 MoE native MTP")
    if config.speculative_token_map and config.model_config.tie_word_embeddings:
        raise ValueError("speculative_token_map requires an untied LM head")
    if config.speculative_token_map:
        from freetoken.spec.mtp.proposer import read_token_map
        read_token_map(config.speculative_token_map, config.model_config.vocab_size)
    return "mtp"


def _resolve_assistant_three_level(config, method, put):
    from .speculative_window import three_level_max_rows

    if config.speculative_algorithm not in (None, method) or config.speculative_draft_method not in ("auto", method):
        raise ValueError(f"this target requires {method} for three_level_gpu")
    if config.speculative_mtp_depth or config.speculative_draft_model:
        raise ValueError("set speculative_depth and speculative_draft_model_path for external three-level drafts")
    if (config.speculative_eagle_topk != 1 or config.speculative_num_draft_tokens is not None
            or config.speculative_tree_strategy != "draft" or config.speculative_graph not in (None, "eager", "full")
            or config.speculative_graph_widths is not None):
        raise ValueError("external three-level drafts require chain verification")
    if (config.speculative_preverify_policy != "fixed_topk" or config.speculative_preverify_replacement != "zero"
            or config.speculative_preverify_token_map or config.speculative_token_map or config.speculative_modes_calibration
            or config.speculative_hybrid_phases or config.speculative_prefetch_demand_fence):
        raise ValueError("external three-level drafts require fixed top-h plus cache hits")
    prefetch_options = ("speculative_prefetch_top_k", "speculative_prefetch_layer_experts",
                        "speculative_prefetch_layer_quotas", "speculative_prefetch_gap_capacity",
                        "speculative_verify_prefetch_layer_experts", "speculative_verify_prefetch_layer_quotas",
                        "speculative_prefetch_cutoff")
    if config.speculative_prefetch is None:
        put("speculative_prefetch", method == "mtp" and config.moe_cache_scope == "per-layer-buffered")
    if config.speculative_prefetch:
        if method != "mtp" or config.moe_cache_scope != "per-layer-buffered":
            raise ValueError("external assistant prefetch requires Gemma MTP with a per-layer-buffered cache")
        from .speculative_prefetch import validate_prefetch
        for name, value in (("speculative_prefetch_top_k", 3), ("speculative_prefetch_layer_experts", 1),
                            ("speculative_verify_prefetch_layer_experts", 1), ("speculative_prefetch_gap_capacity", 9)):
            if getattr(config, name) is None:
                put(name, value)
        validate_prefetch(config)
    elif any(getattr(config, name) is not None for name in prefetch_options):
        raise ValueError("external assistant prefetch options require enabling prefetch")
    if config.tp_info.size != 1 or config.dtype != torch.bfloat16 or config.page_size != 1:
        raise ValueError("three_level_gpu requires TP1, BF16 and page_size=1")
    if config.moe_strategy not in ("auto", "offload") or config.moe_backend not in (None, "offload") or config.moe_cpu_layers:
        raise ValueError("external three-level verification requires GPU expert offload")
    depth = 3 if config.speculative_depth is None else config.speculative_depth
    loops = config.speculative_max_loops
    h = config.speculative_preverify_top_h
    if h is not None and config.speculative_preverify_top_k not in (None, h):
        raise ValueError("speculative_preverify_top_h conflicts with speculative_preverify_top_k")
    if h is None:
        h = config.speculative_preverify_top_k if config.speculative_preverify_top_k is not None else 2
    if type(depth) is not int or not 1 <= depth <= 8 or type(loops) is not int or loops < 1:
        raise ValueError("three_level_gpu requires depth 1..8 and positive max_loops")
    if type(h) is not int or not 1 <= h <= config.model_config.num_experts_per_tok:
        raise ValueError("preverify_top_h must fit the target router top-k")
    limit = config.speculative_submit_tokens
    if type(limit) is not int or limit < 0 or limit == 1:
        raise ValueError("speculative_submit_tokens must be 0 or at least 2 rows including the anchor")
    rows = three_level_max_rows(depth, loops, config.speculative_skip_last_preverify)
    rows = min(rows, limit or rows)
    # Server workers rebuild the dataclass with their GPU assignment after the first resolution.
    if config.speculative_num_steps and not (config.speculative_three_level and config.speculative_num_steps == rows - 1):
        raise ValueError("set speculative_depth instead of speculative_num_steps for three_level_gpu")
    if rows > config.max_seq_len:
        raise ValueError("three-level verification window exceeds context capacity")
    for value in (config.max_running_req, config.speculative_max_input_tokens, config.speculative_max_output_tokens):
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError("concurrency and explicit input/output limits must be positive")
    put("moe_strategy", "offload")
    put("moe_backend", None)
    if not (config.moe_cache_size or config.moe_cache_rate is not None or config.moe_cache_mem is not None):
        put("moe_cache_auto", True)
    put("speculative_algorithm", method)
    put("speculative_num_steps", rows - 1)
    put("speculative_depth", depth)
    put("speculative_preverify_top_h", h)
    put("speculative_expert_scheduler", "gpu")
    if config.speculative_graph == "full" and not (method == "mtp" and config.speculative_prefetch
            and config.max_running_req == 1 and config.attention_backend == "triton"):
        raise ValueError("external three-level graphs require Gemma MTP, prefetch, max_running_req=1 and triton attention")
    put("speculative_graph", config.speculative_graph or "eager")
    # The paged scheduler owns these targets' KV. The native GDN runner owns a different pool.
    put("speculative_mtp_depth", 0)
    put("speculative_three_level", True)
