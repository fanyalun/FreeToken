from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import torch


def validate_cache_prior(strength, protected, replacement):
    if (isinstance(strength, bool) or not isinstance(strength, (int, float))
            or not 0.0 <= strength <= 1.0):
        raise ValueError("Cache-Prior strength must be in [0, 1]")
    if type(protected) is not int or not 0 <= protected <= 8:
        raise ValueError("Cache-Prior protected expert count must be in [0, 8]")
    if replacement != "zero":
        raise ValueError("Cache-Prior requires zero replacement")


@dataclass(frozen=True)
class PreverifyPolicy:
    kind: str = "fixed_topk"
    top_k: int = 4
    replacement: str = "zero"
    importance: tuple[float, ...] = ()
    tau: float = 0.0
    asset_sha256: str = ""
    cache_prior_strength: float = 0.0
    cache_prior_protected: int = 0
    logit_ranges: tuple[float, ...] = ()
    moe_spec_budget: int | None = None
    moe_spec_keep_hits: bool = False

    def __post_init__(self):
        if self.kind not in ("fixed_topk", "modes", "cache_prior", "moe_spec") or self.replacement not in ("zero", "identity"):
            raise ValueError("invalid Pre-Verify policy or replacement")
        if type(self.top_k) is not int or not 0 <= self.top_k <= 8:
            raise ValueError("Pre-Verify top-k must be in [0, 8]")
        if not math.isfinite(self.tau) or self.tau < 0:
            raise ValueError("Pre-Verify threshold must be finite and nonnegative")
        if self.kind == "modes" and (not self.importance or
                any(not math.isfinite(x) or x < 0 for x in self.importance) or
                not math.isclose(sum(self.importance), 1.0, abs_tol=1e-6)):
            raise ValueError("MoDES requires normalized finite layer importance")
        if self.kind == "cache_prior":
            validate_cache_prior(self.cache_prior_strength, self.cache_prior_protected, self.replacement)
            if self.top_k != 8:
                raise ValueError("Cache-Prior requires native top-8 routing")
            if (self.cache_prior_strength and not self.logit_ranges) or any(
                isinstance(x, bool) or not isinstance(x, (int, float))
                or not 0.0 <= x <= torch.finfo(torch.float32).max for x in self.logit_ranges
            ):
                raise ValueError("Cache-Prior requires finite nonnegative layer logit ranges")
        if self.kind == "moe_spec" and (self.top_k == 0 or type(self.moe_spec_budget) is not int
                or self.moe_spec_budget < (0 if self.moe_spec_keep_hits else self.top_k)
                or self.replacement != "zero"):
            raise ValueError("MoE-Spec needs a valid expert budget and zero replacement")

    @classmethod
    def from_config(cls, config, *, layers, model_path):
        kind = getattr(config, "speculative_preverify_policy", "fixed_topk")
        top_k = getattr(config, "speculative_preverify_top_k", 4)
        replacement = getattr(config, "speculative_preverify_replacement", "zero")
        modes_path = getattr(config, "speculative_modes_calibration", None)
        cache_prior_path = getattr(config, "speculative_cache_prior_calibration", None)
        if modes_path and kind != "modes":
            raise ValueError("MoDES calibration requires the modes policy")
        if cache_prior_path and kind != "cache_prior":
            raise ValueError("Cache-Prior calibration requires the cache_prior policy")
        if kind == "moe_spec":
            model = config.model_config
            budget = config.speculative_moe_spec_budget
            keep_hits = config.speculative_moe_spec_keep_hits
            minimum = 0 if keep_hits else model.num_experts_per_tok
            if type(budget) is not int or not minimum <= budget <= model.num_experts:
                raise ValueError(f"MoE-Spec budget must be between {minimum} and {model.num_experts}")
            if not model.norm_topk_prob:
                raise ValueError("MoE-Spec needs normalized top-k routing")
            return cls(kind=kind, top_k=model.num_experts_per_tok, replacement=replacement,
                       moe_spec_budget=budget, moe_spec_keep_hits=keep_hits)
        if kind not in ("modes", "cache_prior"):
            return cls(kind=kind, top_k=top_k, replacement=replacement)

        if kind == "cache_prior":
            strength = getattr(config, "speculative_cache_prior_strength", 0.0)
            protected = getattr(config, "speculative_cache_prior_protected", 0)
            validate_cache_prior(strength, protected, replacement)
            if not strength and not cache_prior_path:
                return cls(kind=kind, top_k=8, replacement=replacement,
                           cache_prior_protected=protected)
        name = "MoDES" if kind == "modes" else "Cache-Prior"
        path = modes_path if kind == "modes" else cache_prior_path
        if not path:
            raise ValueError(f"{name} requires a calibration asset")
        raw = Path(path).read_bytes()
        asset = json.loads(raw)
        model_hash = hashlib.sha256((Path(model_path) / "config.json").read_bytes()).hexdigest()
        if (asset["model_config_sha256"] != model_hash or asset["dtype"] != "bfloat16"
                or asset["top_k"] != 8 or kind == "modes" and asset["replacement"] != replacement
                or asset["score_dtype"] != "float32" or asset["status"] != "validated"):
            raise ValueError(f"{name} calibration model, dtype, replacement or status mismatch")
        index = Path(model_path) / "model.safetensors.index.json"
        if asset.get("weight_index_sha256") != hashlib.sha256(index.read_bytes()).hexdigest():
            raise ValueError(f"{name} checkpoint weight index mismatch")
        for shard, identity in asset.get("weight_shard_stat", {}).items():
            stat = (Path(model_path) / shard).stat()
            if dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns) != identity:
                raise ValueError(f"{name} checkpoint shard identity changed")
        digest = hashlib.sha256(raw).hexdigest()
        if kind == "cache_prior":
            ranges = tuple(asset["logit_ranges"])
            if len(ranges) != layers:
                raise ValueError("Cache-Prior calibration layer coverage mismatch")
            return cls(kind=kind, top_k=8, replacement=replacement, asset_sha256=digest,
                       cache_prior_strength=strength, cache_prior_protected=protected, logit_ranges=ranges)
        importance = tuple(asset["importance"])
        if len(importance) != layers:
            raise ValueError("MoDES calibration layer coverage mismatch")
        return cls(kind, top_k, replacement, importance, float(asset["tau"]), digest)

    def mask(self, weights, layer, ready=None):
        if self.kind == "moe_spec":
            raise ValueError("MoE-Spec requires the GPU router and its full logits")
        if self.kind == "cache_prior":
            return torch.ones_like(weights, dtype=torch.bool)
        if self.kind == "modes":
            keep = weights.float() * self.importance[layer] >= self.tau
        else:
            rank = weights.argsort(dim=-1, descending=True, stable=True).argsort(dim=-1)
            keep = rank < self.top_k
        return keep if ready is None else keep | ready

    def identity_term(self, hidden, weights, keep):
        if self.replacement == "zero":
            return None
        # Resident GEMM can overwrite hidden, so materialize this before expert execution.
        mass = torch.where(keep, 0.0, weights.float()).sum(-1, keepdim=True)
        return hidden.float() * mass


def merge_identity(result, identity):
    return result if identity is None else (result.float() + identity).to(result.dtype)


def add_policy_arguments(parser):
    parser.add_argument("--preverify-policy", choices=("fixed_topk", "modes", "cache_prior", "moe_spec"), default="fixed_topk")
    parser.add_argument("--preverify-top-k", type=int, choices=range(9), default=4)
    parser.add_argument("--preverify-replacement", choices=("zero", "identity"), default="zero")
    parser.add_argument("--modes-calibration")
    parser.add_argument("--cache-prior-strength", type=float, default=0.0)
    parser.add_argument("--cache-prior-protected", type=int, default=0)
    parser.add_argument("--cache-prior-calibration")
    parser.add_argument("--moe-spec-budget", type=int)
    parser.add_argument("--moe-spec-keep-hits", action="store_true")


def policy_config(args):
    return dict(speculative_preverify_policy=args.preverify_policy,
                speculative_preverify_top_k=args.preverify_top_k,
                speculative_preverify_replacement=args.preverify_replacement,
                speculative_modes_calibration=args.modes_calibration,
                speculative_cache_prior_strength=args.cache_prior_strength,
                speculative_cache_prior_protected=args.cache_prior_protected,
                speculative_cache_prior_calibration=args.cache_prior_calibration,
                speculative_moe_spec_budget=args.moe_spec_budget,
                speculative_moe_spec_keep_hits=args.moe_spec_keep_hits)
