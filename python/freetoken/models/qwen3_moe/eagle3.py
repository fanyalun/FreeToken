"""Single-layer Llama EAGLE3 assistant for the Qwen3 MoE target."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from safetensors import safe_open

from freetoken.models.loader import iter_weight_files


class Eagle3Draft:
    @staticmethod
    def geometry(config, target):
        if config.get("architectures") != ["LlamaForCausalLMEagle3"]:
            raise ValueError("expected a LlamaForCausalLMEagle3 safetensors checkpoint")
        if (config.get("num_hidden_layers") != 1 or config.get("hidden_act") != "silu"
                or config.get("hidden_size") != target.hidden_size or config.get("vocab_size") != target.vocab_size):
            raise ValueError("EAGLE3 target hidden/vocabulary or single-layer SiLU decoder does not match")
        if (any(config.get(k) for k in ("quantization_config", "attention_bias", "mlp_bias", "bias",
                                         "fc_norm", "use_aux_norm", "norm_before_fc", "norm_output",
                                         "sliding_window", "use_sliding_window"))
                or (config.get("rope_scaling") or {}).get("rope_type", "default") != "default"):
            raise ValueError("unsupported EAGLE3 quantization, projection, normalization, window or RoPE")
        extra = config.get("eagle_config") or {}
        if extra.get("norm_before_fc"):
            raise ValueError("EAGLE3 pre-FC normalization is not supported")
        # The default reference taps are the inputs of decoder blocks 2, L//2 and L-3.
        taps = tuple(extra.get("eagle_aux_hidden_state_layer_ids") or config.get("eagle_aux_hidden_state_layer_ids")
                     or (1, target.num_layers // 2 - 1, target.num_layers - 4))
        if len(taps) != 3 or len(set(taps)) != 3 or any(type(i) is not int or not 0 <= i < target.num_layers for i in taps):
            raise ValueError("EAGLE3 needs three distinct target layer outputs")
        heads, kv, d = config["num_attention_heads"], config["num_key_value_heads"], config["head_dim"]
        if min(heads, kv, d) < 1 or heads % kv or d % 2:
            raise ValueError("invalid EAGLE3 attention head geometry")
        return taps, heads, kv, d

    def __init__(self, path, config, target, embed, device, dtype):
        self.taps, self.heads, self.kv_heads, self.dim = self.geometry(config, target)
        self.embed, self.eps = embed, config["rms_norm_eps"]
        h, m, d, nh, nk = target.hidden_size, config["intermediate_size"], self.dim, self.heads, self.kv_heads
        vocab = config["draft_vocab_size"]
        shapes = {
            "fc": (h, 3*h), "norm": (h,), "lm_head": (vocab, h),
            "hidden_norm": (h,), "input_layernorm": (h,), "post_attention_layernorm": (h,),
            "self_attn.q_proj": (nh*d, 2*h), "self_attn.k_proj": (nk*d, 2*h),
            "self_attn.v_proj": (nk*d, 2*h), "self_attn.o_proj": (h, nh*d),
            "mlp.gate_proj": (m, h), "mlp.up_proj": (m, h), "mlp.down_proj": (h, m),
        }
        self.weights = {}
        self.token_ids = None
        for file in iter_weight_files(path):
            with safe_open(file, framework="pt", device="cpu") as f:
                for name in f.keys():
                    if name == "t2d":
                        continue
                    if name == "d2t":
                        offsets = f.get_tensor(name)
                        if offsets.dtype not in (torch.int32, torch.int64) or offsets.shape != (vocab,):
                            raise ValueError("invalid EAGLE3 d2t offset vector")
                        ids = torch.arange(vocab, device="cpu") + offsets.long()
                        if ids.min() < 0 or ids.max() >= target.vocab_size or ids.unique().numel() != vocab:
                            raise ValueError("EAGLE3 d2t maps outside the target vocabulary or contains duplicates")
                        self.token_ids = ids.to(device)
                        continue
                    key = name.removeprefix("midlayer.").removeprefix("layers.0.").removesuffix(".weight")
                    weight = f.get_tensor(name)
                    if key == "embed_tokens" and tuple(weight.shape) == (target.vocab_size, h):
                        self.weights[key] = weight.to(device=device, dtype=dtype)
                    elif key not in shapes or tuple(weight.shape) != shapes[key] or key in self.weights:
                        raise ValueError(f"unexpected EAGLE3 tensor {name} {tuple(weight.shape)}")
                    else:
                        self.weights[key] = weight.to(device=device, dtype=dtype)
        missing = set(shapes) - self.weights.keys()
        if missing or self.token_ids is None:
            raise ValueError(f"incomplete EAGLE3 checkpoint (missing weights {sorted(missing)} or d2t)")
        self.inv_freq = config["rope_theta"] ** (-torch.arange(0, d, 2, dtype=torch.float32, device=device) / d)

    def linear(self, x, name):
        return F.linear(x, self.weights[name])

    def norm(self, x, name):
        return F.rms_norm(x.float(), (x.shape[-1],), eps=self.eps).to(x.dtype) * self.weights[name]

    def inputs(self, ids, hidden):
        embed = (F.embedding(ids.long(), self.weights["embed_tokens"]) if "embed_tokens" in self.weights
                 else self.embed.forward(ids))
        return torch.cat((self.norm(embed, "input_layernorm"), self.norm(hidden, "hidden_norm")), dim=-1)

    def rotate(self, x, positions):
        angle = positions.float().reshape(-1, 1, 1) * self.inv_freq
        cos, sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
        a, b = x.chunk(2, dim=-1)
        return torch.cat((a*cos - b*sin, b*cos + a*sin), dim=-1)

    def keys_values(self, x, positions):
        k = self.linear(x, "self_attn.k_proj").reshape(-1, self.kv_heads, self.dim)
        return self.rotate(k, positions), self.linear(x, "self_attn.v_proj").reshape_as(k)

    def step(self, token, hidden, position, past):
        x = self.inputs(token, hidden)
        q = self.rotate(self.linear(x, "self_attn.q_proj").reshape(1, self.heads, self.dim), position)
        k, v = self.keys_values(x, position)
        k, v = torch.cat((past[0], k)), torch.cat((past[1], v))
        def heads(t):
            return t.transpose(0, 1).unsqueeze(0)
        # One last query attends to its entire prefix, including itself.
        a = F.scaled_dot_product_attention(heads(q), heads(k), heads(v), enable_gqa=self.heads != self.kv_heads)
        hidden = hidden + self.linear(a.reshape(1, -1), "self_attn.o_proj")
        z = self.norm(hidden, "post_attention_layernorm")
        hidden = hidden + self.linear(F.silu(self.linear(z, "mlp.gate_proj")) * self.linear(z, "mlp.up_proj"), "mlp.down_proj")
        local = self.linear(self.norm(hidden, "norm"), "lm_head").argmax(dim=-1)
        return self.token_ids[local], hidden, (k, v)
