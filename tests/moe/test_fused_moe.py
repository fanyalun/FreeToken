import pytest
import torch


def _activation_and_mul(gate_up: torch.Tensor, activation: str, alpha: float = 1.0, limit: float = float("inf")) -> torch.Tensor:
    gate, up = gate_up.chunk(2, dim=-1)
    if activation == "silu":
        return torch.nn.functional.silu(gate) * up
    if activation == "gelu":
        return torch.nn.functional.gelu(gate) * up
    if activation == "swigluoai":
        gate = gate.clamp(max=limit)
        return gate / (1.0 + torch.exp(-alpha * gate)) * (up.clamp(-limit, limit) + 1.0)
    raise AssertionError(f"unsupported test activation {activation}")


def _reference_fused_experts_decode(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: str = "silu",
    apply_router_weight_on_input: bool = False,
    act_alpha: float = 1.0,
    act_limit: float = float("inf"),
    w1_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    output = torch.zeros_like(hidden_states, dtype=torch.float32)
    hidden_fp32 = hidden_states.float()
    w1_fp32 = w1.float()
    w2_fp32 = w2.float()
    for token_idx in range(hidden_states.shape[0]):
        for route_idx in range(topk_ids.shape[1]):
            expert_id = int(topk_ids[token_idx, route_idx])
            route_weight = topk_weights[token_idx, route_idx].float()
            gate_up = torch.matmul(w1_fp32[expert_id], hidden_fp32[token_idx])
            if w1_bias is not None:
                gate_up = gate_up + w1_bias[expert_id].float()
            if apply_router_weight_on_input:
                gate_up = gate_up * route_weight
            activated = _activation_and_mul(gate_up, activation, alpha=act_alpha, limit=act_limit)
            contribution = torch.matmul(w2_fp32[expert_id], activated)
            if w2_bias is not None:
                contribution = contribution + w2_bias[expert_id].float()
            if not apply_router_weight_on_input:
                contribution = contribution * route_weight
            output[token_idx] += contribution
    return output.to(hidden_states.dtype)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_fused_topk_accepts_triton_kernel_tuple_output():
    from freetoken.moe.fused import fused_topk

    logits = torch.tensor(
        [[4.0, 1.0, -1.0, 2.0], [0.5, 3.0, 2.0, -2.0]],
        device="cuda",
        dtype=torch.bfloat16,
    )
    hidden_states = torch.zeros((2, 8), device="cuda", dtype=torch.bfloat16)

    weights, ids = fused_topk(hidden_states, logits, topk=2, renormalize=True)

    ref_logits, ref_ids = torch.topk(logits.float(), 2, dim=-1)
    ref_weights = torch.softmax(ref_logits, dim=-1)
    torch.testing.assert_close(ids, ref_ids.to(torch.int32))
    torch.testing.assert_close(weights, ref_weights, rtol=2e-4, atol=2e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("batch_size", [1, 2, 4, 8, 16, 24])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("three_level", [False, True])
def test_fused_experts_decode_matches_reference_for_non_contiguous_slots(batch_size, dtype, three_level, monkeypatch):
    from types import SimpleNamespace

    import freetoken.core as core
    from freetoken.moe.fused import fused_experts_decode_impl

    monkeypatch.setattr(core, "get_active_batch", lambda: SimpleNamespace(rowwise_linear=three_level))
    device = torch.device("cuda")
    cache_size = 37
    hidden_size = 32
    intermediate_size = 24
    top_k = 8
    torch.manual_seed(42 + batch_size)

    hidden_states = 0.5 * torch.randn(batch_size, hidden_size, device=device, dtype=dtype)
    gate_up = torch.randn(
        cache_size,
        intermediate_size * 2,
        hidden_size,
        device=device,
        dtype=dtype,
    ) * 0.5
    down = torch.randn(
        cache_size,
        hidden_size,
        intermediate_size,
        device=device,
        dtype=dtype,
    ) * 0.5
    weights = torch.rand(batch_size, top_k, device=device, dtype=torch.float32)
    topk_weights = weights / weights.sum(dim=-1, keepdim=True)
    slot_ids = torch.tensor([31, 4, 18, 0, 29, 7, 35, 12], device=device, dtype=torch.int32)
    topk_ids = slot_ids.repeat(batch_size, 1).contiguous()

    output = fused_experts_decode_impl(hidden_states, gate_up, down, topk_weights, topk_ids)
    expected = _reference_fused_experts_decode(hidden_states, gate_up, down, topk_weights, topk_ids)
    torch.cuda.synchronize()

    torch.testing.assert_close(output, expected, rtol=5e-2, atol=5e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("rows", [4, 5, 17])
def test_three_level_decode_graph_clears_inactive_routes(monkeypatch, rows):
    from types import SimpleNamespace

    import freetoken.core as core
    from freetoken.moe.fused import fused_experts_decode_impl

    monkeypatch.setattr(core, "get_active_batch", lambda: SimpleNamespace(rowwise_linear=True))
    torch.manual_seed(19)
    hidden = torch.randn(rows, 96, device="cuda", dtype=torch.bfloat16) * 0.25
    gate = torch.randn(8, 160, 96, device="cuda", dtype=hidden.dtype) * 0.03
    down = torch.randn(8, 96, 80, device="cuda", dtype=hidden.dtype) * 0.03
    ids = torch.zeros(rows, 4, device="cuda", dtype=torch.int32)
    weights = torch.ones(rows, 4, device="cuda")
    for _ in range(3):
        fused_experts_decode_impl(hidden, gate, down, weights, ids)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = fused_experts_decode_impl(hidden, gate, down, weights, ids)
    for step in range(8):
        ids.copy_(torch.randint(-1, 8, ids.shape, device="cuda", dtype=ids.dtype))
        weights.copy_(torch.rand_like(weights))
        weights[:, step % 4] = 0
        if step % 3 == 0:
            weights.zero_()
        graph.replay()
        expected = fused_experts_decode_impl(hidden, gate, down, weights, ids)
        assert torch.equal(actual, expected)
        if step % 3 == 0:
            assert torch.count_nonzero(actual) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("apply_router_weight_on_input", [False, True])
def test_fused_experts_decode_matches_grouped_impl(dtype, apply_router_weight_on_input):
    from freetoken.moe.fused import fused_experts_decode_impl, fused_experts_impl

    device = torch.device("cuda")
    batch_size = 4
    num_experts = 37
    hidden_size = 32
    intermediate_size = 24
    top_k = 4
    torch.manual_seed(91)

    hidden_states = 0.25 * torch.randn(batch_size, hidden_size, device=device, dtype=dtype)
    gate_up = torch.randn(
        num_experts,
        intermediate_size * 2,
        hidden_size,
        device=device,
        dtype=dtype,
    ) * 0.25
    down = torch.randn(
        num_experts,
        hidden_size,
        intermediate_size,
        device=device,
        dtype=dtype,
    ) * 0.25
    weights = torch.rand(batch_size, top_k, device=device, dtype=torch.float32)
    topk_weights = weights / weights.sum(dim=-1, keepdim=True)
    topk_ids = torch.tensor(
        [[31, 4, 18, 0], [29, 7, 35, 12], [6, 21, 1, 33], [16, 3, 28, 9]],
        device=device,
        dtype=torch.int32,
    )

    output = fused_experts_decode_impl(
        hidden_states.clone(),
        gate_up,
        down,
        topk_weights,
        topk_ids.clone(),
        apply_router_weight_on_input=apply_router_weight_on_input,
    )
    expected = fused_experts_impl(
        hidden_states.clone(),
        gate_up,
        down,
        topk_weights,
        topk_ids.clone(),
        apply_router_weight_on_input=apply_router_weight_on_input,
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(output, expected, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("impl_name", ["decode", "grouped"])
def test_fused_experts_with_per_expert_biases_match_reference(impl_name):
    """gpt-oss's expert banks carry per-expert biases: w1 before the gated activation, w2 before the routing weight."""
    from freetoken.moe.fused import fused_experts_decode_impl, fused_experts_impl

    device = torch.device("cuda")
    batch_size = 4
    num_experts = 37
    hidden_size = 32
    intermediate_size = 24
    top_k = 4
    torch.manual_seed(104)

    hidden_states = 0.25 * torch.randn(batch_size, hidden_size, device=device, dtype=torch.bfloat16)
    gate_up = torch.randn(
        num_experts,
        intermediate_size * 2,
        hidden_size,
        device=device,
        dtype=torch.bfloat16,
    ) * 0.25
    down = torch.randn(
        num_experts,
        hidden_size,
        intermediate_size,
        device=device,
        dtype=torch.bfloat16,
    ) * 0.25
    w1_bias = 0.5 * torch.randn(num_experts, intermediate_size * 2, device=device, dtype=torch.bfloat16)
    w2_bias = 0.5 * torch.randn(num_experts, hidden_size, device=device, dtype=torch.bfloat16)
    weights = torch.rand(batch_size, top_k, device=device, dtype=torch.float32)
    topk_weights = weights / weights.sum(dim=-1, keepdim=True)
    topk_ids = torch.tensor(
        [[31, 4, 18, 0], [29, 7, 35, 12], [6, 21, 1, 33], [16, 3, 28, 9]],
        device=device,
        dtype=torch.int32,
    )

    impl = fused_experts_decode_impl if impl_name == "decode" else fused_experts_impl
    output = impl(
        hidden_states.clone(),
        gate_up,
        down,
        topk_weights,
        topk_ids,
        activation="swigluoai",
        act_alpha=1.702,
        act_limit=7.0,
        w1_bias=w1_bias,
        w2_bias=w2_bias,
    )
    expected = _reference_fused_experts_decode(
        hidden_states,
        gate_up,
        down,
        topk_weights,
        topk_ids,
        activation="swigluoai",
        act_alpha=1.702,
        act_limit=7.0,
        w1_bias=w1_bias,
        w2_bias=w2_bias,
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(output, expected, rtol=5e-2, atol=5e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_fused_experts_grouped_impl_is_cuda_graph_capturable():
    from freetoken.moe.fused import fused_experts_impl

    device = torch.device("cuda")
    dtype = torch.float16
    batch_size = 1
    num_experts = 8
    hidden_size = 32
    intermediate_size = 24
    torch.manual_seed(17)

    hidden_states = 0.25 * torch.randn(batch_size, hidden_size, device=device, dtype=dtype)
    gate_up = torch.randn(
        num_experts,
        intermediate_size * 2,
        hidden_size,
        device=device,
        dtype=dtype,
    ) * 0.25
    down = torch.randn(
        num_experts,
        hidden_size,
        intermediate_size,
        device=device,
        dtype=dtype,
    ) * 0.25
    topk_weights = torch.tensor([[0.4, 0.3, 0.2, 0.1]], device=device, dtype=torch.float32)
    topk_ids = torch.tensor([[6, 1, 4, 7]], device=device, dtype=torch.int32)
    output = torch.empty_like(hidden_states)

    def run():
        output.copy_(
            fused_experts_impl(
                hidden_states,
                gate_up,
                down,
                topk_weights,
                topk_ids,
            )
        )

    for _ in range(3):
        run()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    graph.replay()
    torch.cuda.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("activation", ["silu", "gelu"])
@pytest.mark.parametrize("apply_router_weight_on_input", [False, True])
def test_fused_experts_decode_activation_and_router_weight_modes(
    activation,
    apply_router_weight_on_input,
):
    from freetoken.moe.fused import fused_experts_decode_impl

    device = torch.device("cuda")
    batch_size = 3
    cache_size = 19
    hidden_size = 32
    intermediate_size = 24
    top_k = 4
    dtype = torch.float16
    torch.manual_seed(123)

    hidden_states = 0.5 * torch.randn(batch_size, hidden_size, device=device, dtype=dtype)
    gate_up = torch.randn(
        cache_size,
        intermediate_size * 2,
        hidden_size,
        device=device,
        dtype=dtype,
    ) * 0.5
    down = torch.randn(
        cache_size,
        hidden_size,
        intermediate_size,
        device=device,
        dtype=dtype,
    ) * 0.5
    topk_weights = torch.tensor(
        [[0.4, 0.3, 0.2, 0.1], [0.15, 0.35, 0.25, 0.25], [0.1, 0.2, 0.3, 0.4]],
        device=device,
        dtype=torch.float32,
    )
    topk_ids = torch.tensor(
        [[17, 2, 11, 5], [3, 17, 0, 14], [8, 6, 12, 1]],
        device=device,
        dtype=torch.int32,
    )

    output = fused_experts_decode_impl(
        hidden_states,
        gate_up,
        down,
        topk_weights,
        topk_ids,
        activation=activation,
        apply_router_weight_on_input=apply_router_weight_on_input,
    )
    expected = _reference_fused_experts_decode(
        hidden_states,
        gate_up,
        down,
        topk_weights,
        topk_ids,
        activation=activation,
        apply_router_weight_on_input=apply_router_weight_on_input,
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(output, expected, rtol=5e-2, atol=5e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_fused_topk_handles_non_power_of_2_k():
    """A top-10 router (qwen4_exp) must route like any other k."""
    from freetoken.moe.fused import _torch_fused_topk, fused_topk

    gating = torch.randn(5, 64, device="cuda")
    hidden = torch.randn(5, 8, device="cuda")
    weights, ids = fused_topk(hidden, gating, 10, renormalize=True)
    ref_w, ref_i = _torch_fused_topk(gating, 10, True, None)
    assert torch.equal(ids, ref_i)
    torch.testing.assert_close(weights, ref_w, rtol=1e-5, atol=1e-6)


# The in-repo triton router behind fused_topk; fp32 logits keep the reference top-k tie-free.
# Ties get their own case below, because torch.topk does not break them by expert id.
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("renormalize", [True, False])
@pytest.mark.parametrize("restrict_experts", [False, True])
@pytest.mark.parametrize(
    "num_tokens,num_experts,topk",
    [(1, 512, 10), (7, 512, 10), (129, 512, 10), (33, 512, 6), (4, 64, 3)],
)
def test_fused_topk_softmax_matches_torch_reference(num_tokens, num_experts, topk, renormalize, restrict_experts):
    from freetoken.kernel.triton.moe_router import fused_topk_softmax
    from freetoken.moe.fused import _torch_fused_topk

    gen = torch.Generator(device="cuda").manual_seed(num_tokens * 31 + topk)
    gating = torch.randn(num_tokens, num_experts, generator=gen, device="cuda")

    expert_mask = None
    reference_logits = gating
    if restrict_experts:
        expert_mask = torch.arange(num_experts, device="cuda") % 2 == 0
        reference_logits = gating.masked_fill(~expert_mask, -torch.inf)
    weights, ids = fused_topk_softmax(gating, topk, renormalize, expert_mask=expert_mask)
    ref_w, ref_i = _torch_fused_topk(reference_logits, topk, renormalize, None)
    if restrict_experts and not renormalize:
        ref_w = gating.softmax(-1).gather(1, ref_i.long())

    assert weights.dtype == torch.float32 and ids.dtype == torch.int32
    assert torch.equal(ids, ref_i)
    torch.testing.assert_close(weights, ref_w, rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("allowed", [None, (2, 5), ()])
def test_fused_topk_softmax_ties_pick_the_lowest_expert_id(allowed):
    from freetoken.kernel.triton.moe_router import fused_topk_softmax

    gating = torch.full((2, 8), -10.0, device="cuda")
    gating[0, [6, 2, 5]] = 1.0  # three-way tie for two slots
    gating[1] = 0.0  # whole row tied

    if allowed is None:
        mask = None
        ids_expected = [[2, 5, 6], [0, 1, 2]]
        weights_expected = [1.0 / 3.0] * 3
    else:
        mask = torch.zeros(8, dtype=torch.bool, device="cuda")
        mask[list(allowed)] = True
        missing = 3 - len(allowed)
        ids_expected = [list(allowed) + [-1] * missing] * 2
        weights_expected = [1.0 / max(1, len(allowed))] * len(allowed) + [0.0] * missing
    weights, ids = fused_topk_softmax(gating, 3, renormalize=True, expert_mask=mask)

    assert ids.tolist() == ids_expected
    torch.testing.assert_close(weights, torch.tensor([weights_expected] * 2, device="cuda"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("limit_dtype", [torch.int32, torch.int64])
def test_fused_topk_softmax_masks_padded_rows(limit_dtype):
    from freetoken.kernel.triton.moe_router import fused_topk_softmax
    from freetoken.moe.fused import _torch_fused_topk

    gen = torch.Generator(device="cuda").manual_seed(5)
    gating = torch.randn(16, 512, generator=gen, device="cuda")
    limit = torch.tensor(5, dtype=limit_dtype, device="cuda")

    weights, ids = fused_topk_softmax(gating, 10, True, limit)
    ref_w, ref_i = _torch_fused_topk(gating, 10, True, limit)

    assert (ids[5:] == -1).all()
    assert torch.equal(ids, ref_i)
    torch.testing.assert_close(weights, ref_w, rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_fused_topk_softmax_is_cuda_graph_capturable():
    """The padded-row limit must come off the device tensor, not a host read baked into the graph."""
    from freetoken.kernel.triton.moe_router import fused_topk_softmax

    gen = torch.Generator(device="cuda").manual_seed(11)
    gating = torch.randn(8, 512, generator=gen, device="cuda")
    limit = torch.tensor(8, dtype=torch.int32, device="cuda")

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fused_topk_softmax(gating, 10, True, limit)
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _, ids = fused_topk_softmax(gating, 10, True, limit)

    limit.fill_(3)
    graph.replay()
    torch.cuda.synchronize()
    assert (ids[:3] != -1).all()
    assert (ids[3:] == -1).all()


def _reference_sigmoid_topk(logits, bias, topk, renormalize, scale, n_group, topk_group, num_token_non_padded):
    """The torch routing of the GLM / MiniMax MoE blocks: sigmoid, bias for selection only, optional group-limited top-k."""
    scores = logits.float().sigmoid()
    choice = scores + bias.float()
    if n_group > 1:
        m, e = choice.shape
        group_scores = choice.view(m, n_group, e // n_group).topk(2, dim=-1)[0].sum(dim=-1)
        group_idx = torch.topk(group_scores, topk_group, dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_scores).scatter_(1, group_idx, 1.0).bool()
        choice = choice.masked_fill(~group_mask.repeat_interleave(e // n_group, dim=1), float("-inf"))
    _, ids = torch.topk(choice, topk, dim=-1)
    weights = scores.gather(-1, ids)
    if renormalize:
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    ids = ids.to(torch.int32)
    ids[torch.arange(ids.shape[0], device=ids.device) >= num_token_non_padded] = -1
    return weights * scale, ids


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("num_tokens", [1, 7, 2048])
@pytest.mark.parametrize(
    "num_experts,topk,n_group,topk_group,renormalize,scale",
    [
        (128, 8, 1, 1, True, 1.0),  # GLM-4.5-Air
        (160, 8, 1, 1, True, 2.5),  # GLM-4.7
        (288, 8, 1, 1, True, 2.5),  # GLM-5.3-Flash
        (128, 4, 1, 1, True, 2.0),  # MiniMax-M3
        (256, 8, 8, 4, True, 2.5),  # DeepSeek-V3 group-limited top-k
        (96, 6, 3, 2, False, 1.0),  # odd group count, no renormalization
    ],
)
def test_fused_topk_sigmoid_matches_torch_reference(num_tokens, num_experts, topk, n_group, topk_group, renormalize, scale):
    from freetoken.kernel.triton.moe_router import fused_topk_sigmoid

    gen = torch.Generator(device="cuda").manual_seed(num_tokens * 31 + num_experts * 7 + topk)
    logits = torch.randn(num_tokens, num_experts, generator=gen, device="cuda")
    bias = torch.randn(num_experts, generator=gen, device="cuda") * 0.1
    limit = torch.tensor(max(1, num_tokens - 3), dtype=torch.int32, device="cuda")

    weights, ids = fused_topk_sigmoid(logits, bias, topk, renormalize, scale, n_group, topk_group, limit)
    ref_w, ref_i = _reference_sigmoid_topk(logits, bias, topk, renormalize, scale, n_group, topk_group, limit)

    assert weights.dtype == torch.float32 and ids.dtype == torch.int32
    assert torch.equal(ids, ref_i)
    torch.testing.assert_close(weights, ref_w, rtol=1e-5, atol=1e-6)
