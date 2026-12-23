"""EVICT on a chain. Table column d is a whole step verifying the anchor and d drafts."""
from __future__ import annotations

import torch

from freetoken.engine.sample import make_device_tensor


def confidence(logits):
    # The vocabulary tail contributes to every factor of a path probability.
    return logits.softmax(dim=-1, dtype=torch.float32).amax(dim=-1)


class Evict:
    """Score each request against the cost curve for the current live batch."""

    def __init__(self, max_bs, depth, costs_ms=None):
        self.max_bs, self.depth = max_bs, depth
        self.costs = None
        if costs_ms is not None:
            self.set_costs(costs_ms)

    def set_costs(self, costs_ms):
        costs = torch.as_tensor(costs_ms, dtype=torch.float32, device="cpu")
        if (costs.shape != (self.max_bs, self.depth + 1) or not torch.isfinite(costs).all()
                or not (costs > 0).all()):
            raise ValueError("Expected positive finite EVICT step times for every live batch and width")
        self.costs = costs.clone()

    def select(self, probabilities, limits, live_bs):
        if self.costs is None:
            raise RuntimeError("EVICT requires measured costs before decoding")
        device = probabilities.device
        if self.costs.device != device:
            self.costs = self.costs.to(device)
        n = probabilities.shape[1]
        scores = probabilities.new_ones((len(limits), n + 1), dtype=torch.float32)
        scores[:, 1:] = probabilities.float().cumprod(1)
        utility = scores.cumsum(1) / self.costs[live_bs - 1, :n + 1]
        valid = torch.arange(n + 1, device=device) <= make_device_tensor(limits, torch.long, device)[:, None]
        return utility.masked_fill_(~valid, -torch.inf).argmax(1).tolist()
