"""Scheduler-side multimodal planning: the embedding rows a chunk gathers and the items it encodes."""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Tuple

import torch

from freetoken.utils import align_down

if TYPE_CHECKING:
    from freetoken.message import MMItem
    from freetoken.mm.encoder_cache import EncoderCache


def mm_rows_after(item: MMItem, cached_len: int) -> int:
    """Embedding rows of the item that prefill will gather once the first cached_len tokens are skipped."""
    return sum(max(0, span_hi - max(span_lo, cached_len)) for span_lo, span_hi in item.offsets)


def mm_chunk_end(items: List[MMItem], chunk_lo: int, end: int, align: int) -> int:
    """The chunk end pulled back to an align multiple before any image span it would cut; end itself when that span already begins at or before chunk_lo (the image is longer than the budget)."""
    cut = end
    for span_lo, span_hi in sorted((lo, hi) for item in items for lo, hi in item.offsets)[::-1]:
        if span_lo < cut < span_hi:
            if span_lo <= chunk_lo:
                return end
            cut = align_down(span_lo, align)
            if cut <= chunk_lo:
                return end
    return cut


def cut_image_spans(reqs) -> List[Tuple[int, int]]:
    """The image spans the reqs' current chunks end inside of; mm_chunk_end leaves such a cut only for an image longer than the chunk."""
    return [(lo, hi) for req in reqs if req.mm_items for item in req.mm_items for lo, hi in item.offsets if lo < req.device_len < hi]


def plan_mm_chunk(
    uid: int,
    items: List[MMItem],
    window_lo: int,
    window_hi: int,
    encoder_cache: EncoderCache | None,
) -> tuple[List[MMItem], List[Tuple[int, int, int, int, int, int]]]:
    """Encoder jobs and the embedding-row gather plan for the items overlapping the chunk window [window_lo, window_hi).

    Plan rows are (uid, hash, row_lo, row_hi, num_tokens, pos): embedding rows [row_lo, row_hi) land at chunk position pos. A repeated image is one job.
    """
    jobs: List[MMItem] = []
    queued: set[int] = set()
    plan: List[Tuple[int, int, int, int, int, int]] = []
    for item in items:
        num_tokens = item.num_tokens
        needs_encode = item.hash not in queued and (encoder_cache is None or not encoder_cache.has(item.hash))
        row_base = 0
        for span_lo, span_hi in item.offsets:
            lo, hi = max(span_lo, window_lo), min(span_hi, window_hi)
            if lo < hi:
                if needs_encode:
                    jobs.append(item)
                    queued.add(item.hash)
                    needs_encode = False
                plan.append((uid, item.hash, row_base + lo - span_lo, row_base + hi - span_lo, num_tokens, lo - window_lo))
            row_base += span_hi - span_lo
    return jobs, plan


def plan_mm_batch(reqs, encoder_cache: EncoderCache | None, *, token_shift: int = 0) -> tuple[List[MMItem], List[Tuple[int, int, int, int, int, int]], List[int], List[int]]:
    """Jobs, plan, the batch rows of every gathered embedding row and, per batch token, the end of the image span holding it (0 for text), over the reqs in batch order (each spans [cached_len, device_len))."""
    jobs: List[MMItem] = []
    plan: List[Tuple[int, int, int, int, int, int]] = []
    rows: List[int] = []
    block_ends: List[int] = []
    offset = 0
    for req in reqs:
        if req.mm_items:
            start, end = req.cached_len + token_shift, req.device_len + token_shift
            req_jobs, req_plan = plan_mm_chunk(req.uid, req.mm_items, start, end, encoder_cache)
            jobs.extend(req_jobs)
            plan.extend(req_plan)
            for _, _, row_lo, row_hi, _, pos in req_plan:
                rows.extend(range(offset + pos, offset + pos + row_hi - row_lo))
            if not block_ends:
                block_ends = [0] * sum(r.extend_len for r in reqs)
            for item in req.mm_items:
                for span_lo, span_hi in item.offsets:
                    for i in range(max(span_lo, start), min(span_hi, end)):
                        block_ends[offset + i - start] = span_hi
        offset += req.extend_len
    return jobs, plan, rows, block_ends


def prepare_mm_batch(batch, encoder_cache, device, *, token_shift: int = 0) -> None:
    jobs, plan, rows, block_ends = plan_mm_batch(batch.padded_reqs, encoder_cache, token_shift=token_shift)
    if plan:
        batch.mm_encoder_jobs = jobs
        batch.mm_gather_plan = plan
        batch.mm_rows = torch.tensor(rows, dtype=torch.int64, pin_memory=True).to(device, non_blocking=True)
        batch.mm_block_ends = torch.tensor(block_ends, dtype=torch.int32, pin_memory=True).to(device, non_blocking=True)


def make_mrope_positions(batch, device: torch.device) -> torch.Tensor:
    """[3, N] RoPE rows: image prompts supply exact columns, then decode uses index + delta."""
    needed = sum(r.extend_len for r in batch.padded_reqs)
    host = torch.empty((3, needed), dtype=torch.int32, pin_memory=True)
    offset = 0
    for req in batch.padded_reqs:
        length = req.extend_len
        out = host[:, offset : offset + length]
        full = req.mrope_positions_full
        prompt_end = min(req.device_len, full.shape[1]) if full is not None else req.cached_len
        prompt_rows = max(0, prompt_end - req.cached_len)
        if prompt_rows:
            out[:, :prompt_rows].copy_(full[:, req.cached_len : prompt_end])
        if prompt_rows < length:
            row = torch.arange(req.cached_len + prompt_rows + req.mrope_delta,
                               req.device_len + req.mrope_delta, dtype=torch.int32)
            out[:, prompt_rows:].copy_(row.expand(3, -1))
        offset += length
    return host.to(device, non_blocking=True)


def decode_mrope_positions(positions: torch.Tensor, deltas: torch.Tensor) -> torch.Tensor:
    """Apply one request delta across its rows while leaving attention's logical positions intact."""
    shifted = positions.view(deltas.numel(), -1) + deltas.view(-1, 1)
    # Masked tree rows have logical position zero but still pass through RoPE.
    return shifted.clamp_min_(0).flatten().expand(3, -1).contiguous()


__all__ = ["cut_image_spans", "decode_mrope_positions", "make_mrope_positions", "mm_chunk_end",
           "mm_rows_after", "plan_mm_batch", "plan_mm_chunk", "prepare_mm_batch"]
