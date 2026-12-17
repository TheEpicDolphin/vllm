# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The top-k log-probabilities of each row of a logits matrix over a large
vocabulary, without materializing log_softmax: per vocab chunk a top-k and a
running log-sum-exp, then one merge per row."""

import torch
from vllm.triton_utils import tl, triton

_CHUNK = 4096


@triton.jit
def _chunk_topk_kernel(
    logits_ptr,
    stride_row,
    vocab,
    values_ptr,  # [rows, num_chunks, K] fp32 out
    indices_ptr,  # [rows, num_chunks, K] int32 out
    max_ptr,  # [rows, num_chunks] fp32 out
    sum_ptr,  # [rows, num_chunks] fp32 out
    num_chunks,
    K: tl.constexpr,
    CHUNK: tl.constexpr,
):
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    cols = chunk * CHUNK + tl.arange(0, CHUNK)
    x = tl.load(
        logits_ptr + row.to(tl.int64) * stride_row + cols,
        mask=cols < vocab,
        other=float("-inf"),
    ).to(tl.float32)
    # NaN (e.g. garbage inputs at graph capture) ranks last, so every index
    # picked is a vocabulary id.
    x = tl.where(x == x, x, float("-inf"))
    m = tl.max(x)
    # A chunk of -inf logits (e.g. outside a draft vocabulary) sums to 0.
    s = tl.sum(tl.exp(x - tl.where(m == float("-inf"), 0.0, m)))
    out = (row * num_chunks + chunk).to(tl.int64)
    tl.store(max_ptr + out, m)
    tl.store(sum_ptr + out, s)
    for i in tl.static_range(K):
        v = tl.max(x)
        idx = tl.minimum(tl.min(tl.where(x == v, cols, vocab)), vocab - 1)
        tl.store(values_ptr + out * K + i, v)
        tl.store(indices_ptr + out * K + i, idx)
        x = tl.where(cols == idx, float("-inf"), x)


@triton.jit
def _merge_topk_kernel(
    values_ptr,
    indices_ptr,
    max_ptr,
    sum_ptr,
    out_values_ptr,  # [rows, K] fp32: log-probabilities
    out_indices_ptr,  # [rows, K] int64
    num_chunks,
    K: tl.constexpr,
    NC_P: tl.constexpr,
    NK_P: tl.constexpr,
):
    row = tl.program_id(0)
    c = tl.arange(0, NC_P)
    cm = tl.load(
        max_ptr + row * num_chunks + c, mask=c < num_chunks, other=float("-inf")
    )
    cs = tl.load(sum_ptr + row * num_chunks + c, mask=c < num_chunks, other=0.0)
    m = tl.max(cm)
    lse = m + tl.log(tl.sum(cs * tl.exp(cm - m)))
    j = tl.arange(0, NK_P)
    cand_mask = j < num_chunks * K
    base = row.to(tl.int64) * num_chunks * K
    v = tl.load(values_ptr + base + j, mask=cand_mask, other=float("-inf"))
    idx = tl.load(indices_ptr + base + j, mask=cand_mask, other=0)
    for i in tl.static_range(K):
        best = tl.max(v)
        pos = tl.min(tl.where(v == best, j, NK_P))
        tl.store(out_values_ptr + row * K + i, best - lse)
        tl.store(
            out_indices_ptr + row * K + i,
            tl.sum(tl.where(j == pos, idx, 0)).to(tl.int64),
        )
        v = tl.where(j == pos, float("-inf"), v)


def topk_logprobs(logits: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``(values, indices)``, each `[rows, k]`: the k largest
    ``log_softmax(logits.float())`` entries of each row of `[rows, vocab]`
    logits, best first."""
    rows, vocab = logits.shape
    assert logits.stride(1) == 1
    num_chunks = triton.cdiv(vocab, _CHUNK)
    device = logits.device
    values = torch.empty(rows, num_chunks, k, dtype=torch.float32, device=device)
    indices = torch.empty(rows, num_chunks, k, dtype=torch.int32, device=device)
    chunk_max = torch.empty(rows, num_chunks, dtype=torch.float32, device=device)
    chunk_sum = torch.empty(rows, num_chunks, dtype=torch.float32, device=device)
    out_values = torch.empty(rows, k, dtype=torch.float32, device=device)
    out_indices = torch.empty(rows, k, dtype=torch.int64, device=device)
    if rows == 0:
        return out_values, out_indices
    _chunk_topk_kernel[(rows, num_chunks)](
        logits,
        logits.stride(0),
        vocab,
        values,
        indices,
        chunk_max,
        chunk_sum,
        num_chunks,
        K=k,
        CHUNK=_CHUNK,
        num_warps=8,
    )
    _merge_topk_kernel[(rows,)](
        values,
        indices,
        chunk_max,
        chunk_sum,
        out_values,
        out_indices,
        num_chunks,
        K=k,
        NC_P=triton.next_power_of_2(num_chunks),
        NK_P=triton.next_power_of_2(num_chunks * k),
        num_warps=4,
    )
    return out_values, out_indices
