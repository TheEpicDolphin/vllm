# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""After a tree verify: the accepted path's KV into chain slots, and the verify
rows a drafter reads reordered into chain order.

Every kernel reads its sizes on device: none syncs with the host."""

from collections.abc import Sequence

import torch

from vllm.triton_utils import tl, triton

# Element types that copy a cache entry bit for bit, by element size.
_COPY_DTYPES = {1: tl.int8, 2: tl.int16, 4: tl.int32}
_TL_FLOAT = {
    torch.bfloat16: tl.bfloat16,
    torch.float16: tl.float16,
    torch.float32: tl.float32,
}


@triton.jit
def _kv_commit_kernel(
    cache_ptrs,  # [num_caches] int64 data pointers
    slot_ptrs,  # [num_caches] int64: each cache's slot mapping (int64)
    tokens_per_block,
    stride_block,
    stride_head,
    stride_tok,
    path_ptr,
    stride_path,
    path_len_ptr,
    query_start_loc_ptr,
    NUM_HEADS: tl.constexpr,
    DIM: tl.constexpr,
    DIM_P: tl.constexpr,
    C: tl.constexpr,
    ELEM: tl.constexpr,
):
    """The KV of accepted row `path[j]` moves to row j's slot, in ascending j:
    `path[j] >= j`, so no source is an earlier destination. Programs
    (cache, request)."""
    cache = tl.load(cache_ptrs + tl.program_id(0)).to(tl.pointer_type(ELEM))
    slots = tl.load(slot_ptrs + tl.program_id(0)).to(tl.pointer_type(tl.int64))
    b = tl.program_id(1)
    depth = tl.load(path_len_ptr + b) - 1
    last = tl.load(path_ptr + b * stride_path + tl.maximum(depth, 0))
    if (depth < 1) | (last == depth):
        # Nothing accepted past the root, or a chain prefix: in place.
        return
    start = tl.load(query_start_loc_ptr + b)
    dims = tl.arange(0, DIM_P)
    in_dim = dims < DIM
    for j in range(1, C):
        src_row = tl.load(path_ptr + b * stride_path + j)
        if (j <= depth) & (src_row != j):
            src = tl.load(slots + start + src_row)
            dst = tl.load(slots + start + j)
            src_base = (src // tokens_per_block) * stride_block + (
                src % tokens_per_block
            ) * stride_tok
            dst_base = (dst // tokens_per_block) * stride_block + (
                dst % tokens_per_block
            ) * stride_tok
            for h in range(NUM_HEADS):
                x = tl.load(cache + src_base + h * stride_head + dims, mask=in_dim)
                tl.store(cache + dst_base + h * stride_head + dims, x, mask=in_dim)


class PagedKVCommit:
    """Moves the accepted path's KV of every target attention layer into the
    slots of a chain, one launch per cache layout. Caches are `[blocks, heads,
    tokens, 2 * head_size]` (as FlashInfer's `do_kv_cache_update` reads them)
    and are addressed through this step's slot mapping of their KV cache
    group, as they were written."""

    def __init__(
        self,
        caches: Sequence[torch.Tensor],
        slot_mappings: Sequence[torch.Tensor],
        max_rows: int,
    ):
        device = caches[0].device
        by_layout: dict[tuple, list[tuple[torch.Tensor, torch.Tensor]]] = {}
        for cache, slots in zip(caches, slot_mappings):
            assert cache.dim() == 4 and cache.stride(-1) == 1, cache.shape
            assert slots.dtype == torch.int64
            if cache.element_size() not in _COPY_DTYPES:
                raise ValueError(f"no KV commit for {cache.dtype} caches")
            key = (cache.shape[1:], cache.stride(), cache.element_size())
            by_layout.setdefault(key, []).append((cache, slots))
        self.groups = []
        for pairs in by_layout.values():
            first = pairs[0][0]
            cache_ptrs, slot_ptrs = (
                torch.tensor(
                    [t.data_ptr() for t in ts], dtype=torch.int64, device=device
                )
                for ts in zip(*pairs)
            )
            self.groups.append((first, cache_ptrs, slot_ptrs))
        self.max_rows = max_rows

    def __call__(
        self,
        path: torch.Tensor,
        path_len: torch.Tensor,
        query_start_loc: torch.Tensor,
        num_reqs: int,
    ) -> None:
        if num_reqs == 0:
            return
        for first, cache_ptrs, slot_ptrs in self.groups:
            _, num_heads, tokens_per_block, dim = first.shape
            _kv_commit_kernel[(cache_ptrs.shape[0], num_reqs)](
                cache_ptrs,
                slot_ptrs,
                tokens_per_block,
                first.stride(0),
                first.stride(1),
                first.stride(2),
                path,
                path.stride(0),
                path_len,
                query_start_loc,
                NUM_HEADS=num_heads,
                DIM=dim,
                DIM_P=triton.next_power_of_2(dim),
                C=self.max_rows,
                ELEM=_COPY_DTYPES[first.element_size()],
                num_warps=4,
            )


@triton.jit
def _gather_path_rows_kernel(
    x_ptrs,  # [num_tensors] int64 data pointers
    stride_x,
    path_ptr,
    stride_path,
    path_len_ptr,
    query_start_loc_ptr,
    hidden,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
    DTYPE: tl.constexpr,
):
    x_ptr = tl.load(x_ptrs + tl.program_id(2)).to(tl.pointer_type(DTYPE))
    b = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < hidden
    depth = tl.load(path_len_ptr + b) - 1
    last = tl.load(path_ptr + b * stride_path + tl.maximum(depth, 0))
    if (depth < 1) | (last == depth):
        return
    start = tl.load(query_start_loc_ptr + b).to(tl.int64)
    for j in range(1, C):
        src_row = tl.load(path_ptr + b * stride_path + j)
        if (j <= depth) & (src_row != j):
            x = tl.load(x_ptr + (start + src_row) * stride_x + cols, mask=mask)
            tl.store(x_ptr + (start + j) * stride_x + cols, x, mask=mask)


# Pointer tables of the tensors gather_path_rows_ moved, by their pointers:
# a drafter's inputs are the same persistent buffers every step.
_POINTER_TABLES: dict[tuple[int, ...], torch.Tensor] = {}


def gather_path_rows_(
    tensors: Sequence[torch.Tensor],
    path: torch.Tensor,
    path_len: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_reqs: int,
) -> None:
    """In place, row `start_b + path[b, j]` of each `[num_tokens, hidden]`
    float tensor moves to row `start_b + j`: the verify rows then read as the
    chain the accepted path committed. Integer tensors pass as float views."""
    if num_reqs == 0 or not tensors:
        return
    flats = [x.view(x.shape[0], -1) for x in tensors]
    first = flats[0]
    if any(
        f.shape[1] != first.shape[1]
        or f.stride() != first.stride()
        or f.dtype != first.dtype
        for f in flats
    ):
        for f in flats:
            gather_path_rows_([f], path, path_len, query_start_loc, num_reqs)
        return
    assert first.stride(1) == 1 and first.dtype in _TL_FLOAT
    key = tuple(f.data_ptr() for f in flats)
    ptrs = _POINTER_TABLES.get(key)
    if ptrs is None:
        ptrs = torch.tensor(key, dtype=torch.int64, device=first.device)
        _POINTER_TABLES[key] = ptrs
    hidden = first.shape[1]
    block = min(1024, triton.next_power_of_2(hidden))
    _gather_path_rows_kernel[(num_reqs, triton.cdiv(hidden, block), len(flats))](
        ptrs,
        first.stride(0),
        path,
        path.stride(0),
        path_len,
        query_start_loc,
        hidden,
        C=path.shape[1],
        BLOCK=block,
        DTYPE=_TL_FLOAT[first.dtype],
        num_warps=4,
    )


@triton.jit
def _chain_positions_kernel(
    positions_ptr,
    query_start_loc_ptr,
    cu_num_logits_ptr,
    C: tl.constexpr,
):
    b = tl.program_id(0)
    n = tl.load(cu_num_logits_ptr + b + 1) - tl.load(cu_num_logits_ptr + b)
    first = tl.load(query_start_loc_ptr + b + 1) - n
    root = tl.load(positions_ptr + first)
    rows = tl.arange(0, C)
    tl.store(positions_ptr + first + rows, root + rows, mask=(rows > 0) & (rows < n))


def restore_chain_positions(
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    cu_num_logits: torch.Tensor,
    num_reqs: int,
    max_rows: int,
) -> None:
    """Undoes the tree verify's positions at depth: verify row r of each
    request back at the root's position + r, as the drafter reads them."""
    if num_reqs == 0:
        return
    _chain_positions_kernel[(num_reqs,)](
        positions,
        query_start_loc,
        cu_num_logits,
        C=triton.next_power_of_2(max_rows),
        num_warps=1,
    )


@triton.jit
def _chain_rows_kernel(
    x_ptrs,  # [num_tensors] int64 data pointers of [num_tokens, hidden] floats
    stride_x,
    ids_ptr,
    positions_ptr,
    path_ptr,
    stride_path,
    path_len_ptr,
    query_start_loc_ptr,
    cu_num_logits_ptr,
    hidden,
    num_tensors,
    C: tl.constexpr,
    CP: tl.constexpr,
    BLOCK: tl.constexpr,
    DTYPE: tl.constexpr,
):
    b = tl.program_id(0)
    rows = tl.arange(0, CP)
    if tl.program_id(1) == 0:
        n = tl.load(cu_num_logits_ptr + b + 1) - tl.load(cu_num_logits_ptr + b)
        first = tl.load(query_start_loc_ptr + b + 1) - n
        root = tl.load(positions_ptr + first)
        tl.store(
            positions_ptr + first + rows, root + rows, mask=(rows > 0) & (rows < n)
        )
    depth = tl.load(path_len_ptr + b) - 1
    last = tl.load(path_ptr + b * stride_path + tl.maximum(depth, 0))
    if (depth < 1) | (last == depth):
        return
    start = tl.load(query_start_loc_ptr + b).to(tl.int64)
    if tl.program_id(1) == 0:
        on = (rows >= 1) & (rows <= depth) & (rows < C)
        src = tl.load(path_ptr + b * stride_path + rows, mask=on, other=0)
        ids = tl.load(ids_ptr + start + src, mask=on)
        tl.store(ids_ptr + start + rows, ids, mask=on)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < hidden
    for t in range(num_tensors):
        x_ptr = tl.load(x_ptrs + t).to(tl.pointer_type(DTYPE))
        for j in range(1, C):
            src_row = tl.load(path_ptr + b * stride_path + j)
            if (j <= depth) & (src_row != j):
                x = tl.load(x_ptr + (start + src_row) * stride_x + cols, mask=mask)
                tl.store(x_ptr + (start + j) * stride_x + cols, x, mask=mask)


def chain_rows_(
    tensors: Sequence[torch.Tensor],
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    path: torch.Tensor,
    path_len: torch.Tensor,
    query_start_loc: torch.Tensor,
    cu_num_logits: torch.Tensor,
    num_reqs: int,
) -> None:
    """The verify rows as the chain the accepted path committed, in one launch:
    `restore_chain_positions`, and `gather_path_rows_` of `tensors` (same
    layout) and of `input_ids`."""
    if num_reqs == 0:
        return
    flats = [x.view(x.shape[0], -1) for x in tensors]
    first = flats[0]
    if any(
        f.shape[1] != first.shape[1]
        or f.stride() != first.stride()
        or f.dtype != first.dtype
        for f in flats
    ):
        restore_chain_positions(
            positions, query_start_loc, cu_num_logits, num_reqs, path.shape[1]
        )
        gather_path_rows_(
            [*flats, input_ids.view(torch.float32)],
            path,
            path_len,
            query_start_loc,
            num_reqs,
        )
        return
    assert first.stride(1) == 1 and first.dtype in _TL_FLOAT
    assert input_ids.dim() == 1 and input_ids.element_size() == 4
    key = tuple(f.data_ptr() for f in flats)
    ptrs = _POINTER_TABLES.get(key)
    if ptrs is None:
        ptrs = torch.tensor(key, dtype=torch.int64, device=first.device)
        _POINTER_TABLES[key] = ptrs
    hidden = first.shape[1]
    block = min(1024, triton.next_power_of_2(hidden))
    rows = path.shape[1]
    _chain_rows_kernel[(num_reqs, triton.cdiv(hidden, block))](
        ptrs,
        first.stride(0),
        input_ids,
        positions,
        path,
        path.stride(0),
        path_len,
        query_start_loc,
        cu_num_logits,
        hidden,
        len(flats),
        C=rows,
        CP=triton.next_power_of_2(rows),
        BLOCK=block,
        DTYPE=_TL_FLOAT[first.dtype],
        num_warps=4,
    )
