# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dynamic draft trees for target-dependent autoregressive drafters (EAGLE,
MTP), greedy only.

From each request's root, every frontier node proposes its `topk` best
children, scored by the product of draft probabilities along their path; the
best `topk` children become the next frontier, for `depth` levels. The
best `num_speculative_tokens` candidates, ranked with a small decay per depth
so that the set stays ancestor-closed, are the verify rows, parent first.

The frontier attends to the request's committed draft KV (gathered once per
proposal) and to its ancestors' KV, which stay in dense buffers and never reach
the paged cache, so one CUDA graph per batch size runs the whole expansion."""

from dataclasses import dataclass

import torch

from vllm.triton_utils import tl, triton

# Decay per depth when ranking candidates, as SGLang does: keeps a child
# strictly below its parent so the selected set stays ancestor-closed.
DEPTH_DECAY = 0.9999


@dataclass
class TreeDraftAttnMetadata:
    """Draft attention for one expansion level: each frontier row attends to
    its request's committed draft KV plus its own ancestors' KV."""

    # The layer's paged cache `[num_blocks, Hkv, block_size, 2 * D]` and the
    # committed prefix of request b: prefix_len[b] tokens from position
    # prefix_start[b], at most max_prefix_len.
    kv_cache: torch.Tensor
    block_table: torch.Tensor
    block_size: int
    prefix_start: torch.Tensor
    prefix_len: torch.Tensor
    max_prefix_len: int
    # [B, max_depth, K, Hkv, D] keys/values of the frontier nodes of each
    # level, and [B, K, max_depth] the slot of each frontier row's ancestor
    # per level (kept by _tree_level_kernel).
    anc_k: torch.Tensor
    anc_v: torch.Tensor
    anc_slot: torch.Tensor
    depth: int = 0


@triton.jit
def _tree_attn_prefix_kernel(
    q_ptr,
    q_row_stride,
    q_head_stride,
    cache_ptr,
    cache_block_stride,
    cache_head_stride,
    cache_token_stride,
    block_table_ptr,
    block_table_stride,
    prefix_start_ptr,
    prefix_len_ptr,
    part_o_ptr,
    part_m_ptr,
    part_l_ptr,
    scale,
    MANAGER_BLOCK: tl.constexpr,
    CACHE_BLOCK: tl.constexpr,
    NUM_ROWS: tl.constexpr,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    """Split-KV attention of a request's frontier rows (all query heads of
    one kv head) over one chunk of its committed prefix."""
    req = tl.program_id(0)
    kv_head = tl.program_id(1)
    split = tl.program_id(2)
    offs_m = tl.arange(0, BLOCK_M)
    row_mask = offs_m < NUM_ROWS * GROUP
    row = req * NUM_ROWS + offs_m // GROUP
    head = kv_head * GROUP + offs_m % GROUP
    dims = tl.arange(0, HEAD_DIM)
    q = tl.load(
        q_ptr
        + row[:, None] * q_row_stride
        + head[:, None] * q_head_stride
        + dims[None, :],
        mask=row_mask[:, None],
        other=0.0,
    )
    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    start = tl.load(prefix_start_ptr + req)
    num_valid = tl.load(prefix_len_ptr + req)
    end = tl.minimum(split * CHUNK + CHUNK, num_valid)
    for n0 in range(split * CHUNK, end, BLOCK_N):
        n = n0 + tl.arange(0, BLOCK_N)
        valid = n < num_valid
        t = start + n
        blk = tl.load(
            block_table_ptr + req * block_table_stride + t // MANAGER_BLOCK,
            mask=valid,
            other=0,
        )
        slot = blk.to(tl.int64) * MANAGER_BLOCK + t % MANAGER_BLOCK
        offs = (
            (slot // CACHE_BLOCK) * cache_block_stride
            + kv_head * cache_head_stride
            + (slot % CACHE_BLOCK) * cache_token_stride
        )[:, None] + dims[None, :]
        k = tl.load(cache_ptr + offs, mask=valid[:, None], other=0.0)
        v = tl.load(cache_ptr + offs + HEAD_DIM, mask=valid[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        s = tl.where(valid[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp(s - m_safe[:, None])
        alpha = tl.exp(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    out_idx = (row * tl.num_programs(1) * GROUP + head) * NUM_SPLITS + split
    tl.store(part_m_ptr + out_idx, m_i, mask=row_mask)
    tl.store(part_l_ptr + out_idx, l_i, mask=row_mask)
    tl.store(
        part_o_ptr + out_idx[:, None] * HEAD_DIM + dims[None, :],
        acc,
        mask=row_mask[:, None],
    )


@triton.jit
def _tree_attn_combine_kernel(
    q_ptr,
    q_row_stride,
    q_head_stride,
    key_ptr,
    key_row_stride,
    key_head_stride,
    value_ptr,
    value_row_stride,
    value_head_stride,
    anc_k_ptr,
    anc_v_ptr,
    anc_req_stride,
    anc_depth_stride,
    anc_slot_stride,
    anc_head_stride,
    anc_slot_ptr,
    part_o_ptr,
    part_m_ptr,
    part_l_ptr,
    out_ptr,
    out_row_stride,
    out_head_stride,
    scale,
    depth,
    TOPK: tl.constexpr,
    MAX_DEPTH: tl.constexpr,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    """Merge the prefix partials with the row's ancestors and itself; also
    record the row's own key/value at (its depth, its slot) for deeper
    levels."""
    row = tl.program_id(0)
    head = tl.program_id(1)
    num_heads = tl.num_programs(1)
    kv_head = head // GROUP
    dims = tl.arange(0, HEAD_DIM)
    splits = tl.arange(0, NUM_SPLITS)
    base = (row * num_heads + head) * NUM_SPLITS
    m_s = tl.load(part_m_ptr + base + splits)
    l_s = tl.load(part_l_ptr + base + splits)
    o_s = tl.load(part_o_ptr + (base + splits)[:, None] * HEAD_DIM + dims[None, :])
    m = tl.max(m_s, 0)
    m_safe = tl.where(m == float("-inf"), 0.0, m)
    w = tl.exp(m_s - m_safe)
    denom = tl.sum(w * l_s, 0)
    acc = tl.sum(w[:, None] * o_s, 0)

    q = tl.load(q_ptr + row * q_row_stride + head * q_head_stride + dims).to(tl.float32)
    req = row // TOPK
    anc_req = req * anc_req_stride + kv_head * anc_head_stride
    for j in range(depth + 1):
        if j < depth:
            slot = tl.load(anc_slot_ptr + row * MAX_DEPTH + j)
            anc = anc_req + j * anc_depth_stride + slot * anc_slot_stride
            k = tl.load(anc_k_ptr + anc + dims).to(tl.float32)
            v = tl.load(anc_v_ptr + anc + dims).to(tl.float32)
        else:
            anc = anc_req + j * anc_depth_stride + (row % TOPK) * anc_slot_stride
            kk = tl.load(
                key_ptr + row * key_row_stride + kv_head * key_head_stride + dims
            )
            vv = tl.load(
                value_ptr + row * value_row_stride + kv_head * value_head_stride + dims
            )
            if head % GROUP == 0:
                tl.store(anc_k_ptr + anc + dims, kk)
                tl.store(anc_v_ptr + anc + dims, vv)
            k = kk.to(tl.float32)
            v = vv.to(tl.float32)
        s = tl.sum(q * k, 0) * scale
        m_new = tl.maximum(m, s)
        alpha = tl.exp(m - m_new)
        p = tl.exp(s - m_new)
        denom = denom * alpha + p
        acc = acc * alpha + p * v
        m = m_new
    tl.store(
        out_ptr + row * out_row_stride + head * out_head_stride + dims, acc / denom
    )


def tree_draft_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    meta: TreeDraftAttnMetadata,
    scale: float,
    output: torch.Tensor,
    chunk: int | None = None,
    block_n: int = 64,
    num_warps: int | None = None,
) -> None:
    """query/output `[B * K, Hq, D]`, key/value `[B * K, Hkv, D]`; each
    program of the prefix pass reads `chunk` tokens (by default about 1024
    programs, in at most 128 chunks per request and kv head)."""
    num_reqs, _, topk, num_kv_heads, head_dim = meta.anc_k.shape
    num_heads = query.shape[1]
    group = num_heads // num_kv_heads
    if chunk is None:
        splits = triton.cdiv(1024, num_reqs * num_kv_heads)
        splits = min(128, triton.next_power_of_2(splits))
        chunk = triton.next_power_of_2(triton.cdiv(meta.max_prefix_len, splits))
        chunk = max(64, chunk)
    if num_warps is None:
        num_warps = 4 if head_dim >= 256 else 2
    num_splits = triton.next_power_of_2(triton.cdiv(meta.max_prefix_len, chunk))
    rows = num_reqs * topk
    part_m = query.new_empty(rows, num_heads, num_splits, dtype=torch.float32)
    part_l = torch.empty_like(part_m)
    part_o = query.new_empty(rows, num_heads, num_splits, head_dim, dtype=torch.float32)
    cache, block_table = meta.kv_cache, meta.block_table
    _tree_attn_prefix_kernel[(num_reqs, num_kv_heads, num_splits)](
        query,
        query.stride(0),
        query.stride(1),
        cache,
        cache.stride(0),
        cache.stride(1),
        cache.stride(2),
        block_table,
        block_table.stride(0),
        meta.prefix_start,
        meta.prefix_len,
        part_o,
        part_m,
        part_l,
        scale,
        MANAGER_BLOCK=meta.block_size,
        CACHE_BLOCK=cache.shape[2],
        NUM_ROWS=topk,
        GROUP=group,
        HEAD_DIM=head_dim,
        CHUNK=chunk,
        BLOCK_N=block_n,
        BLOCK_M=max(16, triton.next_power_of_2(topk * group)),
        NUM_SPLITS=num_splits,
        num_warps=num_warps,
    )
    ak, av = meta.anc_k, meta.anc_v
    key = key.view(rows, num_kv_heads, head_dim)
    value = value.view(rows, num_kv_heads, head_dim)
    _tree_attn_combine_kernel[(rows, num_heads)](
        query,
        query.stride(0),
        query.stride(1),
        key,
        key.stride(0),
        key.stride(1),
        value,
        value.stride(0),
        value.stride(1),
        ak,
        av,
        ak.stride(0),
        ak.stride(1),
        ak.stride(2),
        ak.stride(3),
        meta.anc_slot,
        part_o,
        part_m,
        part_l,
        output,
        output.stride(0),
        output.stride(1),
        scale,
        meta.depth,
        TOPK=topk,
        MAX_DEPTH=meta.anc_slot.shape[-1],
        GROUP=group,
        HEAD_DIM=head_dim,
        NUM_SPLITS=num_splits,
    )


class TreeDraftAttentionProxy:
    """Wraps a draft attention layer's impl: tree metadata takes the tree
    path, anything else goes to the wrapped impl."""

    def __init__(self, impl):
        self._impl = impl

    def __getattr__(self, name):
        return getattr(self._impl, name)

    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output, **kw):
        if not isinstance(attn_metadata, TreeDraftAttnMetadata):
            return self._impl.forward(
                layer, query, key, value, kv_cache, attn_metadata, output, **kw
            )
        tree_draft_attention(query, key, value, attn_metadata, self._impl.scale, output)
        return output


@triton.jit
def _pack_score_index(x, idx):
    """Order-preserving int64 key: float bits in signed int order in the high
    word, the inverted index in the low word (ties pick the lower index)."""
    bits = x.to(tl.int32, bitcast=True)
    key = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    return (key.to(tl.int64) << 32) | (0xFFFFFFFF - idx.to(tl.int64))


@triton.jit
def _unpack_index(packed):
    return (0xFFFFFFFF - (packed & 0xFFFFFFFF)).to(tl.int32)


@triton.jit
def _unpack_score(packed):
    key = (packed >> 32).to(tl.int32)
    bits = tl.where(key < 0, key ^ 0x7FFFFFFF, key)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _tree_level_kernel(
    child_p_ptr,
    child_tok_ptr,
    front_score_ptr,
    front_cand_ptr,
    anc_slot_ptr,
    scores_ptr,
    tokens_ptr,
    parents_ptr,
    num_cands,
    input_ids_ptr,
    positions_ptr,
    root_pos_ptr,
    hidden_ptr,
    hidden_stride,
    input_hidden_ptr,
    input_hidden_stride,
    hidden_size,
    cand_offset,
    depth,
    TOPK: tl.constexpr,
    MAX_DEPTH: tl.constexpr,
    NEXT: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """One tree level per request (frontier at depth `depth`, the root's
    children being depth 1): score the frontier's children into the candidate
    pool, then (NEXT) pick the next frontier and write its input ids, hidden
    states, positions and ancestor slots."""
    req = tl.program_id(0)
    KK: tl.constexpr = TOPK * TOPK
    c = tl.arange(0, KK)
    row = c // TOPK
    p = tl.load(child_p_ptr + req * KK + c)
    fs = tl.load(front_score_ptr + req * TOPK + row)
    fc = tl.load(front_cand_ptr + req * TOPK + row)
    score = fs * p
    out = req * num_cands + cand_offset + c
    tl.store(scores_ptr + out, score)
    tl.store(tokens_ptr + out, tl.load(child_tok_ptr + req * KK + c))
    tl.store(parents_ptr + out, fc)
    if NEXT:
        top = tl.topk(_pack_score_index(score, c), TOPK)
        sel = _unpack_index(top)
        r = tl.arange(0, TOPK)
        front_row = sel // TOPK
        d = tl.arange(0, MAX_DEPTH)
        rows = req * TOPK + front_row
        slots = tl.load(
            anc_slot_ptr + rows[:, None] * MAX_DEPTH + d[None, :],
            mask=d[None, :] < depth - 1,
            other=0,
        )
        slots = tl.where(d[None, :] == depth - 1, front_row[:, None], slots)
        new_tok = tl.load(child_tok_ptr + req * KK + sel)
        tl.debug_barrier()
        tl.store(front_score_ptr + req * TOPK + r, _unpack_score(top))
        tl.store(front_cand_ptr + req * TOPK + r, cand_offset + sel)
        tl.store(input_ids_ptr + req * TOPK + r, new_tok)
        tl.store(
            positions_ptr + req * TOPK + r,
            tl.full([TOPK], depth + 1, tl.int64) + tl.load(root_pos_ptr + req),
        )
        tl.store(
            anc_slot_ptr + (req * TOPK + r)[:, None] * MAX_DEPTH + d[None, :],
            slots,
            mask=d[None, :] <= depth - 1,
        )
        h = tl.arange(0, BLOCK_H)
        for i in range(0, hidden_size, BLOCK_H):
            m = (i + h)[None, :] < hidden_size
            x = tl.load(
                hidden_ptr
                + rows[:, None].to(tl.int64) * hidden_stride
                + (i + h)[None, :],
                mask=m,
            )
            tl.store(
                input_hidden_ptr
                + (req * TOPK + r)[:, None].to(tl.int64) * input_hidden_stride
                + (i + h)[None, :],
                x,
                mask=m,
            )


@triton.jit
def _tree_select_kernel(
    scores_ptr,
    tokens_ptr,
    parents_ptr,
    num_cands,
    draft_tokens_ptr,
    draft_tokens_stride,
    tree_tokens_ptr,
    tree_parents_ptr,
    tree_stride,
    num_select,
    log2_decay,
    TOPK: tl.constexpr,
    CANDS: tl.constexpr,
    SELECT: tl.constexpr,
):
    """For one batch row: the num_select best candidates (score decayed by
    depth, so ancestor-closed) in candidate order, hence parent first, as the
    drafts and as verify rows 1 .. num_select with their parent rows."""
    req = tl.program_id(0)
    KK: tl.constexpr = TOPK * TOPK
    c = tl.arange(0, CANDS)
    valid = c < num_cands
    base = req * num_cands
    score = tl.load(scores_ptr + base + c, mask=valid, other=0.0)
    dep = tl.where(c < TOPK, 1, 2 + (c - TOPK) // KK)
    ranked = score * tl.exp2(dep.to(tl.float32) * log2_decay)
    packed = tl.where(valid, _pack_score_index(ranked, c), -9223372032559808512)
    j = tl.arange(0, SELECT)
    keep = tl.where(j < num_select, _unpack_index(tl.topk(packed, SELECT)), CANDS)
    keep = tl.sort(keep)
    used = j < num_select
    tok = tl.load(tokens_ptr + base + keep, mask=used, other=0)
    par = tl.load(parents_ptr + base + keep, mask=used, other=-1)
    match = keep[None, :] == par[:, None]
    node = tl.sum(tl.where(match, j[None, :] + 1, 0), axis=1)
    tl.store(draft_tokens_ptr + req * draft_tokens_stride + j, tok, mask=used)
    tl.store(tree_tokens_ptr + req * tree_stride + 1 + j, tok.to(tl.int32), mask=used)
    tl.store(tree_parents_ptr + req * tree_stride + 1 + j, node, mask=used)
