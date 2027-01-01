# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDN layers that verify trees (Qwen3.5-style hybrids).

The plugin's `QwenGatedDeltaNetAttention` runs the spec rows of a step whose
metadata carries tree parents through a conv over each row's ancestors and the
chunked (WY) gated delta rule with the ancestor mask; it writes no state, and
stashes what `GDNTreeCommit` needs to write the accepted path's. The commit
writes each accepted row's state and conv input where a chain verify would
have: state slot `d` of the request's spec slots and conv input `WIDTH - 2 + d`
for depth `d`. The next step then resumes as on main, from
`num_accepted_tokens - 1`, and a prefix-cache save at any accepted depth reads
the chain's state."""

import dataclasses
import functools
import os
from collections.abc import Sequence

import torch

from vllm.config import get_layers_from_vllm_config
from vllm.forward_context import get_forward_context
from vllm.model_executor.custom_op import PluggableLayer
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
    is_conv_state_dim_first,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.gdn_attn import (
    GDNAttentionBackend,
    GDNAttentionMetadata,
    GDNAttentionMetadataBuilder,
)


@triton.jit
def _gdn_tree_prep_kernel(
    tree_parents_ptr,  # [batch, C] int32: parents of each batch row's rows
    stride_tree_parents,
    spec_rows_ptr,  # [num_spec] int64: batch row of each spec request
    query_start_loc_ptr,  # [num_spec + 1] int32: spec row offsets
    parents_ptr,  # [num_spec, C] int32 out
    stride_parents,
    sources_ptr,  # [num_spec_tokens, WIDTH] int64 out
    stride_sources,
    C: tl.constexpr,
    CP: tl.constexpr,
    WIDTH: tl.constexpr,
):
    """Per spec request: its rows' parents, and per row and conv tap the input
    it reads: a row of the query along the ancestor path, or `-(1 + req *
    (WIDTH - 1) + col)` for column `col` of the committed window before the
    root (see `tree_conv`)."""
    b = tl.program_id(0)
    start = tl.load(query_start_loc_ptr + b)
    num_rows = tl.load(query_start_loc_ptr + b + 1) - start
    row = tl.load(spec_rows_ptr + b)
    rows = tl.arange(0, CP)
    is_row = rows < num_rows
    par = tl.load(
        tree_parents_ptr + row * stride_tree_parents + rows,
        mask=is_row & (rows < C),
        other=-1,
    )
    par = tl.where((rows > 0) & (par >= 0) & (par < rows), par, rows - 1)
    par = tl.where(rows == 0, -1, par)
    tl.store(parents_ptr + b * stride_parents + rows, par, mask=rows < C)
    depth = tl.zeros([CP], dtype=tl.int32)
    for r in range(1, C):
        parent = tl.sum(tl.where(rows == r, par, 0))
        parent_depth = tl.sum(tl.where(rows == parent, depth, 0))
        depth = tl.where(rows == r, parent_depth + 1, depth)
    for t in tl.static_range(WIDTH):
        k = WIDTH - 1 - t
        node = rows
        for step in tl.static_range(WIDTH - 1):
            up = tl.where(
                node > 0,
                tl.sum(tl.where(rows[None, :] == node[:, None], par[None, :], 0), 1),
                -1,
            )
            node = tl.where(step < k, up, node)
        col = (WIDTH - 1) - (k - depth)
        prior = -(1 + b * (WIDTH - 1) + col).to(tl.int64)
        src = tl.where(k <= depth, (start + node).to(tl.int64), prior)
        tl.store(
            sources_ptr + (start + rows).to(tl.int64) * stride_sources + t,
            src,
            mask=is_row,
        )


@triton.jit
def _tree_conv_kernel(
    x_ptr,
    stride_x,
    out_ptr,
    conv_state_ptr,
    stride_line,
    stride_dim,
    stride_tok,
    lines_ptr,
    stride_lines,
    num_accepted_ptr,
    sources_ptr,
    stride_sources,
    weight_ptr,
    stride_weight,
    bias_ptr,
    cu_seqlens_ptr,
    dim,
    q_dim,
    k_dim,
    total_rows,
    WIDTH: tl.constexpr,
    ROWS_P: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SILU: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One program per (request, dim block), all rows at once: every row's
    conv over its ancestors, then (after every read) the window roll a chain
    verify does."""
    tl.static_assert(WIDTH >= 2)
    req = tl.program_id(0)
    dims = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    dim_mask = dims < dim
    start = tl.load(cu_seqlens_ptr + req).to(tl.int64)
    num_rows = tl.load(cu_seqlens_ptr + req + 1).to(tl.int64) - start
    line = tl.load(lines_ptr + req * stride_lines).to(tl.int64)
    if (num_rows <= 0) | (line <= 0):
        return
    offset = tl.load(num_accepted_ptr + req).to(tl.int64) - 1
    base = conv_state_ptr + line * stride_line + dims * stride_dim
    rows = tl.arange(0, ROWS_P)
    row_mask = rows < num_rows
    mask = row_mask[:, None] & dim_mask[None, :]
    acc = tl.zeros([ROWS_P, BLOCK], dtype=tl.float32)
    for t in tl.static_range(WIDTH):
        src = tl.load(
            sources_ptr + (start + rows) * stride_sources + t, mask=row_mask, other=0
        )
        w = tl.load(weight_ptr + dims * stride_weight + t, mask=dim_mask, other=0.0)
        from_x = src >= 0
        col = (-1 - src) % (WIDTH - 1)
        val_x = tl.load(
            x_ptr + src[:, None] * stride_x + dims[None, :],
            mask=mask & from_x[:, None],
            other=0.0,
        )
        val_h = tl.load(
            base[None, :] + (offset + col)[:, None] * stride_tok,
            mask=mask & ~from_x[:, None],
            other=0.0,
        )
        acc += w.to(tl.float32)[None, :] * (val_x.to(tl.float32) + val_h.to(tl.float32))
    if HAS_BIAS:
        acc += tl.load(bias_ptr + dims, mask=dim_mask, other=0.0).to(tl.float32)[
            None, :
        ]
    if SILU:
        acc = acc / (1.0 + tl.exp(-acc))
    # Split layout: every row's q, then every row's k, then every row's v.
    row = (start + rows)[:, None]
    d = dims[None, :]
    v_dim = dim - q_dim - k_dim
    out_off = tl.where(
        d < q_dim,
        row * q_dim + d,
        tl.where(
            d < q_dim + k_dim,
            total_rows * q_dim + row * k_dim + (d - q_dim),
            total_rows * (q_dim + k_dim) + row * v_dim + (d - q_dim - k_dim),
        ),
    )
    tl.store(out_ptr + out_off, acc, mask=mask)
    # The roll: the window's last WIDTH - 2 columns, then every row's input,
    # once every program thread has read what it overwrites.
    cols = tl.arange(0, ROWS_P)
    keep_mask = (cols < WIDTH - 2)[:, None] & dim_mask[None, :]
    kept = tl.load(
        base[None, :] + (offset + 1 + cols)[:, None] * stride_tok,
        mask=keep_mask,
        other=0.0,
    )
    xs = tl.load(
        x_ptr + (start + rows)[:, None] * stride_x + dims[None, :], mask=mask, other=0.0
    )
    tl.debug_barrier()
    tl.store(base[None, :] + cols[:, None] * stride_tok, kept, mask=keep_mask)
    tl.store(base[None, :] + (WIDTH - 2 + rows)[:, None] * stride_tok, xs, mask=mask)


def tree_conv(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    lines: torch.Tensor,
    num_accepted: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    activation: str | None,
    sources: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_rows: int,
    q_dim: int,
    k_dim: int,
) -> torch.Tensor:
    """Causal conv of each verify row over its ancestor window, and the conv
    state update a chain verify does (`causal_conv1d_update` with
    `num_accepted_tokens`): the tree's commit then rewrites the window along
    the accepted path.

    Args:
        x: `[num_rows, dim]` conv inputs of the verify rows.
        conv_state: `[num_lines, dim, state_len]`; request `b`'s committed
            window before its root starts at offset `num_accepted[b] - 1` of
            line `lines[b]`.
        lines: `[num_reqs]` conv line of each request.
        num_accepted: `[num_reqs]`.
        weight: `[dim, width]`.
        bias: `[dim]` or None.
        activation: "silu"/"swish" or None.
        sources: `[num_rows, width]` from `gdn_tree_prep`.
        cu_seqlens: `[num_reqs + 1]` row offsets.
        max_rows: the most rows a request verifies.
        q_dim: width of the q part of `dim`.
        k_dim: width of the k part of `dim`; v takes the rest.

    Returns:
        `[num_rows * dim]` conv outputs in split layout: `[num_rows, q_dim]`
        q, then `[num_rows, k_dim]` k, then the v rows, each contiguous.

    """
    num_rows, dim = x.shape
    out = torch.empty(num_rows * dim, dtype=x.dtype, device=x.device)
    num_reqs = lines.shape[0]
    if num_reqs == 0:
        return out
    block = 64
    _tree_conv_kernel[(num_reqs, triton.cdiv(dim, block))](
        x,
        x.stride(0),
        out,
        conv_state,
        conv_state.stride(0),
        conv_state.stride(1),
        conv_state.stride(2),
        lines,
        lines.stride(0),
        num_accepted,
        sources,
        sources.stride(0),
        weight,
        weight.stride(0),
        bias,
        cu_seqlens,
        dim,
        q_dim,
        k_dim,
        num_rows,
        WIDTH=weight.shape[1],
        ROWS_P=max(
            triton.next_power_of_2(max_rows), triton.next_power_of_2(weight.shape[1])
        ),
        HAS_BIAS=bias is not None,
        SILU=activation in ("silu", "swish"),
        BLOCK=block,
        num_warps=4,
    )
    return out


class GDNTreeStash:
    """What one GDN layer's tree verify leaves for the commit, which writes the
    accepted row's state, by batch row: per row the normalized key, the update
    after the root path's decayed state and the log decay along that path; the
    slot verification started from (0: nothing to commit) and the request's
    spec slots (column 0 its conv line)."""

    def __init__(
        self,
        max_reqs: int,
        max_rows: int,
        num_k_heads: int,
        num_v_heads: int,
        k_dim: int,
        v_dim: int,
        device: torch.device,
    ):
        f32 = dict(dtype=torch.float32, device=device)
        self.max_rows = max_rows
        self.k = torch.zeros(max_reqs, max_rows, num_k_heads, k_dim, **f32)
        self.u = torch.zeros(max_reqs, max_rows, num_v_heads, v_dim, **f32)
        self.g = torch.zeros(max_reqs, max_rows, num_v_heads, **f32)
        self.h0_slot = torch.zeros(max_reqs, dtype=torch.int32, device=device)
        self.slots = torch.zeros(max_reqs, max_rows, dtype=torch.int32, device=device)


@triton.jit
def _gdn_tree_recurrent_kernel(
    q,
    k,
    v,
    a,
    b,
    A_log,
    dt_bias,
    o,
    state,
    indices,
    num_accepted,
    parents,
    cu_seqlens,
    stash_k,
    stash_u,
    stash_g,
    stash_h0,
    stash_slots,
    spec_rows,
    stash_rows,
    z,
    norm_weight,
    stride_a,
    stride_b,
    stride_z,
    stride_indices,
    stride_parents,
    stride_state,
    scale,
    eps,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    BT: tl.constexpr,
    DOT: tl.constexpr,
    DOT_STATE: tl.constexpr,
    GATE: tl.constexpr,
    LAUNCH_PDL: tl.constexpr,
):
    """Gated delta rule outputs of each request's tree rows in the chunked (WY)
    form, with the causal mask replaced by the ancestor mask and the decays
    taken along each row's root path.
    Writes no state: stashes, by batch row, what `GDNTreeCommit` needs to
    write the accepted row's. With GATE (BV == V) the outputs are normalized
    and gated as `RMSNormGated(norm_before_gate=True)`: GATE 1 silu, 2 sigmoid.
    One program per (value block, request x value head)."""
    if LAUNCH_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)
    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    T = tl.load(cu_seqlens + i_n + 1).to(tl.int64) - bos
    n_acc = tl.load(num_accepted + i_n)
    slot0 = tl.load(indices + i_n * stride_indices + tl.maximum(n_acc - 1, 0))
    slot0 = tl.where(T > 0, slot0, 0).to(tl.int64)
    brow = tl.load(spec_rows + i_n)
    if (i_v == 0) & (i_hv == 0):
        tl.store(stash_h0 + brow, slot0.to(tl.int32))
        cols = tl.arange(0, BT)
        in_cols = cols < stash_rows
        slots = tl.load(indices + i_n * stride_indices + cols, mask=in_cols, other=0)
        tl.store(stash_slots + brow * stash_rows + cols, slots, mask=in_cols)
    if slot0 <= 0:
        return

    r = tl.arange(0, BT)
    valid = r < T
    tok = bos + r
    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    par = tl.load(parents + i_n * stride_parents + r, mask=valid, other=-1)
    anc = r[:, None] == r[None, :]
    cur = r
    for _ in tl.static_range(BT - 1):
        cur = tl.where(
            cur >= 0,
            tl.sum(tl.where(r[None, :] == cur[:, None], par[None, :], 0), 1),
            -1,
        )
        anc = anc | (cur[:, None] == r[None, :])
    anc = anc & valid[:, None] & valid[None, :]
    strict = anc & (r[:, None] != r[None, :])

    kk = tl.load(
        k + (tok[:, None] * H + i_h) * K + o_k[None, :], mask=valid[:, None], other=0.0
    ).to(tl.float32)
    kk = kk * tl.rsqrt(tl.sum(kk * kk, 1) + 1e-6)[:, None]
    qq = tl.load(
        q + (tok[:, None] * H + i_h) * K + o_k[None, :], mask=valid[:, None], other=0.0
    ).to(tl.float32)
    qq = qq * (tl.rsqrt(tl.sum(qq * qq, 1) + 1e-6) * scale)[:, None]
    vv = tl.load(
        v + (tok[:, None] * HV + i_hv) * V + o_v[None, :],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.float32)
    x = tl.load(a + tok * stride_a + i_hv, mask=valid, other=0.0).to(tl.float32)
    x = x + tl.load(dt_bias + i_hv).to(tl.float32)
    g = -tl.exp(tl.load(A_log + i_hv).to(tl.float32)) * tl.where(
        x <= 20.0, tl.log(1 + tl.exp(x)), x
    )
    g = tl.where(valid, g, 0.0)
    beta = tl.sigmoid(
        tl.load(b + tok * stride_b + i_hv, mask=valid, other=0.0).to(tl.float32)
    )
    # Log decay accumulated along each row's root path.
    G = tl.sum(tl.where(anc, g[None, :], 0.0), 1)
    decay = tl.where(anc, tl.exp(G[:, None] - G[None, :]), 0.0)

    A = tl.where(
        strict,
        beta[:, None] * tl.dot(kk, tl.trans(kk), input_precision=DOT_STATE) * decay,
        0.0,
    )
    eye = tl.where(r[:, None] == r[None, :], 1.0, 0.0)
    # (I + A)^-1 = (I - A)(I + A^2)(I + A^4)(I + A^8), A nilpotent (BT = 16).
    tl.static_assert(BT == 16)
    X = -A
    inv = eye + X
    for _ in tl.static_range(3):
        X = tl.dot(X, X, input_precision=DOT_STATE)
        inv = tl.dot(inv, eye + X, input_precision=DOT_STATE)
    w = tl.dot(inv, kk * (beta * tl.exp(G))[:, None], input_precision=DOT_STATE)
    u = tl.dot(inv, vv * beta[:, None], input_precision=DOT_STATE)
    s0 = tl.load(
        state + slot0 * stride_state + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    ).to(tl.float32)
    # Each row's update after its root path's decayed state, `[BT, BV]`.
    u = u - tl.dot(w, tl.trans(s0), input_precision=DOT_STATE)
    qk = tl.dot(qq, tl.trans(kk), input_precision=DOT) * decay
    out = tl.dot(qq, tl.trans(s0), input_precision=DOT) * tl.exp(G)[:, None]
    out += tl.dot(qk, u, input_precision=DOT)
    if GATE:
        out *= tl.rsqrt(tl.sum(out * out, 1) / V + eps)[:, None]
        out *= tl.load(norm_weight + o_v).to(tl.float32)[None, :]
        zz = tl.load(
            z + tok[:, None] * stride_z + i_hv * V + o_v[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)
        out *= zz * tl.sigmoid(zz) if GATE == 1 else tl.sigmoid(zz)
    tl.store(
        o + (tok[:, None] * HV + i_hv) * V + o_v[None, :],
        out.to(o.dtype.element_ty),
        mask=valid[:, None],
    )

    srow = brow * stash_rows + r
    if (i_v == 0) & (i_hv % (HV // H) == 0):
        tl.store(
            stash_k + (srow[:, None] * H + i_h) * K + o_k[None, :],
            kk,
            mask=valid[:, None],
        )
    if i_v == 0:
        tl.store(stash_g + srow * HV + i_hv, G, mask=valid)
    tl.store(
        stash_u + (srow[:, None] * HV + i_hv) * V + o_v[None, :],
        u,
        mask=valid[:, None],
    )


def gdn_tree_recurrent(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    parents: torch.Tensor,
    stash: GDNTreeStash,
    spec_rows: torch.Tensor,
    gate: tuple[torch.Tensor, torch.Tensor, float, str] | None = None,
    out: torch.Tensor | None = None,
    block_v: int | None = None,
    num_warps: int | None = None,
) -> torch.Tensor:
    """Tree verify of the gated delta rule: request `b` starts from slot
    `ssm_state_indices[b, num_accepted[b] - 1]`; no state is written, and
    `GDNTreeCommit` writes the accepted row's from `stash`.

    Args:
        q: `[1, T, H, K]`.
        k: `[1, T, H, K]`.
        v: `[1, T, HV, V]`.
        a: `[T, HV]` gate inputs (row stride may exceed `HV`).
        b: `[T, HV]` beta inputs (row stride may exceed `HV`).
        A_log: `[HV]`.
        dt_bias: `[HV]`.
        ssm_state: `[slots, HV, V, K]`.
        cu_seqlens: `[num_reqs + 1]` row offsets.
        ssm_state_indices: `[num_reqs, num_cols]`.
        num_accepted_tokens: `[num_reqs]`.
        parents: `[num_reqs, num_cols]` from `gdn_tree_prep`.
        stash: this layer's `GDNTreeStash`.
        spec_rows: `[num_reqs]` batch row of each request, for the stash.
        gate: `(z [T, HV, V], weight [V], eps, activation)` to normalize and
            gate the outputs (`RMSNormGated` with `norm_before_gate`).
        out: `[T, HV, V]` to write the outputs to.
        block_v: value block per program (default by batch size).
        num_warps: warps per program.

    Returns:
        `[1, T, HV, V]` outputs.

    """
    _, _, num_heads, k_dim = k.shape
    num_v_heads, v_dim = v.shape[2], v.shape[3]
    num_reqs = cu_seqlens.shape[0] - 1
    assert parents.shape[1] <= min(16, stash.max_rows), "tree too large"
    assert ssm_state[0].is_contiguous()
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    if a.dim() != 2 or a.stride(1) != 1:
        a = a.reshape(-1, num_v_heads).contiguous()
    if b.dim() != 2 or b.stride(1) != 1:
        b = b.reshape(-1, num_v_heads).contiguous()
    o = torch.empty_like(v) if out is None else out.view(v.shape)
    if num_reqs == 0:
        return o
    if gate is not None:
        block_v = v_dim
        z, norm_weight, eps, activation = gate
        assert z.stride(-1) == 1 and z.stride(-2) == v_dim
        gate_kind = {"silu": 1, "swish": 1, "sigmoid": 2}[activation]
    else:
        z, norm_weight, eps, gate_kind = o, o, 0.0, 0
        if block_v is None:
            # More value blocks when few requests keep the GPU busy.
            block_v = min(v_dim, 32 if num_reqs * num_v_heads <= 24 else 64)
    if num_warps is None:
        num_warps = 8 if block_v > 64 else 4
    pdl = _tree_pdl_enabled()
    _gdn_tree_recurrent_kernel[(triton.cdiv(v_dim, block_v), num_reqs * num_v_heads)](
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        o,
        ssm_state,
        ssm_state_indices,
        num_accepted_tokens,
        parents,
        cu_seqlens,
        stash.k,
        stash.u,
        stash.g,
        stash.h0_slot,
        stash.slots,
        spec_rows,
        stash.max_rows,
        z,
        norm_weight,
        a.stride(0),
        b.stride(0),
        z.stride(0),
        ssm_state_indices.stride(0),
        parents.stride(0),
        ssm_state.stride(0),
        k_dim**-0.5,
        eps,
        H=num_heads,
        HV=num_v_heads,
        K=k_dim,
        V=v_dim,
        BV=block_v,
        BT=16,
        DOT="tf32",
        DOT_STATE=gdn_tree_state_precision(),
        GATE=gate_kind,
        LAUNCH_PDL=pdl,
        num_warps=num_warps,
        launch_pdl=pdl,
    )
    return o


def gdn_tree_prep(
    tree_parents: torch.Tensor,
    spec_rows: torch.Tensor,
    query_start_loc: torch.Tensor,
    parents: torch.Tensor,
    sources: torch.Tensor,
) -> None:
    """Fill `parents[:num_spec]` and the conv sources of every spec row."""
    num_spec = query_start_loc.shape[0] - 1
    if num_spec == 0:
        return
    num_cols = parents.shape[1]
    _gdn_tree_prep_kernel[(num_spec,)](
        tree_parents,
        tree_parents.stride(0),
        spec_rows,
        query_start_loc,
        parents,
        parents.stride(0),
        sources,
        sources.stride(0),
        C=num_cols,
        CP=triton.next_power_of_2(num_cols),
        WIDTH=sources.shape[1],
        num_warps=1,
    )


@triton.jit
def _gdn_tree_commit_kernel(
    state_ptrs,  # [num_layers] int64 data pointers
    stash_k_ptrs,
    stash_u_ptrs,
    stash_g_ptrs,
    stash_h0_ptrs,
    stash_slots_ptrs,
    path_ptr,
    stride_path,
    path_len_ptr,
    stride_state,
    stash_rows,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    DTYPE: tl.constexpr,
    ALL_DEPTHS: tl.constexpr,
):
    """Each accepted depth `d`'s state (only the last one's without
    ALL_DEPTHS), `exp(G_d) s0 + sum over the path rows
    j <= d of exp(G_d - G_j) u_j k_j^T`, to spec slot `d`, where a chain verify
    leaves it. Programs (layer, request, value head x block)."""
    layer, b, pid = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_hv, i_v = pid // (V // BV), pid % (V // BV)
    i_h = i_hv // (HV // H)
    h0 = tl.load(stash_h0_ptrs + layer).to(tl.pointer_type(tl.int32))
    slot0 = tl.load(h0 + b).to(tl.int64)
    depth = tl.load(path_len_ptr + b) - 1
    if (slot0 <= 0) | (depth < 0):
        return
    slots = tl.load(stash_slots_ptrs + layer).to(tl.pointer_type(tl.int32))
    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    sk = tl.load(stash_k_ptrs + layer).to(tl.pointer_type(tl.float32))
    su = tl.load(stash_u_ptrs + layer).to(tl.pointer_type(tl.float32))
    sg = tl.load(stash_g_ptrs + layer).to(tl.pointer_type(tl.float32))
    state = tl.load(state_ptrs + layer).to(tl.pointer_type(DTYPE))
    p_s = i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    # Read before any store: a spec slot may be the one verification began from.
    h = tl.load(state + slot0 * stride_state + p_s).to(tl.float32)
    # h_d = exp(G_d - G_{d-1}) h_{d-1} + u_d k_d^T along the path, from s0.
    G_prev = 0.0
    for d in range(0, depth + 1):
        srow = b * stash_rows + tl.load(path_ptr + b * stride_path + d)
        G_d = tl.load(sg + srow * HV + i_hv)
        kk = tl.load(sk + (srow * H + i_h) * K + o_k)
        uu = tl.load(su + (srow * HV + i_hv) * V + o_v)
        h = h * tl.exp(G_d - G_prev) + uu[:, None] * kk[None, :]
        G_prev = G_d
        store = d == depth
        if ALL_DEPTHS:
            store = d >= 0
        if store:
            dst = tl.load(slots + b * stash_rows + d).to(tl.int64)
            if dst > 0:
                tl.store(state + dst * stride_state + p_s, h.to(DTYPE))


@triton.jit
def _conv_window_commit_kernel(
    conv_ptrs,  # [num_layers] int64 data pointers
    stash_h0_ptrs,
    stash_slots_ptrs,
    stash_rows,
    path_ptr,
    stride_path,
    path_len_ptr,
    stride_line,
    stride_dim,
    stride_tok,
    dim,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    DTYPE: tl.constexpr,
):
    """After a verify, a request's conv line holds its last `WIDTH - 2`
    committed inputs at `0 .. WIDTH - 3` and verify row `r`'s input at
    `WIDTH - 2 + r`. Move the accepted path's inputs to `WIDTH - 2 + d` for
    each depth `d`, as after a chain verify, so the window at any offset up to
    the path's depth is the chain's. Programs (layer, request, dim block)."""
    tl.static_assert(WIDTH >= 2)
    b = tl.program_id(1)
    h0 = tl.load(stash_h0_ptrs + tl.program_id(0)).to(tl.pointer_type(tl.int32))
    if tl.load(h0 + b) <= 0:
        return
    depth = tl.load(path_len_ptr + b) - 1
    last = tl.load(path_ptr + b * stride_path + tl.maximum(depth, 0))
    if (depth < 1) | (last == depth):
        return
    slots = tl.load(stash_slots_ptrs + tl.program_id(0)).to(tl.pointer_type(tl.int32))
    line = tl.load(slots + b * stash_rows).to(tl.int64)
    if line <= 0:
        return
    conv = tl.load(conv_ptrs + tl.program_id(0)).to(tl.pointer_type(DTYPE))
    dims = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    mask = dims < dim
    base = conv + line * stride_line + dims * stride_dim
    # A row's parent comes before it, so the row at depth d is at least d:
    # every read is at or past its depth, beyond every earlier store.
    for d in range(1, depth + 1):
        src = tl.load(path_ptr + b * stride_path + d).to(tl.int64)
        v = tl.load(base + (WIDTH - 2 + src) * stride_tok, mask=mask)
        tl.store(base + (WIDTH - 2 + d) * stride_tok, v, mask=mask)


@triton.jit
def _clear_slots_kernel(ptrs, n, BLOCK: tl.constexpr):
    p = tl.load(ptrs + tl.program_id(0)).to(tl.pointer_type(tl.int32))
    offs = tl.arange(0, BLOCK)
    tl.store(p + offs, tl.zeros([BLOCK], dtype=tl.int32), mask=offs < n)


_TL_DTYPES = {
    torch.float32: tl.float32,
    torch.bfloat16: tl.bfloat16,
    torch.float16: tl.float16,
}


class GDNTreeCommit:
    """Commits the accepted path of every GDN layer that verified a tree, in
    one launch per kernel: the conv window and the accepted row's state. Then
    marks the stashes consumed, so a layer that verified nothing this step
    commits nothing."""

    def __init__(self, layers: Sequence["TreeQwenGatedDeltaNetAttention"]):
        states = [layer.kv_cache[1] for layer in layers]
        convs = [layer.conv_state_view() for layer in layers]
        stashes = [layer.tree_stash for layer in layers]
        for ts in (states, convs):
            first = ts[0]
            if any(t.stride() != first.stride() or t.dtype != first.dtype for t in ts):
                raise ValueError("GDN states differ in layout")
            if first.dtype not in _TL_DTYPES:
                raise ValueError(f"no tree commit for {first.dtype} GDN states")
        widths = {layer.conv_width for layer in layers}
        if len(widths) != 1:
            raise ValueError("GDN layers differ in conv width")
        self.width = widths.pop()
        # Prefix caching may save the state at any accepted depth; otherwise
        # the next step reads only the last one's.
        self.all_depths = layers[0].cache_config.enable_prefix_caching
        max_rows = stashes[0].max_rows
        if self.width - 2 + max_rows > convs[0].shape[2]:
            raise ValueError(
                f"conv state holds {convs[0].shape[2]} inputs; a {max_rows}-row "
                f"verify of width {self.width} needs {self.width - 2 + max_rows}"
            )
        device = states[0].device

        def ptrs(ts: list[torch.Tensor]) -> torch.Tensor:
            return torch.tensor(
                [t.data_ptr() for t in ts], dtype=torch.int64, device=device
            )

        self.state, self.conv, self.stash = states[0], convs[0], stashes[0]
        self.state_ptrs = ptrs(states)
        self.conv_ptrs = ptrs(convs)
        self.k_ptrs = ptrs([s.k for s in stashes])
        self.u_ptrs = ptrs([s.u for s in stashes])
        self.g_ptrs = ptrs([s.g for s in stashes])
        self.h0_ptrs = ptrs([s.h0_slot for s in stashes])
        self.slots_ptrs = ptrs([s.slots for s in stashes])

    def __call__(
        self, path: torch.Tensor, path_len: torch.Tensor, num_reqs: int
    ) -> None:
        num_layers = self.state_ptrs.shape[0]
        stash = self.stash
        if num_reqs > 0:
            block = 256
            conv = self.conv
            _conv_window_commit_kernel[
                (num_layers, num_reqs, triton.cdiv(conv.shape[1], block))
            ](
                self.conv_ptrs,
                self.h0_ptrs,
                self.slots_ptrs,
                stash.max_rows,
                path,
                path.stride(0),
                path_len,
                conv.stride(0),
                conv.stride(1),
                conv.stride(2),
                conv.shape[1],
                WIDTH=self.width,
                BLOCK=block,
                DTYPE=_TL_DTYPES[conv.dtype],
                num_warps=4,
            )
            _, num_v_heads, v_dim, k_dim = self.state.shape
            block_v = min(v_dim, 16)
            _gdn_tree_commit_kernel[
                (num_layers, num_reqs, num_v_heads * v_dim // block_v)
            ](
                self.state_ptrs,
                self.k_ptrs,
                self.u_ptrs,
                self.g_ptrs,
                self.h0_ptrs,
                self.slots_ptrs,
                path,
                path.stride(0),
                path_len,
                self.state.stride(0),
                stash.max_rows,
                H=stash.k.shape[2],
                HV=num_v_heads,
                K=k_dim,
                V=v_dim,
                BV=block_v,
                DTYPE=_TL_DTYPES[self.state.dtype],
                ALL_DEPTHS=self.all_depths,
                num_warps=2,
            )
        self.clear()

    def clear(self) -> None:
        max_reqs = self.stash.h0_slot.shape[0]
        _clear_slots_kernel[(self.h0_ptrs.shape[0],)](
            self.h0_ptrs, max_reqs, BLOCK=triton.next_power_of_2(max_reqs)
        )


_GATE_MIN_PROGRAMS = 24


@functools.cache
def _tree_pdl_enabled() -> bool:
    return current_platform.is_arch_support_pdl()


@functools.cache
def gdn_tree_state_precision() -> str:
    """`tl.dot` precision of the state path, from `VLLM_GDN_TREE_DOT`
    (`tf32x3` default, or `tf32`)."""
    precision = os.environ.get("VLLM_GDN_TREE_DOT", "tf32x3")
    assert precision in ("tf32", "tf32x3", "ieee"), precision
    return precision


@dataclasses.dataclass
class GDNTreeMetadata:
    parents: torch.Tensor  # [num_spec (padded), C] int32
    conv_sources: torch.Tensor  # [num_spec_tokens, conv width] int64
    spec_rows: torch.Tensor  # [num_spec (padded)] int64: batch row


class TreeGDNAttentionMetadataBuilder(GDNAttentionMetadataBuilder):
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        # The stock builder shares one build across GDN groups only for its
        # exact type. The tree fields are batch-level too, so share them.
        if not self.supports_update_block_table and device.type == "cuda":
            self.supports_update_block_table = True
            self.mamba_aligned_state_indices: torch.Tensor | None = None
        self.tree_conv_width = 0
        if not self.use_spec_decode:
            return
        layers = get_layers_from_vllm_config(
            vllm_config,
            AttentionLayerBase,  # type: ignore[type-abstract]
            layer_names,
        ).values()
        if not all(isinstance(x, TreeQwenGatedDeltaNetAttention) for x in layers):
            raise ValueError("a GDN group verifies trees only with the tree layer")
        self.tree_conv_width = max(x.conv_width for x in layers)
        sched = vllm_config.scheduler_config
        self.tree_parents = torch.full(
            (sched.max_num_seqs, self.num_spec + 1),
            -1,
            dtype=torch.int32,
            device=device,
        )
        self.tree_conv_sources = torch.zeros(
            (sched.max_num_batched_tokens, self.tree_conv_width),
            dtype=torch.int64,
            device=device,
        )
        self.tree_spec_rows = torch.arange(
            sched.max_num_seqs, dtype=torch.int64, device=device
        )

    def build(  # type: ignore[override]
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        num_accepted_tokens: torch.Tensor | None = None,
        num_decode_draft_tokens_cpu: torch.Tensor | None = None,
        fast_build: bool = False,
    ) -> GDNAttentionMetadata:
        md = super().build(
            common_prefix_len,
            common_attn_metadata,
            num_accepted_tokens,
            num_decode_draft_tokens_cpu,
            fast_build,
        )
        md.tree = None
        parents = common_attn_metadata.spec_tree_parents
        if (
            not self.tree_conv_width
            or parents is None
            or md.spec_sequence_masks is None
            or md.num_spec_decodes == 0
        ):
            return md
        qsl = md.spec_query_start_loc
        assert qsl is not None and md.spec_state_indices_tensor is not None
        num_spec = qsl.shape[0] - 1
        if md.num_prefills == 0 and md.num_decodes == 0:
            # Spec request i is batch row i (padded rows included).
            spec_rows = self.tree_spec_rows[:num_spec]
        else:
            assert md.spec_sequence_masks_cpu is not None
            spec_rows = async_tensor_h2d(
                md.spec_sequence_masks_cpu.nonzero().flatten(),
                device=parents.device,
                dtype=torch.int64,
            )
        gdn_tree_prep(
            parents,
            spec_rows,
            qsl,
            self.tree_parents,
            self.tree_conv_sources,
        )
        md.tree = GDNTreeMetadata(
            self.tree_parents[:num_spec], self.tree_conv_sources, spec_rows
        )
        return md

    def update_block_table(  # type: ignore[override]
        self,
        metadata: GDNAttentionMetadata,
        blk_table: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> GDNAttentionMetadata:
        md = super().update_block_table(metadata, blk_table, slot_mapping)
        md.tree = getattr(metadata, "tree", None)
        return md


class TreeGDNAttentionBackend(GDNAttentionBackend):
    supports_spec_tree_verify = True

    @staticmethod
    def get_builder_cls() -> type[TreeGDNAttentionMetadataBuilder]:
        return TreeGDNAttentionMetadataBuilder


class TreeQwenGatedDeltaNetAttention(QwenGatedDeltaNetAttention):
    """Instantiated in place of vLLM's layer (`register_tree_gdn`)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        spec = self.speculative_config
        if spec is None:
            raise ValueError("the tree GDN layer serves tree speculators only")
        if self.gdn_decode_kernel != "cuda":
            raise ValueError("GDN trees verify with the CUDA decode kernel only")
        from vllm.config import get_current_vllm_config

        self.tree_stash = GDNTreeStash(
            get_current_vllm_config().scheduler_config.max_num_seqs,
            spec.num_speculative_tokens + 1,
            self.num_k_heads // self.tp_size,
            self.num_v_heads // self.tp_size,
            self.head_k_dim,
            self.head_v_dim,
            torch.device(
                current_platform.device_type, torch.accelerator.current_device_index()
            ),
        )

    def get_attn_backend(self) -> type[TreeGDNAttentionBackend]:
        return TreeGDNAttentionBackend

    @property
    def conv_width(self) -> int:
        return self.conv1d.weight.shape[-1]

    def conv_state_view(self) -> torch.Tensor:
        """The conv state as `[num_lines, dim, state_len]`."""
        conv_state = self.kv_cache[0]
        return conv_state if is_conv_state_dim_first() else conv_state.transpose(-1, -2)

    @classmethod
    def make_tree_commit(cls, layers: Sequence["TreeQwenGatedDeltaNetAttention"]):
        return GDNTreeCommit(layers)

    def _tree_md(self):
        metadata = get_forward_context().attn_metadata
        md = metadata.get(self.prefix) if isinstance(metadata, dict) else None
        return metadata, md, getattr(md, "tree", None)

    def _forward_core_fused_norm(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        output_gate: torch.Tensor,
        core_attn_out: torch.Tensor,
    ) -> None:
        _, md, tree = self._tree_md()
        if tree is None:
            return super()._forward_core_fused_norm(
                mixed_qkv, b, a, output_gate, core_attn_out
            )
        n = md.num_actual_tokens
        if md.num_prefills > 0 or md.num_decodes > 0:
            # Mixed batches verify through _forward_core, then the norm.
            self._forward_core(mixed_qkv, b, a, core_attn_out)
            self._rms_norm_gated_cuda(
                core_attn_out[:n], output_gate[:n], core_attn_out[:n]
            )
            return
        self._tree_core(
            mixed_qkv[:n], b[:n], a[:n], md, tree, core_attn_out[:n], output_gate[:n]
        )

    def _forward_core(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        core_attn_out: torch.Tensor,
        skip_spec: bool = False,
    ):
        metadata, md, tree = self._tree_md()
        if tree is None:
            return super()._forward_core(
                mixed_qkv, b, a, core_attn_out, skip_spec=skip_spec
            )
        assert isinstance(md, GDNAttentionMetadata) and not skip_spec
        num_tokens = md.num_actual_tokens
        if md.num_prefills == 0 and md.num_decodes == 0:
            self._tree_core(
                mixed_qkv[:num_tokens],
                b[:num_tokens],
                a[:num_tokens],
                md,
                tree,
                core_attn_out[:num_tokens],
            )
            return
        # A mixed batch: the spec rows verify the tree, the others run as on
        # main without them.
        spec_idx, non_spec_idx = md.spec_token_indx, md.non_spec_token_indx
        assert spec_idx is not None and non_spec_idx is not None
        spec_out = core_attn_out.new_empty(spec_idx.shape[0], *core_attn_out.shape[1:])
        self._tree_core(
            mixed_qkv.index_select(0, spec_idx),
            b.index_select(0, spec_idx),
            a.index_select(0, spec_idx),
            md,
            tree,
            spec_out,
        )
        core_attn_out.index_copy_(0, spec_idx, spec_out)
        num_non_spec = non_spec_idx.shape[0]
        non_spec_md = dataclasses.replace(
            md,
            num_spec_decodes=0,
            num_spec_decode_tokens=0,
            num_actual_tokens=num_non_spec,
            spec_query_start_loc=None,
            spec_state_indices_tensor=None,
            spec_sequence_masks=None,
            spec_sequence_masks_cpu=None,
            spec_token_indx=None,
            non_spec_token_indx=None,
            num_accepted_tokens=None,
        )
        non_spec_out = core_attn_out.new_empty(num_non_spec, *core_attn_out.shape[1:])
        metadata[self.prefix] = non_spec_md
        try:
            super()._forward_core(
                mixed_qkv.index_select(0, non_spec_idx),
                b.index_select(0, non_spec_idx),
                a.index_select(0, non_spec_idx),
                non_spec_out,
            )
        finally:
            metadata[self.prefix] = md
        core_attn_out.index_copy_(0, non_spec_idx, non_spec_out)

    def _tree_core(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        md: GDNAttentionMetadata,
        tree: GDNTreeMetadata,
        out: torch.Tensor,
        output_gate: torch.Tensor | None = None,
    ) -> None:
        """Writes the spec rows' outputs (in spec order) to `out` `[T, HV, V]`,
        normalized and gated by `output_gate` if given."""
        indices = md.spec_state_indices_tensor
        qsl = md.spec_query_start_loc
        assert indices is not None and qsl is not None
        assert md.num_accepted_tokens is not None
        weight = self.conv1d.weight
        q_dim = self.key_dim // self.tp_size
        x = tree_conv(
            mixed_qkv,
            self.conv_state_view(),
            indices[:, 0],
            md.num_accepted_tokens,
            weight.view(weight.size(0), weight.size(2)),
            self.conv1d.bias,
            self.activation,
            tree.conv_sources,
            qsl,
            tree.parents.shape[1],
            q_dim,
            q_dim,
        )
        # The tree conv wrote q, k and v split.
        rows = mixed_qkv.shape[0]
        q_size = rows * q_dim
        query = x[:q_size].view(1, rows, -1, self.head_k_dim)
        key = x[q_size : 2 * q_size].view(1, rows, -1, self.head_k_dim)
        value = x[2 * q_size :].view(1, rows, -1, self.head_v_dim)
        # Few programs: value blocks keep the GPU busy, and the norm follows.
        fuse = output_gate is not None and (
            (qsl.shape[0] - 1) * value.shape[2] > _GATE_MIN_PROGRAMS
        )
        gdn_tree_recurrent(
            query,
            key,
            value,
            a,
            b,
            self.A_log,
            self.dt_bias,
            self.kv_cache[1],
            qsl,
            indices,
            md.num_accepted_tokens,
            tree.parents,
            self.tree_stash,
            tree.spec_rows,
            gate=(output_gate, self.norm.weight, self.norm.eps, self.norm.activation)
            if fuse
            else None,
            out=out,
        )
        if output_gate is not None and not fuse:
            self._rms_norm_gated_cuda(out, output_gate, out)


@functools.cache
def register_tree_gdn() -> None:
    PluggableLayer.register_oot(
        TreeQwenGatedDeltaNetAttention, name="QwenGatedDeltaNetAttention"
    )
