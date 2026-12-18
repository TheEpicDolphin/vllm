# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer that verifies trees: the `CUSTOM` attention backend.

Each verify row sees its context, itself and its ancestors along
`CommonAttentionMetadata.spec_tree_parents`. A batch of decodes with the same
number of rows runs trtllm-gen decode over the context, the rows folded into
the heads, and merges each row's attention over its ancestors in one more
kernel. Other batches (and backends without trtllm-gen) run the decode rows
through FlashInfer's FA2 prefill with a packed custom mask, CUDA-graph
capturable: each step writes the mask and page indices into their persistent
buffers, and plans only when a request's padded KV length or the query layout
changes. Prefill rows of a mixed batch run as in FlashInfer."""

import dataclasses
import os

import numpy as np
import torch
from flashinfer import BatchPrefillWithPagedKVCacheWrapper
from flashinfer.decode import trtllm_batch_decode_with_kv_cache

from vllm.config import VllmConfig
from vllm.distributed.parallel_state import get_dcp_world_size_and_rank
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import canonicalize_singleton_dim_strides
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.flashinfer import (
    FlashInferBackend,
    FlashInferImpl,
    FlashInferMetadata,
    FlashInferMetadataBuilder,
    _get_trtllm_workspace_buffer,
)
from vllm.v1.attention.backends.utils import get_flashinfer_layout_string
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm_tree_plugin.gdn import _tree_pdl_enabled

# Tree plans pad KV lengths to this many tokens (a multiple of the page size;
# 0: the page size) and are reused while the padding holds. Padding past the
# page changes the split-KV partition, hence the numerics.
_TREE_PLAN_PAD = int(os.environ.get("VLLM_TREE_PLAN_PAD", "0"))


@triton.jit
def _tree_row_mask_kernel(
    parents_ptr,  # [num_reqs, ROWS] int32: parent row of each verify row
    stride_parents,
    query_start_loc_ptr,  # [num_reqs + 1] int32
    row_mask_ptr,  # [num_tokens] int32 out: bit j set if the row sees row j
    ROWS: tl.constexpr,
    MAX_Q: tl.constexpr,
):
    """A query longer than the verify rows (a short prefill read as a decode)
    is causal: its parents are a chain."""
    b = tl.program_id(0)
    start = tl.load(query_start_loc_ptr + b)
    num_rows = tl.load(query_start_loc_ptr + b + 1) - start
    tree = num_rows <= ROWS
    for j in range(MAX_Q):
        if j < num_rows:
            parent = j - 1
            if tree & (j < ROWS):
                parent = tl.load(parents_ptr + b * stride_parents + j)
            mask = 1 << j
            if (j > 0) & (parent >= 0) & (parent < j):
                # Parents precede children, so the parent's mask is stored.
                tl.debug_barrier()
                mask |= tl.load(row_mask_ptr + start + parent)
            tl.store(row_mask_ptr + start + j, mask)


@triton.jit
def _tree_verify_merge_kernel(
    q_ptr,  # [T, HQ, D]
    stride_qt,
    stride_qh,
    cache_ptr,  # paged, K then V in each token's last dim
    stride_block,
    stride_head,
    stride_tok,
    block_table_ptr,
    stride_table,
    prefix_len_ptr,  # [num_reqs]
    row_mask_ptr,  # [T] bit j set if the row sees row j
    o_ctx_ptr,  # [num_reqs, HKV * R * G, D] context outputs, rows folded
    lse_ctx_ptr,  # [num_reqs, HKV * R * G] their log2 LSE
    out_ptr,  # [T, HQ, D]
    stride_ot,
    stride_oh,
    scale,
    R: tl.constexpr,
    G: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK_R: tl.constexpr,
    LAUNCH_PDL: tl.constexpr,
):
    """Attention of each verify row over its ancestors (this step's keys at
    the context's end, in row order), merged with its context attention.
    Programs (request, q head)."""
    if LAUNCH_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    b, h = tl.program_id(0), tl.program_id(1)
    g, hh = h // G, h % G
    r = tl.arange(0, BLOCK_R)
    valid = r < R
    tok = b * R + r
    d = tl.arange(0, D)
    q = tl.load(
        q_ptr + tok[:, None] * stride_qt + h * stride_qh + d[None, :],
        mask=valid[:, None],
        other=0.0,
    )
    start = tl.load(prefix_len_ptr + b)
    t = start + tl.where(valid, r, 0)
    blk = tl.load(block_table_ptr + b * stride_table + t // PAGE).to(tl.int64)
    base = blk * stride_block + g * stride_head + (t % PAGE) * stride_tok
    k = tl.load(cache_ptr + base[:, None] + d[None, :], mask=valid[:, None], other=0.0)
    v = tl.load(
        cache_ptr + base[:, None] + D + d[None, :], mask=valid[:, None], other=0.0
    )
    s = tl.dot(q, tl.trans(k)) * scale
    bits = tl.load(row_mask_ptr + tok, mask=valid, other=0)
    sees = (((bits[:, None] >> r[None, :]) & 1) != 0) & valid[None, :]
    s = tl.where(sees, s, float("-inf"))
    m = tl.max(s, 1)
    p = tl.exp(s - m[:, None])
    p = tl.where(sees, p, 0.0)
    denom = tl.sum(p, 1)
    o = tl.dot(p.to(v.dtype), v) / denom[:, None]
    lse = m + tl.log(denom)
    j = b * (HKV * R * G) + (g * R + r) * G + hh
    has_ctx = start > 0
    lse_ctx = tl.load(lse_ctx_ptr + j, mask=valid, other=0.0) * 0.6931471805599453
    lse_ctx = tl.where(has_ctx, lse_ctx, float("-inf"))
    o_ctx = tl.load(o_ctx_ptr + j[:, None] * D + d[None, :], mask=valid[:, None])
    o_ctx = tl.where(has_ctx, o_ctx.to(tl.float32), 0.0)
    mx = tl.maximum(lse, lse_ctx)
    w_ctx = tl.exp(lse_ctx - mx)
    w = tl.exp(lse - mx)
    o = (o_ctx * w_ctx[:, None] + o * w[:, None]) / (w_ctx + w)[:, None]
    tl.store(
        out_ptr + tok[:, None] * stride_ot + h * stride_oh + d[None, :],
        o.to(out_ptr.dtype.element_ty),
        mask=valid[:, None],
    )


@dataclasses.dataclass
class TreeTrtllmVerify:
    """A uniform decode batch's tree verify through trtllm-gen."""

    rows: int
    block_table: torch.Tensor  # [num_reqs, max_blocks]
    prefix_lens: torch.Tensor  # [num_reqs] context lengths
    max_seq_len: int
    row_mask: torch.Tensor  # [num_reqs * rows]

    def run(
        self,
        impl: "TreeFlashInferImpl",
        layer: torch.nn.Module,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        num_reqs, rows = self.prefix_lens.shape[0], self.rows
        num_heads, num_kv_heads, dim = impl.num_heads, impl.num_kv_heads, impl.head_size
        group = num_heads // num_kv_heads
        # The rows of a kv head's queries next to each other, as its heads.
        folded = (
            query.view(num_reqs, rows, num_kv_heads, group, dim)
            .transpose(1, 2)
            .reshape(num_reqs, num_kv_heads * rows * group, dim)
        )
        folded = canonicalize_singleton_dim_strides(folded.contiguous())
        o_ctx = torch.empty_like(folded)
        lse_ctx = folded.new_empty(folded.shape[:2], dtype=torch.float32)
        k_cache, v_cache = kv_cache.split(dim, dim=-1)
        pdl = _tree_pdl_enabled()
        trtllm_batch_decode_with_kv_cache(
            query=folded,
            kv_cache=(k_cache, v_cache),
            workspace_buffer=_get_trtllm_workspace_buffer(),
            block_tables=self.block_table,
            seq_lens=self.prefix_lens,
            max_seq_len=self.max_seq_len,
            bmm1_scale=impl.scale,
            out=o_ctx,
            kv_layout="HND",
            backend="trtllm-gen",
            lse=lse_ctx,
            return_lse=True,
            multi_ctas_kv_counter_buffer=impl._multi_ctas_kv_counter_buffer,
        )
        _tree_verify_merge_kernel[(num_reqs, num_heads)](
            query,
            query.stride(0),
            query.stride(1),
            kv_cache,
            kv_cache.stride(0),
            kv_cache.stride(1),
            kv_cache.stride(2),
            self.block_table,
            self.block_table.stride(0),
            self.prefix_lens,
            self.row_mask,
            o_ctx,
            lse_ctx,
            out,
            out.stride(0),
            out.stride(1),
            impl.scale,
            R=rows,
            G=group,
            HKV=num_kv_heads,
            D=dim,
            PAGE=kv_cache.shape[2],
            BLOCK_R=max(16, triton.next_power_of_2(rows)),
            LAUNCH_PDL=pdl,
            num_warps=4,
            launch_pdl=pdl,
        )


@triton.jit
def _tree_fa2_mask_kernel(
    out_ptr,
    byte_offsets_ptr,
    kv_lens_ptr,
    qo_indptr_ptr,
    seq_lens_ptr,
    row_mask_ptr,
    BLOCK: tl.constexpr,
):
    """Packed FA2 custom mask, one byte-aligned little-endian segment per
    request over its [q_len, planned kv_len] grid: the context is visible, the
    last q_len columns follow each row's mask, and columns past the true length
    (the plan uses padded upper bounds) are masked."""
    req = tl.program_id(0)
    first = tl.load(byte_offsets_ptr + req)
    last = tl.load(byte_offsets_ptr + req + 1)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = first + offs < last
    kv_len = tl.maximum(tl.load(kv_lens_ptr + req), 1)
    q_start = tl.load(qo_indptr_ptr + req)
    q_len = tl.load(qo_indptr_ptr + req + 1) - q_start
    seq_len = tl.load(seq_lens_ptr + req)
    tail = seq_len - q_len
    acc = tl.zeros([BLOCK], dtype=tl.int32)
    for t in tl.static_range(8):
        idx = offs * 8 + t
        row = idx // kv_len
        col = idx % kv_len
        valid = mask & (row < q_len)
        row_mask = tl.load(row_mask_ptr + q_start + row, mask=valid, other=0)
        tree_bit = (row_mask >> tl.maximum(col - tail, 0)) & 1
        bit = tl.where(col < tail, 1, tl.where(col < seq_len, tree_bit, 0))
        acc |= tl.where(valid, bit, 0) << t
    tl.store(out_ptr + first + offs, acc.to(tl.uint8), mask=mask)


@triton.jit
def _copy_page_indices_kernel(
    out_ptr,
    table_ptr,
    stride_table,
    cu_num_blocks,
    seq_lens_ptr,
    page_size,
    BLOCK_SIZE: tl.constexpr,
):
    """Page indices of the planned (padded) KV lengths. Pages past a request's
    true length repeat its last page: they are masked, but their values still
    enter P @ V (as 0 * v), so they must be finite, and unallocated block table
    entries point at memory nothing wrote."""
    req = tl.program_id(0)
    row = table_ptr + req * stride_table
    start = tl.load(cu_num_blocks + req)
    num_blocks = tl.load(cu_num_blocks + req + 1) - start
    last = tl.maximum((tl.load(seq_lens_ptr + req) + page_size - 1) // page_size, 1) - 1
    offset = tl.arange(0, BLOCK_SIZE)
    for i in tl.range(0, num_blocks, BLOCK_SIZE):
        mask = i + offset < num_blocks
        src = tl.minimum(i + offset, last)
        tl.store(out_ptr + start + i + offset, tl.load(row + src, mask=mask), mask=mask)


# Attributes plan() sets that a wrapper sharing another's plan copies before
# it runs outside a graph (every group keeps its own page indices).
_PLAN_ATTRS = (
    "_backend",
    "_batch_size",
    "_block_tables",
    "_cached_kv_data_type",
    "_cached_module",
    "_cached_o_data_type",
    "_cached_q_data_type",
    "_causal",
    "_kv_lens_buffer",
    "_logits_soft_cap",
    "_max_item_len_ptr",
    "_max_kv_len",
    "_max_q_len",
    "_max_total_num_rows",
    "_num_kv_heads",
    "_num_qo_heads",
    "_plan_info",
    "_pos_encoding_mode",
    "_prefix_len_ptr",
    "_qo_indptr_last",
    "_rope_scale",
    "_rope_theta",
    "_seq_lens_kv",
    "_seq_lens_q",
    "_sm_scale",
    "_token_pos_in_items_len",
    "_token_pos_in_items_ptr",
    "_use_fp16_qk_reduction",
    "_window_left",
)


class TreeFA2Planner:
    """The tree-verify FA2 wrappers of every attention group with the same
    rows, one per (group, decode batch size). Groups differ only in their page
    indices: per step the first group to build writes the row masks and the
    packed mask and plans (when needed) into buffers every group's wrapper of
    that batch size shares; the others copy their page indices."""

    _shared: dict[tuple, "TreeFA2Planner"] = {}

    @classmethod
    def shared(
        cls, max_rows: int, max_num_tokens: int, device: torch.device
    ) -> "TreeFA2Planner":
        key = (max_rows, max_num_tokens, device)
        if key not in cls._shared:
            cls._shared[key] = cls(max_rows, max_num_tokens, device)
        return cls._shared[key]

    def __init__(self, max_rows: int, max_num_tokens: int, device: torch.device):
        assert max_rows <= 32, "a row mask is one int32"
        self.max_rows = max_rows
        self.device = device
        self.row_mask = torch.zeros(max_num_tokens, dtype=torch.int32, device=device)
        # Per batch size: the buffers its wrappers share, its first wrapper.
        self.buffers: dict[int, dict[str, torch.Tensor]] = {}
        self.first: dict[int, BatchPrefillWithPagedKVCacheWrapper] = {}
        # Per batch size, pinned plan inputs in rotation with the event of their
        # last upload: plan() uploads without blocking and the CPU runs ahead.
        self.pinned: dict[int, list[dict]] = {}
        self.num_plans = 0
        # Per batch size, the step whose row masks the trtllm path wrote.
        self.mask_step: dict[int, torch.Tensor] = {}
        # Per batch size, the last plan's key and device-side offsets.
        self.reuse: dict[int, dict] = {}
        # Per batch size, the step it last prepared (its tree_parents tensor)
        # and the wrapper that planned it.
        self.step: dict[
            int, tuple[torch.Tensor, BatchPrefillWithPagedKVCacheWrapper]
        ] = {}

    def wrapper(
        self,
        batch_size: int,
        max_pages_per_req: int,
        page_size: int,
        workspace: torch.Tensor,
        layout: str,
    ) -> BatchPrefillWithPagedKVCacheWrapper:
        """A new wrapper of one group, sharing the batch size's buffers."""
        bufs = self.buffers.get(batch_size)
        if bufs is None:
            int32 = dict(dtype=torch.int32, device=self.device)
            max_mask_bytes = cdiv(
                batch_size * self.max_rows * max_pages_per_req * page_size, 8
            )
            bufs = dict(
                qo_indptr_buf=torch.zeros(batch_size + 1, **int32),
                paged_kv_indptr_buf=torch.zeros(batch_size + 1, **int32),
                paged_kv_last_page_len_buf=torch.zeros(batch_size, **int32),
                custom_mask_buf=torch.zeros(
                    max_mask_bytes, dtype=torch.uint8, device=self.device
                ),
                mask_indptr_buf=torch.zeros(batch_size + 1, **int32),
            )
            self.buffers[batch_size] = bufs
        wrapper = BatchPrefillWithPagedKVCacheWrapper(
            workspace,
            layout,
            use_cuda_graph=True,
            backend="fa2",
            paged_kv_indices_buf=torch.zeros(
                batch_size * max_pages_per_req, dtype=torch.int32, device=self.device
            ),
            **bufs,
        )
        # The captured grid covers the most rows a verify batch can have; the
        # first plan would otherwise fix it to that plan's rows.
        wrapper._max_total_num_rows = batch_size * self.max_rows
        first = self.first.setdefault(batch_size, wrapper)
        if first is not wrapper:
            # One plan workspace per batch size.
            wrapper._int_workspace_buffer = first._int_workspace_buffer
            wrapper._pin_memory_int_workspace_buffer = (
                first._pin_memory_int_workspace_buffer
            )
        return wrapper

    def row_masks(
        self, batch_size: int, tree_parents: torch.Tensor, qo_indptr: torch.Tensor
    ) -> torch.Tensor:
        """The step's row masks, written by its first group."""
        if self.mask_step.get(batch_size) is not tree_parents:
            self._row_masks(batch_size, tree_parents, qo_indptr)
            self.mask_step[batch_size] = tree_parents
        return self.row_mask

    def _row_masks(
        self, batch_size: int, tree_parents: torch.Tensor, qo_indptr: torch.Tensor
    ) -> None:
        _tree_row_mask_kernel[(batch_size,)](
            tree_parents,
            tree_parents.stride(0),
            qo_indptr,
            self.row_mask,
            ROWS=tree_parents.shape[1],
            MAX_Q=triton.next_power_of_2(self.max_rows),
            num_warps=1,
        )

    def prepare(
        self,
        wrapper: BatchPrefillWithPagedKVCacheWrapper,
        batch_size: int,
        tree_parents: torch.Tensor,
        qo_indptr_cpu: torch.Tensor,
        kv_lens_cpu: torch.Tensor,
        qo_indptr: torch.Tensor,
        seq_lens: torch.Tensor,
        block_table: torch.Tensor,
        plan_kwargs: dict,
    ) -> None:
        """This group's page indices; for the step's first group also the row
        masks, the packed mask and a plan when a request's padded KV length or
        the query layout changed."""
        page_size = plan_kwargs["page_size"]
        step = self.step.get(batch_size)
        if step is not None and step[0] is tree_parents:
            cached = self.reuse[batch_size]
            self._copy_page_indices(wrapper, cached, block_table, seq_lens, page_size)
            primary = step[1]
            if getattr(wrapper, "_tree_synced", None) != self.num_plans:
                wrapper._tree_synced = self.num_plans
                for name in _PLAN_ATTRS:
                    if hasattr(primary, name):
                        setattr(wrapper, name, getattr(primary, name))
            return
        pad = _TREE_PLAN_PAD or page_size
        assert pad % page_size == 0
        kv_lens_np = kv_lens_cpu.numpy()
        qo_indptr_np = qo_indptr_cpu.numpy()
        padded_np = np.minimum(
            (kv_lens_np + pad - 1) // pad * pad, block_table.shape[1] * page_size
        ).astype(np.int32)
        key = (padded_np.tobytes(), qo_indptr_np.tobytes())
        cached = self.reuse.get(batch_size)
        replan = cached is None or cached["key"] != key
        if replan:
            cached = self._stage_plan(
                wrapper, batch_size, qo_indptr_np, padded_np, page_size
            )
            cached["key"] = key
            self.reuse[batch_size] = cached
        self._row_masks(batch_size, tree_parents, qo_indptr)
        self._copy_page_indices(wrapper, cached, block_table, seq_lens, page_size)
        mask_buf = self.buffers[batch_size]["custom_mask_buf"]
        block = 256
        _tree_fa2_mask_kernel[(batch_size, max(cdiv(cached["max_bytes"], block), 1))](
            mask_buf,
            cached["byte_offsets"],
            cached["kv_lens"],
            qo_indptr,
            seq_lens,
            self.row_mask,
            BLOCK=block,
        )
        if replan:
            stage = cached["stage"]
            wrapper._pin_memory_int_workspace_buffer = stage["workspace"]
            wrapper.plan(
                stage["qo_indptr"],
                stage["kv_indptr"],
                wrapper._paged_kv_indices_buf[: max(cached["total_pages"], 1)],
                stage["last_page_len"],
                packed_custom_mask=mask_buf[: cached["total_bytes"]],
                non_blocking=True,
                seq_lens=stage["kv_lens"],
                **plan_kwargs,
            )
            # plan() writes bit offsets for a packed mask, but the kernel reads
            # byte offsets of byte-aligned segments.
            wrapper._mask_indptr_buf.copy_(cached["byte_offsets"])
            stage["event"] = torch.cuda.Event()
            stage["event"].record()
            self.num_plans += 1
            wrapper._tree_synced = self.num_plans
        self.step[batch_size] = (tree_parents, wrapper)

    @staticmethod
    def _copy_page_indices(
        wrapper: BatchPrefillWithPagedKVCacheWrapper,
        cached: dict,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        page_size: int,
    ) -> None:
        _copy_page_indices_kernel[(block_table.shape[0],)](
            wrapper._paged_kv_indices_buf,
            block_table,
            block_table.stride(0),
            cached["kv_indptr"],
            seq_lens,
            page_size,
            BLOCK_SIZE=1024,
        )

    def _stage_plan(
        self,
        wrapper: BatchPrefillWithPagedKVCacheWrapper,
        batch_size: int,
        qo_indptr_np: np.ndarray,
        kv_lens_np: np.ndarray,
        page_size: int,
    ) -> dict:
        ring = self.pinned.get(batch_size)
        if ring is None:
            int32 = dict(dtype=torch.int32, pin_memory=True)
            ring = [
                dict(
                    workspace=torch.empty_like(
                        wrapper._pin_memory_int_workspace_buffer, pin_memory=True
                    ),
                    qo_indptr=torch.empty(batch_size + 1, **int32),
                    kv_indptr=torch.empty(batch_size + 1, **int32),
                    last_page_len=torch.empty(batch_size, **int32),
                    kv_lens=torch.empty(batch_size, **int32),
                    byte_offsets=torch.empty(
                        batch_size + 1, dtype=torch.int64, pin_memory=True
                    ),
                    event=None,
                )
                for _ in range(3)
            ]
            self.pinned[batch_size] = ring
        stage = ring[(self.num_plans + 1) % len(ring)]
        if stage["event"] is not None:
            stage["event"].synchronize()
        q_lens_np = np.diff(qo_indptr_np)
        num_pages_np = (kv_lens_np + page_size - 1) // page_size
        stage["qo_indptr"].numpy()[:] = qo_indptr_np
        kv_indptr_np = stage["kv_indptr"].numpy()
        kv_indptr_np[0] = 0
        np.cumsum(num_pages_np, out=kv_indptr_np[1:])
        stage["kv_lens"].numpy()[:] = kv_lens_np
        stage["last_page_len"].numpy()[:] = np.where(
            num_pages_np > 0, kv_lens_np - (num_pages_np - 1) * page_size, 0
        )
        num_bytes_np = (q_lens_np.astype(np.int64) * kv_lens_np + 7) // 8
        byte_offsets_np = stage["byte_offsets"].numpy()
        byte_offsets_np[0] = 0
        np.cumsum(num_bytes_np, out=byte_offsets_np[1:])
        return dict(
            stage=stage,
            kv_indptr=stage["kv_indptr"].to(self.device, non_blocking=True),
            byte_offsets=stage["byte_offsets"].to(self.device, non_blocking=True),
            kv_lens=stage["kv_lens"].to(self.device, non_blocking=True),
            total_bytes=int(byte_offsets_np[-1]),
            total_pages=int(kv_indptr_np[-1]),
            max_bytes=int(num_bytes_np.max()),
        )


class TreeFlashInferMetadataBuilder(FlashInferMetadataBuilder):
    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        spec = vllm_config.speculative_config
        self._tree_planner: TreeFA2Planner | None = None
        # This group's tree-verify wrapper per decode batch size.
        self._tree_wrappers: dict[int, BatchPrefillWithPagedKVCacheWrapper] = {}
        if spec is None or not spec.num_speculative_tokens:
            return
        self._tree_trtllm = (
            current_platform.is_device_capability_family(100)
            and self.window_left == -1
            and not self.logits_soft_cap
            and get_flashinfer_layout_string(self.kv_cache_layout) == "HND"
        )
        self._tree_prefix_lens = torch.zeros(
            vllm_config.scheduler_config.max_num_seqs, dtype=torch.int32, device=device
        )
        reason = self._tree_decline_reason()
        if reason is not None:
            raise ValueError(f"FlashInfer does not verify trees with {reason}")
        rows = max(spec.num_speculative_tokens + 1, self.reorder_batch_threshold)
        self._tree_planner = TreeFA2Planner.shared(
            rows, self.max_num_batched_tokens, device
        )

    def _tree_decline_reason(self) -> str | None:
        if self.has_sinks:
            return "attention sinks"
        if get_dcp_world_size_and_rank()[0] > 1:
            return "decode context parallelism"
        if self.cache_dtype != "auto":
            return f"a {self.cache_dtype} KV cache"
        if self.q_data_type_prefill != self.model_config.dtype:
            return "a quantized query"
        if self.reorder_batch_threshold > 32:
            return f"decode queries of up to {self.reorder_batch_threshold} rows"
        return None

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> FlashInferMetadata:
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)
        parents = common_attn_metadata.spec_tree_parents
        metadata.tree = None
        if (
            self._tree_planner is not None
            and parents is not None
            and common_attn_metadata.causal is True
            and metadata.num_decodes > 0
        ):
            num_decodes = metadata.num_decodes
            rows = metadata.num_decode_tokens // num_decodes
            if (
                self._tree_trtllm
                and metadata.num_prefill_tokens == 0
                and rows * num_decodes == metadata.num_decode_tokens
                and rows <= self._tree_planner.max_rows
            ):
                metadata.tree = self._build_tree_trtllm(
                    common_attn_metadata, num_decodes, rows, parents
                )
            else:
                metadata.tree = self._build_tree(
                    common_attn_metadata, num_decodes, parents
                )
        return metadata

    def _build_tree_trtllm(
        self,
        cm: CommonAttentionMetadata,
        num_decodes: int,
        rows: int,
        parents: torch.Tensor,
    ) -> TreeTrtllmVerify:
        assert self._tree_planner is not None
        prefix_lens = self._tree_prefix_lens[:num_decodes]
        torch.sub(cm.seq_lens[:num_decodes], rows, out=prefix_lens)
        prefix_lens.clamp_(min=0)
        return TreeTrtllmVerify(
            rows=rows,
            block_table=cm.block_table_tensor[:num_decodes],
            prefix_lens=prefix_lens,
            max_seq_len=cm.max_seq_len,
            row_mask=self._tree_planner.row_masks(
                num_decodes, parents, cm.query_start_loc[: num_decodes + 1]
            ),
        )

    def _build_tree(
        self,
        cm: CommonAttentionMetadata,
        num_decodes: int,
        parents: torch.Tensor,
    ) -> BatchPrefillWithPagedKVCacheWrapper:
        """The tree-verify wrapper of the decode rows, its mask and page
        indices written and, when needed, planned for this step."""
        planner = self._tree_planner
        assert planner is not None
        upper = cm.seq_lens_cpu_upper_bound
        if upper is None:
            # Capture-time dummy metadata (built outside the graph).
            with gpu_sync_allowed():
                upper = cm.seq_lens.cpu()
        block_table = cm.block_table_tensor
        wrapper = self._tree_wrappers.get(num_decodes)
        if wrapper is None:
            wrapper = planner.wrapper(
                num_decodes,
                block_table.shape[1],
                self.page_size,
                self._get_workspace_buffer(),
                get_flashinfer_layout_string(self.kv_cache_layout),
            )
            self._tree_wrappers[num_decodes] = wrapper
        # Unsliced: the step's later groups find its plan by this object.
        planner.prepare(
            wrapper,
            num_decodes,
            parents,
            cm.query_start_loc_cpu[: num_decodes + 1],
            upper[:num_decodes],
            cm.query_start_loc[: num_decodes + 1],
            cm.seq_lens[:num_decodes],
            block_table[:num_decodes],
            dict(
                num_qo_heads=self.num_qo_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim_qk=self.head_dim,
                page_size=self.page_size,
                causal=False,
                sm_scale=self.sm_scale,
                window_left=self.window_left,
                logits_soft_cap=self.logits_soft_cap,
                q_data_type=self.q_data_type_prefill,
                kv_data_type=self.kv_cache_dtype,
                o_data_type=self.model_config.dtype,
            ),
        )
        return wrapper


class TreeFlashInferImpl(FlashInferImpl):
    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: FlashInferMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tree = getattr(attn_metadata, "tree", None)
        if tree is None or attn_metadata.num_prefill_tokens > 0:
            # A mixed batch: the decode rows' causal output is replaced below.
            super().forward(
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                output_scale,
                output_block_scale,
            )
            if tree is None:
                return output
        assert output_scale is None
        num_decode_tokens = attn_metadata.num_decode_tokens
        kv = kv_cache.permute(*attn_metadata.kv_cache_layout.layer_view_order)
        if isinstance(tree, TreeTrtllmVerify):
            tree.run(
                self,
                layer,
                query[:num_decode_tokens],
                canonicalize_singleton_dim_strides(kv),
                output[:num_decode_tokens],
            )
            return output
        tree.run(
            query[:num_decode_tokens],
            kv.split(self.head_size, dim=-1),
            k_scale=layer._k_scale_float,
            v_scale=layer._v_scale_float,
            out=output[:num_decode_tokens],
        )
        return output


class TreeFlashInferBackend(FlashInferBackend):
    supports_spec_tree_verify = True

    @staticmethod
    def get_impl_cls() -> type[TreeFlashInferImpl]:
        return TreeFlashInferImpl

    @staticmethod
    def get_builder_cls() -> type[TreeFlashInferMetadataBuilder]:
        return TreeFlashInferMetadataBuilder
