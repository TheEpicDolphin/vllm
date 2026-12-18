# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kernels of the tree plugin against chains: the KV and GDN commits, and
the GDN tree verify. Needs a GPU."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from vllm_tree_plugin.commit import (
    PagedKVCommit,
    chain_rows_,
    gather_path_rows_,
    restore_chain_positions,
)
from vllm_tree_plugin.gdn import (
    GDNTreeCommit,
    GDNTreeStash,
    gdn_tree_prep,
    gdn_tree_recurrent,
    tree_conv,
)

from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
from vllm.third_party.flash_linear_attention.ops.fused_sigmoid_gating import (
    fused_sigmoid_gating_delta_rule_update,
)

DEVICE = "cuda"
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

# Root, a 3-deep chain, a sibling of row 1 with one child, a sibling of row 2.
PARENTS = [-1, 0, 1, 2, 0, 4, 1]


def _path_to(parents: list[int], row: int) -> list[int]:
    path = [row]
    while parents[path[-1]] >= 0:
        path.append(parents[path[-1]])
    return path[::-1]


def _i32(x) -> torch.Tensor:
    return torch.tensor(x, dtype=torch.int32, device=DEVICE)


def test_paged_kv_commit_moves_the_path_to_chain_slots():
    """Through the slot mapping the verify wrote: KV of path row path[j] lands
    in row j's slot; rows off the path stay."""
    num_blocks, heads, block_size, dim = 8, 2, 4, 16
    cache = torch.randn(num_blocks, heads, block_size, dim, device=DEVICE).half()
    before = cache.clone()
    context, rows = 5, 7
    table = [3, 1, 6, 0]
    slots = torch.tensor(
        [
            table[p // block_size] * block_size + p % block_size
            for p in range(context, context + rows)
        ],
        device=DEVICE,
    )
    commit = PagedKVCommit([cache], [slots], rows)
    path = _i32([[0, 4, 5, 3, 4, 5, 6]])
    commit(path, _i32([3]), _i32([0, rows]), 1)

    def at(c, row):
        slot = slots[row].item()
        return c[slot // block_size, :, slot % block_size]

    for j, src in enumerate([0, 4, 5]):
        torch.testing.assert_close(at(cache, j), at(before, src))
    for row in range(3, rows):
        torch.testing.assert_close(at(cache, row), at(before, row))


def test_gather_path_rows_and_chain_positions():
    x = torch.arange(14, device=DEVICE, dtype=torch.float32)[:, None].repeat(1, 3)
    path = _i32([[0, 4, 5, 3, 4, 5, 6], [0, 1, 2, 3, 4, 5, 6]])
    gather_path_rows_([x], path, _i32([3, 4]), _i32([0, 7, 14]), 2)
    assert x[:, 0].tolist() == [0, 4, 5, 3, 4, 5, 6, *range(7, 14)]
    # Tree positions back to a chain; the prefill (1 logit) is untouched.
    pos = torch.tensor([10, 11, 11, 12, 0, 1, 2], device=DEVICE)
    restore_chain_positions(pos, _i32([0, 4, 7]), _i32([0, 4, 5]), 2, 4)
    assert pos.tolist() == [10, 11, 12, 13, 0, 1, 2]


def test_chain_rows_fuses_the_gathers_and_positions():
    path = _i32([[0, 4, 5, 3, 4, 5, 6], [0, 1, 2, 3, 4, 5, 6], [0, 2, 3, 3, 4, 5, 6]])
    path_len, qsl = _i32([3, 4, 3]), _i32([0, 7, 14, 21])
    cu_num_logits = _i32([0, 7, 14, 21])
    hs = [torch.randn(21, 2000, device=DEVICE).bfloat16() for _ in range(2)]
    ids = torch.arange(100, 121, device=DEVICE, dtype=torch.int32)
    pos = torch.tensor([5, 6, 7, 6, 6, 7, 7] * 3, device=DEVICE)
    ref = [t.clone() for t in (*hs, ids, pos)]
    restore_chain_positions(ref[3], qsl, cu_num_logits, 3, 7)
    gather_path_rows_(ref[:2], path, path_len, qsl, 3)
    gather_path_rows_([ref[2].view(torch.float32)], path, path_len, qsl, 3)
    chain_rows_(hs, ids, pos, path, path_len, qsl, cu_num_logits, 3)
    for got, want in zip((*hs, ids, pos), ref):
        assert torch.equal(got, want)


def _gdn_inputs(num_rows: int, seed: int = 0):
    gen = torch.Generator(device=DEVICE).manual_seed(seed)

    def rand(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, generator=gen, device=DEVICE).to(dtype)

    heads, v_heads, k_dim, v_dim = 2, 4, 32, 64
    return dict(
        q=rand(1, num_rows, heads, k_dim),
        k=rand(1, num_rows, heads, k_dim),
        v=rand(1, num_rows, v_heads, v_dim),
        a=rand(num_rows, v_heads),
        b=rand(num_rows, v_heads),
        A_log=rand(v_heads, dtype=torch.float32),
        dt_bias=rand(v_heads, dtype=torch.float32),
        h0=rand(1, v_heads, v_dim, k_dim, dtype=torch.float32),
    )


@pytest.mark.parametrize("prefix_caching", [True, False])
@pytest.mark.parametrize("batch_row", [0, 1])
@pytest.mark.parametrize("num_accepted", [1, 3])
def test_gdn_tree_matches_the_chain_and_commits_in_chain_order(
    num_accepted: int, batch_row: int, prefix_caching: bool
):
    """Each tree row's conv and recurrent outputs equal a chain verify of its
    root path. Committing a path ending at a row leaves the states and conv
    windows a chain verify of that path leaves at state slot and window offset
    `d`: at every depth `d` with prefix caching, which may save any, else at
    the last, which the next step reads."""
    rows, width, dim = len(PARENTS), 4, 48
    gen = torch.Generator(device=DEVICE).manual_seed(1)
    x = torch.randn(rows, dim, generator=gen, device=DEVICE).bfloat16()
    weight = torch.randn(dim, width, generator=gen, device=DEVICE).bfloat16()
    bias = torch.randn(dim, generator=gen, device=DEVICE).bfloat16()
    state_len = width - 1 + rows - 1
    conv0 = torch.randn(4, dim, state_len, generator=gen, device=DEVICE).bfloat16()
    acc = _i32([num_accepted])
    qsl = _i32([0, rows])
    # The request's spec slots; column 0 is its conv line.
    slots = torch.arange(1, rows + 1, dtype=torch.int32, device=DEVICE)[None]
    line = slots[0, 0].item()

    # Per batch row parents, the request sitting at batch_row.
    by_batch_row = torch.full((2, rows), -1, dtype=torch.int32, device=DEVICE)
    by_batch_row[batch_row] = _i32(PARENTS)
    spec_rows = torch.tensor([batch_row], device=DEVICE)
    parents = torch.empty(1, rows, dtype=torch.int32, device=DEVICE)
    sources = torch.empty(rows, width, dtype=torch.int64, device=DEVICE)
    gdn_tree_prep(by_batch_row, spec_rows, qsl, parents, sources)
    assert parents[0].tolist() == PARENTS
    conv = conv0.clone()
    q_dim = k_dim = 16
    flat = tree_conv(
        x,
        conv,
        slots[:, 0],
        acc,
        weight,
        bias,
        "silu",
        sources,
        qsl,
        rows,
        q_dim,
        k_dim,
    )
    out = torch.cat(
        [
            flat[: rows * q_dim].view(rows, q_dim),
            flat[rows * q_dim : rows * (q_dim + k_dim)].view(rows, k_dim),
            flat[rows * (q_dim + k_dim) :].view(rows, -1),
        ],
        dim=1,
    )

    g = _gdn_inputs(rows)
    ssm = torch.zeros(rows + 2, *g["h0"].shape[1:], device=DEVICE)
    ssm[slots[0, num_accepted - 1]] = g["h0"][0]
    k_heads, v_heads, k_dim_, v_dim = (
        g["k"].shape[2],
        g["v"].shape[2],
        g["k"].shape[3],
        g["v"].shape[3],
    )
    stash = GDNTreeStash(2, rows, k_heads, v_heads, k_dim_, v_dim, DEVICE)
    o_tree = gdn_tree_recurrent(
        g["q"],
        g["k"],
        g["v"],
        g["a"],
        g["b"],
        g["A_log"],
        g["dt_bias"],
        ssm,
        qsl,
        slots,
        acc,
        parents,
        stash,
        spec_rows,
    )
    # The fused RMSNormGated epilogue, written to a given buffer.
    zgen = torch.Generator(device=DEVICE).manual_seed(2)
    z = torch.randn(o_tree.shape[1:], generator=zgen, device=DEVICE).bfloat16()
    norm_w = torch.rand(v_dim, generator=zgen, device=DEVICE) + 0.5
    gated = torch.empty_like(z)
    gdn_tree_recurrent(
        g["q"],
        g["k"],
        g["v"],
        g["a"],
        g["b"],
        g["A_log"],
        g["dt_bias"],
        ssm,
        qsl,
        slots,
        acc,
        parents,
        stash,
        spec_rows,
        gate=(z, norm_w, 1e-6, "silu"),
        out=gated,
    )
    o = o_tree[0].float()
    o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-6) * norm_w
    torch.testing.assert_close(
        gated.float(), o * F.silu(z.float()), atol=3e-2, rtol=3e-2
    )
    assert stash.h0_slot.tolist()[1 - batch_row] == 0
    layer = SimpleNamespace(
        kv_cache=(None, ssm),
        conv_state_view=lambda: conv,
        tree_stash=stash,
        conv_width=width,
        cache_config=SimpleNamespace(enable_prefix_caching=prefix_caching),
    )
    commit = GDNTreeCommit([layer])
    verified = ssm.clone(), conv.clone(), stash.h0_slot.clone()

    for row in range(rows):
        path = _path_to(PARENTS, row)
        n = len(path)
        idx = torch.tensor(path, device=DEVICE)
        chain_conv = conv0.clone()
        chain_out = causal_conv1d_update(
            x[idx].clone(),
            chain_conv,
            weight,
            bias,
            "silu",
            conv_state_indices=slots[:, 0],
            num_accepted_tokens=acc,
            query_start_loc=_i32([0, n]),
            max_query_len=n,
            validate_data=False,
        )
        torch.testing.assert_close(out[idx], chain_out, atol=2e-2, rtol=2e-2)

        chain_ssm = torch.zeros_like(ssm)
        chain_ssm[slots[0, num_accepted - 1]] = g["h0"][0]
        o_chain, _ = fused_sigmoid_gating_delta_rule_update(
            A_log=g["A_log"],
            a=g["a"][idx],
            b=g["b"][idx],
            dt_bias=g["dt_bias"],
            q=g["q"][:, idx],
            k=g["k"][:, idx],
            v=g["v"][:, idx],
            initial_state=chain_ssm,
            inplace_final_state=True,
            cu_seqlens=_i32([0, n]),
            ssm_state_indices=slots.clone(),
            num_accepted_tokens=acc,
            use_qk_l2norm_in_kernel=True,
        )
        torch.testing.assert_close(o_tree[:, idx], o_chain, atol=2e-2, rtol=2e-2)

        # Verify wrote no state: commit a path ending at this row.
        ssm.copy_(verified[0])
        conv.copy_(verified[1])
        stash.h0_slot.copy_(verified[2])
        commit_path = torch.zeros(2, rows, dtype=torch.int32, device=DEVICE)
        commit_path[batch_row] = torch.arange(rows, device=DEVICE)
        commit_path[batch_row, :n] = idx.int()
        path_len = torch.ones(2, dtype=torch.int32, device=DEVICE)
        path_len[batch_row] = n
        commit(commit_path, path_len, 2)
        assert stash.h0_slot.eq(0).all()
        for d in range(n):
            if prefix_caching or d == n - 1:
                torch.testing.assert_close(
                    ssm[slots[0, d]], chain_ssm[slots[0, d]], atol=1e-4, rtol=1e-4
                )
            torch.testing.assert_close(
                conv[line, :, d : d + width - 1],
                chain_conv[line, :, d : d + width - 1],
            )


def test_tree_fa2_verify_sees_context_and_ancestors():
    """Each verify row attends to its request's context, its ancestors and
    itself, for two KV cache groups sharing the step's plan (the second takes
    it over and only writes its own page indices)."""
    from vllm_tree_plugin.flashinfer_tree import TreeFA2Planner

    gen = torch.Generator(device=DEVICE).manual_seed(2)
    rows, page, heads, kv_heads, dim = len(PARENTS), 16, 8, 2, 128
    trees = [PARENTS, list(range(-1, rows - 1)), [-1, 0, 0, 1, 1, 2, 3]]
    contexts = [5, 37, 64]
    batch = len(trees)
    seq_lens_cpu = torch.tensor([c + rows for c in contexts], dtype=torch.int32)
    pages_per_req = 6
    qo_cpu = torch.arange(0, (batch + 1) * rows, rows, dtype=torch.int32)
    parents = _i32(trees)
    planner = TreeFA2Planner(rows, 1024, torch.device(DEVICE))
    workspace = torch.empty(128 << 20, dtype=torch.uint8, device=DEVICE)
    plan_kwargs = dict(
        num_qo_heads=heads,
        num_kv_heads=kv_heads,
        head_dim_qk=dim,
        page_size=page,
        causal=False,
        sm_scale=dim**-0.5,
        window_left=-1,
        logits_soft_cap=None,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
        o_data_type=torch.bfloat16,
    )

    def rand(*shape):
        return torch.randn(*shape, generator=gen, device=DEVICE).bfloat16()

    groups = []
    for _ in range(2):
        num_pages = batch * pages_per_req + 3
        perm = torch.randperm(num_pages, generator=gen, device=DEVICE)
        table = perm[: batch * pages_per_req].view(batch, -1).int().contiguous()
        k, v = (
            rand(num_pages, page, kv_heads, dim),
            rand(num_pages, page, kv_heads, dim),
        )
        wrapper = planner.wrapper(batch, pages_per_req, page, workspace, "NHD")
        planner.prepare(
            wrapper,
            batch,
            parents,
            qo_cpu,
            seq_lens_cpu,
            qo_cpu.to(DEVICE),
            seq_lens_cpu.to(DEVICE),
            table,
            plan_kwargs,
        )
        groups.append((wrapper, table, k, v))

    q = rand(batch * rows, heads, dim)
    for wrapper, table, k, v in groups:
        out = torch.empty_like(q)
        wrapper.run(q, (k, v), k_scale=1.0, v_scale=1.0, out=out)
        for b, tree in enumerate(trees):
            n = contexts[b] + rows
            tok = torch.arange(n, device=DEVICE)
            slots = table[b, tok // page].long() * page + tok % page
            kb = k.view(-1, kv_heads, dim)[slots].float()
            vb = v.view(-1, kv_heads, dim)[slots].float()
            for j in range(rows):
                seen = torch.zeros(n, dtype=torch.bool, device=DEVICE)
                seen[: contexts[b]] = True
                seen[[contexts[b] + a for a in _path_to(tree, j)]] = True
                qj = q[b * rows + j].float().view(kv_heads, heads // kv_heads, dim)
                s = torch.einsum("hgd,nhd->hgn", qj, kb) * dim**-0.5
                s = s.masked_fill(~seen, float("-inf"))
                ref = torch.einsum("hgn,nhd->hgd", s.softmax(-1), vb)
                torch.testing.assert_close(
                    out[b * rows + j].float(),
                    ref.reshape(heads, dim),
                    atol=2e-2,
                    rtol=2e-2,
                )
