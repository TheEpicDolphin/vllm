# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tree speculators: EAGLE and MTP drafting a dynamic tree per request.

The draft prefill runs as on main, on the accepted path laid out as a chain;
the draft decode steps are replaced by one tree expansion per batch (a CUDA
graph per batch size). The verify rows and their parents reach the runner
through `spec_tree_parents`, the runner's tree rejection sampler leaves the
accepted path in `input_batch.spec_tree_path`, and it is committed to the
target's caches in `commit_spec_tree`, before the runner post-processes the
target's state, so prefix-cache saves and the next step's target forward read
a chain."""

import math
from typing import Any

import torch
from torch import nn

from vllm.compilation.cudagraph_pool import capture_pool
from vllm.config import VllmConfig, get_layers_from_vllm_config
from vllm.distributed.parallel_state import graph_capture
from vllm.logger import init_logger
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.platforms import current_platform
from vllm.triton_utils import triton
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.eagle.speculator import EagleSpeculator
from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator
from vllm_tree_plugin.commit import (
    PagedKVCommit,
    chain_rows_,
    restore_chain_positions,
)
from vllm_tree_plugin.config import tree_options
from vllm_tree_plugin.draft_tree import (
    DEPTH_DECAY,
    TreeDraftAttentionProxy,
    TreeDraftAttnMetadata,
    _tree_level_kernel,
    _tree_select_kernel,
)
from vllm_tree_plugin.topk_logprobs import topk_logprobs

logger = init_logger(__name__)


class TreeSpeculatorMixin:
    """Over a `TargetDependentARSpeculator`."""

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        from vllm_tree_plugin.gdn import register_tree_gdn

        # Before the target model is built: GDN targets verify trees with the
        # plugin's layer (no-op for targets without GDN layers).
        register_tree_gdn()
        super().__init__(vllm_config, device)  # type: ignore[call-arg]
        self.tree = tree_options(self.speculative_config)
        if self.num_speculative_steps < 2:
            raise ValueError("a draft tree needs num_speculative_tokens >= 2")
        rows = self.num_speculative_steps + 1
        self.chain_parents = torch.arange(
            -1, rows - 1, dtype=torch.int32, device=device
        )
        # Verify rows' parents by request state, read by the runner.
        self.spec_tree_parents = self.chain_parents.expand(
            self.max_num_reqs, -1
        ).contiguous()
        # The last expansion's drafts by batch row (tokens are also in
        # draft_tokens).
        self.tree_parents_out = self.spec_tree_parents.clone()
        self.tree_tokens_out = torch.zeros_like(self.spec_tree_parents)
        self.tree_root_hidden = torch.zeros_like(
            self.hidden_states[: self.max_num_reqs]
        )
        # The path when nothing was verified: every verify row is a root.
        self.root_path = torch.zeros(
            self.max_num_reqs, rows, dtype=torch.int32, device=device
        )
        self.tree_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.kv_commit: PagedKVCommit | None = None
        self.state_commits: list[Any] | None = None
        self._dummy_run = False

    # Runner hooks.

    def set_attn(self, *args, **kwargs) -> None:
        super().set_attn(*args, **kwargs)  # type: ignore[misc]
        # The draft prefill reads the accepted path as a chain. It reuses the
        # target's metadata when the draft layers have KV cache groups of their
        # own, which then never verify trees.
        draft_groups = [
            group
            for groups in self.target_attn_groups
            for group in groups
            if self.draft_attn_layer_names & set(group.layer_names)
        ]
        if not all(
            set(g.layer_names) <= self.draft_attn_layer_names for g in draft_groups
        ):
            self.can_reuse_target_attn_metadata = False
            return
        for group in draft_groups:
            for builder in group.metadata_builders:
                if hasattr(builder, "_tree_planner"):
                    builder._tree_planner = None

    def add_request(self, req_index: int, new_req_data) -> None:
        super().add_request(req_index, new_req_data)  # type: ignore[misc]
        self.spec_tree_parents[req_index] = self.chain_parents

    def load_model(self, target_model: nn.Module) -> None:
        super().load_model(target_model)  # type: ignore[misc]
        layers = get_layers_from_vllm_config(
            self.vllm_config,
            AttentionLayerBase,  # type: ignore[type-abstract]
        )
        self.tree_draft_layers = {
            name: layers[name] for name in self.draft_attn_layer_names
        }
        for layer in self.tree_draft_layers.values():
            layer.impl = TreeDraftAttentionProxy(layer.impl)
        self.target_layers = {
            name: layer
            for name, layer in layers.items()
            if name not in self.draft_attn_layer_names
        }

    def capture(self) -> None:
        # The draft prefill graphs as on main; the tree expansion in place of
        # the draft decode graphs. The draft prefill captures on the target's
        # input buffers, whose dummy batches carry chain tree parents: a
        # drafter's metadata has none (`_build_drafter_attn_metadata`).
        buffers = self.target_input_buffers
        steps, chain = self.num_speculative_steps, buffers.spec_tree_chain
        self.num_speculative_steps = 1
        buffers.spec_tree_chain = None
        try:
            super().capture()  # type: ignore[misc]
        finally:
            self.num_speculative_steps = steps
            buffers.spec_tree_chain = chain
        self._capture_tree()

    # Commit.

    def _bind_commits(self) -> None:
        caches, slot_mappings = [], []
        state_layers: dict[type, list[nn.Module]] = {}
        for gid, group in enumerate(self.kv_cache_config.kv_cache_groups):
            for name in group.layer_names:
                layer = self.target_layers.get(name)
                if layer is None:
                    continue
                if hasattr(layer, "make_tree_commit"):
                    state_layers.setdefault(type(layer), []).append(layer)
                elif isinstance(group.kv_cache_specs[name], AttentionSpec):
                    if getattr(layer, "kv_sharing_target_layer_name", None):
                        continue
                    caches.append(layer.kv_cache)
                    slot_mappings.append(self.block_tables.slot_mappings[gid])
                else:
                    raise ValueError(
                        f"no tree commit for layer {name} "
                        f"({type(group.kv_cache_specs[name]).__name__})"
                    )
        self.kv_commit = (
            PagedKVCommit(caches, slot_mappings, self.num_speculative_steps + 1)
            if caches
            else None
        )
        # Layers whose verify leaves their state to a commit.
        self.state_commits = [
            cls.make_tree_commit(layers) for cls, layers in state_layers.items()
        ]

    def commit_spec_tree(
        self, input_batch: InputBatch, num_sampled: torch.Tensor
    ) -> None:
        if self.state_commits is None:
            self._bind_commits()
        num_reqs = input_batch.num_reqs
        # The accepted path is its first num_sampled rows (none within a prefill).
        path = input_batch.spec_tree_path
        if path is None:
            if not self.state_commits:
                return
            # No drafts, hence no accept: the verify rows are the roots.
            path = self.root_path
        elif self.kv_commit is not None:
            self.kv_commit(path, num_sampled, input_batch.query_start_loc, num_reqs)
        for commit in self.state_commits:
            commit(path, num_sampled, num_reqs)

    # Draft prefill.

    def _build_drafter_attn_metadata(
        self, input_batch: InputBatch, *args, **kwargs
    ) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
        # The draft prefill reads the verify rows as a chain (see propose).
        parents = input_batch.spec_tree_parents
        input_batch.spec_tree_parents = None
        try:
            return super()._build_drafter_attn_metadata(  # type: ignore[misc]
                input_batch, *args, **kwargs
            )
        finally:
            input_batch.spec_tree_parents = parents

    @torch.inference_mode()
    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        *args,
        dummy_run: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        self._dummy_run = dummy_run
        if dummy_run:
            for commit in self.state_commits or ():
                commit.clear()
        num_reqs = input_batch.num_reqs
        path = input_batch.spec_tree_path
        if not dummy_run and path is not None:
            # The verify rows as the chain the accepted path committed.
            chain_rows_(
                [last_hidden_states, *(aux_hidden_states or ())],
                input_batch.input_ids,
                input_batch.positions,
                path,
                num_sampled,
                input_batch.query_start_loc,
                input_batch.cu_num_logits,
                num_reqs,
            )
        elif not dummy_run and input_batch.num_draft_tokens > 0:
            restore_chain_positions(
                input_batch.positions,
                input_batch.query_start_loc,
                input_batch.cu_num_logits,
                num_reqs,
                self.num_speculative_steps + 1,
            )
        return super().propose(  # type: ignore[misc]
            input_batch,
            attn_metadata,
            slot_mappings,
            last_hidden_states,
            aux_hidden_states,
            num_sampled,
            *args,
            dummy_run=dummy_run,
            **kwargs,
        )

    def sample_draft(self, hidden_states: torch.Tensor, *args, **kwargs):
        # Only the draft prefill samples: its hidden states are the roots of
        # the expansion, which drafts every token.
        num_reqs = hidden_states.shape[0]
        self.tree_root_hidden[:num_reqs] = hidden_states
        return self.tree_tokens_out[:num_reqs, 0]

    # Tree expansion.

    def _run_multi_step_decode(
        self, input_batch: InputBatch, num_rejected, num_reqs: int, *args, **kwargs
    ) -> None:
        if self._dummy_run:
            return
        graph = self.tree_graphs.get(num_reqs)
        if graph is not None:
            graph.replay()
        else:
            self._tree_expand(num_reqs)
        self.spec_tree_parents.index_copy_(
            0, input_batch.idx_mapping, self.tree_parents_out[:num_reqs]
        )

    def _tree_children(
        self, hidden_states: torch.Tensor, step: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.compute_draft_logits(hidden_states, step)
        logprobs, token_ids = topk_logprobs(logits, self.tree.topk)
        return logprobs.exp(), token_ids

    def _draft_group_id(self) -> int:
        for i, group in enumerate(self.kv_cache_config.kv_cache_groups):
            if self.draft_attn_layer_names & set(group.layer_names):
                return i
        raise ValueError("no KV cache group holds the draft attention layers")

    def _capture_tree(self) -> None:
        """One graph per batch size for the whole expansion."""
        self.tree_graphs.clear()
        gid = self._draft_group_id()
        pool = current_platform.get_global_graph_pool()
        with graph_capture(self.device) as context:
            for num_reqs in range(1, self.max_num_reqs + 1):
                self.block_tables.input_block_tables[gid][:num_reqs].zero_()
                self.input_buffers.positions[:num_reqs].zero_()
                self._tree_expand(num_reqs)
                graph = torch.cuda.CUDAGraph()
                with (
                    capture_pool(pool, self.vllm_config) as graph_pool,
                    torch.cuda.graph(graph, graph_pool, stream=context.stream),
                ):
                    self._tree_expand(num_reqs)
                self.tree_graphs[num_reqs] = graph
        logger.info("Captured %d draft tree graphs.", len(self.tree_graphs))

    def _tree_pool(self) -> dict[str, torch.Tensor]:
        """Persistent expansion state per batch row: the candidate pool
        (scores, tokens, parent candidates), the frontier and its ancestor
        slots."""
        if not hasattr(self, "_tree_pool_bufs"):
            k, n = self.tree.topk, self.max_num_reqs
            cands = self.tree.num_candidates
            f32 = dict(dtype=torch.float32, device=self.device)
            i32 = dict(dtype=torch.int32, device=self.device)
            parents = torch.empty(n, cands, **i32)
            parents[:, :k] = -1
            self._tree_pool_bufs = dict(
                scores=torch.zeros(n, cands, **f32),
                tokens=torch.zeros(n, cands, dtype=torch.int64, device=self.device),
                parents=parents,
                front_score=torch.zeros(n, k, **f32),
                front_cand=torch.zeros(n, k, **i32),
                root_cand=torch.arange(k, **i32).expand(n, -1).contiguous(),
                anc_slot=torch.zeros(
                    n, k, triton.next_power_of_2(self.tree.depth), **i32
                ),
            )
        return self._tree_pool_bufs

    def _tree_expand(self, num_reqs: int) -> None:
        """Graph-capturable: reads only persistent buffers (root hidden
        states, root positions, block table)."""
        topk, depth = self.tree.topk, self.tree.depth
        num_select = self.num_speculative_steps
        pool = self._tree_pool()
        num_cands = pool["scores"].shape[1]

        root_pos = self.input_buffers.positions[:num_reqs].clone()
        # Node positions stay in range, as the chain decode clamps them.
        node_base = torch.minimum(
            root_pos, (self.max_model_len_gpu - 1 - depth).to(root_pos.dtype)
        )
        root_next_hidden = self.hidden_states[:num_reqs].clone()
        score, tok = self._tree_children(self.tree_root_hidden[:num_reqs], 0)
        pool["scores"][:num_reqs, :topk] = score
        pool["tokens"][:num_reqs, :topk] = tok
        pool["front_score"][:num_reqs] = score
        pool["front_cand"][:num_reqs] = pool["root_cand"][:num_reqs]
        num_rows = num_reqs * topk
        self.input_buffers.input_ids[:num_rows].view(num_reqs, topk).copy_(tok)
        self.hidden_states[:num_rows].view(num_reqs, topk, -1).copy_(
            root_next_hidden[:, None].expand(-1, topk, -1)
        )
        self.input_buffers.positions[:num_rows].view(num_reqs, topk).copy_(
            (node_base + 1)[:, None].expand(-1, topk)
        )

        gid = self._draft_group_id()
        block_table = self.block_tables.input_block_tables[gid][:num_reqs]
        block_size = self.block_tables.block_sizes[gid]
        anc_slot = pool["anc_slot"][:num_reqs]
        metas: dict[str, TreeDraftAttnMetadata] = {}
        seq_lens = root_pos + 1
        for name, layer in self.tree_draft_layers.items():
            window = layer.impl.sliding_window[0]
            max_prefix_len = self.max_model_len
            prefix_start = torch.zeros_like(seq_lens)
            if window >= 0:
                max_prefix_len = min(max_prefix_len, window + 1)
                prefix_start = (seq_lens - max_prefix_len).clamp(min=0)
            cache = layer.kv_cache
            assert cache.dim() == 4, "expects a [blocks, heads, tokens, 2 * D] cache"
            anc_shape = (num_reqs, depth, topk, cache.shape[1], cache.shape[3] // 2)
            metas[name] = TreeDraftAttnMetadata(
                kv_cache=cache,
                block_table=block_table,
                block_size=block_size,
                prefix_start=prefix_start,
                prefix_len=(seq_lens - prefix_start).to(torch.int32),
                max_prefix_len=max_prefix_len,
                anc_k=cache.new_empty(anc_shape),
                anc_v=cache.new_empty(anc_shape),
                anc_slot=anc_slot,
            )

        for level in range(1, depth):
            for m in metas.values():
                m.depth = level - 1
            last_hidden, hidden = self._run_model(
                num_rows, metas, {}, num_tokens_across_dp=None
            )
            child_p, child_tok = self._tree_children(last_hidden[:num_rows], level)
            _tree_level_kernel[(num_reqs,)](
                child_p,
                child_tok,
                pool["front_score"],
                pool["front_cand"],
                anc_slot,
                pool["scores"],
                pool["tokens"],
                pool["parents"],
                num_cands,
                self.input_buffers.input_ids,
                self.input_buffers.positions,
                node_base,
                hidden,
                hidden.stride(0),
                self.hidden_states,
                self.hidden_states.stride(0),
                hidden.shape[-1],
                topk + (level - 1) * topk * topk,
                level,
                TOPK=topk,
                MAX_DEPTH=anc_slot.shape[-1],
                NEXT=level + 1 < depth,
                BLOCK_H=1024,
            )

        _tree_select_kernel[(num_reqs,)](
            pool["scores"],
            pool["tokens"],
            pool["parents"],
            num_cands,
            self.draft_tokens,
            self.draft_tokens.stride(0),
            self.tree_tokens_out,
            self.tree_parents_out,
            self.tree_parents_out.stride(0),
            num_select,
            math.log2(DEPTH_DECAY),
            TOPK=topk,
            CANDS=triton.next_power_of_2(num_cands),
            SELECT=triton.next_power_of_2(num_select),
        )


class TreeEagleSpeculator(TreeSpeculatorMixin, EagleSpeculator):
    pass


class TreeMTPSpeculator(TreeSpeculatorMixin, MTPSpeculator):
    pass
