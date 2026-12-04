# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Speculator configs of the tree methods. Imported in every vLLM process, so
it must not import the speculator."""

from typing import TYPE_CHECKING, Any

from vllm.v1.worker.gpu.spec_decode.eagle.config import Eagle3SpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.mtp.config import MTPSpeculatorConfig

from vllm_tree_plugin.options import ARTree

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig


def tree_options(spec: "SpeculativeConfig") -> ARTree:
    options = dict(spec.speculator_options or {})
    tree = options.pop("tree", None)
    if options:
        raise ValueError(f"unknown speculator_options {sorted(options)}")
    if tree is None:
        raise ValueError('tree methods need speculator_options {"tree": {...}}')
    return ARTree.from_options(tree, spec.num_speculative_tokens)


def check_tree_support(spec: "SpeculativeConfig") -> None:
    """What the tree speculators do not support: greedy drafts and a fixed
    number of verify rows only."""
    tree_options(spec)
    if spec.enable_adaptive_verification:
        raise ValueError("draft trees do not support adaptive verification")
    if spec.draft_sample_method == "probabilistic":
        raise ValueError("draft trees draft greedily")
    if spec.uses_dynamic_speculative_decoding():
        raise ValueError("draft trees do not support dynamic speculative decoding")
    if spec.use_local_argmax_reduction:
        raise ValueError("draft trees need the full draft logits")


class TreeConfigMixin:
    drafts_trees = True
    supports_watermarking = False
    supports_pcp = False

    @classmethod
    def apply_options(cls, spec: "SpeculativeConfig") -> None:
        super().apply_options(spec)  # type: ignore[misc]
        check_tree_support(spec)

    def hash_factors(self) -> list[Any]:
        tree = tree_options(self.spec_config)  # type: ignore[attr-defined]
        return [*super().hash_factors(), tree.depth, tree.topk]  # type: ignore[misc]


class TreeEagle3SpeculatorConfig(TreeConfigMixin, Eagle3SpeculatorConfig):
    speculator_class = "vllm_tree_plugin.speculator.TreeEagleSpeculator"
    supported_options = Eagle3SpeculatorConfig.supported_options | {
        "speculator_options"
    }


class TreeMTPSpeculatorConfig(TreeConfigMixin, MTPSpeculatorConfig):
    speculator_class = "vllm_tree_plugin.speculator.TreeMTPSpeculator"
    supported_options = MTPSpeculatorConfig.supported_options | {"speculator_options"}

    @classmethod
    def specialize(cls, spec: "SpeculativeConfig") -> type:
        if spec.use_multi_module_mtp():
            raise ValueError("draft trees do not support multi-module MTP")
        return cls
