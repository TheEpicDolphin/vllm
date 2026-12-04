# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tree speculative decoding for vLLM, out of tree.

Registers the speculative methods `eagle3_tree` and `mtp_tree`, and the
`CUSTOM` attention backend: FlashInfer that verifies trees. Serve a tree method
with `--attention-backend CUSTOM`. The GDN layer that verifies trees replaces
vLLM's when a tree speculator is built."""


def register() -> None:
    from vllm.v1.attention.backends.registry import (
        AttentionBackendEnum,
        register_backend,
    )
    from vllm.v1.worker.gpu.spec_decode.speculator_config import (
        register_speculative_method,
    )

    register_speculative_method(
        "eagle3_tree", "vllm_tree_plugin.config.TreeEagle3SpeculatorConfig"
    )
    register_speculative_method(
        "mtp_tree", "vllm_tree_plugin.config.TreeMTPSpeculatorConfig"
    )
    register_backend(
        AttentionBackendEnum.CUSTOM,
        "vllm_tree_plugin.flashinfer_tree.TreeFlashInferBackend",
    )
