# Tree speculative decoding plugin (example)

An out-of-tree plugin that drafts trees for MTP and EAGLE-3 on the core hooks
of vllm-project/vllm#71940. Core verifies the tree (`TreeRejectionSampler`);
this plugin supplies everything tree-shaped:

- `speculator.py`, `draft_tree.py`, `topk_logprobs.py`: `TreeEagleSpeculator`
  and `TreeMTPSpeculator`. They expand a top-k tree with the draft model, set
  `spec_tree_parents`, and commit the accepted path in `commit_spec_tree`.
- `config.py`, `options.py`: the `eagle3_tree` and `mtp_tree` methods
  (`drafts_trees = True`).
- `flashinfer_tree.py`: a `CUSTOM` attention backend that subclasses FlashInfer
  and verifies with an ancestor mask.
- `gdn.py`: a GDN layer, swapped in with `PluggableLayer.register_oot`, that
  verifies trees and commits the accepted row's recurrent and conv state.
- `commit.py`: moves the accepted path's KV to chain slots.

```bash
pip install -e .
vllm serve meta-llama/Llama-3.1-8B-Instruct --attention-backend CUSTOM \
  --speculative-config '{"method": "eagle3_tree",
    "model": "yuhuili/EAGLE3-LLaMA3.1-Instruct-8B",
    "num_speculative_tokens": 11,
    "speculator_options": {"tree": {"depth": 4, "topk": 4}}}'
```

`num_speculative_tokens` is the number of verified tree nodes after the root.
Tests: `pytest tests/` (needs a GPU).

## Servers for the PR's throughput results

Each arm of the throughput table in vllm-project/vllm#71940 ran on one GB200
node, one server per arm and concurrency `C`:

```bash
export VLLM_USE_V2_MODEL_RUNNER=1 TORCHINDUCTOR_ENABLE_PDL=1
COMMON="--dtype bfloat16 --max-model-len 16384 --max-num-batched-tokens 16384 \
  --seed 721 --no-enable-prefix-caching --gpu-memory-utilization 0.80 \
  --async-scheduling --max-num-seqs $C --reasoning-parser qwen3"

# Qwen3.8-27B with its MTP head, TP4: chain K=5, then tree depth 6, top-k 4
vllm serve Qwen/Qwen3.8-27B $COMMON --tensor-parallel-size 4 \
  --mamba-ssm-cache-dtype float32 --attention-backend FLASHINFER \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 5}'
vllm serve Qwen/Qwen3.8-27B $COMMON --tensor-parallel-size 4 \
  --mamba-ssm-cache-dtype float32 --attention-backend CUSTOM \
  --speculative-config '{"method": "mtp_tree", "num_speculative_tokens": 15,
    "speculator_options": {"tree": {"depth": 6, "topk": 4}}}'

# Qwen3-32B with an EAGLE-3 drafter, TP1: chain K=5, then trees of depth 4
# (K=11) and depth 6 (K=15), top-k 4
vllm serve Qwen/Qwen3-32B $COMMON --attention-backend FLASHINFER \
  --speculative-config '{"method": "eagle3",
    "model": "RedHatAI/Qwen3-32B-speculator.eagle3", "num_speculative_tokens": 5}'
vllm serve Qwen/Qwen3-32B $COMMON --attention-backend CUSTOM \
  --speculative-config '{"method": "eagle3_tree",
    "model": "RedHatAI/Qwen3-32B-speculator.eagle3", "num_speculative_tokens": 11,
    "speculator_options": {"tree": {"depth": 4, "topk": 4}}}'
```
