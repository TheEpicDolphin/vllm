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
