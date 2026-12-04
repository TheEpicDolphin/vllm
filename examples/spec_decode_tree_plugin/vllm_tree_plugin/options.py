# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Draft tree options: plain Python, importable from configs."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

# A verify row's attention mask is one int32 of bits; the GDN tree kernels
# hold 16 rows.
MAX_TREE_ROWS = 16


@dataclass(frozen=True)
class ARTree:
    depth: int
    """Levels below the root the drafter expands."""
    topk: int
    """Children per frontier node, and frontier width."""

    @classmethod
    def from_options(
        cls, options: Mapping[str, Any], num_speculative_tokens: int
    ) -> "ARTree":
        """From `{"depth": D, "topk": W}`; `num_speculative_tokens` rows below
        the root are verified."""
        unknown = set(options) - {"depth", "topk"}
        if unknown:
            raise ValueError(f"unknown draft tree options {sorted(unknown)}")
        depth, topk = options.get("depth"), options.get("topk")
        if not isinstance(depth, int) or depth < 1:
            raise ValueError(f"a draft tree's depth is a positive int; got {depth}")
        if not isinstance(topk, int) or topk < 2:
            raise ValueError(f"a draft tree's topk is an int >= 2; got {topk}")
        tree = cls(depth, topk)
        if not 1 <= num_speculative_tokens <= tree.num_candidates:
            raise ValueError(
                f"a draft tree of depth {depth} and topk {topk} has "
                f"{tree.num_candidates} candidates; got "
                f"num_speculative_tokens={num_speculative_tokens}"
            )
        if num_speculative_tokens + 1 > MAX_TREE_ROWS:
            raise ValueError(
                f"a draft tree verifies at most {MAX_TREE_ROWS} rows; got "
                f"num_speculative_tokens={num_speculative_tokens}"
            )
        return tree

    @property
    def num_candidates(self) -> int:
        return self.topk + (self.depth - 1) * self.topk * self.topk
