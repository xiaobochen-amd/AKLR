# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the operators of GLM-5.3's three kinds of decoder layer share. They are no operators themselves, so
they are here and not in operator.py, where every operator defined is one AKLR serves.
"""

from typing import Any

import torch

from aklr.core.operator import DistOperator
from aklr.plugins.sglang.mono_kernels.glm53.layers.reference import FP8_LINEARS, INDEX_TOPK, SHUFFLED

# a cache or a table: sglang sizes them by its server (its KV slots, index pages, context, positions), and a
# kernel reads them by address, whatever their size
SIZED_BY_SERVER = (
    "page_table",
    "kv_cache",
    "index_k_cache",
    "cos_cache",
    "sin_cache",
    "index_cos",
    "index_sin",
)


class Glm53Layer(DistOperator):
    """A layer of any of the three kinds."""

    @classmethod
    def fingerprint(cls, call: dict[str, Any]) -> tuple[Any, ...]:
        """As Operator's, a cache or a table (SIZED_BY_SERVER) by its dtype alone."""
        sized = {name: getattr(call[name], "dtype", None) for name in SIZED_BY_SERVER if name in call}
        return super().fingerprint(call | sized)

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and the fp8 linear weights are marked shuffled, as sglang's are: the reference
        reads them so.
        """
        weights = [call[f"{name}_weight"] for name in FP8_LINEARS if f"{name}_weight" in call]
        return super().supports(call) and all(getattr(weight, SHUFFLED, False) is True for weight in weights)


class Glm53SelectingLayer(Glm53Layer):
    """A layer that selects its own KV: its outputs are layer_out and topk_indices."""

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        """The outputs as meta tensors: index_topk is no input's axis, it is GLM-5.3's 2048."""
        sizes = cls.axis_sizes(call)
        return {
            "layer_out": torch.empty((sizes["rows"], sizes["d_model"]), dtype=torch.bfloat16, device="meta"),
            "topk_indices": torch.empty((sizes["rows"], INDEX_TOPK), dtype=torch.int32, device="meta"),
        }
