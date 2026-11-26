# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import BF16_TOLERANCE, FP16_TOLERANCE


def unshuffle(w: torch.Tensor) -> torch.Tensor:
    """The inverse of shuffle_weight(w, layout=(16, 16)) for a one-byte dtype."""
    n, k = w.shape
    return w.view(n // 16, k // 32, 2, 16, 16).permute(0, 3, 1, 2, 4).reshape(n, k)


class GemmA8W8BlockscaleBpreshuffleReference(Reference):
    """WQ unshuffled, both operands scaled and multiplied in float32, as aiter's test does."""

    criteria = {"out": {torch.bfloat16: BF16_TOLERANCE, torch.float16: FP16_TOLERANCE}}

    def run(
        self,
        XQ: torch.Tensor,
        WQ: torch.Tensor,
        x_scale: torch.Tensor,
        w_scale: torch.Tensor,
        dtype: torch.dtype = torch.bfloat16,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        m, k = XQ.shape
        n = WQ.shape[0]
        # x_scale's bytes are column-major, whatever its strides
        x_scale = x_scale.as_strided(x_scale.shape, (1, m)).float().repeat_interleave(128, 1)[:, :k]
        w_scale = w_scale.float().repeat_interleave(128, 0).repeat_interleave(128, 1)[:n, :k]
        result = (XQ.float() * x_scale) @ (unshuffle(WQ).float() * w_scale).T
        return result.to(dtype) if out is None else out.copy_(result)
