# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.aiter.gemm.baseline import GemmA8W8BlockscaleBpreshuffleBaseline
from aklr.plugins.aiter.gemm.initializer import GemmA8W8BlockscaleBpreshuffleInitializer
from aklr.plugins.aiter.gemm.reference import GemmA8W8BlockscaleBpreshuffleReference

FP8 = (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
SCALE = (torch.float32, torch.float8_e8m0fnu)
OUT = (torch.bfloat16, torch.float16)

m = Axis(name="m", description="tokens")
n = Axis(name="n", description="output columns")
k = Axis(name="k", description="reduction length")
n_blocks = Axis(name="n_blocks", description="ceil(n / 128): one scale per 128 rows of WQ")
k_blocks = Axis(name="k_blocks", description="ceil(k / 128): one scale per 128 values along k")


class GemmA8W8BlockscaleBpreshuffle(Operator):
    name = "aiter.gemm_a8w8_blockscale_bpreshuffle@1.0"
    definition = Definition(
        description=(
            "out = (XQ * x_scale) @ (WQ * w_scale).T, a scale per 1 x 128 block of XQ and per"
            " 128 x 128 block of WQ; WQ is preshuffled"
        ),
        inputs={
            "XQ": Tensor(shape=(m, k), dtypes=FP8, description="activations"),
            "WQ": Tensor(
                shape=(n, k),
                dtypes=FP8,
                description="weights, shuffled by shuffle_weight(w, layout=(16, 16))",
            ),
            "x_scale": Tensor(
                shape=(m, k_blocks),
                dtypes=SCALE,
                description=(
                    "scale per 1 x 128 block of XQ, the dtype of w_scale. Its bytes are column-major,"
                    " whatever its strides: sglang passes fp32 ones as a column-major view, vLLM as a"
                    " contiguous tensor; e8m0 ones are always contiguous"
                ),
            ),
            "w_scale": Tensor(
                shape=(n_blocks, k_blocks),
                dtypes=SCALE,
                description=(
                    "scale per 128 x 128 block of WQ, the dtype of x_scale; e8m0 ones need n % 128 == 0"
                ),
            ),
            "dtype": Scalar(
                type=torch.dtype,
                values=OUT,
                description="dtype of out",
                optional=True,
                default=torch.bfloat16,
            ),
            "out": Tensor(
                shape=(m, n),
                dtypes=OUT,
                description="buffer for the result; allocated when left out",
                optional=True,
            ),
        },
        outputs={"out": Tensor(shape=(m, n), dtypes=OUT, description="(XQ * x_scale) @ (WQ * w_scale).T")},
    )

    reference = GemmA8W8BlockscaleBpreshuffleReference
    baseline = GemmA8W8BlockscaleBpreshuffleBaseline
    initializer = GemmA8W8BlockscaleBpreshuffleInitializer

    @classmethod
    def infer_outputs(cls, inputs: dict[str, Any]) -> dict[str, torch.Tensor]:
        XQ, WQ = inputs["XQ"], inputs["WQ"]
        return {"out": torch.empty(XQ.shape[0], WQ.shape[0], dtype=inputs["dtype"], device="meta")}
