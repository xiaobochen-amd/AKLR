# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A made-up operator several GPUs compute together, for the tests: y = the sum of every GPU's x."""

import torch
import torch.distributed as dist

from aklr.core.operator import Axis, Baseline, Definition, DistOperator, Initializer, Reference, Tensor
from aklr.core.operator.criteria import FP32_TOLERANCE

F32 = (torch.float32,)
m = Axis(name="m", description="rows")
k = Axis(name="k", description="columns")


class AllSumReference(Reference):
    """Every GPU's x gathered here and summed in the order of the ranks."""

    criteria = {"y": {torch.float32: FP32_TOLERANCE}}

    def run(self, x):
        if not dist.is_initialized():
            return x.clone()
        parts = [torch.empty_like(x) for _ in range(dist.get_world_size())]
        dist.all_gather(parts, x)
        return torch.stack(parts).sum(dim=0)


class AllSumBaseline(Baseline):
    """torch.distributed's all_reduce, 3 times the work it need be, so a kernel can be faster."""

    def run(self, x):
        for _ in range(3):
            y = x.clone()
            if dist.is_initialized():
                dist.all_reduce(y)
        return y


class AllSumInitializer(Initializer):
    """Each rank its own x: the seed, and the rank."""

    def generate(self, workload, seed):
        return super().generate(workload, seed + (dist.get_rank() if dist.is_initialized() else 0))


class AllSum(DistOperator):
    name = "fake.all_sum@1"
    requires: dict[str, str] = {}
    definition = Definition(
        description="y = the sum of x over the GPUs computing the call",
        inputs={"x": Tensor(shape=(m, k), dtypes=F32, description="this GPU's x")},
        outputs={"y": Tensor(shape=(m, k), dtypes=F32, description="the sum", mutable=True)},
    )
    reference = AllSumReference
    baseline = AllSumBaseline
    initializer = AllSumInitializer
