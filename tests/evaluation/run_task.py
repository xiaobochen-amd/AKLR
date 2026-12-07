# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.kernel import Kernel, TaskResult
from aklr.core.operator import Operator
from aklr.evaluation.tasks import TASKS
from tests.fake_op.kernels import kernel_file, workload


def run_task(task: str, operator: type[Operator], sources: list[str], rows: int = 4) -> list[TaskResult]:
    """The task's result on each kernel in turn: kernels of these sources, for one workload of rows."""
    ids = [f"000000c{i}" for i in range(len(sources))]
    kernels = [
        Kernel.from_json(kernel_id, operator, kernel_file([workload(rows)], source))
        for kernel_id, source in zip(ids, sources, strict=True)
    ]
    results = TASKS[task].run(kernels, dict.fromkeys(ids, operator), [torch.cuda.current_device()], seeds=[0])
    return [results[kernel_id][0] for kernel_id in ids]
