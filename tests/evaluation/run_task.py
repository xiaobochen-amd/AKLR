# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
from collections.abc import Callable
from typing import Any

import torch

from aklr.core.kernel import Kernel, TaskResult
from aklr.core.operator import Operator
from aklr.evaluation.processes import TIMEOUT_S, Processes
from aklr.evaluation.runner import evaluate_kernel
from aklr.evaluation.tasks import TASKS
from tests.fake_op.kernels import kernel_file, workload


def run_task(task: str, operator: type[Operator], sources: list[str], rows: int = 4) -> list[TaskResult]:
    """The task's result on each kernel in turn: kernels of these sources, for one workload of rows."""
    kernels = [
        Kernel.from_json(f"000000c{i}", operator, kernel_file([workload(rows)], source))
        for i, source in enumerate(sources)
    ]
    device = torch.cuda.current_device()
    return [
        evaluate_kernel(kernel, operator, [TASKS[task]], [device], seeds=[0])[0].tasks[0]
        for kernel in kernels
    ]


def run_group(
    fn: Callable[[Any], Any], item: Any, devices: list[int], timeout: float = TIMEOUT_S, group: bool = True
) -> list[Any] | Exception:
    """fn(item) in a new process on each of devices at once, one torch.distributed group unless group is
    False: what each returned, or the exception that stands for them.
    """
    processes = Processes(devices, group)
    try:
        return processes.call(functools.partial(fn, item), timeout)
    finally:
        processes.close()
