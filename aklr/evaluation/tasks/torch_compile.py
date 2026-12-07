# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
from collections.abc import Callable
from typing import Any

import torch

from aklr.core.kernel import Kernel, TaskResult, build
from aklr.core.operator import Operator, Workload
from aklr.core.runtime import custom_op
from aklr.evaluation.parallel import spread
from aklr.evaluation.task import Task, by_kernel, call, inputs


class TorchCompileTask(Task):
    """The kernel called from code torch.compile compiled, as vLLM's is. Its function is made a torch custom
    op as the runtime makes the operator's (custom_op), the compiler learning its outputs from
    Operator.infer_outputs; a function calling it is compiled whole and run on each group of inputs, and
    the result judged by the reference. So a kernel fails whose outputs are not what infer_outputs gives, or
    that is wrong when called so. The function is compiled anew for each group: the compiler gives up on
    one it has compiled for too many kinds of call. An operator the runtime makes no custom op of passes:
    compiled code runs the engine's own there. Each kernel on a device of its own.
    """

    name = "torch_compile"

    def run(
        self,
        kernels: list[Kernel],
        operators: dict[str, type[Operator]],
        devices: list[int],
        seeds: list[int],
    ) -> dict[str, list[TaskResult]]:
        return by_kernel(
            self.name,
            kernels,
            spread(functools.partial(_check, operators=operators, seeds=seeds), kernels, devices),
        )


def _check(kernel: Kernel, operators: dict[str, type[Operator]], seeds: list[int]) -> list[TaskResult]:
    operator = operators[kernel.id]
    function = build(kernel)
    try:
        op = custom_op(operator, function, f"{operator.name}_{kernel.id}")
    except NotImplementedError:  # an operator the runtime refuses to make one of
        op = None
    if op is None:
        return [TaskResult(task=TorchCompileTask.name, passed=True, metrics={})] * len(kernel.workloads)
    return [_check_workload(operator, op, workload, seeds) for workload in kernel.workloads]


def _check_workload(
    operator: type[Operator], op: Callable[..., Any], workload: Workload, seeds: list[int]
) -> TaskResult:
    reference = operator.reference()
    failures = []
    for i, group in enumerate(inputs(operator, workload, seeds)):
        torch.compiler.reset()
        compiled = torch.compile(lambda **kwargs: op(**kwargs), fullgraph=True)  # no break around the op
        try:
            check = reference.check(call(operator, compiled, group), call(operator, reference.run, group))
            failures += [f"group {i}: {name}: {failure}" for name, failure in check.failures.items()]
        except Exception as e:  # noqa: BLE001 - a kernel that cannot be compiled around fails the group
            failures.append(f"group {i}: {type(e).__name__}: {str(e)[:500]}")  # the compiler's run to pages
    return TaskResult(
        task=TorchCompileTask.name, passed=not failures, metrics={}, reason="; ".join(failures) or None
    )
