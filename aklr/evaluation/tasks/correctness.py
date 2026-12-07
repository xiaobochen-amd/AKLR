# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
from collections.abc import Callable
from typing import Any

from aklr.core.kernel import Kernel, TaskResult, build
from aklr.core.operator import Operator, Tensor, Workload
from aklr.evaluation.parallel import spread
from aklr.evaluation.task import Task, by_kernel, call, inputs


class CorrectnessTask(Task):
    """The kernel against the reference on each group of inputs, and the baseline as well: a baseline that
    disagrees with the reference, or raises, is recorded and reported, someone to find out what is wrong; the
    kernel is judged all the same. Each kernel on a device of its own.
    """

    name = "correctness"

    def run(
        self,
        kernels: list[Kernel],
        operators: dict[str, type[Operator]],
        devices: list[int],
        seeds: list[int],
    ) -> dict[str, list[TaskResult]]:
        for operator in {operators[kernel.id] for kernel in kernels}:
            _check_criteria(operator)
        return by_kernel(
            self.name,
            kernels,
            spread(functools.partial(_check, operators=operators, seeds=seeds), kernels, devices),
        )


def _check_criteria(operator: type[Operator]) -> None:
    """Raises unless the reference compares the tensors the function changes, each and no other: the
    Definition's mutable ones.
    """
    definition = operator.definition
    mutable = {
        name
        for name, arg in (definition.inputs | definition.outputs).items()
        if isinstance(arg, Tensor) and arg.mutable
    }
    compared = set(operator.reference.criteria)
    if compared != mutable:
        raise ValueError(
            f"{operator.name}: the reference compares {sorted(compared)}, the mutable tensors are {sorted(mutable)}"
        )


def _check(kernel: Kernel, operators: dict[str, type[Operator]], seeds: list[int]) -> list[TaskResult]:
    operator = operators[kernel.id]
    function = build(kernel)
    return [_check_workload(operator, function, workload, seeds) for workload in kernel.workloads]


def _check_workload(
    operator: type[Operator], function: Callable[..., Any], workload: Workload, seeds: list[int]
) -> TaskResult:
    reference, baseline = operator.reference(), operator.baseline()
    failures, baseline_failures = [], []
    for i, group in enumerate(inputs(operator, workload, seeds)):
        expected = call(operator, reference.run, group)
        check = reference.check(call(operator, function, group), expected)
        failures += [f"group {i}: {name}: {failure}" for name, failure in check.failures.items()]
        try:
            baseline_check = reference.check(call(operator, baseline.run, group), expected)
        except Exception as e:  # noqa: BLE001 - the engine's own code fails here: to be looked into
            baseline_failures.append(f"group {i}: the baseline raised {type(e).__name__}: {e}")
            continue
        baseline_failures += [
            f"group {i}: the baseline's {name}: {failure}"
            for name, failure in baseline_check.failures.items()
        ]
    return TaskResult(
        task=CorrectnessTask.name,
        passed=not failures,
        baseline_passed=not baseline_failures,
        metrics={},
        reason="; ".join(failures + baseline_failures) or None,
    )
