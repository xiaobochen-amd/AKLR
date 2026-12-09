# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import copy
import dataclasses
import functools
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, ClassVar

from aklr.core.kernel import Kernel, TaskResult
from aklr.core.operator import DistOperator, FixedValue, Operator, Workload
from aklr.evaluation.processes import run_each, run_group


class Task(ABC):
    """One check, minding only itself: which kernels it is given is the runner's to decide, how they share
    the devices its own.
    """

    name: ClassVar[str]
    needs_gpu: ClassVar[bool] = True  # False for a task that runs no kernel

    @abstractmethod
    def run(
        self,
        kernels: list[Kernel],
        operators: dict[str, type[Operator]],
        devices: list[int],
        seeds: list[int],
    ) -> dict[str, list[TaskResult]]:
        """A result per workload of each kernel, by the kernel's id. operators has each kernel's, by its
        id; seeds make the inputs, a group or more each.
        """


def for_each_kernel(
    task: str,
    fn: Callable[[Kernel], list[TaskResult]],
    kernels: list[Kernel],
    operators: dict[str, type[Operator]],
    devices: list[int],
) -> dict[str, list[TaskResult]]:
    """fn(kernel), a result per workload, for each kernel, by its id. A kernel of an operator one GPU computes
    runs in a new process on one of devices, as many at once as there are devices. Those of a DistOperator
    go after, one at a time: each may take every device. What a process raises fails the workloads it ran.
    """
    alone = [kernel for kernel in kernels if not issubclass(operators[kernel.id], DistOperator)]
    results = {}
    for kernel, outcome in zip(alone, run_each(fn, alone, devices), strict=True):
        results[kernel.id] = _failed(task, outcome, kernel) if isinstance(outcome, Exception) else outcome
    for kernel in kernels:
        operator = operators[kernel.id]
        if issubclass(operator, DistOperator):
            results[kernel.id] = _in_groups(task, fn, kernel, operator, devices)
    return results


def devices_needed(kernel: Kernel, operator: type[Operator]) -> int:
    """How many devices the kernel takes at once: of a DistOperator, the most ranks of its workloads."""
    return max(map(_ranks, kernel.workloads)) if issubclass(operator, DistOperator) else 1


def _in_groups(
    task: str,
    fn: Callable[[Kernel], list[TaskResult]],
    kernel: Kernel,
    operator: type[DistOperator],
    devices: list[int],
) -> list[TaskResult]:
    """fn's results for a kernel of a DistOperator. Its workloads of one number of ranks run together, fn in a
    process on each of that many devices, in what the operator sets up; a workload's result is its ranks'
    merged.
    """
    results: dict[int, TaskResult] = {}  # by the workload's place in the kernel
    for ranks in dict.fromkeys(map(_ranks, kernel.workloads)):
        places = [i for i, workload in enumerate(kernel.workloads) if _ranks(workload) == ranks]
        part = dataclasses.replace(kernel, workloads=tuple(kernel.workloads[i] for i in places))
        outcome = run_group(functools.partial(_in_rank, fn, operator), part, devices[:ranks])
        if isinstance(outcome, Exception):
            results |= dict(zip(places, _failed(task, outcome, part), strict=True))
        else:
            results |= dict(zip(places, map(_merged, zip(*outcome, strict=True)), strict=True))
    return [results[i] for i in range(len(kernel.workloads))]


def _in_rank(
    fn: Callable[[Kernel], list[TaskResult]], operator: type[DistOperator], kernel: Kernel
) -> list[TaskResult]:
    """fn(kernel) in a rank's process, between the setup and the teardown of the operator's reference and
    of its baseline. Where fn raises nothing is torn down: the process is killed.
    """
    operator.reference.setup()
    operator.baseline.setup()
    results = fn(kernel)
    operator.baseline.teardown()
    operator.reference.teardown()
    return results


def _ranks(workload: Workload) -> int:
    ranks = workload.axes["ranks"]
    assert isinstance(ranks, FixedValue)  # DistOperator.workload_from_json sees to it
    return ranks.size


def _failed(task: str, raised: Exception, kernel: Kernel) -> list[TaskResult]:
    """Every workload of the kernel failed, for what the process running them raised."""
    return [TaskResult(task=task, passed=False, metrics={}, reason=str(raised))] * len(kernel.workloads)


def _merged(results: tuple[TaskResult, ...]) -> TaskResult:
    """One workload's result from each rank's: passed where every rank passed, each metric the largest of
    the ranks', so a time is the slowest rank's, and the reasons by rank.
    """

    def every(verdicts: list[bool | None]) -> bool | None:
        return None if None in verdicts else all(verdicts)

    return TaskResult(
        task=results[0].task,
        passed=every([result.passed for result in results]),
        baseline_passed=every([result.baseline_passed for result in results]),
        metrics={
            name: max(result.metrics[name] for result in results)
            for name in results[0].metrics
            if all(name in result.metrics for result in results)
        },
        reason="; ".join(f"rank {i}: {result.reason}" for i, result in enumerate(results) if result.reason)
        or None,
    )


def input_groups(operator: type[Operator], workload: Workload, seeds: list[int]) -> list[dict[str, Any]]:
    """The groups of inputs the operator's Initializer makes for workload, from each seed."""
    return [group for seed in seeds for group in operator.inputs_from_workload(workload, seed)]


def call(operator: type[Operator], fn: Callable[..., Any], group: dict[str, Any]) -> dict[str, Any]:
    """fn called as the operator's function, on its own copy of a group of inputs: every input and output by
    name after it ran, as Reference.check takes them. The copy is the group as it was made: each tensor's
    strides, offset and storage, the storage tensors share, their marks.
    """
    copied = copy.deepcopy(group)
    return copied | outputs(operator, fn(**copied))


def outputs(operator: type[Operator], returned: Any) -> dict[str, Any]:
    """What the operator's function returned, by the Definition's outputs. An output not returned is None:
    each one where it returns nothing, those after the last where it returns fewer. Raises where an output
    that is None is not optional, or more are returned than the Definition has.
    """
    defined = operator.definition.outputs
    values = () if returned is None else returned if isinstance(returned, tuple) else (returned,)
    if len(values) > len(defined):
        raise ValueError(f"{len(values)} outputs are returned, the definition has {len(defined)}")
    values += (None,) * (len(defined) - len(values))
    for (name, output), value in zip(defined.items(), values, strict=True):
        if value is None and not output.optional:
            raise ValueError(f"output {name!r} is not returned, and is not optional")
    return dict(zip(defined, values, strict=True))
