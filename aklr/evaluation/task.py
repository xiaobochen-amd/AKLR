# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import copy
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, ClassVar

from aklr.core.kernel import Kernel, TaskResult
from aklr.core.kernel.result import REQUIRED
from aklr.core.operator import Operator, Workload


class Task(ABC):
    """One check, minding only itself: which kernels it is given is the runner's to decide, how to spread them
    over the devices its own.
    """

    name: ClassVar[str]
    needs_gpu: ClassVar[bool] = True  # False for a task that runs no kernel

    @property
    def required(self) -> bool:
        """Must pass, as qualified has it (REQUIRED): a kernel it fails is tested no further."""
        return self.name in REQUIRED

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


def by_kernel(
    task: str, kernels: list[Kernel], outcomes: list[list[TaskResult] | Exception]
) -> dict[str, list[TaskResult]]:
    """Each kernel's results by its id, from what a check of each gave: its results, or what it raised, which
    fails every workload of the kernel.
    """
    return {
        kernel.id: outcome
        if not isinstance(outcome, Exception)
        else [TaskResult(task=task, passed=False, metrics={}, reason=str(outcome))] * len(kernel.workloads)
        for kernel, outcome in zip(kernels, outcomes, strict=True)
    }


def inputs(operator: type[Operator], workload: Workload, seeds: list[int]) -> list[dict[str, Any]]:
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
