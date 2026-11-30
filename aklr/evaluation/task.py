# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, ClassVar

import torch

from aklr.core.kernel import Kernel, TaskResult
from aklr.core.kernel.result import REQUIRED
from aklr.core.operator import Operator, Workload


class Task(ABC):
    """One check, minding only itself: which kernels it is given is the runner's to decide, how to spread them
    over the devices its own.
    """

    name: ClassVar[str]

    @property
    def required(self) -> bool:
        """Must pass, as qualified has it (REQUIRED): a kernel it fails is tested no further."""
        return self.name in REQUIRED

    @abstractmethod
    def run(self, kernels: list[Kernel], devices: list[int], seeds: list[int]) -> dict[str, list[TaskResult]]:
        """A result per workload of each kernel, by the kernel's id. seeds make the inputs, a group or more
        each.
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
    initializer = operator.initializer()
    return [group for seed in seeds for group in initializer.make(workload, seed)]


def call(operator: type[Operator], fn: Callable[..., Any], group: dict[str, Any]) -> dict[str, Any]:
    """fn called as the operator's function, on its own copy of a group of inputs: every input and output by
    name after it ran, as Reference.check takes them.
    """
    copy = {
        name: value.clone() if isinstance(value, torch.Tensor) else value for name, value in group.items()
    }
    returned = fn(**copy)
    values = returned if isinstance(returned, tuple) else (returned,)
    return copy | dict(zip(operator.definition.outputs, values, strict=True))
