# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
from collections.abc import Callable
from statistics import geometric_mean, median
from typing import Any

from aklr.core.kernel import Kernel, TaskResult, build
from aklr.core.operator import Operator, Workload
from aklr.evaluation.parallel import spread
from aklr.evaluation.task import Task, by_kernel, inputs

PROFILES = 5  # of the kernel and of the baseline, in turn, on each group of inputs


class PerformanceTask(Task):
    """How long the kernel and the baseline take: on each group of inputs each timed PROFILES times, in turn,
    the median kept; over the groups, the geometric mean, whose ratio is the geometric mean of the groups'
    speedups. Each kernel on a device of its own. Only measured; qualified judges it. A baseline that raises
    leaves its workload unmeasured, the reason written, and so not qualified; the kernel's other workloads are
    timed all the same.
    """

    name = "performance"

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
            spread(functools.partial(_time, operators=operators, seeds=seeds), kernels, devices),
        )


def _time(kernel: Kernel, operators: dict[str, type[Operator]], seeds: list[int]) -> list[TaskResult]:
    operator = operators[kernel.id]
    function = build(kernel)
    return [_time_workload(operator, function, workload, seeds) for workload in kernel.workloads]


def _time_workload(
    operator: type[Operator], function: Callable[..., Any], workload: Workload, seeds: list[int]
) -> TaskResult:
    baseline = operator.baseline()
    kernel_ms, baseline_ms = [], []
    for group in inputs(operator, workload, seeds):
        kernel_times, baseline_times = [], []
        for _ in range(PROFILES):
            kernel_times.append(baseline.profile(function, group).ms)
            try:
                baseline_times.append(baseline.profile(baseline.run, group).ms)
            except Exception as e:  # noqa: BLE001 - the engine's own code fails: no speed to beat on this workload
                reason = f"the baseline raised {type(e).__name__}: {e}"
                return TaskResult(task=PerformanceTask.name, passed=None, metrics={}, reason=reason)
        kernel_ms.append(median(kernel_times))
        baseline_ms.append(median(baseline_times))
    return TaskResult(
        task=PerformanceTask.name,
        passed=None,
        metrics={
            "kernel_ms": _rounded(geometric_mean(kernel_ms)),
            "baseline_ms": _rounded(geometric_mean(baseline_ms)),
        },
    )


def _rounded(ms: float) -> float:
    """ms to 4 significant digits: timings vary by more than that from run to run."""
    return float(f"{ms:.4g}")
