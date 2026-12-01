# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
import hashlib
import importlib
import json
import pkgutil
import random
from collections.abc import Iterator
from pathlib import Path

import aklr.plugins
from aklr.core.kernel import Kernel, Result, Results, TaskResult
from aklr.core.logger import logger
from aklr.core.operator import Operator
from aklr.core.platform.device import arch, machine
from aklr.core.platform.versions import unmet
from aklr.evaluation.task import Task


def kernel_files(given: list[Path] | None) -> list[Path]:
    """The kernel files given, a directory standing for its *.json; none given, every kernel's: impl/*.json
    in the operators' directories under aklr/plugins.
    """
    if not given:
        return sorted(Path(aklr.plugins.__file__).parent.glob("**/impl/*.json"))
    return [file for path in given for file in (sorted(path.glob("*.json")) if path.is_dir() else [path])]


def evaluate(
    paths: list[Path], tasks: list[Task], devices: list[int], seed: int, repeats: int
) -> list[Results]:
    """Each kernel's results, the kernels in the files at paths that can be tested here put through tasks.
    repeats seeds are drawn from seed, each making a group of inputs or more per workload.
    """
    kernels = _testable_kernels(paths, devices[0])
    draw = random.Random(seed)
    seeds = [draw.randrange(2**63) for _ in range(repeats)]
    task_results = _run(tasks, kernels, devices, seeds)
    return [
        Results(
            kernel=kernel.id,
            machine=machine(devices[0]),
            seed=seed,
            repeats=repeats,
            hashes={"kernel": _code_hash(kernel)},
            results=tuple(
                Result(workload=workload, tasks=tuple(workload_results))
                for workload, workload_results in zip(kernel.workloads, task_results[kernel.id], strict=True)
            ),
        )
        for kernel in kernels
    ]


def _testable_kernels(paths: list[Path], device: int) -> list[Kernel]:
    """The kernels in the files at paths, but those for another arch than device's, or whose requires, or
    their operators', the installed libraries miss: a warning says why each is left out.
    """
    kernels = [_read_kernel(path) for path in paths]
    if len({kernel.id for kernel in kernels}) < len(kernels):
        raise ValueError("a kernel is given twice")
    device_arch = arch(device)
    testable = []
    for kernel in kernels:
        reasons = unmet(find_operator(kernel.operator).requires) + unmet(kernel.requires)
        if kernel.arch != device_arch:
            reasons.append(f"it is for {kernel.arch}, the device is {device_arch}")
        if reasons:
            logger.warning("%s is not tested: %s", kernel.id, "; ".join(reasons))
        else:
            testable.append(kernel)
    if not testable:
        raise ValueError("no kernel can be tested here")
    return testable


def _read_kernel(path: Path) -> Kernel:
    data = json.loads(path.read_text())
    return Kernel.from_json(path.stem, find_operator(data["operator"]), data)


def _run(
    tasks: list[Task], kernels: list[Kernel], devices: list[int], seeds: list[int]
) -> dict[str, list[list[TaskResult]]]:
    """The tasks one after another, each over all the kernels before the next; a kernel that fails a task
    that must pass goes through no more. By kernel id, each workload's results, one per task it went through.
    """
    task_results: dict[str, list[list[TaskResult]]] = {
        kernel.id: [[] for _ in kernel.workloads] for kernel in kernels
    }
    testing = kernels
    for task in tasks:
        if not testing:
            break
        results = task.run(testing, devices, seeds)
        for kernel in testing:
            for workload_results, result in zip(task_results[kernel.id], results[kernel.id], strict=True):
                workload_results.append(result)
        if task.required:
            testing = [kernel for kernel in testing if all(result.passed for result in results[kernel.id])]
    return task_results


def _code_hash(kernel: Kernel) -> str:
    """Of the kernel's code, its workloads left out: adding one keeps the others' results."""
    code = json.dumps([kernel.language, kernel.requires, kernel.entry, kernel.sources], sort_keys=True)
    return hashlib.sha256(code.encode()).hexdigest()


def find_operator(name: str) -> type[Operator]:
    """The operator of this name (source.name@version), as a kernel file names it."""
    operators = _operators()
    if name not in operators:
        raise ValueError(f"no operator is named {name}")
    return operators[name]


@functools.cache
def _operators() -> dict[str, type[Operator]]:
    """Every operator by name. A name must start with its source, and no two may be one."""
    operators: dict[str, type[Operator]] = {}
    for source, operator in _defined_operators():
        if not operator.name.startswith(f"{source}."):
            raise ValueError(f"{operator} is named {operator.name}, which must start with {source}.")
        if operator.name in operators:
            raise ValueError(f"{operator.name} names both {operators[operator.name]} and {operator}")
        operators[operator.name] = operator
    return operators


def _defined_operators() -> Iterator[tuple[str, type[Operator]]]:
    """Each operator defined in an operator.py under aklr.plugins, with its source, the engine of its plugin:
    aklr.plugins.aiter.gemm.operator -> aiter.
    """
    for module in pkgutil.walk_packages(aklr.plugins.__path__, "aklr.plugins."):
        if not module.name.endswith(".operator"):
            continue
        source = module.name.split(".")[2]
        for value in vars(importlib.import_module(module.name)).values():
            if isinstance(value, type) and issubclass(value, Operator) and value.__module__ == module.name:
                yield source, value
