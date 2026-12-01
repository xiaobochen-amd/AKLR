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

import torch

import aklr.plugins
from aklr.core.kernel import Kernel, Result, Results, TaskResult
from aklr.core.logger import logger
from aklr.core.operator import Operator
from aklr.core.platform.versions import unmet
from aklr.evaluation.task import Task


def evaluate(
    paths: list[Path], tasks: list[Task], devices: list[int], seed: int, repeats: int
) -> list[Results]:
    """The kernels in the files at paths put through tasks one after another, each task over all of them
    before the next. A kernel is not tested when the installed libraries miss its requires or its operator's,
    a warning saying why, and tested no further once it fails a task that must pass. repeats seeds are drawn
    from seed, each making a group of inputs or more per workload.
    """
    kernels = [_read(path) for path in paths]
    if len({kernel.id for kernel in kernels}) < len(kernels):
        raise ValueError("a kernel is given twice")
    kernels = [kernel for kernel in kernels if _testable(kernel)]
    if not kernels:
        raise ValueError("no kernel can be tested with the libraries installed")
    draw = random.Random(seed)
    seeds = [draw.randrange(2**63) for _ in range(repeats)]
    done: dict[str, list[list[TaskResult]]] = {
        kernel.id: [[] for _ in kernel.workloads] for kernel in kernels
    }
    testing = kernels
    for task in tasks:
        if not testing:
            break
        found = task.run(testing, devices, seeds)
        for kernel in testing:
            for workload_results, result in zip(done[kernel.id], found[kernel.id], strict=True):
                workload_results.append(result)
        if task.required:
            testing = [kernel for kernel in testing if all(result.passed for result in found[kernel.id])]
    machine = torch.cuda.get_device_name(devices[0])
    return [
        Results(
            kernel=kernel.id,
            machine=machine,
            seed=seed,
            repeats=repeats,
            hashes={"kernel": _hash(kernel)},
            results=tuple(
                Result(workload=workload, tasks=tuple(workload_results))
                for workload, workload_results in zip(kernel.workloads, done[kernel.id], strict=True)
            ),
        )
        for kernel in kernels
    ]


def _read(path: Path) -> Kernel:
    data = json.loads(path.read_text())
    return Kernel.from_json(path.stem, find(data["operator"]), data)


def _testable(kernel: Kernel) -> bool:
    """Whether the installed libraries meet the kernel's requires and its operator's; a warning when not."""
    missed = unmet(find(kernel.operator).requires) + unmet(kernel.requires)
    if missed:
        logger.warning("%s is not tested: %s", kernel.id, "; ".join(missed))
    return not missed


def _hash(kernel: Kernel) -> str:
    """Of the kernel's code, its workloads left out: adding one keeps the others' results."""
    code = json.dumps([kernel.language, kernel.requires, kernel.entry, kernel.sources], sort_keys=True)
    return hashlib.sha256(code.encode()).hexdigest()


def kernel_files(given: list[Path] | None) -> list[Path]:
    """The kernel files given, a directory standing for its *.json; none given, every kernel's: impl/*.json
    in the operators' directories under aklr/plugins.
    """
    if not given:
        return sorted(Path(aklr.plugins.__file__).parent.glob("**/impl/*.json"))
    return [file for path in given for file in (sorted(path.glob("*.json")) if path.is_dir() else [path])]


def find(name: str) -> type[Operator]:
    """The operator of this name (source.name@version), as a kernel file names it."""
    operators = _operators()
    if name not in operators:
        raise ValueError(f"no operator is named {name}")
    return operators[name]


@functools.cache
def _operators() -> dict[str, type[Operator]]:
    """Every operator by name. A name must start with its source, and no two may be one."""
    operators: dict[str, type[Operator]] = {}
    for source, operator in _defined():
        if not operator.name.startswith(f"{source}."):
            raise ValueError(f"{operator} is named {operator.name}, which must start with {source}.")
        if operator.name in operators:
            raise ValueError(f"{operator.name} names both {operators[operator.name]} and {operator}")
        operators[operator.name] = operator
    return operators


def _defined() -> Iterator[tuple[str, type[Operator]]]:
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
