# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import hashlib
import importlib
import inspect
import json
import random
import sys
from pathlib import Path
from types import ModuleType

import aklr.plugins
from aklr.core.kernel import Kernel, KernelResults, TaskResult, WorkloadResult
from aklr.core.logger import logger
from aklr.core.operator import Operator
from aklr.core.platform.device import arch, machine
from aklr.core.platform.versions import unsatisfied_requirements
from aklr.evaluation.tasks.base import Task, devices_needed


def kernel_files(given: list[Path] | None, device_arch: str | None) -> list[Path]:
    """The kernel files given, a directory standing for the *.json under it; none given, every kernel's for
    device_arch, or for any arch where it is None: impls/<arch>/*.json in the operators' directories under
    aklr/plugins.
    """
    if not given:
        return sorted(Path(aklr.plugins.__file__).parent.glob(f"**/impls/{device_arch or '*'}/*.json"))
    return [file for path in given for file in (sorted(path.rglob("*.json")) if path.is_dir() else [path])]


def evaluate(
    paths: list[Path], tasks: list[Task], devices: list[int], seed: int, repeats: int
) -> list[KernelResults]:
    """Each kernel's results, the kernels in the files at paths that can be tested here put through tasks.
    repeats seeds are drawn from seed, each making a group of inputs or more per workload. Where no task
    needs a GPU, as static_check alone, devices may be empty, and every kernel is checked.
    """
    read = [_read_kernel(path) for path in paths]
    operators = {kernel.id: operator for kernel, operator in read}
    kernels = [kernel for kernel, _ in read]
    if len({kernel.id for kernel in kernels}) < len(kernels):
        raise ValueError("a kernel is given twice")
    on_gpu = any(task.needs_gpu for task in tasks)
    if on_gpu:
        kernels = _testable_kernels(kernels, operators, devices[0])
        for kernel in kernels:  # before any is tested, not when its turn comes
            needed = devices_needed(kernel, operators[kernel.id])
            if needed > len(devices):
                raise ValueError(f"{kernel.id} takes {needed} devices at once, {len(devices)} are given")
    # first: a missing trace fails here
    traces = {kernel.id: _trace_hashes(kernel, operators[kernel.id]) for kernel in kernels}
    draw = random.Random(seed)
    seeds = [draw.randrange(2**63) for _ in range(repeats)]
    task_results = _run(tasks, kernels, operators, devices, seeds)
    return [
        KernelResults(
            kernel=kernel.id,
            arch=kernel.arch,  # the device's too: a kernel for another arch is not tested on it
            machine=machine(devices[0]) if on_gpu else "",
            seed=seed,
            repeats=repeats,
            hashes={"kernel": kernel.code_hash(), "traces": traces[kernel.id]},
            results=tuple(
                WorkloadResult(workload=workload, tasks=tuple(workload_results))
                for workload, workload_results in zip(kernel.workloads, task_results[kernel.id], strict=True)
            ),
        )
        for kernel in kernels
    ]


def _testable_kernels(
    kernels: list[Kernel], operators: dict[str, type[Operator]], device: int
) -> list[Kernel]:
    """The kernels, but those for another arch than device's, or whose requires, or their operators', the
    installed libraries miss: a warning says why each is left out.
    """
    device_arch = arch(device)
    testable = []
    for kernel in kernels:
        reasons = unsatisfied_requirements(operators[kernel.id].requires) + unsatisfied_requirements(
            kernel.requires
        )
        if kernel.arch != device_arch:
            reasons.append(f"it is for {kernel.arch}, the device is {device_arch}")
        if reasons:
            logger.warning("%s is not tested: %s", kernel.id, "; ".join(reasons))
        else:
            testable.append(kernel)
    if not testable:
        raise ValueError("no kernel can be tested here")
    return testable


def _read_kernel(path: Path) -> tuple[Kernel, type[Operator]]:
    """The kernel in the file at path, and its operator: the one the file names, defined in the operator.py
    of the operator's directory, in whose impls/<arch>/ the file is, arch the kernel's.
    """
    data = json.loads(path.read_text())
    directory = path.resolve().parent
    operator_file = directory.parent.parent / "operator.py"
    if not operator_file.is_file():
        raise ValueError(f"{path} is not in an operator's impls/<arch>/: there is no {operator_file}")
    module = _imported(operator_file)
    for value in vars(module).values():  # the operators defined in it, as aklr.plugins takes them
        defined_here = (
            isinstance(value, type) and issubclass(value, Operator) and value.__module__ == module.__name__
        )
        if defined_here and getattr(value, "name", None) == data["operator"]:
            kernel = Kernel.from_json(path.stem, value, data)
            if kernel.arch != directory.name:
                raise ValueError(
                    f"{path}: the kernel is for {kernel.arch}, its directory for {directory.name}"
                )
            return kernel, value
    raise ValueError(f"{path} is a kernel of {data['operator']}, which {operator_file} does not define")


def _imported(file: Path) -> ModuleType:
    """The module the file is, imported by its name from the outermost package it is in, its own directory
    counting as one: aklr.plugins.aiter.gemm.operator, or, of a directory elsewhere, <directory>.operator.
    The processes tasks start import it by that name too, being given this one's sys.path.
    """
    package = file.parent
    while (package.parent / "__init__.py").exists():
        package = package.parent
    if str(package.parent) not in sys.path:
        sys.path.append(str(package.parent))
    name = ".".join(file.relative_to(package.parent).with_suffix("").parts)
    module = importlib.import_module(name)
    if Path(inspect.getfile(module)).resolve() != file:
        raise ValueError(f"{file} cannot be imported: {name} is {inspect.getfile(module)}")
    return module


def _trace_hashes(kernel: Kernel, operator: type[Operator]) -> dict[str, str]:
    """sha256 of each trace file the kernel's workloads name, by its path in the operator's directory: a trace
    changed, the workloads tested at it are to be tested again. The runtime does not look at them.
    """
    directory = Path(inspect.getfile(operator)).parent
    traces = sorted({trace for workload in kernel.workloads for trace in workload.traces})
    return {trace: hashlib.sha256((directory / trace).read_bytes()).hexdigest() for trace in traces}


def _run(
    tasks: list[Task],
    kernels: list[Kernel],
    operators: dict[str, type[Operator]],
    devices: list[int],
    seeds: list[int],
) -> dict[str, list[list[TaskResult]]]:
    """The tasks one after another, each over all the kernels before the next; a kernel that fails a task
    goes through no more. By kernel id, each workload's results, one per task it went through.
    """
    task_results: dict[str, list[list[TaskResult]]] = {
        kernel.id: [[] for _ in kernel.workloads] for kernel in kernels
    }
    testing = kernels
    for task in tasks:
        if not testing:
            break
        results = task.run(testing, operators, devices, seeds)
        for kernel in testing:
            for workload_results, result in zip(task_results[kernel.id], results[kernel.id], strict=True):
                workload_results.append(result)
        testing = [
            kernel for kernel in testing if all(result.passed is not False for result in results[kernel.id])
        ]
    return task_results
