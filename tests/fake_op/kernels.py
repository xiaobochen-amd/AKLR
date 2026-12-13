# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kernels of the made-up operator and their results, as the files the framework reads, and calls of it."""

import inspect
import json
from pathlib import Path

import torch

from aklr.core.kernel import Kernel, KernelResults, TaskResult, WorkloadResult
from aklr.core.kernel.result import REQUIRED_TASKS
from aklr.core.operator import Operator
from aklr.core.platform.device import arch
from tests.fake_op.operator import Sum

NAME = Sum.name
HEAD = "def run(a, b, negate=False):\n"  # a kernel's function, called as the operator's
SOURCE = HEAD + "    return -(a + b) if negate else a + b\n"  # one that is right


def workload(m: int | tuple[int, int], negate: bool = False) -> dict:
    """A workload of 8 columns as JSON: m one size, or a range (from, to), which names a trace."""
    float32 = {"tensor": {"dtype": "float32"}}
    inputs = {"a": float32, "b": float32, "negate": {"scalar": negate}}
    if isinstance(m, int):
        return {"operator": NAME, "axes": {"m": {"fixed": m}, "k": {"fixed": 8}}, "inputs": inputs}
    axes = {"m": {"range": list(m)}, "k": {"fixed": 8}}
    return {"operator": NAME, "axes": axes, "inputs": inputs, "traces": ["traces/m.json"]}


def kernel_file(workloads: list[dict], source: str = SOURCE) -> dict:
    """A kernel file's JSON: source for these workloads, for this machine's GPU."""
    return {
        "operator": NAME,
        "description": "a + b",
        "authors": [],
        "arch": arch(torch.cuda.current_device()),
        "workloads": workloads,
        "language": "triton",
        "requires": {"triton": ">=0"},
        "entry": "kernel.py::run",
        "sources": {"kernel.py": source},
    }


def results_file(operator: type[Operator], kernel_id: str, kernel: dict, speedups: list[float]) -> dict:
    """The kernel's results file's JSON, as evaluation writes it: on each workload every task that must
    pass passed, and the kernel that many times as fast as the baseline.
    """
    read = Kernel.from_json(kernel_id, operator, kernel)
    passed = [TaskResult(task=task, passed=True, metrics={}) for task in REQUIRED_TASKS]
    timed = [
        TaskResult(task="performance", passed=None, metrics={"kernel_ms": 1.0, "baseline_ms": speedup})
        for speedup in speedups
    ]
    return KernelResults(
        kernel=kernel_id,
        arch=read.arch,
        machine="any",
        seed=0,
        repeats=1,
        hashes={"kernel": read.code_hash(), "traces": {}},
        results=tuple(
            WorkloadResult(workload=workload, tasks=(*passed, performance))
            for workload, performance in zip(read.workloads, timed, strict=True)
        ),
    ).to_json()


def write(operator: type[Operator], kernel_id: str, kernel: dict, results: dict | None) -> None:
    """The two files where the framework reads them: impls/<arch>/ and results/<arch>/ beside the file
    defining the operator, arch the kernel's. No results file where results is None.
    """
    directory = Path(inspect.getfile(operator)).parent
    impls, results_directory = directory / "impls" / kernel["arch"], directory / "results" / kernel["arch"]
    impls.mkdir(parents=True, exist_ok=True)
    (impls / f"{kernel_id}.json").write_text(json.dumps(kernel))
    if results is not None:
        results_directory.mkdir(parents=True, exist_ok=True)
        (results_directory / f"{kernel_id}.results.json").write_text(json.dumps(results))


def add(operator: type[Operator], kernel_id: str, workloads: list[dict], speedups: list[float]) -> None:
    """A kernel for these workloads in the operator's directory, that many times as fast on each."""
    kernel = kernel_file(workloads)
    write(operator, kernel_id, kernel, results_file(operator, kernel_id, kernel, speedups))


def call(m: int) -> tuple[torch.Tensor, torch.Tensor]:
    """a and b of m rows and 8 columns, on the GPU."""
    return torch.randn(m, 8, device="cuda"), torch.randn(m, 8, device="cuda")
