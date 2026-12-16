# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""evaluate: kernels of the made-up operator put through the tasks, and what the runtime then uses."""

import inspect
import json
from pathlib import Path

import pytest
import torch

from aklr.core.kernel import KernelResults, qualified
from aklr.core.runtime import select
from aklr.evaluation.report import write_results
from aklr.evaluation.runner import evaluate, kernel_files
from aklr.evaluation.tasks import TASKS
from tests.fake_op.kernels import HEAD, call, compiles_hip, hip_kernel_file, kernel_file, workload, write

ROWS = 2**20  # 32 MB an input: a timing rotates through 16 copies of them, not through millions


def test_kernels_go_through_the_tasks_and_the_runtime_uses_the_one_that_qualifies(operator):
    directory = Path(inspect.getfile(operator)).parent
    write(operator, "000000b1", kernel_file([workload(ROWS)]), results=None)
    write(operator, "000000b2", kernel_file([workload(ROWS)], HEAD + "    return a - b\n"), results=None)
    write(operator, "000000b3", kernel_file([workload(ROWS)]) | {"arch": "gfx000"}, results=None)

    paths = kernel_files([directory / "impls"], device_arch=None)  # the three, in their archs' directories
    evaluated = list(evaluate(paths, list(TASKS.values()), [torch.cuda.current_device()], seed=0, repeats=1))
    right, wrong = evaluated  # the kernel for another arch is left out
    assert [task.task for task in right.results[0].tasks] == list(TASKS)  # every task, in their order
    assert qualified(right.results[0])
    assert [task.task for task in wrong.results[0].tasks] == ["static_check", "correctness"]  # and no further
    assert not qualified(wrong.results[0])

    for results in evaluated:
        write_results(results, directory / "results" / results.arch)
    written = json.loads((directory / "results" / right.arch / "000000b1.results.json").read_text())
    assert KernelResults.from_json(operator, written) == right
    a, b = call(ROWS)
    choice = select(operator, (a, b), {})
    assert choice.kernel.id == "000000b1"
    assert torch.equal(choice.run(a, b), a + b)


@compiles_hip
def test_a_hip_kernel_goes_through_the_tasks_and_the_runtime_uses_it(operator):
    directory = Path(inspect.getfile(operator)).parent
    write(operator, "000000b1", hip_kernel_file([workload(ROWS)]), results=None)
    paths = kernel_files([directory / "impls"], device_arch=None)
    (results,) = evaluate(paths, list(TASKS.values()), [torch.cuda.current_device()], seed=0, repeats=1)
    assert [task.task for task in results.results[0].tasks] == list(TASKS)
    assert qualified(results.results[0])

    write_results(results, directory / "results" / results.arch)
    a, b = call(ROWS)
    choice = select(operator, (a, b), {})
    assert choice.kernel.id == "000000b1"
    assert torch.equal(choice.run(a, b, negate=True), -(a + b))


def test_static_check_alone_needs_no_gpu_and_leaves_no_kernel_out(operator):
    write(operator, "000000b1", kernel_file([workload(4)]) | {"arch": "gfx000"}, results=None)
    path = Path(inspect.getfile(operator)).parent / "impls" / "gfx000" / "000000b1.json"
    (results,) = evaluate([path], [TASKS["static_check"]], devices=[], seed=0, repeats=1)
    assert results.results[0].tasks[0].passed
    assert (results.arch, results.machine) == ("gfx000", "")


def test_a_kernel_file_outside_an_operators_directory_is_refused(tmp_path):
    kernel = kernel_file([workload(4)])
    path = tmp_path / "impls" / kernel["arch"] / "000000b1.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(kernel))
    with pytest.raises(ValueError, match=r"operator\.py"):
        list(evaluate([path], list(TASKS.values()), [torch.cuda.current_device()], seed=0, repeats=1))


def test_a_kernel_file_in_another_archs_directory_is_refused(operator):
    kernel = kernel_file([workload(4)])
    write(operator, "000000b1", kernel, results=None)
    path = Path(inspect.getfile(operator)).parent / "impls" / kernel["arch"] / "000000b1.json"
    path.write_text(json.dumps(kernel | {"arch": "gfx000"}))
    with pytest.raises(ValueError, match="gfx000"):
        list(evaluate([path], [TASKS["static_check"]], devices=[], seed=0, repeats=1))
