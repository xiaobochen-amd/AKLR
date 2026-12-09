# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kernels of an operator several GPUs compute, put through evaluation."""

import inspect
import time
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

from aklr.core.kernel import Kernel, qualified
from aklr.core.operator import Operator
from aklr.core.runtime import select
from aklr.evaluation.processes import run_group
from aklr.evaluation.report import write_results
from aklr.evaluation.runner import evaluate, kernel_files
from aklr.evaluation.tasks import TASKS
from aklr.evaluation.tasks.base import _in_rank
from tests.fake_op import kernels as fake

needs_gpus = pytest.mark.skipif(torch.cuda.device_count() < 4, reason="needs 4 GPUs")
ROWS = 2**20  # 32 MB an x: a timing rotates through 32 copies of it, not through millions

HEAD = "import torch.distributed as dist\n\n\ndef run(x):\n"
RIGHT = HEAD + "    y = x.clone()\n    dist.all_reduce(y)\n    return y\n"
ALONE = HEAD + "    return x * dist.get_world_size()\n"  # right, were every rank's x the same


def workload(operator, ranks: int, m: int = 4) -> dict:
    axes = {"m": {"fixed": m}, "k": {"fixed": 8}, "ranks": {"fixed": ranks}}
    return {"operator": operator.name, "axes": axes, "inputs": {"x": {"tensor": {"dtype": "float32"}}}}


def kernel_file(operator, workloads: list[dict], source: str) -> dict:
    return fake.kernel_file(workloads, source) | {"operator": operator.name}


def timed(operator: type[Operator]) -> float:
    """In a rank: when the baseline's profile of a function was done, rank 1 slow to capture it."""

    def double(x: torch.Tensor) -> torch.Tensor:
        time.sleep(0.2 * (dist.get_rank() == 1))  # some 8 seconds over the calls warmed up and captured
        return x * 2

    operator.baseline().profile(double, {"x": torch.randn(ROWS, 8, device="cuda")})
    return time.time()


def served(operator: type[Operator]) -> tuple[str, bool] | None:
    """In a rank: the kernel the runtime picks for a call of ROWS rows, and whether it is right there."""
    operator.reference.setup()
    x = torch.randn(ROWS, 8, device="cuda")
    choice = select(operator, (x,), {})
    if choice is None:
        return None
    return choice.kernel.id, torch.allclose(choice.run(x), operator.reference().run(x))


@needs_gpus
def test_each_workload_runs_on_as_many_gpus_as_its_ranks_and_passes_where_every_rank_does(dist_operator):
    workloads = [workload(dist_operator, 2), workload(dist_operator, 4), workload(dist_operator, 2, m=8)]
    right = Kernel.from_json("000000e1", dist_operator, kernel_file(dist_operator, workloads, RIGHT))
    alone = Kernel.from_json("000000e2", dist_operator, kernel_file(dist_operator, workloads, ALONE))
    operators = {right.id: dist_operator, alone.id: dist_operator}
    results = TASKS["correctness"].run([right, alone], operators, [0, 1, 2, 3], seeds=[0])
    assert [result.passed for result in results[right.id]] == [True, True, True]
    assert all(result.baseline_passed for result in results[right.id])
    assert [result.passed for result in results[alone.id]] == [False, False, False]
    assert "rank 0: " in results[alone.id][1].reason and "rank 3: " in results[alone.id][1].reason


@needs_gpus
def test_kernels_of_both_kinds_of_operator_go_through_one_task(operator, dist_operator):
    one = Kernel.from_json("000000e1", operator, fake.kernel_file([fake.workload(4)]))
    several = Kernel.from_json(
        "000000e2", dist_operator, kernel_file(dist_operator, [workload(dist_operator, 2)], RIGHT)
    )
    operators = {one.id: operator, several.id: dist_operator}
    results = TASKS["correctness"].run([several, one], operators, [0, 1], seeds=[0])
    assert [result.passed for result in results[one.id]] == [True]
    assert [result.passed for result in results[several.id]] == [True]


def test_devices_too_few_for_a_kernel_are_refused_before_any_is_tested(dist_operator):
    fake.write(
        dist_operator, "000000e1", kernel_file(dist_operator, [workload(dist_operator, 4)], RIGHT), None
    )
    paths = kernel_files([Path(inspect.getfile(dist_operator)).parent / "impls"], device_arch=None)
    with pytest.raises(ValueError, match="takes 4 devices at once, 1 are given"):
        evaluate(paths, [TASKS["correctness"]], [torch.cuda.current_device()], seed=0, repeats=1)


@needs_gpus
def test_a_kernel_goes_through_every_task_and_the_runtime_uses_it_in_a_group_of_its_ranks(dist_operator):
    directory = Path(inspect.getfile(dist_operator)).parent
    kernel = kernel_file(dist_operator, [workload(dist_operator, 2, m=ROWS)], RIGHT)
    fake.write(dist_operator, "000000e1", kernel, None)
    paths = kernel_files([directory / "impls"], device_arch=None)
    (results,) = evaluate(paths, list(TASKS.values()), [0, 1], seed=0, repeats=1)
    (result,) = results.results
    assert [task.task for task in result.tasks] == list(TASKS)  # every task, in their order
    assert qualified(result)  # the baseline does 3 times the work

    write_results(results, directory / "results" / results.arch)
    assert run_group(served, dist_operator, [0, 1]) == [("000000e1", True)] * 2
    assert run_group(served, dist_operator, [0, 1, 2]) == [None] * 3  # no workload of 3 ranks


def test_a_rank_runs_between_the_setups_and_the_teardowns_of_the_reference_and_the_baseline(dist_operator):
    def ready(_: None) -> list[bool]:
        return [dist_operator.reference.ready, dist_operator.baseline.ready]

    assert _in_rank(ready, dist_operator, None) == [True, True]
    assert ready(None) == [False, False]


@needs_gpus
def test_the_ranks_wait_for_each_other_before_a_timing_starts(dist_operator):
    done, done_late = run_group(timed, dist_operator, [0, 1])
    assert abs(done - done_late) < 2  # rank 0 waited for rank 1 before it replayed
