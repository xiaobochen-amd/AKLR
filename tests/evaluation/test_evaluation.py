# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""evaluate: kernels of the made-up operator put through the tasks, and what the runtime then uses."""

import inspect
import json
from pathlib import Path

import pytest
import torch

from aklr.core.kernel import Results, qualified
from aklr.core.runtime import select
from aklr.evaluation.report import write as write_results_file
from aklr.evaluation.runner import evaluate
from aklr.evaluation.tasks import TASKS
from tests.fake_op.kernels import HEAD, call, kernel_file, workload, write

ROWS = 2**20  # 32 MB an input: a timing rotates through 16 copies of them, not through millions


def test_kernels_go_through_the_tasks_and_the_runtime_uses_the_one_that_qualifies(operator):
    directory = Path(inspect.getfile(operator)).parent
    write(operator, "000000b1", kernel_file([workload(ROWS)]), results=None)
    write(operator, "000000b2", kernel_file([workload(ROWS)], HEAD + "    return a - b\n"), results=None)
    write(operator, "000000b3", kernel_file([workload(ROWS)]) | {"arch": "gfx000"}, results=None)

    paths = sorted((directory / "impls").glob("*.json"))
    evaluated = evaluate(paths, list(TASKS.values()), [torch.cuda.current_device()], seed=0, repeats=1)
    right, wrong = evaluated  # the kernel for another arch is left out
    assert [task.task for task in right.results[0].tasks] == list(TASKS)  # every task, in their order
    assert qualified(right.results[0])
    assert [task.task for task in wrong.results[0].tasks] == ["correctness"]  # failed, so tested no further
    assert not qualified(wrong.results[0])

    for results in evaluated:
        write_results_file(results, directory / "results")
    written = json.loads((directory / "results" / "000000b1.results.json").read_text())
    assert Results.from_json(operator, written) == right
    a, b = call(ROWS)
    choice = select(operator, (a, b), {})
    assert choice.kernel.id == "000000b1"
    assert torch.equal(choice.run(a, b), a + b)


def test_a_kernel_file_outside_an_operators_directory_is_refused(tmp_path):
    (tmp_path / "impls").mkdir()
    path = tmp_path / "impls" / "000000b1.json"
    path.write_text(json.dumps(kernel_file([workload(4)])))
    with pytest.raises(ValueError, match="operator.py"):
        evaluate([path], list(TASKS.values()), [torch.cuda.current_device()], seed=0, repeats=1)
