# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.kernel import Kernel
from aklr.evaluation.runner import evaluate_kernel
from aklr.evaluation.tasks import TASKS
from tests.evaluation.run_task import run_task
from tests.fake_op.kernels import HEAD, SOURCE, kernel_file, workload

WRONG = HEAD + "    return a - b\n"
RAISES = HEAD + "    raise RuntimeError('out of luck')\n"


def test_correctness_fails_a_kernel_that_is_wrong_or_raises(operator):
    right, wrong, raises = run_task("correctness", operator, [SOURCE, WRONG, RAISES])
    assert (right.passed, wrong.passed, raises.passed) == (True, False, False)
    assert right.baseline_passed  # the baseline is judged too
    assert "out of luck" in raises.reason


def test_correctness_fails_a_kernel_that_leaves_an_input_out_otherwise_than_the_operator(operator):
    body = "    return -(a + b) if negate else a + b\n"
    sources = ["def run(a, b, negate):\n" + body, "def run(a, b, negate=True):\n" + body]
    no_default, another = run_task("correctness", operator, sources)
    assert (no_default.passed, another.passed) == (False, False)
    assert "negate" in no_default.reason
    assert "negate" in another.reason


def test_correctness_fails_a_kernel_whose_function_as_built_takes_other_than_the_operators_inputs(operator):
    (swapped,) = run_task("correctness", operator, ["def run(b, a, negate=False):\n    return a + b\n"])
    assert not swapped.passed
    assert "by name and in order: a, b, negate" in swapped.reason


def test_a_kernel_that_raises_on_one_workload_fails_that_one(operator):
    source = HEAD + "    assert a.shape[0] != 8\n    return a + b\n"
    kernel = Kernel.from_json("000000c0", operator, kernel_file([workload(4), workload(8)], source))
    results = evaluate_kernel(kernel, operator, [TASKS["correctness"]], [torch.cuda.current_device()], [0])
    assert [result.tasks[0].passed for result in results] == [True, False]
