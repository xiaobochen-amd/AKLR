# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from tests.evaluation.run_task import run_task
from tests.fake_op.kernels import HEAD, SOURCE

WRONG = HEAD + "    return a - b\n"
RAISES = HEAD + "    raise RuntimeError('out of luck')\n"


def test_correctness_fails_a_kernel_that_is_wrong_or_raises(operator):
    right, wrong, raises = run_task("correctness", operator, [SOURCE, WRONG, RAISES])
    assert (right.passed, wrong.passed, raises.passed) == (True, False, False)
    assert right.baseline_passed  # the baseline is judged too
    assert "out of luck" in raises.reason
