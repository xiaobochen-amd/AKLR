# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from tests.evaluation.run_task import run_task
from tests.fake_op.kernels import HEAD, SOURCE

READS_A_VALUE_BACK = HEAD + "    return a + b if float(a.sum()) > 0 else b + a\n"
ON_ITS_FIRST_INPUTS = (
    "KEPT = []\n" + HEAD + "    if not KEPT:\n        KEPT.extend((a, b))\n    return KEPT[0] + KEPT[1]\n"
)
COMPUTED_ONCE = "KEPT = []\n" + HEAD + "    if not KEPT:\n        KEPT.append(a + b)\n    return KEPT[0]\n"


def test_cudagraph_fails_a_kernel_that_goes_by_what_it_read_or_kept_before_the_replay(operator):
    sources = [SOURCE, READS_A_VALUE_BACK, ON_ITS_FIRST_INPUTS, COMPUTED_ONCE]
    passed = [result.passed for result in run_task("cudagraph", operator, sources)]
    assert passed == [True, False, False, False]
