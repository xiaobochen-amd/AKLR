# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from tests.evaluation.run_task import run_task
from tests.fake_op.kernels import HEAD, SOURCE

ROWS = 2**20  # 32 MB an input: a timing rotates through 16 copies of them, not through millions
SLOWER = HEAD + "    for _ in range(64):\n        y = a + b\n    return y\n"  # the baseline's work 8 times


def test_performance_times_the_kernel_and_the_baseline(operator):
    faster, slower = run_task("performance", operator, [SOURCE, SLOWER], ROWS)
    assert faster.passed is None and slower.passed is None  # measured, not judged
    assert faster.metrics["kernel_ms"] < faster.metrics["baseline_ms"]
    assert slower.metrics["kernel_ms"] > slower.metrics["baseline_ms"]
