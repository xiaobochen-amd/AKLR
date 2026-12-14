# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator.baseline import MAX_ROTATED_COPIES, WARMUP_CALLS
from tests.evaluation.run_task import run_task
from tests.fake_op.kernels import HEAD, SOURCE
from tests.fake_op.operator import Sum

ROWS = 2**20  # 32 MB an input: a timing rotates through 16 copies of them, not through millions
SLOWER = HEAD + "    for _ in range(64):\n        y = a + b\n    return y\n"  # the baseline's work 8 times


def test_performance_times_the_kernel_and_the_baseline(operator):
    faster, slower = run_task("performance", operator, [SOURCE, SLOWER], ROWS)
    assert faster.passed is None and slower.passed is None  # measured, not judged
    assert faster.metrics["kernel_ms"] < faster.metrics["baseline_ms"]
    assert slower.metrics["kernel_ms"] > slower.metrics["baseline_ms"]


def test_a_timed_call_is_given_its_inputs_as_they_were_made():
    """A tensor's strides are a part of what is timed: an engine may hold a weight with its rows further
    apart than their length, and its own code may be faster or slower on such a one.
    """
    apart = torch.randn(ROWS, 16, device="cuda")[:, :8]  # a row 16 values from the last, 8 long
    seen = []

    def fn(a, b):
        seen.append((a.stride(), a.is_contiguous(), b.is_contiguous()))
        return a + b

    Sum.baseline().profile(fn, {"a": apart, "b": torch.randn(ROWS, 8, device="cuda")})
    assert set(seen) == {((16, 1), False, True)}


def test_small_inputs_are_timed_on_a_bounded_number_of_copies():
    """Inputs of 64 bytes fill the rotating buffer with millions of copies: the most allowed are taken."""
    calls = []

    def fn(a, b):
        calls.append(a)
        return a + b

    Sum.baseline().profile(fn, {"a": torch.randn(1, 8, device="cuda"), "b": torch.randn(1, 8, device="cuda")})
    assert len(calls) == WARMUP_CALLS + MAX_ROTATED_COPIES  # the calls warming up, then the graph's
