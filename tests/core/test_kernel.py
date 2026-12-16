# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A kernel file, its results file, whether a result qualifies, and building a kernel."""

import inspect

import pytest
import torch

from aklr.core.kernel import Kernel, KernelResults, build, qualified, speedup
from tests.fake_op.kernels import SOURCE, call, hip_kernel_file, kernel_file, results_file, workload
from tests.machine import needs_gpu, needs_hip


def test_a_kernel_file_is_read_and_written_back(operator):
    data = kernel_file([workload(4), workload((1, 16))])
    assert Kernel.from_json("000000a1", operator, data).to_json() == data


@pytest.mark.parametrize(
    "change",
    [
        {"operator": "fake.other@1"},
        {"description": ""},
        {"authors": "someone"},  # not a list
        {"arch": "MI355X"},  # a machine, not an architecture
        {"workloads": []},
        {"language": "c"},
        {"requires": {}},  # no version of its language's library
        {"requires": {"triton": "3.8 or so"}},
        {"entry": "other.py::run"},  # not among its sources
        {"sources": {"../kernel.py": SOURCE}},  # outside the kernel
        {"language": "hip", "requires": {"hip": ">=0"}},  # its entry in no .hip file
    ],
)
def test_a_kernel_file_written_wrong_is_refused(operator, change):
    with pytest.raises(ValueError):
        Kernel.from_json("000000a1", operator, kernel_file([workload(4)]) | change)


def test_an_id_that_is_not_8_hex_digits_is_refused(operator):
    with pytest.raises(ValueError, match="id 'a1' is not 8 hex digits"):
        Kernel.from_json("a1", operator, kernel_file([workload(4)]))


def test_the_code_hash_is_of_the_code_and_not_of_the_workloads(operator):
    kernel = Kernel.from_json("000000a1", operator, kernel_file([workload(4)]))
    more = Kernel.from_json("000000a1", operator, kernel_file([workload(4), workload(5)]))
    other = Kernel.from_json("000000a1", operator, kernel_file([workload(4)], source=SOURCE + "#\n"))
    assert more.code_hash() == kernel.code_hash()
    assert other.code_hash() != kernel.code_hash()


def test_a_results_file_is_read_and_written_back(operator):
    data = results_file(operator, "000000a1", kernel_file([workload(4), workload(5)]), speedups=[2.0, 1.0])
    assert KernelResults.from_json(operator, data).to_json() == data


def test_a_result_qualifies_where_every_task_that_must_pass_did_and_it_is_1_05_times_as_fast(operator):
    data = results_file(
        operator, "000000a1", kernel_file([workload(m) for m in (1, 2, 3, 4)]), [1.05, 1.04, 2.0, 2.0]
    )
    data["results"][2]["tasks"][0]["passed"] = False  # a task that must pass failed
    del data["results"][3]["tasks"][-1]  # not timed
    results = KernelResults.from_json(operator, data).results
    assert [qualified(result) for result in results] == [True, False, False, False]
    assert [speedup(result) for result in results] == [1.05, 1.04, 2.0, None]


def test_where_the_baseline_is_wrong_a_result_qualifies_however_fast_the_kernel_is(operator):
    data = results_file(operator, "000000a1", kernel_file([workload(m) for m in (1, 2, 3)]), [0.5, 0.5, 0.5])
    for index in (0, 1, 2):
        correctness = next(t for t in data["results"][index]["tasks"] if t["task"] == "correctness")
        correctness["baseline_passed"] = index != 0  # the baseline is wrong on the first workload alone
    results = KernelResults.from_json(operator, data).results
    assert [qualified(result) for result in results] == [True, False, False]


def test_a_wrong_baseline_does_not_qualify_a_kernel_that_failed_a_task_or_was_not_timed(operator):
    data = results_file(operator, "000000a1", kernel_file([workload(m) for m in (1, 2)]), [0.5, 0.5])
    for result in data["results"]:
        next(t for t in result["tasks"] if t["task"] == "correctness")["baseline_passed"] = False
    data["results"][0]["tasks"][0]["passed"] = False  # a task that must pass failed
    del data["results"][1]["tasks"][-1]  # not timed
    results = KernelResults.from_json(operator, data).results
    assert [qualified(result) for result in results] == [False, False]


def test_a_kernel_is_built_into_a_function_called_as_the_operators(operator, kernel_cache):
    kernel = Kernel.from_json("000000a1", operator, kernel_file([workload(4)]))
    a, b = call(4)
    assert torch.equal(build(kernel)(a, b), a + b)
    assert torch.equal(build(kernel)(a, b, negate=True), -(a + b))
    built = kernel_cache / kernel.code_hash()[:16]  # a directory named after its code
    assert (built / "kernel.py").read_text() == SOURCE


@needs_gpu
@needs_hip
def test_a_hip_kernel_is_compiled_into_an_op_called_and_read_as_the_operators_function(operator):
    kernel = Kernel.from_json("000000a1", operator, hip_kernel_file([workload(4)]))
    a, b = call(4)
    assert torch.equal(build(kernel)(a, b), a + b)
    assert torch.equal(build(kernel)(a, b, negate=True), -(a + b))
    assert str(inspect.signature(build(kernel))) == "(a, b, negate=False)"
