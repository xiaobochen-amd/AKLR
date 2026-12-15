# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from aklr.core.kernel import Kernel
from aklr.evaluation.tasks import TASKS
from tests.evaluation.run_task import run_task
from tests.fake_op.kernels import HEAD, HIP_REGISTRATION, HIP_SOURCE, SOURCE, hip_kernel_file, workload

SEEDS = "from torch import manual_seed as seed\n" + HEAD + "    seed(0)\n    return a + b\n"
SAVES = "import torch.cuda\n" + HEAD + "    torch.save(a, 'a.pt')\n    return a + b\n"
COUNTS = "CALLS = 0\n" + HEAD + "    global CALLS\n    CALLS += 1\n    return a + b\n"
REJECTED = {  # what the task says of a kernel -> the kernel
    "does not parse": "def run(:\n",
    "no function run": "def other(a, b, negate=False):\n    return a + b\n",
    "must take the operator's inputs": "def run(a, b):\n    return a + b\n",
    "imports aiter": "import aiter\n" + SOURCE,
    "imports aklr.core.kernel": "from aklr.core.kernel import build\n" + SOURCE,
    "calls torch.manual_seed": SEEDS,
    "calls torch.save": SAVES,
    "calls print": HEAD + "    print(a)\n    return a + b\n",
    "a global statement": COUNTS,
}


def test_static_check_fails_a_kernel_by_its_sources_alone(operator):
    right, *rejected = run_task("static_check", operator, [SOURCE, *REJECTED.values()])
    assert right.passed
    for result, said in zip(rejected, REJECTED, strict=True):
        assert not result.passed
        assert said in result.reason


HIP_REJECTED = {  # what the task says of a hip kernel -> the kernel
    "TORCH_LIBRARY other than as": HIP_SOURCE.replace(
        "TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME", "TORCH_LIBRARY(sum"
    ),
    "registers ops 2 times": HIP_SOURCE + HIP_REGISTRATION.replace("run(", "again("),
    "registers ops 0 times": HIP_SOURCE.replace(
        HIP_REGISTRATION, "// TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m)\n"
    ),
}


def test_static_check_fails_a_hip_kernel_that_registers_ops_otherwise_than_once_under_its_librarys_name(
    operator,
):
    ids = [f"000000c{i}" for i in range(len(HIP_REJECTED) + 1)]
    kernels = [
        Kernel.from_json(kernel_id, operator, hip_kernel_file([workload(4)], source))
        for kernel_id, source in zip(ids, [HIP_SOURCE, *HIP_REJECTED.values()], strict=True)
    ]
    results = TASKS["static_check"].run(kernels, dict.fromkeys(ids, operator), devices=[], seeds=[0])
    right, *rejected = [results[kernel_id][0] for kernel_id in ids]
    assert right.passed
    for result, said in zip(rejected, HIP_REJECTED, strict=True):
        assert not result.passed
        assert said in result.reason
