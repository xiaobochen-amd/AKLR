# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from tests.evaluation.run_task import run_task
from tests.fake_op.kernels import HEAD, SOURCE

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
