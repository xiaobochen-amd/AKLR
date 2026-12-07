# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from tests.evaluation.run_task import run_task
from tests.fake_op.kernels import HEAD, SOURCE

ANOTHER_DTYPE = HEAD + "    return (a + b).double()\n"
A_ROW_MORE = "import torch\n" + HEAD + "    return torch.cat([a + b, a[:1]])\n"


def test_torch_compile_fails_a_kernel_whose_output_is_not_as_the_operator_infers_it(operator):
    sources = [SOURCE, ANOTHER_DTYPE, A_ROW_MORE]
    passed = [result.passed for result in run_task("torch_compile", operator, sources)]
    assert passed == [True, False, False]
