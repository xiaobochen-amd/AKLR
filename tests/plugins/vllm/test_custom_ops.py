# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The vLLM plugin's custom_ops: vLLM's SiluAndMul with AklrSiluAndMul in its place. Run where vLLM is
installed.
"""

import pytest
import torch

from aklr.plugins.vllm import custom_ops
from tests.fake_op.kernels import kernel_file, results_file, write

pytest.importorskip("vllm")

# a kernel that is wrong, so that what ran shows: every element 7
SEVENS = (
    "import torch\n\n\n"
    "def run(x):\n"
    "    return torch.full((x.shape[0], x.shape[1] // 2), 7.0, dtype=x.dtype, device=x.device)\n"
)


def workload(m: int) -> dict:
    """A workload of the operator as JSON: x of m rows and 8 columns."""
    return {
        "operator": "vllm.silu_and_mul@1",
        "axes": {"m": {"fixed": m}, "n": {"fixed": 8}},
        "inputs": {"x": {"tensor": {"dtype": "bfloat16"}}},
    }


def add_sevens(operator, m: int) -> None:
    """The kernel of sevens in the operator's directory, qualified on x of m rows and 8 columns."""
    kernel = kernel_file([workload(m)], SEVENS) | {"operator": operator.name}
    write(operator, "000000d1", kernel, results_file(operator, "000000d1", kernel, [2.0]))


def x_of(m: int) -> torch.Tensor:
    return torch.randn(m, 8, device="cuda").to(torch.bfloat16)


def sevens(m: int) -> torch.Tensor:
    return torch.full((m, 4), 7.0, dtype=torch.bfloat16, device="cuda")


@pytest.fixture
def vllms(vllm_config):
    """An object of vLLM's own SiluAndMul, built before AKLR's is installed."""
    from vllm.model_executor.layers.activation import SiluAndMul

    return SiluAndMul()


def test_vllm_builds_aklrs_class_where_it_builds_silu_and_mul(vllms, silu_operator, logged):
    from vllm.model_executor.layers.activation import SiluAndMul

    from aklr.plugins.vllm.custom_ops.silu_and_mul.custom_op import AklrSiluAndMul

    assert type(vllms) is SiluAndMul
    custom_ops.register()
    built = SiluAndMul()
    assert type(built) is AklrSiluAndMul
    assert AklrSiluAndMul.name == SiluAndMul.name == "silu_and_mul"  # what vLLM's custom_ops setting names
    assert logged == [
        "aklr.plugins.vllm.custom_ops.silu_and_mul.custom_op.AklrSiluAndMul serves"
        " vllm.model_executor.layers.activation.SiluAndMul"
    ]
    custom_ops.register()  # again: nothing changes
    assert type(SiluAndMul()) is AklrSiluAndMul


def test_without_a_kernel_the_result_is_vllms_bit_for_bit(vllms, silu_operator):
    from vllm.model_executor.layers.activation import SiluAndMul

    custom_ops.register()
    ours = SiluAndMul()
    for x in (x_of(1), x_of(4), x_of(33), torch.randn(2, 3, 8, device="cuda").to(torch.bfloat16)):
        assert torch.equal(ours(x), vllms(x))


def test_a_call_with_a_qualified_kernel_runs_it_and_another_runs_vllms(vllms, silu_operator):
    from vllm.model_executor.layers.activation import SiluAndMul

    add_sevens(silu_operator, 4)
    custom_ops.register()
    ours = SiluAndMul()
    assert torch.equal(ours(x_of(4)), sevens(4))
    x = x_of(5)
    assert torch.equal(ours(x), vllms(x))
    x = x_of(4).float()  # not the operator's dtype
    assert torch.equal(ours(x), vllms(x))


@pytest.mark.parametrize("off", ["AKLR_PLUGIN", "AKLR_PLUGIN_VLLM"])
def test_switched_off_vllm_builds_its_own(vllm_config, silu_operator, monkeypatch, off):
    from vllm.model_executor.custom_op import op_registry_oot
    from vllm.model_executor.layers.activation import SiluAndMul

    monkeypatch.setenv(off, "0")
    custom_ops.register()
    assert not op_registry_oot
    assert type(SiluAndMul()) is SiluAndMul


def test_compiled_code_runs_the_kernel_and_each_object_falls_back_to_its_own_forward(
    vllm_config, silu_operator
):
    """Two objects in one compiled function: each has a fallback of its own, the forward vLLM gave that
    object, here made to differ so that which ran shows.
    """
    from vllm.model_executor.layers.activation import SiluAndMul

    add_sevens(silu_operator, 4)
    custom_ops.register()
    first, second = SiluAndMul(), SiluAndMul()
    first._forward_method = lambda x: x[:, :4] + 1
    second._forward_method = lambda x: x[:, :4] + 2

    @torch.compile(fullgraph=True)
    def both(x):
        return first(x), second(x)

    x = x_of(5)  # no kernel
    one, two = both(x)
    assert torch.equal(one, x[:, :4] + 1)
    assert torch.equal(two, x[:, :4] + 2)
    one, two = both(x_of(4))  # the kernel's
    assert torch.equal(one, sevens(4))
    assert torch.equal(two, sevens(4))


def test_vllms_custom_ops_setting_still_names_the_class(silu_operator):
    """custom_ops "+silu_and_mul" has vLLM run the class's forward_hip, with AKLR's class as with its own."""
    from vllm.config import (
        CompilationConfig,
        VllmConfig,
        get_cached_compilation_config,
        set_current_vllm_config,
    )
    from vllm.model_executor.layers.activation import SiluAndMul

    config = VllmConfig(compilation_config=CompilationConfig(custom_ops=["none", "+silu_and_mul"]))
    get_cached_compilation_config.cache_clear()
    try:
        with set_current_vllm_config(config):
            vllms = SiluAndMul()
            custom_ops.register()
            ours = SiluAndMul()
            assert type(ours) is not type(vllms)
            assert ours.enabled() and vllms.enabled()
            assert ours._forward_method.__func__ is vllms._forward_method.__func__ is SiluAndMul.forward_hip
            x = x_of(5)
            assert torch.equal(ours(x), vllms(x))
    finally:
        get_cached_compilation_config.cache_clear()
