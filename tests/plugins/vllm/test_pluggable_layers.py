# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The vLLM plugin's pluggable_layers: vLLM's GateLinear with AklrGateLinear in its place. Run where vLLM is
installed.
"""

import pytest
import torch

from aklr.plugins.vllm import pluggable_layers
from tests.fake_op.kernels import kernel_file, results_file, write

pytest.importorskip("vllm")

K, N = 64, 8  # a gate of 8 experts by a hidden size of 64

# a kernel that is wrong, so that what ran shows: every element 7
SEVENS = (
    "import torch\n\n\n"
    "def run(x, weight, bias, out_dtype, return_bias):\n"
    "    return torch.full((x.shape[0], weight.shape[0]), 7.0, dtype=out_dtype, device=x.device), None\n"
)


def workload(m: int) -> dict:
    """A workload of the operator as JSON: GLM-5.3's gate, of the small sizes, on m tokens."""
    bf16 = {"tensor": {"dtype": "bfloat16"}}
    return {
        "operator": "vllm.gate_linear@1",
        "axes": {"m": {"fixed": m}, "n": {"fixed": N}, "k": {"fixed": K}},
        "inputs": {
            "x": bf16,
            "weight": bf16,
            "bias": {"tensor": None},
            "out_dtype": {"scalar": "float32"},
            "return_bias": {"scalar": True},
        },
    }


def add_sevens(operator, m: int) -> None:
    """The kernel of sevens in the operator's directory, qualified on m tokens."""
    kernel = kernel_file([workload(m)], SEVENS) | {"operator": operator.name}
    write(operator, "000000d1", kernel, results_file(operator, "000000d1", kernel, [2.0]))


def x_of(m: int) -> torch.Tensor:
    return torch.randn(m, K, device="cuda").to(torch.bfloat16)


def sevens(m: int) -> torch.Tensor:
    return torch.full((m, N), 7.0, dtype=torch.float32, device="cuda")


def gate(seed: int = 0, **settings):
    """A gate as GLM-5.3's MoE builds it, but for settings, with random weights: of the class vLLM builds
    for GateLinear at the time.
    """
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear

    settings = {"out_dtype": torch.float32, "params_dtype": torch.bfloat16} | settings
    layer = GateLinear(K, N, **settings).cuda()
    generator = torch.Generator(device="cuda").manual_seed(seed)
    for parameter in layer.parameters():
        values = torch.randn(parameter.shape, generator=generator, device="cuda")
        parameter.data.copy_(values.to(parameter.dtype))
    return layer


def test_vllm_builds_aklrs_class_where_it_builds_gate_linear(one_gpu, gate_operator, logged):
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear

    from aklr.plugins.vllm.pluggable_layers.gate_linear.pluggable_layer import AklrGateLinear

    assert type(gate()) is GateLinear
    pluggable_layers.register()
    built = gate()
    assert type(built) is AklrGateLinear
    assert [name for name, _ in built.named_parameters()] == ["weight"]  # as vLLM's: nothing added
    assert logged == [
        "aklr.plugins.vllm.pluggable_layers.gate_linear.pluggable_layer:AklrGateLinear serves"
        " vllm.model_executor.layers.fused_moe.router.gate_linear.GateLinear"
    ]
    pluggable_layers.register()  # again: nothing changes
    assert type(gate()) is AklrGateLinear


# GLM-5.3's gate, then gates the operator does not take: a float32 weight, a bias, the output of the
# weight's dtype, and the output returned alone
@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"params_dtype": torch.float32},
        {"bias": True},
        {"out_dtype": None},
        {"return_bias": False},
    ],
)
def test_without_a_kernel_the_result_is_vllms_bit_for_bit(one_gpu, gate_operator, settings):
    vllms = gate(**settings)
    pluggable_layers.register()
    ours = gate(**settings)
    assert type(ours) is not type(vllms)
    for m in (1, 4, 33):
        x = x_of(m)
        theirs, mine = vllms(x), ours(x)
        if settings.get("return_bias", True):
            (theirs, their_bias), (mine, my_bias) = theirs, mine
            assert their_bias is None and my_bias is None
        assert mine.dtype == theirs.dtype and torch.equal(mine, theirs)


def test_a_call_with_a_qualified_kernel_runs_it_and_another_runs_vllms(one_gpu, gate_operator):
    vllms = gate()
    add_sevens(gate_operator, 4)
    pluggable_layers.register()
    ours = gate()
    output, bias = ours(x_of(4))
    assert torch.equal(output, sevens(4)) and bias is None
    x = x_of(5)
    assert torch.equal(ours(x)[0], vllms(x)[0])


@pytest.mark.parametrize(
    "settings", [{"params_dtype": torch.float32}, {"bias": True}, {"out_dtype": None}, {"return_bias": False}]
)
def test_a_gate_the_operator_does_not_take_runs_vllms_whatever_kernel_there_is(
    one_gpu, gate_operator, settings
):
    vllms = gate(**settings)
    add_sevens(gate_operator, 4)
    pluggable_layers.register()
    ours = gate(**settings)
    x = x_of(4)
    theirs, mine = vllms(x), ours(x)
    if settings.get("return_bias", True):
        theirs, mine = theirs[0], mine[0]
    assert torch.equal(mine, theirs)


@pytest.mark.parametrize("off", ["AKLR_PLUGIN", "AKLR_PLUGIN_VLLM"])
def test_switched_off_vllm_builds_its_own(one_gpu, gate_operator, monkeypatch, off):
    from vllm.model_executor.custom_op import op_registry_oot
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear

    monkeypatch.setenv(off, "0")
    pluggable_layers.register()
    assert not op_registry_oot
    assert type(gate()) is GateLinear


def test_in_compiled_code_each_layer_falls_back_to_its_own_forward(one_gpu, gate_operator):
    """Two gates of different weights in one compiled function. The operator has an optional output, so in
    compiled code AKLR leaves the call to vLLM whatever kernel there is: each gate's own forward is compiled,
    as it is without AKLR.
    """
    their_first, their_second = gate(seed=1), gate(seed=2)
    add_sevens(gate_operator, 4)
    pluggable_layers.register()
    first, second = gate(seed=1), gate(seed=2)

    @torch.compile(fullgraph=True)
    def ours(x):
        return first(x)[0], second(x)[0]

    @torch.compile(fullgraph=True)
    def theirs(x):
        return their_first(x)[0], their_second(x)[0]

    for m in (4, 5):
        x = x_of(m)
        (one, two), (their_one, their_two) = ours(x), theirs(x)
        assert torch.equal(one, their_one) and torch.equal(two, their_two)
        assert not torch.equal(one, two)
    assert torch.equal(first(x_of(4))[0], sevens(4))  # not compiled, the kernel's
