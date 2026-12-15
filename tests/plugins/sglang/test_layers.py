# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The sglang plugin's layers: a made-up class under sglang.srt.layers with a subclass in its place, what is
checked before a subclass is registered, and AklrSiluAndMul called as sglang's forward calls it. Run where
sglang is installed.
"""

import importlib
import shutil
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from aklr.plugins.sglang import layers
from aklr.plugins.sglang.layers import SglLayer, sgl_layer
from tests.fake_op.kernels import kernel_file, results_file, write

hook_registry = pytest.importorskip("sglang.srt.plugins.hook_registry")

MADE_UP = "sglang.srt.layers.made_up"
SCALE = f"{MADE_UP}.Scale"
# sglang's side: a layer with a setting, whose forward calls a private method of its own, a class derived
# from it, and what is no layer of the module
SGLANG = """
import torch
from torch.nn import Identity


class Scale(torch.nn.Module):
    limit = 10

    def forward(self, x, factor=2.0):
        return self._scaled(x, factor)

    def _scaled(self, x, factor):
        return x * factor


class Derived(Scale):
    pass


class _Hidden(torch.nn.Module):
    def forward(self, x):
        return x


def scale(x):
    return x
"""
# a kernel that is wrong, so that what ran shows: every element 7
SEVENS = (
    "import torch\n\n\n"
    "def run(x):\n"
    "    return torch.full((x.shape[0], x.shape[1] // 2), 7.0, dtype=x.dtype, device=x.device)\n"
)


def forward(self, x, factor=2.0):
    """A forward of Scale's parameters that subtracts, so that what ran shows."""
    return x - factor


def subclass(*bases: type, **methods) -> type:
    """A class named Ours of these bases that defines these methods."""
    return type("Ours", bases, methods)


@pytest.fixture(autouse=True)
def no_hooks_left():
    hook_registry.HookRegistry.reset()
    yield
    hook_registry.HookRegistry.reset()


@pytest.fixture
def made_up(monkeypatch):
    """The module sglang.srt.layers.made_up, of the source above."""
    import sglang.srt.layers

    module = types.ModuleType(MADE_UP)
    exec(SGLANG, module.__dict__)
    monkeypatch.setitem(sys.modules, MADE_UP, module)
    monkeypatch.setattr(sglang.srt.layers, "made_up", module, raising=False)
    return module


@pytest.fixture
def model(made_up, monkeypatch):
    """A module of sglang's that imported Scale by name, as a model's file does."""
    module = types.ModuleType("sglang.srt.models.made_up")
    module.Scale = made_up.Scale
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module


@pytest.fixture
def logged(monkeypatch):
    """The lines the plugin logs while it registers, as text."""
    lines: list[str] = []
    monkeypatch.setattr(
        layers, "logger", SimpleNamespace(info=lambda text, *values: lines.append(text % values))
    )
    return lines


def register(monkeypatch, *declared: SglLayer) -> None:
    """What sglang does at its start with the plugin, these the layers declared: registered, then applied."""
    monkeypatch.setattr(layers, "declared_layers", lambda: list(declared))
    layers.register()
    hook_registry.HookRegistry.apply_hooks()


def test_sglang_builds_the_subclass_where_it_builds_the_layer(made_up, model, monkeypatch, logged):
    ours = subclass(made_up.Scale, forward=forward)
    register(monkeypatch, SglLayer(target=SCALE, cls=ours, version=">=0"))
    assert made_up.Scale is ours and model.Scale is ours
    x = torch.ones(3)
    assert torch.equal(model.Scale()(x), x - 2.0)
    assert logged == [f"{__name__}:Ours serves {SCALE}"]


def test_a_subclass_may_override_a_private_method_and_the_rest_is_sglangs(made_up, monkeypatch):
    ours = subclass(made_up.Scale, _scaled=lambda self, x, factor: x * 7)
    register(monkeypatch, SglLayer(target=SCALE, cls=ours, version=">=0"))
    x = torch.ones(3)
    assert torch.equal(made_up.Scale()(x), x * 7)  # sglang's forward, which calls _scaled


def test_a_class_sglang_derived_from_the_layer_before_stays_sglangs(made_up, monkeypatch):
    ours = subclass(made_up.Scale, forward=forward)
    register(monkeypatch, SglLayer(target=SCALE, cls=ours, version=">=0"))
    x = torch.ones(3)
    assert not issubclass(made_up.Derived, ours)
    assert torch.equal(made_up.Derived()(x), x * 2.0)


@pytest.mark.parametrize("off", ["AKLR_PLUGIN", "AKLR_PLUGIN_SGLANG", "version"])
def test_switched_off_or_for_another_sglang_the_layer_is_sglangs(made_up, monkeypatch, logged, off):
    theirs = made_up.Scale
    if off != "version":
        monkeypatch.setenv(off, "0")
    version = "==0.0.1" if off == "version" else ">=0"
    register(monkeypatch, SglLayer(target=SCALE, cls=subclass(theirs, forward=forward), version=version))
    assert made_up.Scale is theirs
    assert len(logged) == (off == "version") and all("is not ==0.0.1" in line for line in logged)


@pytest.mark.parametrize(
    ("target", "cls", "error"),
    [
        # not under sglang.srt.layers
        ("sglang.srt.models.made_up.Scale", lambda m: subclass(m.Scale, forward=forward), "not a public"),
        # private
        (f"{MADE_UP}._Hidden", lambda m: subclass(m._Hidden, forward=lambda self, x: x), "not a public"),
        # sglang has none of the name
        (f"{MADE_UP}.Missing", lambda m: subclass(m.Scale, forward=forward), "sglang has no"),
        # a function
        (f"{MADE_UP}.scale", lambda m: subclass(m.Scale, forward=forward), "is not a class"),
        # named by a module that imported it
        (f"{MADE_UP}.Identity", lambda m: subclass(m.Identity, forward=lambda self, x: x), "is not a class"),
        # not a subclass of the target
        (SCALE, lambda m: subclass(torch.nn.Module, forward=forward), "is not a subclass"),
        # a subclass of the target through another class, which may override anything
        (SCALE, lambda m: subclass(subclass(m.Scale), forward=forward), "is not a subclass"),
        # a subclass of the target and of another class
        (SCALE, lambda m: subclass(m.Scale, torch.nn.Identity, forward=forward), "is not a subclass"),
        # overrides nothing
        (SCALE, lambda m: subclass(m.Scale), "overrides no method"),
        (SCALE, lambda m: subclass(m.Scale, __init__=lambda self: None), "overrides no method"),
        # a method sglang's class has not
        (SCALE, lambda m: subclass(m.Scale, forward=forward, scaled=lambda self, x: x), "defines scaled"),
        # a method of other parameters than sglang's: one missing, another default
        (SCALE, lambda m: subclass(m.Scale, forward=lambda self, x: x), "forward takes"),
        (SCALE, lambda m: subclass(m.Scale, forward=lambda self, x, factor=3.0: x), "forward takes"),
        (SCALE, lambda m: subclass(m.Scale, _scaled=lambda self, x: x), "_scaled takes"),
        # sets an attribute of sglang's class
        (SCALE, lambda m: subclass(m.Scale, forward=forward, limit=3), "sets limit"),
    ],
)
def test_a_subclass_that_may_not_take_the_layers_place_is_refused(made_up, monkeypatch, target, cls, error):
    theirs = made_up.Scale
    with pytest.raises(ValueError, match=error):
        register(monkeypatch, SglLayer(target=target, cls=cls(made_up), version=">=0"))
    assert made_up.Scale is theirs


def test_a_subclass_may_set_a_name_of_its_own(made_up, monkeypatch):
    ours = subclass(made_up.Scale, forward=forward, BLOCK=512)
    register(monkeypatch, SglLayer(target=SCALE, cls=ours, version=">=0"))
    assert made_up.Scale is ours


def test_a_subclass_that_sets_the_order_a_fused_op_picks_its_backend_in_is_refused(monkeypatch):
    from sglang.srt.layers.activation import SiluAndMul

    ours = subclass(SiluAndMul, forward_cuda=lambda self, x: x, priority=())
    declared = SglLayer(target="sglang.srt.layers.activation.SiluAndMul", cls=ours, version=">=0")
    with pytest.raises(ValueError, match="sets priority"):
        register(monkeypatch, declared)


@pytest.mark.parametrize(
    "defined",
    [
        {"forward": lambda self, *args, backend=None, **kwargs: None},
        {"forward_cuda": lambda self, x: x},
        {"forward_aiter": lambda self, x, limit=0.0: x},
        {"forward_native": lambda self, x: x},
    ],
)
def test_which_method_of_a_fused_op_a_subclass_overrides_is_its_own_choice(defined):
    from sglang.srt.layers.activation import SiluAndMul

    ours = subclass(SiluAndMul, **defined)
    # checked, not registered: sglang's own class stays in its place for the other tests
    layers._check(SglLayer(target="sglang.srt.layers.activation.SiluAndMul", cls=ours, version=">=0"))


def test_a_layer_two_subclasses_name_is_refused(made_up, monkeypatch):
    theirs = made_up.Scale
    declared = [
        SglLayer(target=SCALE, cls=subclass(theirs, forward=forward), version=">=0") for _ in range(2)
    ]
    with pytest.raises(ValueError, match="is named by"):
        register(monkeypatch, *declared)
    assert made_up.Scale is theirs


def test_the_decorator_declares_the_class_and_leaves_it_as_it_is(made_up, monkeypatch):
    # a copy, of the plugin's own, which are imported for it: what is declared here is gone after the test
    monkeypatch.setattr(layers, "_declared", layers.declared_layers())
    ours = subclass(made_up.Scale, forward=forward)
    attributes = dict(vars(ours))
    assert sgl_layer(target=SCALE, version=">=0")(ours) is ours
    assert dict(vars(ours)) == attributes
    declared = SglLayer(target=SCALE, cls=ours, version=">=0")
    assert layers._declared[-1] == declared
    # the class is not defined under aklr/plugins/sglang/layers
    assert declared not in layers.declared_layers()


def test_every_layer_the_plugin_declares_here_may_take_its_layers_place(logged):
    assert layers.declared_layers()
    layers.register()  # the layers as declared: raises for a subclass that fails a check
    assert logged == [
        "aklr.plugins.sglang.layers.activation.layer:AklrSiluAndMul serves"
        " sglang.srt.layers.activation.SiluAndMul"
    ]


@pytest.fixture
def silu_operator(tmp_path, monkeypatch):
    """The SiluAndMul operator with no kernel but those the test puts in its directory, which
    AklrSiluAndMul is given in place of the plugin's: defined in a copy of its file in the test's own
    directory.
    """
    from aklr.plugins.sglang.layers.activation import layer

    directory = tmp_path.with_name(f"{tmp_path.name}_silu")
    directory.mkdir()
    shutil.copy(Path(layer.__file__).with_name("operator.py"), directory)
    monkeypatch.syspath_prepend(directory.parent)
    module = importlib.import_module(f"{directory.name}.operator")
    monkeypatch.setattr(layer, "operator", module)
    yield module.SiluAndMul
    del sys.modules[f"{directory.name}.operator"], sys.modules[directory.name]


def x_of(m: int) -> torch.Tensor:
    """x of m rows and 16 columns: sglang's own kernel does not take fewer on MI300X."""
    return torch.randn(m, 16, device="cuda").to(torch.bfloat16)


def test_without_a_kernel_silu_and_mul_is_sglangs_bit_for_bit(silu_operator):
    from sglang.srt.layers.activation import SiluAndMul

    from aklr.plugins.sglang.layers.activation.layer import AklrSiluAndMul

    ours, theirs = AklrSiluAndMul(), SiluAndMul()
    for x in (x_of(1), x_of(4), x_of(33), torch.randn(2, 3, 16, device="cuda").to(torch.bfloat16)):
        assert torch.equal(ours(x), theirs(x))


def test_a_call_with_a_qualified_kernel_runs_it_and_another_runs_sglangs(silu_operator):
    from sglang.srt.layers.activation import SiluAndMul

    from aklr.plugins.sglang.layers.activation.layer import AklrSiluAndMul

    workload = {
        "operator": silu_operator.name,
        "axes": {"m": {"fixed": 4}, "n": {"fixed": 16}},
        "inputs": {"x": {"tensor": {"dtype": "bfloat16"}}},
    }
    kernel = kernel_file([workload], SEVENS) | {"operator": silu_operator.name}
    write(silu_operator, "000000d1", kernel, results_file(silu_operator, "000000d1", kernel, [2.0]))
    ours, theirs = AklrSiluAndMul(), SiluAndMul()
    assert torch.equal(ours(x_of(4)), torch.full((4, 8), 7.0, dtype=torch.bfloat16, device="cuda"))
    x = x_of(5)
    assert torch.equal(ours(x), theirs(x))
    x = x_of(4).float()  # not the operator's dtype
    assert torch.equal(ours(x), theirs(x))
