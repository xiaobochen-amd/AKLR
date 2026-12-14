# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The sglang plugin's models: GLM-5.3's architecture found to be AKLR's class, what is checked before a
class is registered, and how AKLR's classes differ from sglang's they copy. No model is built here: a
server is what builds one. Run where sglang is installed.
"""

import ast
import difflib
import importlib
import inspect
import itertools
import textwrap
from types import SimpleNamespace

import pytest
import torch

from aklr.plugins.sglang import models
from aklr.plugins.sglang.models import SglModel

registry = pytest.importorskip("sglang.srt.models.registry")

GLM = "GlmMoeDsaForCausalLM"
OURS = f"aklr.plugins.sglang.models.glm53.model:{GLM}"
SUBCLASS = "from sglang.srt.models import {module}\n\n\nclass {name}({module}.{of}):\n    pass\n"
numbers = itertools.count()


@pytest.fixture(autouse=True)
def sglang_as_it_was():
    """After the test sglang's registry holds what it held before it: what a test registers is gone. So is
    what a test declares; what the plugin's own directories declare stays, as they are imported once.
    """
    architectures, declared = dict(registry.ModelRegistry.models), list(models._declared)
    yield
    registry.ModelRegistry.models.clear()
    registry.ModelRegistry.models.update(architectures)
    models._declared[:] = [
        one
        for one in models._declared
        if one in declared or one.cls.__module__.startswith("aklr.plugins.sglang.")
    ]


@pytest.fixture
def logged(monkeypatch):
    """The lines the plugin logs while it registers, as text."""
    lines: list[str] = []
    monkeypatch.setattr(
        models, "logger", SimpleNamespace(info=lambda text, *values: lines.append(text % values))
    )
    return lines


@pytest.fixture
def made(tmp_path, monkeypatch):
    """Makes a directory of a model, of the test's own, its model.py of the source given with the class
    named its EntryClass, and gives the class. Each has a name of its own, as sglang remembers the classes
    it found in one.
    """
    monkeypatch.syspath_prepend(tmp_path)

    def make(source: str, name: str) -> type:
        package = f"aklr_test_models_{next(numbers)}"
        (tmp_path / package).mkdir()
        (tmp_path / package / "__init__.py").write_text("")
        (tmp_path / package / "model.py").write_text(f"{source}\n\nEntryClass = {name}\n")
        return getattr(importlib.import_module(f"{package}.model"), name)

    return make


def declare(monkeypatch, *declared: SglModel) -> None:
    """These as the models the plugin's directories declare."""
    monkeypatch.setattr(models, "declared_models", lambda: list(declared))


def glm53(**changes) -> SglModel:
    """The plugin's declaration of GLM-5.3, with changes."""
    from aklr.plugins.sglang.models.glm53.model import GlmMoeDsaForCausalLM

    declaration = {"architecture": GLM, "cls": GlmMoeDsaForCausalLM, "version": "==1.0.0"}
    return SglModel(**(declaration | changes))


def resolved(architecture: str = GLM) -> type:
    """The class sglang builds a model of the architecture of, as its loader finds it."""
    return registry.ModelRegistry.resolve_model_cls([architecture])[0]


def test_sglang_resolves_the_architecture_to_aklrs_class(logged):
    from sglang.srt.models import glm4_moe

    assert resolved() is glm4_moe.GlmMoeDsaForCausalLM
    others = {name: cls for name, cls in registry.ModelRegistry.models.items() if name != GLM}
    models.register()
    ours = resolved()
    assert f"{ours.__module__}:{ours.__name__}" == OURS
    assert issubclass(ours, glm4_moe.GlmMoeDsaForCausalLM)
    assert logged == [f"{OURS} serves {GLM}"]
    models.register()  # again: nothing changes
    assert resolved() is ours
    assert {name: cls for name, cls in registry.ModelRegistry.models.items() if name != GLM} == others


@pytest.mark.parametrize("off", ["AKLR_PLUGIN", "AKLR_PLUGIN_SGLANG"])
def test_switched_off_the_architecture_is_sglangs(monkeypatch, logged, off):
    theirs = resolved()
    monkeypatch.setenv(off, "0")
    models.register()
    assert resolved() is theirs and not logged


def test_a_model_for_another_sglang_is_left_to_sglang_and_the_others_are_registered(
    monkeypatch, logged, made
):
    theirs = resolved("DeepseekV3ForCausalLM")
    name = "DeepseekV3ForCausalLM"
    other = made(SUBCLASS.format(module="deepseek_v2", name=name, of=name), name)
    declare(monkeypatch, glm53(architecture=name, cls=other, version="==0.0.1"), glm53())
    models.register()
    assert resolved(name) is theirs
    assert f"{resolved().__module__}:{resolved().__name__}" == OURS
    assert [" serves " in line for line in logged] == [False, True] and "is not ==0.0.1" in logged[0]


@pytest.mark.parametrize(
    ("source", "name", "architecture", "error"),
    [
        # sglang has no model of the architecture: nothing to take the place of
        (
            "import torch\n\n\nclass NoSuchForCausalLM(torch.nn.Module):\n    pass\n",
            "NoSuchForCausalLM",
            "NoSuchForCausalLM",
            "sglang has no model of architecture NoSuchForCausalLM",
        ),
        # not a subclass of sglang's class for the architecture
        (
            "import torch\n\n\nclass DeepseekV3ForCausalLM(torch.nn.Module):\n    pass\n",
            "DeepseekV3ForCausalLM",
            "DeepseekV3ForCausalLM",
            "does not inherit sglang's <class 'sglang.srt.models.deepseek_v2.DeepseekV3ForCausalLM'>",
        ),
        # the class has another name than its architecture's, which sglang registers a class by
        (
            SUBCLASS.format(module="deepseek_v2", name="Other", of="DeepseekV3ForCausalLM"),
            "Other",
            "DeepseekV3ForCausalLM",
            r"its EntryClass is to name the classes it declares.*\['DeepseekV3ForCausalLM'\]",
        ),
    ],
)
def test_what_fails_a_check_raises_and_nothing_is_registered(
    monkeypatch, made, source, name, architecture, error
):
    other = made(source, name)
    before = dict(registry.ModelRegistry.models)
    declare(monkeypatch, glm53(), glm53(architecture=architecture, cls=other))
    with pytest.raises(ValueError, match=error):
        models.register()
    assert registry.ModelRegistry.models == before


def test_an_architecture_two_classes_name_raises(monkeypatch, made):
    other = made(SUBCLASS.format(module="glm4_moe", name=GLM, of=GLM), GLM)
    before = dict(registry.ModelRegistry.models)
    declare(monkeypatch, glm53(), glm53(cls=other))
    with pytest.raises(ValueError, match=f"{GLM} is named by {OURS} and {other.__module__}:{GLM}"):
        models.register()
    assert registry.ModelRegistry.models == before


def test_an_architecture_another_plugin_has_registered_raises_and_names_the_way_to_choose():
    class Theirs(torch.nn.Module):
        pass

    registry.ModelRegistry.models[GLM] = Theirs
    with pytest.raises(ValueError, match=f"another plugin has a class for {GLM} too.*SGLANG_PLUGINS"):
        models.register()
    assert registry.ModelRegistry.models[GLM] is Theirs


def test_a_directory_that_does_not_import_raises(tmp_path, monkeypatch):
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "__init__.py").write_text("raise RuntimeError('broken')\n")
    monkeypatch.setattr(models, "__path__", [*models.__path__, str(tmp_path)])
    with pytest.raises(RuntimeError, match="broken"):
        models.declared_models()


def test_the_decorator_declares_the_class_and_leaves_it_as_it_is():
    class Made(torch.nn.Module):
        pass

    assert models.sgl_model(architecture=GLM, version=">=0")(Made) is Made
    assert models._declared[-1] == SglModel(architecture=GLM, cls=Made, version=">=0")
    assert models._declared[-1] not in models.declared_models()  # not of a directory of the plugin


def test_the_plugins_directories_declare_glm53():
    assert models.declared_models() == [glm53()]


def statements(cls: type) -> list[str]:
    """The statements of the class's __init__, each written out on lines of its own: the same for the same
    code, however it is broken into lines and commented.
    """
    function = ast.parse(textwrap.dedent(inspect.getsource(cls.__init__))).body[0]
    return ast.unparse(function.body).splitlines()


def parameters(cls: type) -> list[tuple[str, object, object]]:
    return [(p.name, p.default, p.kind) for p in inspect.signature(cls.__init__).parameters.values()]


# AKLR's class, sglang's class whose __init__ it copies, how the statements sglang's alone has begin, and
# how those AKLR's alone has begin
COPIES = [
    (
        "DeepseekV2DecoderLayer",
        "DeepseekV2DecoderLayer",
        ["super().__init__()", "self.mlp = DeepseekV2MoE("],
        ["torch.nn.Module.__init__(self)", "moe_quant_config = ", "moe = next(", "self.mlp = moe("],
    ),
    (
        "DeepseekV2Model",
        "DeepseekV2Model",
        [
            "super().__init__()",
            "self.layers, self.start_layer, self.end_layer = make_pp_layers(",  # a dict(...) written {...}
            "self.next_full_attention_layer_id = dict(zip(",
            "self.gemm_output_zero_allocator_size = get_dsv3_gemm_output_zero_allocator_size(",
        ],
        [
            "torch.nn.Module.__init__(self)",
            "self.layers, self.start_layer, self.end_layer = make_pp_layers(",
            "self.next_full_attention_layer_id = dict(itertools.pairwise(",
            "self.gemm_output_zero_allocator_size = deepseek_v2.get_dsv3_gemm_output_zero_allocator_size(",
        ],
    ),
    (
        "GlmMoeDsaForCausalLM",
        "DeepseekV2ForCausalLM",
        ["super().__init__()"],
        ["torch.nn.Module.__init__(self)", "self._log_what_is_built("],
    ),
]


@pytest.mark.parametrize(("ours", "theirs", "sglangs_alone", "aklrs_alone"), COPIES)
def test_a_constructor_is_sglangs_but_for_the_class_it_builds(ours, theirs, sglangs_alone, aklrs_alone):
    from sglang.srt.models import deepseek_v2

    from aklr.plugins.sglang.models.glm53 import model

    ours, theirs = getattr(model, ours), getattr(deepseek_v2, theirs)
    assert issubclass(ours, theirs) and parameters(ours) == parameters(theirs)
    differ = list(difflib.unified_diff(statements(theirs), statements(ours), n=0, lineterm=""))[2:]
    for sign, begins in (("-", sglangs_alone), ("+", aklrs_alone)):
        lines = [line[1:].strip() for line in differ if line.startswith(sign)]
        assert len(lines) == len(begins)
        assert all(line.startswith(begin) for line, begin in zip(lines, begins, strict=True)), lines


GLM53_ROUTING = {
    "scoring_func": "sigmoid",
    "n_group": 1,
    "topk_group": 1,
    "norm_topk_prob": True,
    "n_shared_experts": 1,
}
FP8 = {"is_checkpoint_fp8_serialized": True, "weight_block_size": [128, 128]}


@pytest.mark.parametrize(
    ("quantized", "routing", "fnuz", "reasons"),
    [
        (FP8, {}, True, []),
        (None, {}, True, ["the weights are not fp8"]),
        ({"is_checkpoint_fp8_serialized": True, "use_mxfp8": True}, {}, True, ["the weights are not fp8"]),
        (
            {"is_checkpoint_fp8_serialized": True, "weight_block_size": [1, 128]},
            {},
            True,
            ["the weights' scales are for blocks of [1, 128], not [128, 128]"],
        ),
        (
            {"is_checkpoint_fp8_serialized": True},
            {},
            True,
            ["the weights' scales are for blocks of None, not [128, 128]"],
        ),
        (FP8, {}, False, ["the GPU's fp8 is not e4m3fnuz"]),
        (
            FP8,
            {"n_group": 8, "topk_group": 4},
            True,
            ["the model's n_group is 8, not 1", "the model's topk_group is 4, not 1"],
        ),
    ],
)
def test_aklrs_fp8_moe_is_for_glm53s_routing_and_block_fp8_weights_on_a_gpu_of_e4m3fnuz(
    monkeypatch, quantized, routing, fnuz, reasons
):
    from sglang.srt.layers.quantization.fp8 import Fp8Config

    from aklr.plugins.sglang.models.glm53.layers.moe import layer

    monkeypatch.setattr(layer, "is_fp8_fnuz", lambda: fnuz)
    quant_config = None if quantized is None else Fp8Config(**quantized)
    config = SimpleNamespace(**(GLM53_ROUTING | routing))
    assert layer.AklrGlm53MoEFp8.config_disable_reasons(config, quant_config) == reasons


@pytest.mark.parametrize(
    ("takes_more", "rows", "reason"),
    [(False, 4, None), (True, 4, "it passes more than hidden_states"), (False, 0, "it has no rows")],
)
def test_a_call_with_more_than_hidden_states_or_without_rows_is_sglangs(takes_more, rows, reason):
    from aklr.plugins.sglang.models.glm53.layers.moe.layer import _call_disable_reason

    assert _call_disable_reason(takes_more, rows) == reason


def test_aklrs_moe_takes_what_sglangs_forward_takes():
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

    from aklr.plugins.sglang.models.glm53.layers.moe.layer import AklrGlm53MoEFp8

    def called_with(cls):
        parameters = inspect.signature(cls.forward).parameters.values()
        return [(p.name, p.default, p.kind) for p in parameters]

    assert called_with(AklrGlm53MoEFp8) == called_with(DeepseekV2MoE)
