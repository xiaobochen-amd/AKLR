# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The vLLM plugin's models: GLM-5.3's architecture built of AKLR's class, and what is checked before a
class is registered. No weights are loaded: the model built here is one of GLM-5.3's layout at small sizes,
its weights random. Run where vLLM is installed.
"""

import json
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from aklr.plugins.vllm import custom_ops, models, pluggable_layers
from aklr.plugins.vllm.models import VllmModel

pytest.importorskip("vllm")

GLM = "GlmMoeDsaForCausalLM"
OURS = "aklr.plugins.vllm.models.glm53.model:AklrGlm53ForCausalLM"
HIDDEN, LAYERS = 256, 4

# GLM-5.3's config.json, the sizes made small and the fp8 quantization left out: one dense layer, then MoEs
TINY_GLM53 = {
    "architectures": [GLM],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "dtype": "bfloat16",
    "eos_token_id": [1],
    "ep_size": 1,
    "first_k_dense_replace": 1,
    "head_dim": 32,
    "hidden_act": "silu",
    "hidden_size": HIDDEN,
    "index_head_dim": 32,
    "index_n_heads": 4,
    "index_share_for_mtp_iteration": True,
    "index_skip_topk_offset": 3,
    "index_topk": 16,
    "index_topk_freq": 4,
    "index_topk_pattern": None,
    "indexer_rope_interleave": True,
    "indexer_types": ["full", "full", "full", "shared"],
    "initializer_range": 0.02,
    "intermediate_size": 512,
    "kv_lora_rank": 32,
    "max_position_embeddings": 4096,
    "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
    "model_type": "glm_moe_dsa",
    "moe_intermediate_size": 64,
    "moe_layer_freq": 1,
    "moe_router_dtype": "float32",
    "n_group": 1,
    "n_routed_experts": 8,
    "n_shared_experts": 1,
    "norm_topk_prob": True,
    "num_attention_heads": 4,
    "num_experts_per_tok": 2,
    "num_hidden_layers": LAYERS,
    "num_key_value_heads": 4,
    "num_nextn_predict_layers": 1,
    "pad_token_id": 1,
    "pretraining_tp": 1,
    "q_lora_rank": 64,
    "qk_head_dim": 48,
    "qk_nope_head_dim": 32,
    "qk_rope_head_dim": 16,
    "rms_norm_eps": 1e-05,
    "rope_interleave": True,
    "rope_parameters": {"rope_theta": 8000000, "rope_type": "default"},
    "routed_scaling_factor": 2.5,
    "scoring_func": "sigmoid",
    "tie_word_embeddings": False,
    "topk_group": 1,
    "topk_method": "noaux_tc",
    "transformers_version": "5.15.0",
    "use_cache": True,
    "v_head_dim": 32,
    "vocab_size": 1024,
}


def resolved(architecture: str = GLM) -> type:
    """The class vLLM builds a model of the architecture of, as its loader finds it."""
    from vllm import ModelRegistry

    config = SimpleNamespace(model_impl="vllm", runner_type="generate", convert_type="none")
    return ModelRegistry.resolve_model_cls(architecture, config)[0]


def declare(monkeypatch, *declared: VllmModel) -> None:
    """These as the models the plugin's directories declare."""
    monkeypatch.setattr(models, "declared_models", lambda: list(declared))


def glm53(**changes: Any) -> VllmModel:
    """The plugin's declaration of GLM-5.3, with changes."""
    from aklr.plugins.vllm.models.glm53.model import AklrGlm53ForCausalLM

    declaration = {"architecture": GLM, "cls": AklrGlm53ForCausalLM, "version": "==0.35.0"}
    return VllmModel(**(declaration | changes))


def test_vllm_resolves_the_architecture_to_aklrs_class(logged):
    from vllm.models.deepseek_v32 import DeepseekV32ForCausalLM

    assert resolved() is DeepseekV32ForCausalLM  # vLLM's own, for the GPUs here
    models.register()
    ours = resolved()
    assert f"{ours.__module__}:{ours.__name__}" == OURS
    assert issubclass(ours, DeepseekV32ForCausalLM)
    assert ours.model_cls.__name__ == "AklrGlm53Model"
    assert logged == [f"{OURS} serves {GLM}"]
    models.register()  # again: nothing changes
    assert resolved() is ours


@pytest.mark.parametrize("off", ["AKLR_PLUGIN", "AKLR_PLUGIN_VLLM"])
def test_switched_off_the_architecture_is_vllms(monkeypatch, logged, off):
    theirs = resolved()
    monkeypatch.setenv(off, "0")
    models.register()
    assert resolved() is theirs and not logged


@pytest.mark.parametrize(
    ("declared", "error"),
    [
        # two declare the architecture
        ([glm53(), glm53(cls=torch.nn.Identity)], f"{GLM} is named by {OURS} and "),
        # vLLM has no model of the architecture: nothing to take the place of
        ([glm53(architecture="NoSuchForCausalLM")], "vLLM has no model of architecture NoSuchForCausalLM"),
    ],
)
def test_what_fails_a_check_raises_and_nothing_is_registered(monkeypatch, declared, error):
    from vllm import ModelRegistry

    before = dict(ModelRegistry.models)
    declare(monkeypatch, glm53(architecture="DeepseekV32ForCausalLM"), *declared)
    with pytest.raises(ValueError, match=error):
        models.register()
    assert ModelRegistry.models == before


def test_a_model_for_another_vllm_is_left_to_vllm_and_the_others_are_registered(monkeypatch, logged):
    from vllm import ModelRegistry

    theirs = ModelRegistry.models["DeepseekV32ForCausalLM"]
    declare(monkeypatch, glm53(architecture="DeepseekV32ForCausalLM", version="==0.0.1"), glm53())
    models.register()
    assert ModelRegistry.models["DeepseekV32ForCausalLM"] is theirs
    assert resolved().__name__ == "AklrGlm53ForCausalLM"
    assert [" serves " in line for line in logged] == [False, True] and "is not ==0.0.1" in logged[0]


@pytest.mark.parametrize("theirs", ["their_plugin.model:Theirs", torch.nn.Identity])
def test_an_architecture_another_plugin_has_registered_raises_and_names_the_way_to_choose(theirs):
    from vllm import ModelRegistry

    ModelRegistry.register_model(GLM, theirs)
    registered = ModelRegistry.models[GLM]
    with pytest.raises(ValueError, match=f"another plugin has a class for {GLM} too.*VLLM_PLUGINS"):
        models.register()
    assert ModelRegistry.models[GLM] is registered


def test_a_directory_that_does_not_import_raises(tmp_path, monkeypatch):
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "__init__.py").write_text("raise RuntimeError('broken')\n")
    monkeypatch.setattr(models, "__path__", [*models.__path__, str(tmp_path)])
    with pytest.raises(RuntimeError, match="broken"):
        models.declared_models()


@pytest.fixture
def build(tmp_path, one_gpu):
    """Builds the small GLM-5.3 as vLLM's loader builds a model, of the classes registered at the time,
    and fills its weights: the same values each time.
    """
    from vllm.config import ModelConfig, VllmConfig
    from vllm.model_executor.model_loader.utils import initialize_model, process_weights_after_loading
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    reset_workspace_manager()
    init_workspace_manager(torch.device("cuda"))  # a worker's, which the attention layers take buffers from

    def build(name, **settings):
        # a directory for each model: vLLM remembers the class it found for a model's path. And a config
        # for each: vLLM keeps a model's layers by name in its config
        (tmp_path / name).mkdir()
        (tmp_path / name / "config.json").write_text(json.dumps(TINY_GLM53))
        model_config = ModelConfig(model=str(tmp_path / name), dtype="bfloat16")
        config = VllmConfig(model_config=model_config, **settings)
        torch.set_default_dtype(torch.bfloat16)  # as vLLM's loader sets it while it builds a model
        try:
            with torch.device("cuda"):
                model = initialize_model(config)
        finally:
            torch.set_default_dtype(torch.float32)
        for index, parameter in enumerate(model.parameters()):
            generator = torch.Generator(device="cuda").manual_seed(index)
            values = torch.randn(parameter.shape, generator=generator, device="cuda") * 0.05
            parameter.data.copy_(values.to(parameter.dtype))
        # what vLLM's loader does once the weights are in: a MoE picks its kernel here
        process_weights_after_loading(model, config.model_config, torch.device("cuda"))
        return model, config

    yield build
    reset_workspace_manager()


@pytest.fixture
def model_log(monkeypatch):
    """The lines AKLR's GLM-5.3 logs while it is built, as text."""
    from aklr.plugins.vllm.models.glm53 import model as glm53_model

    lines: list[str] = []
    log = SimpleNamespace(info=lambda text, *values: lines.append(text % values))
    monkeypatch.setattr(glm53_model, "logger", log)
    return lines


@pytest.fixture
def moe_is_written_for_any_server(monkeypatch):
    """AKLR's MoE takes the small model's config, which its own check declines: one GPU, no quantization.
    A model built so holds the class, but its MoEs are not to be run: they hold no fp8 weights.
    """
    from aklr.plugins.vllm.models.glm53.layers.moe.layer import AklrGlm53MoEFp8

    monkeypatch.setattr(AklrGlm53MoEFp8, "config_disable_reasons", staticmethod(lambda vllm_config: []))


def test_the_model_vllm_builds_has_aklrs_classes_in_the_three_places(
    build, model_log, moe_is_written_for_any_server
):
    """The model class, the MoE of each sparse layer, the gate inside it, and the activation of the dense
    layer: vLLM's before the plugin is installed, AKLR's after, the weights the same.
    """
    from vllm.model_executor.models.deepseek_v2 import DeepseekV2MLP, DeepseekV2MoE

    theirs, _ = build("vllms")
    assert type(theirs).__name__ == "DeepseekV32ForCausalLM"
    assert [type(layer.mlp) for layer in theirs.model.layers] == [DeepseekV2MLP] + [DeepseekV2MoE] * 3

    custom_ops.register()
    pluggable_layers.register()
    models.register()
    ours, _ = build("aklrs")
    # the line a server's log has of each of its processes. SiluAndMul: the dense layer's, and the shared
    # expert's of each MoE, which vLLM builds unless it is told to merge it into the routed ones
    activations = sum(type(module).__name__ == "AklrSiluAndMul" for module in ours.modules())
    assert activations in (1, 4)
    assert model_log == [
        "AklrGlm53Model is built with 3 AklrGateLinear, 4 AklrGlm53DecoderLayer, 3 AklrGlm53MoEFp8, "
        f"{activations} AklrSiluAndMul"
    ]
    assert type(ours).__name__ == "AklrGlm53ForCausalLM"
    assert type(ours.model).__name__ == "AklrGlm53Model"
    dense, *sparse = [layer.mlp for layer in ours.model.layers]
    assert type(dense) is DeepseekV2MLP and type(dense.act_fn).__name__ == "AklrSiluAndMul"
    assert [type(mlp).__name__ for mlp in sparse] == ["AklrGlm53MoEFp8"] * 3
    assert all(isinstance(mlp, DeepseekV2MoE) for mlp in sparse)  # what vLLM finds a model's MoEs by
    assert all(type(mlp.gate).__name__ == "AklrGateLinear" for mlp in sparse)

    def parameters(model):
        return [(name, tuple(p.shape), p.dtype) for name, p in model.named_parameters()]

    assert parameters(ours) == parameters(theirs)  # a checkpoint loads into either
    assert len(ours.moe_layers) == len(theirs.moe_layers) == 3  # vLLM's set_moe_parameters found them


def test_the_layers_of_aklrs_model_give_vllms_results(build):
    """The dense layer and a MoE of the small model, which is built with vLLM's MoE: AKLR's activation in
    the one, AKLR's gate in the other.
    """
    from vllm.forward_context import set_forward_context

    theirs, their_config = build("vllms")
    custom_ops.register()
    pluggable_layers.register()
    models.register()
    ours, our_config = build("aklrs")
    assert type(ours.model.layers[0].mlp.act_fn).__name__ == "AklrSiluAndMul"
    assert type(ours.model.layers[1].mlp.gate).__name__ == "AklrGateLinear"
    generator = torch.Generator(device="cuda").manual_seed(0)
    for m in (1, 5, 33):
        h = torch.randn(m, HIDDEN, generator=generator, device="cuda").to(torch.bfloat16)
        results = []
        for model, config in ((theirs, their_config), (ours, our_config)):
            # as vLLM's own MoE tests run a layer: a forward context of no attention
            with torch.inference_mode(), set_forward_context(None, config):
                results.append([model.model.layers[0].mlp(h), model.model.layers[1].mlp(h)])
        for mine, vllms in zip(results[1], results[0], strict=True):
            assert torch.isfinite(mine.float()).all() and torch.equal(mine, vllms)


def test_a_server_aklrs_moe_is_not_written_for_is_built_with_vllms_and_the_log_tells_why(build, model_log):
    from vllm.model_executor.models.deepseek_v2 import DeepseekV2MLP, DeepseekV2MoE

    models.register()
    ours, _ = build("aklrs")  # one GPU and no quantization: not what a MoE of AKLR's is written for
    assert type(ours.model).__name__ == "AklrGlm53Model"
    assert [type(layer.mlp) for layer in ours.model.layers] == [DeepseekV2MLP] + [DeepseekV2MoE] * 3
    fp8, mxfp4, built = model_log
    # then what the GPU and vLLM's settings here miss
    assert fp8.startswith(
        "AklrGlm53Model has vLLM's MoE, not AklrGlm53MoEFp8: tensor parallel size 1 is not 8; "
        "the weights are not quantized, fp8 is required"
    )
    assert mxfp4.startswith(
        "AklrGlm53Model has vLLM's MoE, not AklrGlm53MoEMxfp4: tensor parallel size 1 is not 8; "
        "the weights are not quantized, a Quark MXFP4 checkpoint is required"
    )
    assert built == "AklrGlm53Model is built with 4 AklrGlm53DecoderLayer"


def test_a_server_is_built_with_the_first_of_aklrs_moes_it_misses_nothing_of(build, model_log, monkeypatch):
    """A model's MoEs are of one class: the MXFP4 one where the fp8 one alone has a reason
    against the server. Not to be run: the small model holds no MXFP4 weights.
    """
    from aklr.plugins.vllm.models.glm53.layers.moe.layer import AklrGlm53MoEMxfp4

    monkeypatch.setattr(AklrGlm53MoEMxfp4, "config_disable_reasons", staticmethod(lambda vllm_config: []))
    models.register()
    ours, _ = build("aklrs")
    assert [type(layer.mlp).__name__ for layer in ours.model.layers[1:]] == ["AklrGlm53MoEMxfp4"] * 3
    assert model_log == ["AklrGlm53Model is built with 4 AklrGlm53DecoderLayer, 3 AklrGlm53MoEMxfp4"]


@pytest.mark.parametrize("moe", ["vLLM's", "AKLR's"])
def test_the_model_and_its_layers_are_built_as_vllm_builds_them(build, moe, request):
    """AKLR's model and decoder layers are built by vLLM's constructors written again: all they hold is
    what vLLM's hold, but for the classes that are AKLR's.
    """
    if moe == "AKLR's":
        request.getfixturevalue("moe_is_written_for_any_server")
    theirs, _ = build("vllms")
    models.register()
    ours, _ = build("aklrs")

    def modules(model):
        return dict(model.named_modules())

    assert list(modules(ours)) == list(modules(theirs))
    for name, mine in modules(ours).items():
        vllms = modules(theirs)[name]
        assert isinstance(mine, type(vllms)), name  # vLLM's class, or AKLR's subclass of it
        # an AKLR class holds its call into AKLR besides, and the model what --monokernel asks of it
        assert vars(mine).keys() - {"_dispatch", "monokernel", "mono"} == vars(vllms).keys(), name
        for attribute, value in vars(vllms).items():
            if isinstance(value, bool | int | float | str | tuple | frozenset | None):
                assert vars(mine)[attribute] == value, f"{name}.{attribute}"


# what a server AKLR's MoE is written for has: its model's routing, then its parallel and quantization
# settings
SERVER = {
    "scoring_func": "sigmoid",
    "topk_method": "noaux_tc",
    "n_group": 1,
    "topk_group": 1,
    "norm_topk_prob": True,
    "n_shared_experts": 1,
    "moe_router_dtype": "float32",
    "tp": 8,
    "ep": False,
    "sequence_parallel": False,
    "quantization": "fp8",
    "block": [128, 128],
}
# what the GPU and vLLM's settings give such a server
HERE = {"fnuz": True, "aiter": True, "merged": True}


@pytest.mark.parametrize(
    ("server", "here", "reasons"),
    [
        ({}, {}, []),
        ({"tp": 4}, {}, ["tensor parallel size 4 is not 8"]),
        ({"ep": True}, {}, ["expert parallel is on"]),
        ({"sequence_parallel": True}, {}, ["sequence parallel MoE is on"]),
        ({"quantization": None}, {}, ["the weights are not quantized, fp8 is required"]),
        ({"quantization": "mxfp4"}, {}, ["the weights are mxfp4, fp8 is required"]),
        ({"block": None}, {}, ["the fp8 weights' block size is None, not [128, 128]"]),
        ({}, {"fnuz": False}, ["the GPU's fp8 is not e4m3fnuz"]),
        ({}, {"aiter": False}, ["aiter's fused MoE is off, VLLM_ROCM_USE_AITER=1 is required"]),
        (
            {},
            {"merged": False},
            ["the shared expert is not merged into the routed ones, VLLM_ROCM_USE_AITER_FUS"],
        ),
        (
            {"n_group": 2, "moe_router_dtype": None},
            {},
            ["the model's n_group is 2, not 1", "the model's moe_router_dtype is None, not float32"],
        ),
        (
            {"tp": 1, "ep": True, "quantization": None},
            {},
            ["tensor parallel size 1 is not 8", "expert parallel is on", "the weights are not"],
        ),
    ],
)
def test_what_aklrs_moe_asks_of_a_server(monkeypatch, server, here, reasons):
    from aklr.plugins.vllm.models.glm53.layers.moe import layer

    server, here = SERVER | server, HERE | here
    quantization, block = server.pop("quantization"), server.pop("block")
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=server.pop("tp"),
            enable_expert_parallel=server.pop("ep"),
            use_sequence_parallel_moe=server.pop("sequence_parallel"),
        ),
        quant_config=quantization and SimpleNamespace(get_name=lambda: quantization, weight_block_size=block),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(**server)),
    )
    monkeypatch.setattr(layer.current_platform, "is_fp8_fnuz", lambda: here["fnuz"])
    monkeypatch.setattr(layer.rocm_aiter_ops, "is_fused_moe_enabled", lambda: here["aiter"])
    monkeypatch.setattr(layer.rocm_aiter_ops, "is_fusion_moe_shared_experts_enabled", lambda: here["merged"])
    told = layer.AklrGlm53MoEFp8.config_disable_reasons(config)
    assert len(told) == len(reasons)
    assert all(line.startswith(start) for line, start in zip(told, reasons, strict=True))


# of a tensor in MXFP4, as a Quark checkpoint has it: fp4 values and an e8m0 scale per 32 columns
FP4 = {
    "dtype": "fp4",
    "qscheme": "per_group",
    "ch_axis": -1,
    "group_size": 32,
    "block_size": None,
    "symmetric": None,
    "round_method": "half_even",
    "scale_type": "float",
    "zero_point_type": "int32",
    "scale_format": "e8m0",
    "scale_calculation_mode": "even",
    "mx_element_dtype": None,
    "observer_cls": "PerBlockMXObserver",
    "is_scale_quant": False,
}
# a Quark checkpoint's quantization_config whose experts are MXFP4, weights and inputs
QUARK = {
    "quant_method": "quark",
    "global_quant_config": {
        "input_tensors": FP4 | {"is_dynamic": True},
        "output_tensors": None,
        "weight": FP4 | {"is_dynamic": False},
        "bias": None,
        "target_device": None,
    },
    "exclude": [],
    "layer_type_quant_config": {},
    "layer_quant_config": {},
    "export": {
        "kv_cache_group": [],
        "min_kv_scale": 0.0,
        "pack_method": "reorder",
        "weight_format": "real_quantized",
        "weight_merge_groups": None,
    },
}
# of a tensor in fp8 at one scale, as a Quark checkpoint has it: a weight's, and an input's
FP8_WEIGHT = {"dtype": "fp8_e4m3", "qscheme": "per_tensor", "is_dynamic": False, "symmetric": True}
FP8_INPUT = FP8_WEIGHT | {"is_dynamic": True}


@pytest.mark.parametrize(
    ("server", "here", "reasons"),
    [
        ({}, {}, []),
        ({"tp": 4, "ep": True}, {}, ["tensor parallel size 4 is not 8", "expert parallel is on"]),
        ({"quantization": None}, {}, ["the weights are not quantized, a Quark MXFP4 checkpoint is required"]),
        ({"quantization": "fp8"}, {}, ["the weights are fp8, a Quark MXFP4 checkpoint is required"]),
        (
            {"experts": {"weight": FP8_WEIGHT, "input_tensors": FP8_INPUT}},
            {},
            ["the experts' weights are not MXFP4"],
        ),
        ({"experts": {"input_tensors": None}}, {}, ["the experts' inputs are not quantized to MXFP4"]),
        ({"experts": {"input_tensors": FP8_INPUT}}, {}, ["the experts' inputs are not quantized to MXFP4"]),
        ({}, {"gfx950": False}, ["the GPU is not gfx950"]),
        ({}, {"aiter": False}, ["aiter's fused MoE is off, VLLM_ROCM_USE_AITER=1 is required"]),
        ({"n_group": 2}, {"merged": False}, ["the shared expert is not merged", "the model's n_group is 2"]),
    ],
)
def test_what_aklrs_mxfp4_moe_asks_of_a_server(monkeypatch, server, here, reasons):
    """As the fp8 one's, but for the experts' format, which vLLM's own reading of a Quark checkpoint's
    config tells, and the GPU.
    """
    from vllm.model_executor.layers.quantization.quark.quark import QuarkConfig

    from aklr.plugins.vllm.models.glm53.layers.moe import layer

    server = SERVER | {"quantization": "quark", "experts": {}, "first_k_dense_replace": 1} | server
    here = HERE | {"gfx950": True} | here
    quantization, experts = server.pop("quantization"), server.pop("experts")
    if quantization == "quark":
        quant = QuarkConfig.from_config(
            QUARK | {"global_quant_config": QUARK["global_quant_config"] | experts}
        )
    else:
        quant = quantization and SimpleNamespace(get_name=lambda: quantization)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=server.pop("tp"),
            enable_expert_parallel=server.pop("ep"),
            use_sequence_parallel_moe=server.pop("sequence_parallel"),
        ),
        quant_config=quant,
        model_config=SimpleNamespace(hf_config=SimpleNamespace(**server)),
    )
    monkeypatch.setattr(layer, "on_gfx950", lambda: here["gfx950"])
    monkeypatch.setattr(layer.rocm_aiter_ops, "is_fused_moe_enabled", lambda: here["aiter"])
    monkeypatch.setattr(layer.rocm_aiter_ops, "is_fusion_moe_shared_experts_enabled", lambda: here["merged"])
    told = layer.AklrGlm53MoEMxfp4.config_disable_reasons(config)
    assert len(told) == len(reasons)
    assert all(line.startswith(start) for line, start in zip(told, reasons, strict=True))


def test_a_server_without_monokernel_has_no_mono_kernel(build):
    models.register()
    model, _ = build("plain")

    assert model.model.mono is None


def test_monokernel_in_a_server_the_mono_kernel_cannot_run_is_refused_when_the_model_is_built(build):
    from vllm.config import KernelConfig

    models.register()
    # the small model's server: one GPU, its weights not quantized
    told = r"--monokernel cannot run this setup: .*tensor parallel size 1 is not 8; .*fp8 is required"
    with pytest.raises(ValueError, match=told):
        build("mono", kernel_config=KernelConfig(monokernel=True))


def test_with_monokernel_the_mono_kernel_is_built_after_the_weights_and_handed_the_steps_it_supports(
    build, monkeypatch
):
    from vllm.config import KernelConfig
    from vllm.models.deepseek_v32.amd.model import DeepseekV32Model

    from aklr.plugins.vllm.models.glm53 import model as glm53_model

    class Mono:
        """In place of the mono kernel's MonoRunner: supports the steps of 4 rows."""

        def __init__(self, model):
            self.loaded = bool(model.embed_tokens.weight.abs().sum() > 0)  # the weights are the test's

        def supports_step(self, positions, inputs_embeds):
            return positions.shape[0] == 4

        def forward(self, *given):
            return ("the mono kernel's", *given)

    monkeypatch.setattr(glm53_model.mono_spec, "config_disable_reasons", lambda vllm_config: [])
    monkeypatch.setattr(glm53_model.mono_spec, "build", Mono)
    monkeypatch.setattr(DeepseekV32Model, "forward", lambda self, *given: ("vLLM's", *given))
    models.register()
    model, _ = build("mono", kernel_config=KernelConfig(monokernel=True))
    inner = model.model

    assert isinstance(inner.mono, Mono) and inner.mono.loaded
    ids, positions = torch.zeros(4, dtype=torch.int32), torch.arange(4)
    assert inner(ids, positions) == ("the mono kernel's", ids, positions, None, None)
    ids, positions = torch.zeros(5, dtype=torch.int32), torch.arange(5)
    assert inner(ids, positions) == ("vLLM's", ids, positions, None, None)


# a server the mono kernel runs, on gfx950; graphs and compilation are names of vLLM's CUDAGraphMode and
# CompilationMode
MONO_SERVER = {
    "gfx950": True,
    "tp": 8,
    "pp": 1,
    "dp": 1,
    "ep": False,
    "quantization": "fp8",
    "block": [128, 128],
    "kv_cache": "fp8_e4m3",
    "speculative": None,
    "compilation": "VLLM_COMPILE",
    "graphs": "FULL_AND_PIECEWISE",
    "ubatching": False,
    "sleep_mode": False,
    "cpu_offload_gb": 0,
    "offload_group_size": 0,
    "weight_transfer": None,
}


@pytest.mark.parametrize(
    ("server", "reasons"),
    [
        ({}, []),
        ({"speculative": "mtp"}, []),
        ({"graphs": "FULL_DECODE_ONLY"}, []),
        ({"graphs": "NONE"}, []),
        ({"graphs": None}, []),
        ({"compilation": "NONE"}, []),
        ({"gfx950": False}, ["the GPU is not gfx950"]),
        ({"tp": 4}, ["tensor parallel size 4 is not 8"]),
        ({"pp": 2}, ["pipeline parallel is on"]),
        ({"dp": 2}, ["data parallel is on"]),
        ({"ep": True}, ["expert parallel is on"]),
        ({"quantization": None}, ["the weights are not quantized, fp8 is required"]),
        ({"block": None}, ["the fp8 weights' block size is None, not [128, 128]"]),
        ({"kv_cache": "auto"}, ["the KV cache is auto, not fp8_e4m3 (--kv-cache-dtype fp8_e4m3)"]),
        ({"speculative": "ngram"}, ["speculative decoding is ngram, not mtp"]),
        ({"compilation": "STOCK_TORCH_COMPILE"}, ["the model's forward is compiled by torch.compile"]),
        ({"graphs": "PIECEWISE"}, ["the CUDA graphs of decode steps are PIECEWISE, not FULL"]),
        ({"ubatching": True}, ["dual-batch overlap is on"]),
        ({"sleep_mode": True}, ["sleep mode is on"]),
        ({"cpu_offload_gb": 4}, ["weights are offloaded to the CPU"]),
        ({"offload_group_size": 2}, ["weights are offloaded to the CPU"]),
        ({"weight_transfer": object()}, ["weight updates are on"]),
        (
            {"tp": 1, "kv_cache": "auto", "graphs": "PIECEWISE", "sleep_mode": True},
            ["tensor parallel size 1", "the KV cache is auto", "the CUDA graphs of", "sleep mode is on"],
        ),
    ],
)
def test_what_the_mono_kernel_asks_of_a_server(monkeypatch, server, reasons):
    from vllm.config import CompilationMode
    from vllm.config.compilation import CUDAGraphMode

    from aklr.plugins.vllm.models.glm53.mono import spec

    server = MONO_SERVER | server
    quantization, block, method = server["quantization"], server["block"], server["speculative"]
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=server["tp"],
            pipeline_parallel_size=server["pp"],
            data_parallel_size=server["dp"],
            enable_expert_parallel=server["ep"],
            use_ubatching=server["ubatching"],
        ),
        quant_config=quantization and SimpleNamespace(get_name=lambda: quantization, weight_block_size=block),
        cache_config=SimpleNamespace(cache_dtype=server["kv_cache"]),
        speculative_config=method and SimpleNamespace(method=method),
        compilation_config=SimpleNamespace(
            mode=CompilationMode[server["compilation"]],
            cudagraph_mode=server["graphs"] and CUDAGraphMode[server["graphs"]],
        ),
        model_config=SimpleNamespace(enable_sleep_mode=server["sleep_mode"]),
        offload_config=SimpleNamespace(
            uva=SimpleNamespace(cpu_offload_gb=server["cpu_offload_gb"]),
            prefetch=SimpleNamespace(offload_group_size=server["offload_group_size"]),
        ),
        weight_transfer_config=server["weight_transfer"],
    )
    monkeypatch.setattr(spec, "on_gfx950", lambda: server["gfx950"])
    told = spec.config_disable_reasons(config)
    assert len(told) == len(reasons)
    assert all(line.startswith(start) for line, start in zip(told, reasons, strict=True))
