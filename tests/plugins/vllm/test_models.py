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
    models.install()
    ours = resolved()
    assert f"{ours.__module__}:{ours.__name__}" == OURS
    assert issubclass(ours, DeepseekV32ForCausalLM)
    assert ours.model_cls.__name__ == "AklrGlm53Model"
    assert logged == [f"{OURS} serves {GLM}"]
    models.install()  # again: nothing changes
    assert resolved() is ours


@pytest.mark.parametrize("off", ["AKLR_PLUGIN", "AKLR_PLUGIN_VLLM"])
def test_switched_off_the_architecture_is_vllms(monkeypatch, logged, off):
    theirs = resolved()
    monkeypatch.setenv(off, "0")
    models.install()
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
        models.install()
    assert ModelRegistry.models == before


def test_a_model_for_another_vllm_is_left_to_vllm_and_the_others_are_registered(monkeypatch, logged):
    from vllm import ModelRegistry

    theirs = ModelRegistry.models["DeepseekV32ForCausalLM"]
    declare(monkeypatch, glm53(architecture="DeepseekV32ForCausalLM", version="==0.0.1"), glm53())
    models.install()
    assert ModelRegistry.models["DeepseekV32ForCausalLM"] is theirs
    assert resolved().__name__ == "AklrGlm53ForCausalLM"
    assert [" serves " in line for line in logged] == [False, True] and "is not ==0.0.1" in logged[0]


@pytest.mark.parametrize("theirs", ["their_plugin.model:Theirs", torch.nn.Identity])
def test_an_architecture_another_plugin_has_registered_raises_and_names_the_way_to_choose(theirs):
    from vllm import ModelRegistry

    ModelRegistry.register_model(GLM, theirs)
    registered = ModelRegistry.models[GLM]
    with pytest.raises(ValueError, match=f"another plugin has a class for {GLM} too.*VLLM_PLUGINS"):
        models.install()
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

    def build(name):
        # a directory for each model: vLLM remembers the class it found for a model's path. And a config
        # for each: vLLM keeps a model's layers by name in its config
        (tmp_path / name).mkdir()
        (tmp_path / name / "config.json").write_text(json.dumps(TINY_GLM53))
        config = VllmConfig(model_config=ModelConfig(model=str(tmp_path / name), dtype="bfloat16"))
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
    """AKLR's MoE takes the small model's config, which its own check declines: one GPU, no quantization."""
    from aklr.plugins.vllm.models.glm53.layers.moe.layer import AklrGlm53MoE

    monkeypatch.setattr(AklrGlm53MoE, "unmet", staticmethod(lambda vllm_config: []))


def test_the_model_vllm_builds_has_aklrs_classes_in_the_three_places(
    build, model_log, moe_is_written_for_any_server
):
    """The model class, the MoE of each sparse layer, the gate inside it, and the activation of the dense
    layer: vLLM's before the plugin is installed, AKLR's after, the weights and the results the same.
    """
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.models.deepseek_v2 import DeepseekV2MLP, DeepseekV2MoE

    theirs, their_config = build("vllms")
    assert type(theirs).__name__ == "DeepseekV32ForCausalLM"
    assert [type(layer.mlp) for layer in theirs.model.layers] == [DeepseekV2MLP] + [DeepseekV2MoE] * 3

    custom_ops.install()
    pluggable_layers.install()
    models.install()
    ours, our_config = build("aklrs")
    # the line a server's log has of each of its processes. SiluAndMul: the dense layer's, and the shared
    # expert's of each MoE, which vLLM builds unless it is told to merge it into the routed ones
    activations = sum(type(module).__name__ == "AklrSiluAndMul" for module in ours.modules())
    assert activations in (1, 4)
    assert model_log == [
        "AklrGlm53Model is built with 3 AklrGateLinear, 4 AklrGlm53DecoderLayer, 3 AklrGlm53MoE, "
        f"{activations} AklrSiluAndMul"
    ]
    assert type(ours).__name__ == "AklrGlm53ForCausalLM"
    assert type(ours.model).__name__ == "AklrGlm53Model"
    dense, *sparse = [layer.mlp for layer in ours.model.layers]
    assert type(dense) is DeepseekV2MLP and type(dense.act_fn).__name__ == "AklrSiluAndMul"
    assert [type(mlp).__name__ for mlp in sparse] == ["AklrGlm53MoE"] * 3
    assert all(isinstance(mlp, DeepseekV2MoE) for mlp in sparse)  # what vLLM finds a model's MoEs by
    assert all(type(mlp.gate).__name__ == "AklrGateLinear" for mlp in sparse)

    def parameters(model):
        return [(name, tuple(p.shape), p.dtype) for name, p in model.named_parameters()]

    assert parameters(ours) == parameters(theirs)  # a checkpoint loads into either
    assert len(ours.moe_layers) == len(theirs.moe_layers) == 3  # vLLM's set_moe_parameters found them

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

    models.install()
    ours, _ = build("aklrs")  # one GPU and no quantization: not what AklrGlm53MoE is written for
    assert type(ours.model).__name__ == "AklrGlm53Model"
    assert [type(layer.mlp) for layer in ours.model.layers] == [DeepseekV2MLP] + [DeepseekV2MoE] * 3
    assert model_log == [
        "AklrGlm53Model has vLLM's MoE, not AklrGlm53MoE: tensor parallel size 1 is not 8; "
        "the weights are not quantized, fp8 is required",
        "AklrGlm53Model is built with 4 AklrGlm53DecoderLayer",
    ]


@pytest.mark.parametrize("moe", ["vLLM's", "AKLR's"])
def test_the_model_and_its_layers_are_built_as_vllm_builds_them(build, moe, request):
    """AKLR's model and decoder layers are built by vLLM's constructors written again: all they hold is
    what vLLM's hold, but for the classes that are AKLR's.
    """
    if moe == "AKLR's":
        request.getfixturevalue("moe_is_written_for_any_server")
    theirs, _ = build("vllms")
    models.install()
    ours, _ = build("aklrs")

    def modules(model):
        return dict(model.named_modules())

    assert list(modules(ours)) == list(modules(theirs))
    for name, mine in modules(ours).items():
        vllms = modules(theirs)[name]
        assert isinstance(mine, type(vllms)), name  # vLLM's class, or AKLR's subclass of it
        assert vars(mine).keys() == vars(vllms).keys(), name
        for attribute, value in vars(vllms).items():
            if isinstance(value, bool | int | float | str | tuple | frozenset | None):
                assert vars(mine)[attribute] == value, f"{name}.{attribute}"


@pytest.mark.parametrize(
    ("tp", "ep", "quantization", "missed"),
    [
        (8, False, "fp8", []),
        (4, False, "fp8", ["tensor parallel size 4 is not 8"]),
        (8, True, "fp8", ["expert parallel is on"]),
        (8, False, None, ["the weights are not quantized, fp8 is required"]),
        (8, False, "mxfp4", ["the weights are mxfp4, fp8 is required"]),
        (1, True, None, ["tensor parallel size 1 is not 8", "expert parallel is on", "the weights are not"]),
    ],
)
def test_what_aklrs_moe_asks_of_a_servers_config(tp, ep, quantization, missed):
    from aklr.plugins.vllm.models.glm53.layers.moe.layer import AklrGlm53MoE

    config = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=tp, enable_expert_parallel=ep),
        quant_config=quantization and SimpleNamespace(get_name=lambda: quantization),
    )
    told = AklrGlm53MoE.unmet(config)
    assert len(told) == len(missed)
    assert all(line.startswith(start) for line, start in zip(told, missed, strict=True))
