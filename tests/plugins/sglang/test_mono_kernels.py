# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""AKLR's mono kernels for sglang: what is registered with sglang, and what it runs."""

import hashlib
import importlib
import inspect
import os
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.distributed as dist

sglang_spec = pytest.importorskip("sglang.kernels.plugin_kernels.amd.spec")

from aklr.core.operator import Operator  # noqa: E402 - after the skip
from aklr.evaluation.processes import run_group  # noqa: E402 - after the skip
from aklr.plugins.sglang import mono_kernels  # noqa: E402 - after the skip
from aklr.plugins.sglang.mono_kernels.glm53 import draft as glm53_draft  # noqa: E402 - after the skip
from aklr.plugins.sglang.mono_kernels.glm53 import spec as glm53  # noqa: E402 - after the skip
from aklr.plugins.sglang.mono_kernels.glm53.spec import SPEC, MonoRunner  # noqa: E402 - after the skip
from tests.fake_op import kernels as fake  # noqa: E402 - after the skip

needs_gpus = pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 GPUs")
GLM53 = SimpleNamespace(architectures=["GlmMoeDsaForCausalLM"], model_type="glm_moe_dsa")
GLM53_DRAFT = SimpleNamespace(architectures=["GlmMoeDsaForCausalLMNextN"], model_type="glm_moe_dsa")
GLM53_PACKAGE = "aklr.plugins.sglang.mono_kernels.glm53"
ALL_SUM = (
    "import torch.distributed as dist\n\n\n"
    "def run(x):\n    y = x.clone()\n    dist.all_reduce(y)\n    return y\n"
)


def chosen(given: tuple[type[Operator], tuple[int, ...], int | None, bool]) -> list[str]:
    """In a rank: what choose_kernels gives for calls of the numbers of rows given, then for calls of 4, 8
    and 5 rows: the operator's kernel, none, or the error's text. The runtime of the rank given picks no
    kernel; with check, the check switch is on.
    """
    operator, looked_for, without, check = given
    os.environ[mono_kernels.CHECK_ENV] = "1" if check else "0"
    if dist.get_rank() == without:
        mono_kernels.select = lambda *_: None
    calls = {f"{rows} rows": {"x": torch.ones(rows, 8, device="cuda")} for rows in looked_for}
    try:
        kernel_of = mono_kernels.choose_kernels(operator, calls)
    except RuntimeError as error:
        return [str(error)]
    runs = []
    for rows in (4, 8, 5):
        x = torch.ones(rows, 8, device="cuda")
        try:
            kernel = kernel_of(x=x)
            # the kernel sums the 2 ranks' ones
            runs.append("none" if kernel is None else {2.0: "kernel"}[kernel(x=x)[0, 0].item()])
        except RuntimeError as error:
            runs.append(str(error))
    return runs


class Layer:
    """A layer of the test's model, called as sglang's own are: gives the output it was given with its index
    after it and, as sglang's, the top-k it attended, named by the layer that computed it, if the next layer
    shares it; keeps what it was called with.
    """

    def __init__(self, index: int, sparse: bool, shares: bool, next_shares: bool) -> None:
        self.index, self.is_layer_sparse, self.next_shares = index, sparse, next_shares
        self.self_attn = SimpleNamespace(skip_topk=shares)

    def __call__(
        self,
        positions,
        hidden_states,
        forward_batch,
        zero_allocator,
        gemm_output_zero_allocator=None,
        llama_4_scaling=None,
        prev_topk_indices=None,
        captured_last_layer_outputs=None,
        next_full_attention_layer_id=None,
    ):
        self.given = vars()
        topk_indices = prev_topk_indices if self.self_attn.skip_topk else f"top-k of {self.index}"
        return f"{hidden_states} {self.index}", topk_indices if self.next_shares else None


def model_of_the_test() -> tuple[Any, list[Layer]]:
    """A model as GLM-5.3's spec reads sglang's, of 2 dense layers and 4 MoE ones, of which layers 2, 4 and 5
    attend the top-k of the layer before; and its layers.
    """

    class Embedding:
        weight = torch.zeros(32, 8, dtype=torch.bfloat16)

        def __call__(self, input_ids):
            return "embedded"

    sparse, shares = (False, False, True, True, True, True), (False, False, True, False, True, True)
    next_shares = (*shares[1:], False)
    layers = [Layer(index, *of) for index, of in enumerate(zip(sparse, shares, next_shares, strict=True))]
    backbone = SimpleNamespace(
        embed_tokens=Embedding(),
        layers=layers,
        norm=lambda hidden_states: f"norm of {hidden_states}",
        start_layer=0,
        end_layer=len(layers),
        llama_4_scaling_config=None,
        gemm_output_zero_allocator_size=0,
        next_full_attention_layer_id={index: index + 1 for index in range(len(layers) - 1)},
    )
    model = SimpleNamespace(
        model=backbone,
        lm_head=SimpleNamespace(weight=torch.zeros(4, 8, dtype=torch.bfloat16)),
        capture_aux_hidden_states=False,
        logits_processor=Processor(),
    )
    return model, layers


class Processor:
    """sglang's logits processor, as GLM-5.3's spec reads it: it gives what it was given, then the logits its
    _get_logits gives of the hidden states.
    """

    do_tensor_parallel_all_gather, do_tensor_parallel_all_gather_dp_attn, use_attn_tp_group = (
        True,
        False,
        False,
    )
    use_fp32_lm_head = use_fp32_lm_head_output = False
    logit_scale = final_logit_softcapping = None
    sharded_verify = defer_verify_gather = False

    def _get_logits(self, hidden_states, lm_head, logits_metadata):
        return f"sglang's logits of {hidden_states}"

    def __call__(self, input_ids, hidden_states, lm_head, forward_batch, aux_hidden_states=None):
        logits = self._get_logits(hidden_states, lm_head, forward_batch)
        return input_ids, hidden_states, lm_head, forward_batch, aux_hidden_states, logits


def plan(mode: str = "target_verify") -> Any:
    return SimpleNamespace(key=SimpleNamespace(forward_mode=mode))


class Pool:
    """sglang's caches, as GLM-5.3's spec reads them: each layer's, told by the layer."""

    def get_key_buffer(self, layer: int) -> Any:
        return SimpleNamespace(kv_of=layer, nbytes=2**31)

    def get_index_k_with_scale_buffer(self, layer: int) -> str:
        return f"index of {layer}"


def kernels_of_the_test(kernel_of_kind: Any, pool: Any) -> None:
    """In a rank: GLM-5.3's spec reads the test's model: a layer's own inputs are its index, its kinds'
    kernels are kernel_of_kind's, each what choose_kernels gives, and sglang's caches are the pool's.
    """
    kinds = {operator: kind for kind, operator in glm53.LAYER_OPERATORS.items()}
    kinds |= {glm53.Glm53Embed: "embed", glm53.Glm53Head: "head"}
    page_table = torch.zeros(4, 16)
    metadata = SimpleNamespace(get_page_table_64=lambda: page_table, get_seqlens_expanded=lambda: "lengths")
    glm53.layer_weights = lambda layer, kind: {"layer": layer.index}
    glm53.stand_in_calls = lambda operator, widths, own: {}
    glm53.choose_kernels = lambda operator, calls: kernel_of_kind(kinds[operator])
    glm53.DSATokenToKVPool = type(pool)
    glm53.get_token_to_kv_pool = lambda: pool
    glm53.get_attn_backend = lambda: SimpleNamespace(get_indexer_metadata=lambda layer, batch: metadata)


def kernel_steps(given: dict[str, Any]) -> list[Any]:
    """In a rank: the hidden states the logits processor is given in a step of the test's model, and whether
    it is given the rest as sglang's forward gives it; for each kernel run, its kind and the inputs it was
    called with that are not what the spec is to call it with; the step's residual stream after it; whether
    each of sglang's own layers ran; the hidden states of a step given its embeddings; the logits the
    processor gets in the step, those it gets outside one, and what it is told when it asks, in a step, for
    the logits of other hidden states than the step's. Or the text of the error the step raises. given says
    more of the server: the most bytes of a KV cache, the most keys of a page table, whether its KV pool is
    another than sglang's DSATokenToKVPool.
    """
    model, layers = model_of_the_test()
    ran = []
    tokens, positions = torch.zeros(4, dtype=torch.int64), torch.arange(4, device="cuda")
    batch = SimpleNamespace(can_run_tbo=False, out_cache_loc="slots")

    def same(one: Any, other: Any) -> bool:
        return one is other or (not isinstance(one, torch.Tensor) and one == other)

    def kernel_of_kind(of: str) -> Any:
        def run(**call: Any) -> Any:
            if of == "embed":
                assert call["input_ids"] is tokens and call["embed_weight"] is model.model.embed_tokens.weight
                return "kernel's embedded"
            if of == "head":
                assert call["lm_head_weight"] is model.lm_head.weight
                return f"kernel's logits of {call['hidden_states']}"
            layer, hidden_states = call["layer"], call["hidden_states"]
            due = {"layer": layer, "hidden_states": hidden_states, "positions": positions}
            due |= {"out_cache_loc": "slots", "kv_cache": Pool().get_key_buffer(layer)}
            if of == "moe_layer":  # layer 2 attends the top-k of layer 1, layers 4 and 5 that of layer 3
                due["topk_indices"] = f"top-k of {1 if layer == 2 else 3}"
            else:
                due |= {
                    "page_table": call["page_table"],
                    "seq_lens": "lengths",
                    "index_k_cache": f"index of {layer}",
                }
            names = sorted(call.keys() | due.keys())
            ran.append((of, [name for name in names if not same(call.get(name), due.get(name))]))
            out = f"{hidden_states} kernel's {layer}"
            return out if of == "moe_layer" else (out, f"top-k of {layer}")

        return lambda **call: run

    kernels_of_the_test(kernel_of_kind, Pool())
    if given.get("other_pool"):
        glm53.DSATokenToKVPool = type("DSATokenToKVPool", (), {})
    glm53.MAX_KV_CACHE_BYTES = given.get("kv_bytes", glm53.MAX_KV_CACHE_BYTES)
    glm53.MAX_INDEX_KEYS = given.get("index_keys", glm53.MAX_INDEX_KEYS)
    built = SPEC.build(model, GLM53, SimpleNamespace(widths=(4, 8)))
    try:
        got = built.forward(plan(), tokens, positions, batch)
    except RuntimeError as error:
        return [str(error)]
    as_sglangs = got[0] is tokens and got[2] is model.lm_head and got[3:5] == (batch, None)
    with_embeds = built.forward(plan(), tokens, positions, batch, input_embeds="given")[1]
    own_ran = [hasattr(layer, "given") for layer in layers]
    processor = model.logits_processor
    outside = processor._get_logits("others", model.lm_head, batch)
    built._step_logits = ("the step's", "the kernel's")
    try:
        processor._get_logits("others", model.lm_head, batch)
    except RuntimeError as error:
        refused = str(error)
    logits = [got[5], outside, refused]
    return [got[1], as_sglangs, ran[: len(layers)], batch.residual_stream, own_ran, with_embeds, logits]


class WritingLayer(Layer):
    """A Layer on tensors: gives the stream with its index + 1 added, which it writes into its KV cache at
    the step's slots; its top-k is slots 0 and 1 for every row.
    """

    def __call__(self, positions, hidden_states, forward_batch, *rest, prev_topk_indices=None, **more):
        self.given = {"prev_topk_indices": prev_topk_indices, **more}
        out = hidden_states + self.index + 1
        self.kv_cache[forward_batch.out_cache_loc] = out
        topk_indices = prev_topk_indices if self.self_attn.skip_topk else torch.tensor([[0, 1]] * 4)
        return out, topk_indices if self.next_shares else None


def checked_steps(given: dict[str, Any]) -> list[Any]:
    """In a rank, with the check switch on: steps of the test's model, of WritingLayers, where every kind of
    layer has a kernel but the one given, and the embedding one unless without is embed. A layer's kernel
    gives sglang's output but for moe_layer's, a tenth more; writes other values into its caches
    at the step's slots;
    its top-k is slots 0 and 9. With graphs, the server captures its decode steps into CUDA graphs. Given
    are the hidden states of the logits processor, what the check logged, whether each layer's caches are
    left as sglang's layer wrote them, and the top-k and the next layer's index sglang's layers were given.
    """
    os.environ[mono_kernels.CHECK_ENV] = "1"
    from aklr.plugins.sglang.mono_kernels.glm53 import check

    model, layers = model_of_the_test()
    for layer in layers:
        layer.__class__, layer.kv_cache = WritingLayer, torch.zeros(16, 8)
    index_caches = [torch.full((1, 64 * 132), 0x40, dtype=torch.uint8) for _ in layers]  # keys of 6
    pool = SimpleNamespace(
        get_key_buffer=lambda layer: layers[layer].kv_cache,
        get_index_k_with_scale_buffer=lambda layer: index_caches[layer],
    )
    type(model.model.embed_tokens).__call__ = lambda self, input_ids: torch.ones(4, 8)
    type(model.logits_processor)._get_logits = lambda self, hidden_states, *rest: hidden_states.sum(
        -1, keepdim=True
    )
    model.model.norm = lambda hidden_states: hidden_states * 2
    slots = torch.tensor([3, 4, 5, 6])
    batch = SimpleNamespace(can_run_tbo=False, out_cache_loc=slots)

    def kernel_of_kind(of: str) -> Any:
        def run(**call: Any) -> Any:
            if of == "embed":
                return torch.ones(4, 8)
            if of == "head":
                return call["hidden_states"].sum(-1, keepdim=True) * 1.1
            out = call["hidden_states"] + call["layer"] + 1
            call["kv_cache"][slots] = 7
            if of == "moe_layer":
                return out * 1.1
            call["index_k_cache"][slots // 64] = 0x38  # keys of some 0.00004
            return out, torch.tensor([[0, 9]] * 4)

        return lambda **call: None if of == given.get("without") else run

    logged = []
    kernels_of_the_test(kernel_of_kind, pool)
    backend = "captured" if given.get("graphs") else check.Backend.DISABLED
    graph = SimpleNamespace(cuda_graph_config=SimpleNamespace(decode=SimpleNamespace(backend=backend)))
    check.get_exec = lambda: SimpleNamespace(graph=graph)
    check.logger = SimpleNamespace(warning=lambda text, *values, rank: logged.append(text % values))
    check.COMPARED_STEPS = 2
    built = SPEC.build(model, GLM53, SimpleNamespace(widths=(4, 8)))
    for _ in range(3):  # the third is past COMPARED_STEPS: not compared
        got = built.forward(plan(), torch.zeros(4, dtype=torch.int64), torch.arange(4), batch)
    stream = torch.ones(4, 8)
    as_sglangs = []
    for index, layer in enumerate(layers):
        stream = stream + index + 1
        written = torch.zeros(16, 8)
        written[slots] = stream
        as_sglangs.append(torch.equal(layer.kv_cache, written) and bool((index_caches[index] == 0x40).all()))
    of_layers = [
        (layer.given["prev_topk_indices"], layer.given["next_full_attention_layer_id"]) for layer in layers
    ]
    of_layers = [(None if topk is None else topk.tolist()[0], following) for topk, following in of_layers]
    return [got[1].tolist()[0][0], type(built).__name__, logged, as_sglangs, of_layers]


@pytest.fixture(autouse=True)
def registry(monkeypatch):
    """sglang's registry of specs, empty for the test."""
    monkeypatch.setattr(sglang_spec, "_REGISTRY", {})


def found(config=GLM53):
    return sglang_spec.find_spec(
        backend="amd", architectures=config.architectures, isa="gfx950", model_type=config.model_type
    )[0]


def test_the_models_declared_are_registered_with_sglang():
    mono_kernels.register()
    assert found() is SPEC
    assert found(GLM53_DRAFT) is glm53_draft.SPEC  # a draft model's spec is in another module than spec.py


def test_nothing_is_registered_with_the_plugin_switched_off(monkeypatch):
    monkeypatch.setenv("AKLR_PLUGIN_SGLANG", "0")
    mono_kernels.register()
    assert found() is None


def test_a_model_declared_for_another_sglang_is_not_registered(monkeypatch):
    others = [
        mono_kernels.SglMonoKernel(**(vars(model) | {"version": "==0.0.1"}))
        for model in mono_kernels.declared_models()
    ]
    monkeypatch.setattr(mono_kernels, "declared_models", lambda: others)
    mono_kernels.register()
    assert found() is None and found(GLM53_DRAFT) is None


@pytest.mark.parametrize("model", mono_kernels.declared_models(), ids=lambda model: model.architecture)
def test_a_model_another_plugin_serves_too_is_refused_when_its_server_starts(model):
    spec = importlib.import_module(f"{model.package}.{model.spec}").SPEC
    config = SimpleNamespace(architectures=[model.architecture], model_type=model.model_type)
    mono_kernels.register()
    arguments = SimpleNamespace(speculative_algorithm="EAGLE", expert_distribution_recorder_mode=None)
    assert spec.config_disable_reasons(arguments, config) == []
    sglang_spec.register(backend="amd", architecture=model.architecture, path="other.spec:SPEC")
    assert found(config) is spec  # AKLR's is the one sglang finds, and it refuses to start
    (reason,) = spec.config_disable_reasons(arguments, config)
    assert "SGLANG_PLUGINS" in reason


def test_a_model_declared_outside_the_directory_is_not_taken():
    mono_kernels.sgl_mono_kernel(package="elsewhere.model", architecture="A", model_type="a", version=">=0")
    try:
        assert [(model.package, model.spec) for model in mono_kernels.declared_models()] == [
            (GLM53_PACKAGE, "spec"),
            (GLM53_PACKAGE, "draft"),
        ]
    finally:
        mono_kernels._declared.pop()


KINDS = ["dense_index_layer", "dense_index_layer", "moe_layer", "moe_index_layer", "moe_layer", "moe_layer"]


@needs_gpus
def test_a_step_routed_to_glm53s_runs_the_kernels_in_turn_each_on_what_the_one_before_gave():
    of_ranks = run_group(kernel_steps, {}, [0, 1])
    assert of_ranks[0] == of_ranks[1]
    hidden_states, as_sglangs, ran, residual_stream, own_ran, with_embeds, logits = of_ranks[0]
    layers = " ".join(f"kernel's {layer}" for layer in range(6))
    assert hidden_states == f"norm of kernel's embedded {layers}"
    in_a_step, outside, refused = logits
    assert in_a_step == f"kernel's logits of {hidden_states}"  # the processor's own are not computed
    assert outside == "sglang's logits of others"
    assert "asks for the logits of other hidden states" in refused
    assert as_sglangs
    assert ran == [(of, []) for of in KINDS]  # each called with sglang's tensors of the step and its own
    assert residual_stream is None  # as sglang's forward leaves it
    assert own_ran == [False] * 6
    assert with_embeds == f"norm of given {layers}"


@needs_gpus
@pytest.mark.parametrize(
    ("given", "told"),
    [
        ({"other_pool": True}, "this server's KV pool is a Pool"),
        ({"kv_bytes": 2**31 - 1}, "this server's is 2.00 GiB"),
        ({"index_keys": 16 * 64 - 1}, "this server's page table lists 1024"),
    ],
    ids=lambda given: next(iter(given)) if isinstance(given, dict) else "",
)
def test_a_step_of_a_server_the_layers_kernels_cannot_read_the_caches_of_raises_telling_why(given, told):
    of_ranks = run_group(kernel_steps, given, [0, 1])
    assert of_ranks[0] == of_ranks[1]
    (text,) = of_ranks[0]
    assert told in text


def test_a_server_whose_steps_glm53s_kernels_cannot_run_is_refused_when_it_starts_telling_why():
    arguments = {"speculative_algorithm": "EAGLE", "expert_distribution_recorder_mode": None}
    assert glm53.config_disable_reasons(SimpleNamespace(**arguments), GLM53) == []
    (reason,) = glm53.config_disable_reasons(
        SimpleNamespace(**arguments | {"speculative_algorithm": None}), GLM53
    )
    assert "--speculative-algorithm" in reason
    recorded = arguments | {"expert_distribution_recorder_mode": "stat"}
    (reason,) = glm53.config_disable_reasons(SimpleNamespace(**recorded), GLM53)
    assert "--expert-distribution-recorder-mode" in reason


def test_a_model_whose_logits_glm53s_kernel_does_not_compute_is_refused_when_it_is_loaded_telling_why():
    model, _ = model_of_the_test()
    processor = model.logits_processor
    assert glm53.model_disable_reasons(model, GLM53, {}) == []
    for name, value, told in [
        ("do_tensor_parallel_all_gather", False, "gathers the logits over the TP group"),
        ("use_attn_tp_group", True, "gathers the logits over the TP group"),
        ("use_fp32_lm_head", True, "in bf16, not fp32"),
        ("logit_scale", 2.0, "logit_scale"),
        ("final_logit_softcapping", 30.0, "final_logit_softcapping"),
    ]:
        setattr(processor, name, value)
        (reason,) = glm53.model_disable_reasons(model, GLM53, {})
        assert told in reason
        delattr(processor, name)


def test_glm53s_takes_the_steps_all_its_layers_have_kernels_for():
    assert SPEC.widths("gfx950") == tuple(range(1, 17))


@needs_gpus
def test_with_the_check_switch_on_a_step_is_sglangs_own_and_each_kernel_there_is_is_compared_with_it():
    of_ranks = run_group(checked_steps, {"without": "moe_index_layer"}, [0, 1])
    assert of_ranks[0] == of_ranks[1]
    hidden_states, built, logged, as_sglangs, of_layers = of_ranks[0]
    assert hidden_states == 2 * (1 + 1 + 2 + 3 + 4 + 5 + 6)  # the norm of sglang's own layers' stream
    assert built == "CheckedMonoRunner"
    assert as_sglangs == [True] * 6  # what the kernels wrote into the caches is taken back
    assert of_layers == [(None, 1), (None, 2), ([0, 1], 3), (None, 4), ([0, 1], 5), ([0, 1], None)]
    start, *of_steps = logged
    assert "compares the first 2 steps of each number of rows" in start
    assert len(of_steps) == 2
    head, *lines = of_steps[1].split("\n")
    assert head.startswith("AKLR_PLUGIN_SGLANG_MONO_CHECK: step 2 of 4 rows")
    assert [line.split() for line in lines] == [
        "out dB (worst) KV dB (worst) index dB (worst) top-k same".split(),
        "embed same".split(),
        "0 dense_index_layer same -8.0 (-8.0) 0.0 (0.0) -".split(),
        "1 dense_index_layer same 2.5 (2.5) 0.0 (0.0) 50.0%".split(),
        "2 moe_layer 20.0 (20.0) same - -".split(),
        "3 moe_index_layer no kernel".split(),
        "4 moe_layer 20.0 (20.0) 5.0 (5.0) - -".split(),
        "5 moe_layer 20.0 (20.0) 3.3 (3.3) - -".split(),
        "head 20.0 (20.0)".split(),
    ]


@needs_gpus
def test_with_the_check_switch_on_a_part_without_a_kernel_is_told_and_left_out():
    logged = run_group(checked_steps, {"without": "embed"}, [0, 1])[0][2]
    assert logged[1].split("\n")[2].split() == ["embed", "no", "kernel"]
    logged = run_group(checked_steps, {"without": "head"}, [0, 1])[0][2]
    assert logged[1].split("\n")[-1].split() == ["head", "no", "kernel"]


@needs_gpus
def test_with_the_check_switch_on_a_server_that_captures_its_steps_is_told_nothing_is_compared():
    hidden_states, _, logged, as_sglangs, _ = run_group(checked_steps, {"graphs": True}, [0, 1])[0]
    assert hidden_states == 2 * 22
    assert as_sglangs == [True] * 6
    (start,) = logged
    assert "compares nothing" in start and "--disable-decode-cuda-graph" in start


def test_the_layers_of_the_test_are_called_as_sglangs():
    from sglang.srt.models.deepseek_v2 import DeepseekV2DecoderLayer

    own = inspect.signature(DeepseekV2DecoderLayer.forward).parameters
    assert list(inspect.signature(Layer.__call__).parameters) == list(own)


# sglang's functions that MonoRunner of glm53/spec.py and DraftMonoRunner of glm53/draft.py are written after,
# each with the first 16 hex digits of the SHA-256 of its source in sglang 1.0.0
WRITTEN_AFTER = {
    # the model's, which is DeepseekV2ForCausalLM's
    "models.glm4_moe.GlmMoeDsaForCausalLM.forward": "16c0dd74510cb20d",
    "models.deepseek_v2.DeepseekV2Model.forward": "e02cee2a6665035c",
    # the logits processor's: forward calls _get_logits once in a verify step, on the hidden states it was
    # given, and MonoRunner puts its own in _get_logits' place
    "layers.logits_processor.LogitsProcessor.forward": "2ab5e51ec3b83e0a",
    "layers.logits_processor.LogitsProcessor._get_logits": "1928fbbb011d8260",
    # the draft model's, which is DeepseekV3ForCausalLMNextN's
    "models.deepseek_nextn.DeepseekV3ForCausalLMNextN.forward": "6f4fd94b369d558d",
    "models.deepseek_nextn.DeepseekModelNextN.forward": "c64e6ca116735d7e",
}


@pytest.mark.parametrize("function", WRITTEN_AFTER)
def test_the_forward_glm53s_step_is_written_after_is_as_it_was(function):
    package, module, name, method = function.split(".")
    source = inspect.getsource(
        getattr(getattr(importlib.import_module(f"sglang.srt.{package}.{module}"), name), method)
    )
    assert hashlib.sha256(source.encode()).hexdigest()[:16] == WRITTEN_AFTER[function], (
        f"sglang's {name}.{method} has changed, be it a comment. Read what changed, change MonoRunner of"
        " glm53/spec.py where a verify step is affected, or DraftMonoRunner of glm53/draft.py where a draft"
        " step is, then put the new digest here."
    )


def test_what_glm53s_runs_a_step_with_takes_what_the_models_forward_takes():
    from sglang.srt.models.glm4_moe import GlmMoeDsaForCausalLM

    own = list(inspect.signature(GlmMoeDsaForCausalLM.forward).parameters)
    assert list(inspect.signature(MonoRunner.forward).parameters) == ["self", "plan", *own[1:]]


def test_what_glm53s_draft_model_is_run_with_takes_what_its_forward_takes():
    from sglang.srt.models.glm4_moe import GlmMoeDsaForCausalLMNextN

    own = list(inspect.signature(GlmMoeDsaForCausalLMNextN.forward).parameters)
    assert list(inspect.signature(glm53_draft.DraftMonoRunner._route).parameters) == own
    assert GlmMoeDsaForCausalLMNextN.forward.__qualname__ == "DeepseekV3ForCausalLMNextN.forward"


class Mode:
    """A step's forward mode, as GLM-5.3's draft spec asks sglang's."""

    def __init__(self, name: str) -> None:
        self.name = name

    def is_draft_extend_v2(self) -> bool:
        return self.name == "DRAFT_EXTEND_V2"

    def is_decode(self) -> bool:
        return self.name == "DECODE"


class Norm:
    """An RMSNorm of the test's draft model: gives what it is given."""

    weight, variance_epsilon = torch.ones(8), 1e-5

    def __call__(self, hidden_states):
        return hidden_states


class Decoder:
    """The layer of the test's draft model, layer 5 of its KV pool, called as sglang's own: gives its
    input + 1, which it writes into its KV cache at the step's slots, and the top-k it attended, the one
    it was given or slots 0 and 1 for every row; keeps what it was called with.
    """

    self_attn = SimpleNamespace(attn_mqa=SimpleNamespace(layer_id=5))

    def __init__(self) -> None:
        self.kv_cache = torch.zeros(32, 8)
        self.index_cache = torch.full((1, 64 * 132), 0x40, dtype=torch.uint8)  # keys of 6

    def __call__(self, positions, hidden_states, forward_batch, zero_allocator, prev_topk_indices=None):
        self.given = vars()
        out = hidden_states + 1
        self.kv_cache[forward_batch.out_cache_loc] = out
        own = torch.tensor([[0, 1]] * hidden_states.shape[0])
        return out, own if prev_topk_indices is None else prev_topk_indices


class Share:
    """sglang's IndexTopKShareState of a step, as a draft step uses it: the top-k the step carries is the
    forward batch's; keeps what it is told.
    """

    told: list[Any] = []

    def __init__(self, topk_indices) -> None:
        self.topk_indices = topk_indices

    @classmethod
    def from_mtp_carry(cls, forward_batch):
        cls.told = [forward_batch]
        carried = forward_batch.spec_info.dsa_topk_indices
        return cls(carried if forward_batch.reuse_dsa_topk_indices else None)

    def update(self, topk_indices):
        self.told.append(topk_indices)

    def publish(self):
        self.told.append("published")


class DraftProcessor(Processor):
    """sglang's logits processor in a draft step: it asks _get_logits for the logits of rows it picks."""

    def __call__(self, input_ids, hidden_states, lm_head, forward_batch):
        return hidden_states, self._get_logits(hidden_states[:2], lm_head, forward_batch)


def draft_of_the_test(monkeypatch, check: bool = False, without: str | None = None) -> Any:
    """A draft model as GLM-5.3's draft spec reads sglang's, built by the spec, with the check switch on if
    check: the kernel of its layer's input gives twos, that of its layer, as either kind, its input + 1, and
    that of its output layer the rows' sums, the last two a tenth more with check, and the one named by
    without is missing; a layer's kernel writes sevens into its KV cache at the step's slots, and one with
    an indexer other keys into its index cache, its top-k slots 0 and 9. The layer's own inputs are its
    kind's name. sglang's own forward tells it ran, its entry gives ones, its _get_logits the rows' sums.
    Given with what is logged, and each call of a kernel.
    """
    logged: list[str] = []
    calls: list[tuple[str, dict[str, Any]]] = []
    kinds = {operator: kind for kind, operator in glm53.LAYER_OPERATORS.items()}
    kinds |= {glm53_draft.Glm53NextnEntry: "nextn_entry", glm53_draft.Glm53Head: "head"}
    more = 1.1 if check else 1

    def kernel_of_kind(of: str) -> Any:
        def run(**call: Any) -> Any:
            calls.append((of, call))
            if of == "nextn_entry":
                return torch.full((call["input_ids"].shape[0], 8), 2.0)
            if of == "head":
                return call["hidden_states"].sum(-1, keepdim=True) * more
            out, slots = (call["hidden_states"] + 1) * more, call["out_cache_loc"]
            call["kv_cache"][slots] = 7
            if of == "moe_layer":
                return out
            call["index_k_cache"][slots // 64] = 0x38  # keys of some 0.00004
            return out, torch.tensor([[0, 9]] * out.shape[0])

        return lambda **call: None if of == without else run

    def log(text: str, *values: Any, rank: int) -> None:
        logged.append(text % values)

    from aklr.plugins.sglang.mono_kernels.glm53 import check as glm53_check

    monkeypatch.setenv(mono_kernels.CHECK_ENV, "1" if check else "0")
    monkeypatch.setattr(
        glm53_draft, "choose_kernels", lambda operator, calls: kernel_of_kind(kinds[operator])
    )
    monkeypatch.setattr(glm53_draft, "IndexTopKShareState", Share)
    monkeypatch.setattr(glm53_draft, "layer_weights", lambda layer, kind: {"layer": kind})
    monkeypatch.setattr(glm53_draft, "stand_in_calls", lambda operator, widths, own: {})
    decoder = Decoder()
    pool = SimpleNamespace(
        get_key_buffer=lambda layer: {5: decoder.kv_cache}[layer],
        get_index_k_with_scale_buffer=lambda layer: {5: decoder.index_cache}[layer],
    )
    monkeypatch.setattr(glm53_draft, "kv_pool", lambda: pool)
    index = {"page_table": torch.zeros(4, 16), "seq_lens": "lengths"}
    monkeypatch.setattr(glm53_draft, "index_inputs", lambda forward_batch: index)
    monkeypatch.setattr(glm53_draft, "logger", SimpleNamespace(info=log))
    monkeypatch.setattr(glm53_check, "logger", SimpleNamespace(warning=log))
    monkeypatch.setattr(glm53_check, "COMPARED_STEPS", 2)
    monkeypatch.setattr(DraftProcessor, "_get_logits", lambda self, rows, *rest: rows.sum(-1, keepdim=True))
    nextn = SimpleNamespace(
        embed_tokens=lambda input_ids: torch.ones(input_ids.shape[0], 8),
        enorm=Norm(),
        hnorm=Norm(),
        eh_proj=torch.nn.Linear(16, 8, bias=False),
        rot_weight=None,
        decoder=decoder,
        shared_head=SimpleNamespace(norm=lambda hidden_states: hidden_states * 2),
    )
    nextn.embed_tokens.weight = torch.zeros(32, 8)
    torch.nn.init.eye_(nextn.eh_proj.weight)  # gives the embedding's half of its input
    model = SimpleNamespace(
        model=nextn, lm_head=SimpleNamespace(weight=torch.zeros(4, 8)), logits_processor=DraftProcessor()
    )

    def forward(input_ids, positions, forward_batch, pp_proxy_tensors=None):
        return "sglang's forward", input_ids

    model.forward = forward
    built = glm53_draft.SPEC.build(model, GLM53_DRAFT, SimpleNamespace(widths=(4, 8)))
    return model, built, logged, calls


def draft_step(mode: str, rows: int, **more: Any) -> tuple[torch.Tensor, torch.Tensor, Any]:
    """A draft step's input_ids, positions and forward batch, as sglang's are: of requests of 4 rows where
    it is a draft extend step, else of a row; its rows are written at KV slots 3 on; it carries the top-k
    more says, as sglang's draft decode steps do, or none.
    """
    input_ids, carried = torch.zeros(rows, dtype=torch.int64), more.pop("carried", None)
    spec_info = SimpleNamespace(hidden_states=torch.ones(rows, 8), dsa_topk_indices=carried)
    batch = {"forward_mode": Mode(mode), "input_ids": input_ids, "mm_input_embeds": None}
    batch |= {"batch_size": rows // 4 if mode == "DRAFT_EXTEND_V2" else rows}
    batch |= {"reuse_dsa_topk_indices": carried is not None, "out_cache_loc": torch.arange(rows) + 3} | more
    return input_ids, torch.arange(rows), SimpleNamespace(spec_info=spec_info, **batch)


CARRIED = torch.tensor([[2, 3]] * 16)


@pytest.mark.parametrize(
    ("mode", "rows", "carried"),
    [("DRAFT_EXTEND_V2", 8, None), ("DECODE", 3, CARRIED[:3]), ("DECODE", 16, CARRIED)],
)
def test_a_draft_step_runs_the_kernels_of_its_layers_input_its_layer_and_its_logits(
    monkeypatch, mode, rows, carried
):
    model, built, logged, calls = draft_of_the_test(monkeypatch)
    assert type(built).__name__ == "DraftMonoRunner"
    # sglang shares the target's table and LM head with the draft model after its spec is built
    table, head = torch.zeros(32, 8), torch.zeros(4, 8)
    model.model.embed_tokens.weight, model.lm_head.weight = table, head
    input_ids, positions, batch = draft_step(mode, rows, carried=carried)
    hidden_states, logits = model.forward(input_ids, positions, batch)
    # the entry's twos, the layer's + 1, the norm's * 2; the logits of the rows the processor asks for
    assert torch.equal(hidden_states, torch.full((rows, 8), 6.0))
    assert torch.equal(logits, torch.full((2, 1), 48.0))
    (entry, call), (layer, of_layer), (output, of_logits) = calls
    assert (entry, output) == ("nextn_entry", "head")
    nextn = model.model
    assert call["input_ids"] is input_ids and call["hidden_states"] is batch.spec_info.hidden_states
    assert call["embed_weight"] is table and call["eh_proj_weight"] is nextn.eh_proj.weight
    assert call["enorm_weight"] is nextn.enorm.weight and call["hnorm_weight"] is nextn.hnorm.weight
    assert call["eps"] == 1e-5
    assert of_logits["lm_head_weight"] is head and of_logits["hidden_states"].shape == (2, 8)
    # the layer is a moe_index_layer in a draft extend step, a moe_layer on the top-k a decode step carries
    assert layer == ("moe_index_layer" if carried is None else "moe_layer")
    assert of_layer["layer"] == layer and torch.equal(of_layer["hidden_states"], torch.full((rows, 8), 2.0))
    assert of_layer["positions"] is positions and of_layer["out_cache_loc"] is batch.out_cache_loc
    assert of_layer["kv_cache"] is nextn.decoder.kv_cache  # layer 5 of the pool
    if carried is None:
        assert of_layer["index_k_cache"] is nextn.decoder.index_cache and of_layer["seq_lens"] == "lengths"
        assert of_layer["page_table"].shape == (4, 16) and "topk_indices" not in of_layer
        assert Share.told[1].tolist()[0] == [0, 9]  # the kernel's own
    else:
        assert of_layer["topk_indices"] is carried and "page_table" not in of_layer
        assert Share.told[1] is carried
    assert Share.told[0] is batch and Share.told[2] == "published"
    assert not hasattr(nextn.decoder, "given")  # sglang's own layer did not run
    assert logged[-1] == f"GLM-5.3's draft model: a {mode} step of {rows} rows runs AKLR's kernels"
    model.forward(input_ids, positions, batch)
    assert len(logged) == 2  # a step's mode and rows are logged once


@pytest.mark.parametrize(
    ("mode", "rows", "more"),
    [
        ("DECODE", 17, {"carried": CARRIED}),
        ("DECODE", 2, {}),  # it carries no top-k: its layer would select its own, a row a request
        ("DECODE", 4, {"carried": CARRIED[:4], "batch_size": 1}),
        ("DRAFT_EXTEND_V2", 20, {}),
        ("DRAFT_EXTEND_V2", 6, {}),  # not of requests of 4 rows
        ("EXTEND", 8, {}),
        ("IDLE", 0, {}),
        ("DECODE", 4, {"carried": CARRIED[:4], "mm_input_embeds": "embeddings"}),
    ],
)
def test_any_other_step_of_the_draft_model_runs_sglangs_own_forward(monkeypatch, mode, rows, more):
    model, built, _, calls = draft_of_the_test(monkeypatch)
    input_ids, positions, batch = draft_step(mode, rows, **more)
    assert model.forward(input_ids, positions, forward_batch=batch) == ("sglang's forward", input_ids)
    # a step sglang routes by the target's key, which no draft model runs
    assert built.forward(plan(), input_ids, positions, batch) == ("sglang's forward", input_ids)
    assert calls == []
    # as sglang's graph runners read the forward's parameters
    assert list(inspect.signature(model.forward).parameters) == [
        "input_ids",
        "positions",
        "forward_batch",
        "pp_proxy_tensors",
    ]


def test_outside_a_draft_step_the_logits_are_sglangs_own_and_in_one_nothing_more_is_asked(monkeypatch):
    model, built, _, calls = draft_of_the_test(monkeypatch)
    processor, rows = model.logits_processor, torch.ones(2, 8)
    assert torch.equal(processor._get_logits(rows, model.lm_head, None), torch.full((2, 1), 8.0))
    assert calls == []
    built._in_step = True
    with pytest.raises(RuntimeError, match="asks, in a draft step, for more: \\['embedding_bias'\\]"):
        processor._get_logits(rows, model.lm_head, None, embedding_bias="a bias")


def test_a_draft_model_the_kernels_cannot_run_is_refused_when_it_is_loaded_telling_why(monkeypatch):
    model, *_ = draft_of_the_test(monkeypatch)
    assert glm53_draft.model_disable_reasons(model, GLM53_DRAFT, {}) == []
    model.model.rot_weight = "a rotation"
    (reason,) = glm53_draft.model_disable_reasons(model, GLM53_DRAFT, {})
    assert "rot_weight" in reason
    model.model.rot_weight, model.model.eh_proj = None, SimpleNamespace()
    (reason,) = glm53_draft.model_disable_reasons(model, GLM53_DRAFT, {})
    assert "this model's is a SimpleNamespace" in reason
    model.model.eh_proj, model.logits_processor.logit_scale = torch.nn.Linear(16, 8), 2.0
    (reason,) = glm53_draft.model_disable_reasons(model, GLM53_DRAFT, {})
    assert "logit_scale" in reason  # as the target's (output_layer_disable_reasons)


def test_with_the_check_switch_on_a_draft_step_is_sglangs_own_and_each_kernel_is_compared_with_it(
    monkeypatch,
):
    model, built, logged, _ = draft_of_the_test(monkeypatch, check=True)
    assert type(built).__name__ == "CheckedDraftMonoRunner"
    for _ in range(3):  # the third is past COMPARED_STEPS: not compared
        hidden_states, logits = model.forward(*draft_step("DECODE", 4, carried=CARRIED[:4]))
    # sglang's own entry gives ones, the layer + 1, the norm * 2; its own logits
    assert torch.equal(hidden_states, torch.full((4, 8), 4.0))
    assert torch.equal(logits, torch.full((2, 1), 32.0))
    decoder = model.model.decoder
    assert decoder.given["prev_topk_indices"].tolist() == CARRIED[:4].tolist()
    written = torch.zeros(32, 8)
    written[3:7] = 2
    assert torch.equal(decoder.kv_cache, written)  # what the kernel wrote into the cache is taken back
    start, *of_steps = [text for text in logged if text.startswith(mono_kernels.CHECK_ENV)]
    assert "the draft model's steps are computed by sglang's own code" in start
    assert len(of_steps) == 2
    head, *lines = of_steps[1].split("\n")
    assert head.startswith("AKLR_PLUGIN_SGLANG_MONO_CHECK: draft model, DECODE step 2 of 4 rows")
    assert [line.split() for line in lines] == [
        "out dB (worst) KV dB (worst) index dB (worst) top-k same".split(),
        "nextn_entry 0.0 (0.0)".split(),  # twos against ones
        "moe_layer 20.0 (20.0) -8.0 (-8.0) - -".split(),  # the kind of layer it is with a top-k carried
        "head 20.0 (20.0)".split(),
    ]


@pytest.mark.parametrize("without", ["nextn_entry", "moe_index_layer", "head", None])
def test_with_the_check_switch_on_a_part_of_the_draft_model_without_a_kernel_is_told(monkeypatch, without):
    model, _, logged, _ = draft_of_the_test(monkeypatch, check=True, without=without)
    model.forward(*draft_step("DRAFT_EXTEND_V2", 8))  # it carries no top-k: the layer selects its own
    lines = [line.split() for line in logged[-1].split("\n")[2:]]
    assert len(lines) == 3
    if without:
        assert [without, "no", "kernel"] in lines
    else:  # of its two slots a row, the kernel selected one of sglang's
        assert lines[1] == "moe_index_layer 20.0 (20.0) -8.0 (-8.0) 0.0 (0.0) 50.0%".split()
    decoder = model.model.decoder
    assert bool((decoder.index_cache == 0x40).all())  # what the kernel wrote is taken back


@needs_gpus
def test_a_call_runs_the_kernel_qualified_for_it_where_every_rank_picks_it(dist_operator):
    axes = {"m": {"fixed": 4}, "k": {"fixed": 8}, "ranks": {"fixed": 2}}
    workload = {
        "operator": dist_operator.name,
        "axes": axes,
        "inputs": {"x": {"tensor": {"dtype": "float32"}}},
    }
    kernel = fake.kernel_file([workload], ALL_SUM) | {"operator": dist_operator.name}
    fake.write(dist_operator, "000000e1", kernel, fake.results_file(dist_operator, "000000e1", kernel, [2.0]))
    # a kernel for 4 rows alone: a step's call of other rows is like no call a kernel was picked for
    for kernel, *unlike in run_group(chosen, (dist_operator, (4,), None, False), [0, 1]):
        assert kernel == "kernel"
        assert all("unlike any call a kernel was picked for" in text and "x is" in text for text in unlike)


@needs_gpus
def test_a_call_no_kernel_is_picked_for_raises_on_every_rank_alike_telling_why(dist_operator):
    axes = {"m": {"fixed": 4}, "k": {"fixed": 8}, "ranks": {"fixed": 2}}
    workload = {
        "operator": dist_operator.name,
        "axes": axes,
        "inputs": {"x": {"tensor": {"dtype": "float32"}}},
    }
    kernel = fake.kernel_file([workload], ALL_SUM) | {"operator": dist_operator.name}
    fake.write(dist_operator, "000000e1", kernel, None)
    of_ranks = run_group(chosen, (dist_operator, (4, 8), None, False), [0, 1])
    assert of_ranks[0] == of_ranks[1]
    (text,) = of_ranks[0]
    assert text.startswith(
        f"{dist_operator.name} has no kernel for 4 rows, 8 rows: kernel 000000e1: it has no"
    )
    assert "000000e1.results.json" in text and "AKLR_PLUGIN_SGLANG_MONO_CHECK=1" in text

    fake.write(dist_operator, "000000e1", kernel, fake.results_file(dist_operator, "000000e1", kernel, [2.0]))
    of_ranks = run_group(chosen, (dist_operator, (4, 8), None, False), [0, 1])
    assert of_ranks[0] == of_ranks[1]
    (text,) = of_ranks[0]
    assert text.startswith(
        f"{dist_operator.name} has no kernel for 8 rows: its kernels (000000e1) are qualified on other"
    )
    # rank 1 picks none: neither runs it
    of_ranks = run_group(chosen, (dist_operator, (4,), 1, False), [0, 1])
    assert of_ranks[0] == of_ranks[1]
    (text,) = of_ranks[0]
    assert text.startswith(
        f"{dist_operator.name} has no kernel for 4 rows: the ranks differ: kernel 000000e1 of"
    )


@needs_gpus
def test_with_the_check_switch_on_a_call_without_a_kernel_is_told_none(dist_operator):
    axes = {"m": {"fixed": 4}, "k": {"fixed": 8}, "ranks": {"fixed": 2}}
    workload = {
        "operator": dist_operator.name,
        "axes": axes,
        "inputs": {"x": {"tensor": {"dtype": "float32"}}},
    }
    kernel = fake.kernel_file([workload], ALL_SUM) | {"operator": dist_operator.name}
    fake.write(dist_operator, "000000e1", kernel, fake.results_file(dist_operator, "000000e1", kernel, [2.0]))
    assert run_group(chosen, (dist_operator, (4, 8), None, True), [0, 1]) == [["kernel", "none", "none"]] * 2


def test_the_check_switch_is_off_unless_set_to_1(monkeypatch):
    monkeypatch.delenv(mono_kernels.CHECK_ENV, raising=False)
    assert not mono_kernels.is_checking()
    monkeypatch.setenv(mono_kernels.CHECK_ENV, "1")
    assert mono_kernels.is_checking()
    monkeypatch.setenv(mono_kernels.CHECK_ENV, "yes")
    with pytest.raises(ValueError, match="AKLR_PLUGIN_SGLANG_MONO_CHECK"):
        mono_kernels.is_checking()
