# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""GLM-5.3's mono kernel: in a server started with vLLM's --monokernel, AklrGlm53Model hands it the model's
decode steps of up to 16 rows (SERVED_ROWS), and it runs each module by module: the token embedding and
the layers in turn, each computed by AKLR's kernel for it, then the final norm, which is vLLM's own. A step
it took is never left to vLLM's own embedding or layers: where a kernel is missing, the server stops with an
error that tells why, at its start for the embedding and at the first step handed over for the layers,
whose caches vLLM makes after the model. With the check switch on (AKLR_PLUGIN_VLLM_MONO_CHECK=1) the steps
are run by check.py's CheckedMonoRunner instead.

vLLM has no entry for a plugin's mono kernel, as sglang has: --monokernel is a switch each of vLLM's models
reads. So AklrGlm53Model (model.py) does what sglang's entry does with a spec: it asks
config_disable_reasons when it is built, calls build once its weights are loaded, and hands a step over
where MonoRunner.supports_step tells it is one served.
"""

from collections.abc import Callable
from operator import attrgetter
from typing import Any, cast

import torch
from vllm.config import CompilationMode, CUDAGraphMode
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.platforms.rocm import on_gfx950

from aklr.core.logger import logger
from aklr.core.operator import DistOperator, Tensor
from aklr.plugins.vllm.models.glm53.mono import choose_kernels, evaluated_sizes, is_checking
from aklr.plugins.vllm.models.glm53.mono.embed.operator import Glm53Embed
from aklr.plugins.vllm.models.glm53.mono.layers.baseline import HELD
from aklr.plugins.vllm.models.glm53.mono.layers.operator import (
    SIZED_BY_SERVER,
    Glm53DenseIndexLayer,
    Glm53MoeIndexLayer,
    Glm53MoeLayer,
)
from aklr.plugins.vllm.models.glm53.mono.layers.reference import INDEX_TOPK
from aklr.plugins.vllm.models.glm53.server_config import (
    expert_parallel_disable_reasons,
    fp8_weights_disable_reasons,
    tensor_parallel_disable_reasons,
)

# ---- Constants ----

# A step's rows that are handed over: up to 16 requests decoding together. Any other step the model runs
# itself.
SERVED_ROWS = tuple(range(1, 17))
TP_SIZES = (8,)
KV_CACHE_DTYPE = "fp8_e4m3"


# ---- The inputs of a layer's kernel ----


def layer_operator(layer: Any) -> type[DistOperator]:
    """Which kind one of vLLM's layers is: its operator."""
    assert not layer.zero_mlp_output  # each rank computes its shard of the MLP, and the ranks are summed
    selects = layer.self_attn.indexer is not None  # else it attends the top-k of the last layer that does
    if hasattr(layer.mlp, "gate_up_proj"):  # the dense MLP
        assert selects, "a dense layer that shares the top-k has no kind here"
        return Glm53DenseIndexLayer
    return Glm53MoeIndexLayer if selects else Glm53MoeLayer


def layer_weights(layer: Any, operator: type[DistOperator]) -> dict[str, Any]:
    """The inputs of the operator that are a layer's own: vLLM's tensors, as it holds them."""
    return {name: attrgetter(HELD[name])(layer) for name in operator.definition.inputs if name in HELD}


def step_inputs(layer: Any, operator: type[DistOperator]) -> dict[str, Any]:
    """What a layer of the operator's kind reads of the step being run beside the stream, its positions and
    the top-k: the step's slots and block table, which vLLM gives its attention, and the layer's caches.
    """
    attention, context = layer.self_attn, get_forward_context()
    metadata = context.attn_metadata[attention.layer_name]
    inputs = {
        "slot_mapping": context.slot_mapping[attention.layer_name],
        "block_table": metadata.block_table,
        "kv_cache": attention.kv_cache,
    }
    if "index_k_cache" in operator.definition.inputs:
        inputs |= {"seq_lens": metadata.seq_lens, "index_k_cache": attention.indexer.k_cache.kv_cache}
    return inputs


def stand_ins(operator: type[DistOperator], device: torch.device) -> dict[str, Any]:
    """Tensors that stand for what vLLM sizes by its server (SIZED_BY_SERVER) where a kernel is picked:
    zeros of the sizes the operator's kernels were evaluated at (evaluated_sizes). The runtime picks a
    kernel by those sizes, and a server's KV cache is of the blocks its memory has room for.
    """
    inputs = cast(dict[str, Tensor], operator.definition.inputs)  # none of a layer's is a scalar
    sizes = evaluated_sizes(operator, device)
    return {
        name: torch.zeros(
            [sizes.get(axis.name, 1) for axis in inputs[name].shape],
            dtype=inputs[name].dtypes[0],
            device=device,
        )
        for name in SIZED_BY_SERVER
        if name in inputs
    }


def padding_call(operator: type[DistOperator], rows: int, tensors: dict[str, Any]) -> dict[str, Any]:
    """A call of the operator on rows padding rows, as in a step vLLM fills up its CUDA graph's rows with:
    a kernel reads no key for such a row and writes nothing. tensors are a layer's weights, its caches and
    rotary table, and a block table, whose width is read.
    """
    inputs = cast(dict[str, Tensor], operator.definition.inputs)
    device = tensors["input_norm_weight"].device

    def filled(name: str, value: int, *shape: int) -> torch.Tensor:
        return torch.full(shape, value, dtype=inputs[name].dtypes[0], device=device)

    call = {
        "hidden_states": filled("hidden_states", 0, rows, tensors["input_norm_weight"].shape[0]),
        "positions": filled("positions", 0, rows),
        "slot_mapping": filled("slot_mapping", -1, rows),
        "block_table": filled("block_table", 0, rows, tensors["block_table"].shape[1]),
        "seq_lens": torch.zeros(rows, dtype=torch.int32, device=device),
        "topk_indices": torch.full((rows, INDEX_TOPK), -1, dtype=torch.int32, device=device),
    }
    call = tensors | call
    return {name: call[name] for name in inputs}


# ---- A step ----


class MonoRunner:
    """What AklrGlm53Model runs a step it hands over with: the step of DeepseekV32Model.forward, as vLLM
    0.35.0 has it, without the branches no step handed over takes:
    - pipeline parallelism, the hidden states a draft model asks of some layers (speculative decoding): a
      server with either does not start (config_disable_reasons);
    - a step given its embeddings: not handed over (supports_step).
    The asserts are of these.

    The embedding is computed by the kernel picked for it when this is built, for each number of rows a
    step handed over has; each layer by the kernel picked for its kind at the first step handed over
    (_layer_calls), on the whole stream the one before gave. The final norm is vLLM's own.
    """

    def __init__(self, model: Any, widths: tuple[int, ...]) -> None:
        self._model = model
        assert (model.start_layer, model.end_layer) == (0, len(model.layers))
        assert not model.aux_hidden_state_layers
        self._widths = widths
        self._attention = model.layers[0].self_attn.layer_name  # the layer a step's metadata is read of
        self._embed_weight = model.embed_tokens.weight  # this rank's rows of it
        ids = {
            f"{rows} rows": torch.zeros(rows, dtype=torch.int32, device=self._embed_weight.device)
            for rows in widths
        }
        self._embed_kernel = choose_kernels(
            Glm53Embed, {name: self._embed_call(of) for name, of in ids.items()}
        )
        # each layer's operator, its own inputs of it, and each kind's kernels: made at the first step
        self._layers: list[tuple[type[DistOperator], dict[str, Any]]] | None = None
        self._layer_kernels: dict[type[DistOperator], Callable[..., Any]] = {}

    def supports_step(self, positions: torch.Tensor, inputs_embeds: torch.Tensor | None) -> bool:
        """Whether the step the model's forward was called for is one to hand over: a decode step of the
        rows served, its tokens given as ids. By what every rank reads alike of a step, and what is the
        same at every step of its CUDA graph: vLLM captures whole decode steps alone.
        """
        if inputs_embeds is not None or positions.shape[0] not in self._widths:
            return False
        if not is_forward_context_available():
            return False
        context = get_forward_context()
        # a piecewise capture is replayed for steps with prefills too
        if context.cudagraph_runtime_mode not in (CUDAGraphMode.NONE, CUDAGraphMode.FULL):
            return False
        metadata = context.attn_metadata
        if not isinstance(metadata, dict):  # a profiling run has none
            return False
        step = metadata[self._attention]
        return bool(step.num_prefills == 0 and step.num_decodes > 0)

    def _embed_call(self, input_ids: torch.Tensor) -> dict[str, Any]:
        return {"input_ids": input_ids, "embed_weight": self._embed_weight}

    def _embed(self, input_ids: torch.Tensor) -> Any:
        call = self._embed_call(input_ids)
        return self._embed_kernel(**call)(**call)

    def _layer_calls(self) -> list[tuple[type[DistOperator], dict[str, Any]]]:
        """Each layer's operator and its call of the operator's kernel in the step being run, but for the
        stream, its positions and the top-k.

        At the first step, on every rank at once, each kind's kernels are picked, for the first layer of
        the kind on padding rows, with stand-ins for what vLLM sizes by its server (stand_ins), and then
        run on the layer's own caches and tables: vLLM makes a layer's caches after the model is built,
        and a kernel is compiled and set up at its first call of a size, which is to be before vLLM
        captures its graphs. vLLM warms a graph's step up before it captures it, so that step is not a
        capture's.
        """
        layers = self._model.layers
        if self._layers is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "--monokernel: the first decode step AKLR's kernels are handed is one vLLM captures"
                    " into a CUDA graph, and the layers' kernels are picked and set up at their first step:"
                    " leave vLLM its warm-up before a capture (cudagraph_num_of_warmups)"
                )
            operators = [layer_operator(layer) for layer in layers]
            own = [layer_weights(layer, of) for layer, of in zip(layers, operators, strict=True)]
            for of in dict.fromkeys(operators):  # in the order the kinds first come in: every rank's alike
                first = operators.index(of)
                stand = own[first] | stand_ins(of, self._embed_weight.device)
                picked = choose_kernels(
                    of, {f"{rows} rows": padding_call(of, rows, stand) for rows in self._widths}
                )
                del stand
                served = own[first] | step_inputs(layers[first], of)
                for rows in self._widths:
                    call = padding_call(of, rows, served)
                    picked(**call)(**call)
                self._layer_kernels[of] = picked
            self._layers = list(zip(operators, own, strict=True))
            logger.info(
                "monokernel aklr_glm53: AKLR's kernels of the %d layers are picked: %s",
                len(layers),
                ", ".join(f"{operators.count(of)} of {of.name}" for of in dict.fromkeys(operators)),
                rank=0,
            )
        return [
            (of, own | step_inputs(layer, of)) for layer, (of, own) in zip(layers, self._layers, strict=True)
        ]

    def _run_layers(self, positions: torch.Tensor, hidden_states: Any) -> Any:
        """The layers' kernels in turn, each on the whole stream the one before gave; a layer without an
        indexer attends the top-k of the last layer with one. Then vLLM's final norm, on the whole stream:
        vLLM's own last layer leaves the stream and its output apart, for the final norm to add.
        """
        topk_indices = None
        for of, call in self._layer_calls():
            call |= {"hidden_states": hidden_states, "positions": positions}
            if "topk_indices" in of.definition.inputs:
                call["topk_indices"] = topk_indices
                hidden_states = self._layer_kernels[of](**call)(**call)
            else:
                hidden_states, topk_indices = self._layer_kernels[of](**call)(**call)
        return self._model.norm(hidden_states)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: Any = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> Any:
        """As the model's forward, whose parameters these are."""
        assert input_ids is not None and intermediate_tensors is None and inputs_embeds is None
        return self._run_layers(positions, self._embed(input_ids))


# ---- What AklrGlm53Model reads when a server starts ----


def build(model: Any) -> MonoRunner:
    """What runs the steps of the model, its weights loaded: every rank calls this at once."""
    if is_checking():
        from aklr.plugins.vllm.models.glm53.mono.check import CheckedMonoRunner  # it imports this module

        return CheckedMonoRunner(model, SERVED_ROWS)
    built = MonoRunner(model, SERVED_ROWS)
    logger.info(
        "monokernel aklr_glm53 runs decode steps of up to %d rows: AKLR's kernels of the embedding and of"
        " the layers, then vLLM's own final norm; every other step runs vLLM's own forward",
        SERVED_ROWS[-1],
        rank=0,
    )
    return built


def config_disable_reasons(vllm_config: Any) -> list[str]:
    """Why AKLR's kernels cannot run the steps of a server of this config: the server then does not start,
    telling this.
    """
    parallel = vllm_config.parallel_config
    reasons = [] if on_gfx950() else ["the GPU is not gfx950"]
    reasons += tensor_parallel_disable_reasons(vllm_config, TP_SIZES)
    if parallel.pipeline_parallel_size != 1:
        reasons.append("pipeline parallel is on")
    if parallel.data_parallel_size != 1:
        reasons.append("data parallel is on")
    reasons += expert_parallel_disable_reasons(vllm_config) + fp8_weights_disable_reasons(vllm_config)
    if vllm_config.cache_config.cache_dtype != KV_CACHE_DTYPE:
        reasons.append(
            f"the KV cache is {vllm_config.cache_config.cache_dtype}, not {KV_CACHE_DTYPE}"
            f" (--kv-cache-dtype {KV_CACHE_DTYPE})"
        )
    if vllm_config.speculative_config is not None:
        reasons.append(
            "speculative decoding is on: AKLR's kernels run decode steps alone, not its verify steps"
        )
    return reasons + _forward_disable_reasons(vllm_config) + _weights_disable_reasons(vllm_config)


def _forward_disable_reasons(vllm_config: Any) -> list[str]:
    """Of how the server runs the model's forward: MonoRunner is called in it, and tells a step by the one
    batch's attention metadata vLLM gives a whole decode step.
    """
    compilation = vllm_config.compilation_config
    reasons = []
    if compilation.mode == CompilationMode.STOCK_TORCH_COMPILE:
        reasons.append(
            "the model's forward is compiled by torch.compile (compilation mode STOCK_TORCH_COMPILE)"
        )
    graphs = compilation.cudagraph_mode
    if graphs not in (None, CUDAGraphMode.NONE) and graphs.decode_mode() != CUDAGraphMode.FULL:
        reasons.append(
            f"the CUDA graphs of decode steps are {graphs.decode_mode().name}, not FULL: no step of them"
            " would be handed over"
        )
    if vllm_config.parallel_config.use_ubatching:
        reasons.append("dual-batch overlap is on")
    return reasons


def _weights_disable_reasons(vllm_config: Any) -> list[str]:
    """Of what moves or changes the loaded weights: the kernels read them where they are."""
    offload = vllm_config.offload_config
    reasons = []
    if vllm_config.model_config.enable_sleep_mode:
        reasons.append("sleep mode is on")
    if offload.uva.cpu_offload_gb > 0 or offload.prefetch.offload_group_size > 0:
        reasons.append("weights are offloaded to the CPU")
    if vllm_config.weight_transfer_config is not None:
        reasons.append("weight updates are on")
    return reasons
