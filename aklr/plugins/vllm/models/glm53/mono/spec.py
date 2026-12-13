# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""GLM-5.3's mono kernel: in a server started with vLLM's --monokernel, AklrGlm53Model hands it the model's
decode steps of up to 16 rows (SERVED_ROWS), and it runs each as vLLM's own forward does, module by module:
the token embedding, computed by AKLR's kernel for it, then the layers in turn and the final norm, which
are vLLM's own. A step it took is never left to vLLM's own embedding: where a kernel is missing, the server
stops with an error that tells why, when it starts. With the check switch on (AKLR_PLUGIN_VLLM_MONO_CHECK=1)
the steps are run by check.py's CheckedMonoRunner instead.

vLLM has no entry for a plugin's mono kernel, as sglang has: --monokernel is a switch each of vLLM's models
reads. So AklrGlm53Model (model.py) does what sglang's entry does with a spec: it asks
config_disable_reasons when it is built, calls build once its weights are loaded, and hands a step over
where MonoRunner.supports_step tells it is one served.
"""

from typing import Any

import torch
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.models.common.ops.fused_allreduce_rms_norm import fused_allreduce_rms_norm
from vllm.platforms.rocm import on_gfx950

from aklr.core.logger import logger
from aklr.plugins.vllm.models.glm53.mono import choose_kernels, is_checking
from aklr.plugins.vllm.models.glm53.mono.embed.operator import Glm53Embed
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


# ---- A step ----


class MonoRunner:
    """What AklrGlm53Model runs a step it hands over with: the step of DeepseekV32Model.forward, as vLLM
    0.35.0 has it, without the branches no step handed over takes:
    - pipeline parallelism, the hidden states a draft model asks of some layers (speculative decoding): a
      server with either does not start (config_disable_reasons);
    - a step given its embeddings: not handed over (supports_step).
    The asserts are of these.

    The embedding is computed by the kernel picked for it when this is built, for each number of rows a
    step handed over has. The layers and the final norm are vLLM's own.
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

    def _run_layers(self, positions: torch.Tensor, hidden_states: Any) -> tuple[Any, Any]:
        """vLLM's own layers in turn, as DeepseekV32Model.forward runs them: a layer is given what the one
        before gave, its output, whose sum over the ranks is still owed, and the residual that is to be
        added to. The last one's two are left for the final norm.
        """
        residual = None
        for layer in self._model.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)
        return hidden_states, residual

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: Any = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> Any:
        """As the model's forward, whose parameters these are."""
        assert input_ids is not None and intermediate_tensors is None and inputs_embeds is None
        hidden_states = self._embed(input_ids)
        hidden_states, residual = self._run_layers(positions, hidden_states)
        hidden_states, _ = fused_allreduce_rms_norm(hidden_states, residual, self._model.norm)
        return hidden_states


# ---- What AklrGlm53Model reads when a server starts ----


def build(model: Any) -> MonoRunner:
    """What runs the steps of the model, its weights loaded: every rank calls this at once."""
    if is_checking():
        from aklr.plugins.vllm.models.glm53.mono.check import CheckedMonoRunner  # it imports this module

        return CheckedMonoRunner(model, SERVED_ROWS)
    built = MonoRunner(model, SERVED_ROWS)
    logger.info(
        "monokernel aklr_glm53 runs decode steps of up to %d rows: AKLR's kernel of the embedding, then"
        " vLLM's own layers and final norm; every other step runs vLLM's own forward",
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
    return reasons
