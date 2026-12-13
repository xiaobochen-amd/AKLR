# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The check switch (AKLR_PLUGIN_VLLM_MONO_CHECK=1) for GLM-5.3: a step handed over is computed by vLLM's
own embedding, layers and final norm, whose results are the step's, and the embedding is computed by AKLR's
kernel of it too, where there is one, on the inputs vLLM's was given, and the log tells how the two compare.
The layers' kernels are not compared: a layer's kernel takes the whole stream and writes the layer's caches,
and vLLM's own layer is given the stream in two parts and writes them too.

It judges nothing: whether a kernel is right is told by its evaluation against the Reference.

A step captured into a CUDA graph is run by Python once, so nothing of it can be compared: start the server
with --enforce-eager.
"""

from collections.abc import Sequence
from typing import Any

import torch
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.models.common.ops.fused_allreduce_rms_norm import fused_allreduce_rms_norm

from aklr.core.logger import logger
from aklr.plugins.vllm.models.glm53.mono import CHECK_ENV
from aklr.plugins.vllm.models.glm53.mono.spec import MonoRunner

COMPARED_STEPS = 10  # the steps compared of each number of rows: a step logs a line a module
LEGEND = (
    "A step's lines tell how AKLR's kernel of the embedding compares with vLLM's own on the same inputs:"
    " same, or the most two values are apart."
)


def format_line(index: Any, module: str, cells: Sequence[str]) -> str:
    return (f"{index:>4} {module:<19}" + "".join(f"{cell:<18}" for cell in cells)).rstrip()


class CheckedMonoRunner(MonoRunner):
    """MonoRunner, but a step's embedding and layers are vLLM's own, the embedding followed by AKLR's
    kernel of it on the same inputs where there is one, for the first COMPARED_STEPS steps of each number of
    rows that are not captured into a CUDA graph; rank 0 logs a step's comparisons.
    """

    def __init__(self, model: Any, widths: tuple[int, ...]) -> None:
        super().__init__(model, widths)
        self._step_counts: dict[int, int] = {}  # the steps compared so far, by their rows
        self._lines: list[str] | None = None  # of the step being run, if it is compared
        logger.warning(
            "%s=1: the steps are computed by vLLM's own code, and AKLR compares the first %d steps of each"
            " number of rows. A step captured into a CUDA graph is not compared: start the server with"
            " --enforce-eager. %s",
            CHECK_ENV,
            COMPARED_STEPS,
            LEGEND,
            rank=0,
        )

    def forward(
        self, input_ids: torch.Tensor | None, positions: torch.Tensor, *rest: Any, **named: Any
    ) -> Any:
        rows, step = positions.shape[0], 0
        if get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.NONE:
            step = self._step_counts[rows] = self._step_counts.get(rows, 0) + 1
        self._lines = [] if 1 <= step <= COMPARED_STEPS else None
        out = super().forward(input_ids, positions, *rest, **named)
        if self._lines is not None:
            head = (
                f"{CHECK_ENV}: step {step} of {rows} rows, AKLR's kernels against vLLM's own on the same"
                " inputs"
            )
            logger.warning("%s", "\n".join([head, *self._lines]), rank=0)
        self._lines = None
        return out

    def _run_layers(self, positions: torch.Tensor, hidden_states: Any) -> Any:
        """vLLM's own layers in turn, as DeepseekV32Model.forward runs them: a layer is given what the one
        before gave, its output, whose sum over the ranks is still owed, and the residual that is to be
        added to. The last one's two are summed by the final norm.
        """
        residual = None
        for layer in self._model.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)
        hidden_states, _ = fused_allreduce_rms_norm(hidden_states, residual, self._model.norm)
        return hidden_states

    def _embed(self, input_ids: torch.Tensor) -> Any:
        theirs = self._model.embed_input_ids(input_ids)
        if self._lines is not None:
            call = self._embed_call(input_ids)
            kernel, told = self._embed_kernel(**call), "no kernel"
            if kernel is not None:
                apart = (kernel(**call).float() - theirs.float()).abs().max()
                told = "same" if apart == 0 else f"{apart:.3g} apart at the most"
            self._lines.append(format_line("", "embed", [told]))
        return theirs
