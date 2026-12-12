# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The MoE of a GLM-5.3 decoder layer, AKLR's in the place of vLLM's DeepseekV2MoE in the servers it is
written for.
"""

from typing import Any

from vllm.model_executor.models.deepseek_v2 import DeepseekV2MoE

TP_SIZE = 8


class AklrGlm53MoE(DeepseekV2MoE):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """The MoE of a decoder layer. Its forward is vLLM's own: AKLR has no operator for it yet."""

    @staticmethod
    def unmet(vllm_config: Any) -> list[str]:
        """What a server's config misses of what this class is written for, such as "tensor parallel size
        4 is not 8"; empty when it misses nothing. A server that misses any is built with vLLM's MoE.
        """
        parallel, quant = vllm_config.parallel_config, vllm_config.quant_config
        missed = []
        if parallel.tensor_parallel_size != TP_SIZE:
            missed.append(f"tensor parallel size {parallel.tensor_parallel_size} is not {TP_SIZE}")
        if parallel.enable_expert_parallel:
            missed.append("expert parallel is on")
        if quant is None:
            missed.append("the weights are not quantized, fp8 is required")
        elif quant.get_name() != "fp8":
            missed.append(f"the weights are {quant.get_name()}, fp8 is required")
        return missed
