# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from aklr.plugins.sglang.mono_kernels import sgl_mono_kernel

sgl_mono_kernel(
    package=__name__,
    architecture="GlmMoeDsaForCausalLM",
    model_type="glm_moe_dsa",
    version="==1.0.0",
)
