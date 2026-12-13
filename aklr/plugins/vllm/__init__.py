# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""AKLR's plugin for vLLM: vLLM calls register in each of its processes, before it builds a model, through
the entry point vllm.general_plugins.
"""

from aklr.plugins.aiter import enable_aiter_provider
from aklr.plugins.vllm import custom_ops, models, pluggable_layers


def register() -> None:
    """Has the aiter functions vLLM calls served by AKLR, and registers what custom_ops/, pluggable_layers/
    and models/ declare. AKLR_PLUGIN_VLLM at 0 leaves those three out, and aiter's functions served.
    """
    enable_aiter_provider("aklr vLLM plugin")
    custom_ops.register()
    pluggable_layers.register()
    models.register()
