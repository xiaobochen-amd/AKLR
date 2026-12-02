# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""AKLR's plugin for vLLM: vLLM calls register in each of its processes, through the entry point
vllm.general_plugins.
"""

from aklr.plugins.aiter import enable_aiter_provider


def register() -> None:
    """Has the aiter functions vLLM calls served by AKLR."""
    enable_aiter_provider("aklr vLLM plugin")
