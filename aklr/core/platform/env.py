# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import os


def switched_on(name: str) -> bool:
    """Whether the switch, an environment variable such as AKLR_PLUGIN, is on: 1, its default, or 0; anything
    else raises.
    """
    value = os.environ.get(name, "1")
    if value not in ("0", "1"):
        raise ValueError(f"{name}={value!r}: a switch is 0 or 1")
    return value == "1"
