# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch


def arch(device: torch.device | int) -> str:
    """The device's architecture, such as gfx942, as a kernel file's arch names it."""
    return torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]


def machine(device: torch.device | int) -> str:
    """The device's model, such as MI355X, its name less "AMD Instinct ":
    the machine results were measured on.
    """
    return torch.cuda.get_device_name(device).removeprefix("AMD Instinct ")
