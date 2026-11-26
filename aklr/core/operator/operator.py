# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from aklr.core.operator.baseline import Baseline
from aklr.core.operator.definition import Definition
from aklr.core.operator.initializer import Initializer
from aklr.core.operator.reference import Reference


class Operator:
    """One operator, written once: its interface, its right answer, what it must beat, and how its
    test inputs are made. A subclass sets every field below and holds no sizes."""

    name: str  # name and version, e.g. "gemm@1.0"
    definition: Definition  # what it computes, and its tensors and scalars
    reference: type[Reference]  # the right answer, and whether a kernel's outputs match it
    baseline: type[Baseline]  # what the engine runs without AKLR, and how a call is timed
    initializer: type[Initializer]  # how a workload becomes the input tensors
