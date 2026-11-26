# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from dataclasses import dataclass

import torch


@dataclass(frozen=True, kw_only=True)
class Axis:
    """A named axis of tensor shapes."""

    name: str  # e.g. "m"
    description: str  # e.g. "tokens"


@dataclass(frozen=True, kw_only=True)
class Tensor:
    """A tensor input or output."""

    shape: tuple[Axis, ...]  # e.g. (m, k)
    dtypes: tuple[torch.dtype, ...]  # allowed dtypes
    description: str
    optional: bool = False  # may be None, e.g. bias


@dataclass(frozen=True, kw_only=True)
class Scalar:
    """A single non-tensor value: an int, float, bool, str, torch.dtype or enum."""

    type: type  # e.g. int, float, torch.dtype
    values: tuple = ()  # allowed values, e.g. ("MN", "K"); empty means any value
    description: str
    optional: bool = False  # may be None, e.g. out_dtype


@dataclass(frozen=True, kw_only=True)
class Definition:
    """The interface of an operator. Inputs are in the order of the function's parameters, outputs
    in the order it returns them."""

    description: str  # what it computes, e.g. "out = a @ b.T + bias"
    inputs: dict[str, Tensor | Scalar]
    outputs: dict[str, Tensor | Scalar]

    def __post_init__(self):
        # TODO: two different axes must not share a name
        # TODO: inputs and outputs must not share a name
        pass
