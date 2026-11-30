# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from dataclasses import dataclass

import torch


@dataclass(frozen=True, kw_only=True)
class Axis:
    """A named axis of tensor shapes."""

    name: str
    description: str


@dataclass(frozen=True, kw_only=True)
class Tensor:
    """A tensor input or output."""

    shape: tuple[Axis, ...]
    dtypes: tuple[torch.dtype, ...]
    description: str
    optional: bool = False  # may be None: an input left out, an output not computed


@dataclass(frozen=True, kw_only=True)
class Scalar:
    """A single non-tensor input: an int, float, bool, str, torch.dtype or enum."""

    type: type
    values: tuple = ()  # empty: any value
    description: str
    optional: bool = False
    default: object = None


@dataclass(frozen=True, kw_only=True)
class Definition:
    """The interface of an operator, written as the engine's function is: inputs are its parameters
    in order, outputs what it returns in order. A name in both is an input the function writes into
    and returns, e.g. out; when it is not passed, the framework allocates it.
    """

    description: str
    inputs: dict[str, Tensor | Scalar]
    outputs: dict[str, Tensor]

    def __post_init__(self) -> None:
        axes: dict[str, Axis] = {}
        for arg in (*self.inputs.values(), *self.outputs.values()):
            if isinstance(arg, Tensor):
                for axis in arg.shape:
                    if axis.name in axes and axes[axis.name] != axis:
                        raise ValueError(f"two different axes are named {axis.name!r}")
                    axes[axis.name] = axis
        for name, output in self.outputs.items():
            given = self.inputs.get(name)
            if given is not None and (
                not isinstance(given, Tensor) or given.shape != output.shape or given.dtypes != output.dtypes
            ):
                raise ValueError(f"input and output {name!r} must be tensors of the same shape and dtypes")
