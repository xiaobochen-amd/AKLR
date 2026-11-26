# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator.baseline import Baseline
from aklr.core.operator.definition import Definition, Tensor
from aklr.core.operator.initializer import Initializer
from aklr.core.operator.reference import Reference


class Operator:
    """One operator, written once: its interface, its right answer, what it must beat, and how its
    test inputs are made. A subclass sets every field below and holds no sizes."""

    name: str  # name@version
    definition: Definition
    reference: type[Reference]
    baseline: type[Baseline]
    initializer: type[Initializer]

    @classmethod
    def infer_outputs(cls, *args: Any, **inputs: Any) -> dict[str, torch.Tensor]:
        """The output tensors for these inputs: shape, dtype and device inferred, contents unset. Every
        input is given by name, the ones left out at their default. By default an output's axes are
        read off the input tensors and its dtype is its only allowed one; an operator overrides this
        when that is not enough."""
        sizes: dict[str, int] = {}
        device = None
        for name, arg in cls.definition.inputs.items():
            value = inputs.get(name)
            if isinstance(arg, Tensor) and isinstance(value, torch.Tensor):
                if value.dim() != len(arg.shape):
                    raise ValueError(f"{name} has {value.dim()} dims, its definition {len(arg.shape)}")
                sizes |= {axis.name: size for axis, size in zip(arg.shape, value.shape, strict=True)}
                if device is None:
                    device = value.device
        outputs = {}
        for name, out in cls.definition.outputs.items():
            unknown = [axis.name for axis in out.shape if axis.name not in sizes]
            if unknown or len(out.dtypes) != 1:
                why = f"no input has axes {unknown}" if unknown else f"it may be any of {out.dtypes}"
                raise NotImplementedError(
                    f"{cls.__name__} cannot infer {name}: {why}; override infer_outputs"
                )
            shape = [sizes[axis.name] for axis in out.shape]
            outputs[name] = torch.empty(shape, dtype=out.dtypes[0], device=device)
        return outputs
