# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator.baseline import Baseline
from aklr.core.operator.definition import Definition, Tensor
from aklr.core.operator.initializer import Initializer
from aklr.core.operator.reference import Reference
from aklr.core.operator.workload import Workload


class Operator:
    """One operator, written once: its interface, its right answer, what it must beat, and how its
    test inputs are made. A subclass sets every field below and holds no sizes.
    """

    name: str  # source.name@version: the engine whose function it follows, the function's interface version
    requires: dict[str, str]  # the engine versions it was tested on, such as {"aiter": "==0.1.30"}
    definition: Definition
    reference: type[Reference]
    baseline: type[Baseline]
    initializer: type[Initializer]
    workload: type[Workload] = Workload

    @classmethod
    def fingerprint(cls, call: dict[str, Any]) -> tuple[Any, ...]:
        """What tells calls apart, the call's inputs as Definition.bind puts them: the runtime keeps by it the
        kernel it picked, and whether that kernel has run on such calls. Each tensor as _tensor_key has it,
        each other input as it is. An operator overrides this for an input that changes from call to call
        yet picks no kernel: it puts None in its place, or for an int a compiler is given, whether it is 1,
        a multiple of 16 or neither, then calls this.
        """
        return tuple(
            _tensor_key(value) if isinstance(value, torch.Tensor) else value for value in call.values()
        )

    @classmethod
    def infer_outputs(cls, inputs: dict[str, Any]) -> dict[str, torch.Tensor]:
        """The outputs for these inputs as meta tensors: shape and dtype, no data, no device. It only
        infers; the framework allocates from what it returns. inputs holds every input by name, the ones
        left out at their default. By default an output's axes are read off the input tensors and its
        dtype is its only allowed one; an operator overrides this when that is not enough.
        """
        sizes: dict[str, int] = {}
        for name, arg in cls.definition.inputs.items():
            value = inputs.get(name)
            if isinstance(arg, Tensor) and isinstance(value, torch.Tensor):
                if value.dim() != len(arg.shape):
                    raise ValueError(f"{name} has {value.dim()} dims, its definition {len(arg.shape)}")
                for axis, size in zip(arg.shape, value.shape, strict=True):
                    if sizes.setdefault(axis.name, size) != size:
                        raise ValueError(
                            f"{name}: {axis.name} is {size}, another input has {sizes[axis.name]}"
                        )
        outputs: dict[str, torch.Tensor] = {}
        for name, out in cls.definition.outputs.items():
            unknown = [axis.name for axis in out.shape if axis.name not in sizes]
            if unknown or len(out.dtypes) != 1:
                why = f"no input has axes {unknown}" if unknown else f"it may be any of {out.dtypes}"
                raise NotImplementedError(
                    f"{cls.__name__} cannot infer {name}: {why}; override infer_outputs"
                )
            shape = [sizes[axis.name] for axis in out.shape]
            outputs[name] = torch.empty(shape, dtype=out.dtypes[0], device="meta")
        return outputs


def _tensor_key(tensor: torch.Tensor) -> tuple[Any, ...]:
    """What of a tensor a kernel is picked by, or a compiler makes a version per."""
    return (
        tensor.shape,
        tensor.dtype,
        tensor.stride(),  # triton: an int is 1, divisible by 16, or neither
        tensor.device,  # triton keeps its versions per device
        tensor.data_ptr() % 16 == 0,  # triton: an address divisible by 16 or not
        tensor.untyped_storage().nbytes() <= 2**31 - 1,  # triton on AMD: within 2 GB or not
    )
