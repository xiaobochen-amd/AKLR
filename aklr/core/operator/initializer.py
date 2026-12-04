# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator.definition import Definition, Tensor
from aklr.core.operator.workload import FixedValue, ScalarValue, TensorValue, Workload


class Initializer:
    """Turns a workload into the inputs given to the kernel, the reference and the baseline: one group or
    more, each holding every input by name. An operator's own overrides generate. The Operator makes it,
    with its Definition, and checks what it makes (Operator.inputs_from_workload).
    """

    def __init__(self, definition: Definition) -> None:
        self.definition = definition

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        """At least one group of inputs, the same for the same seed; what cannot be made raises. By default,
        one group for a workload without a trace, so fixed in full: each scalar its value, each tensor passed
        random on the default device, floating point only. An operator with more to it overrides this.
        """
        if workload.trace is not None:
            raise NotImplementedError(
                f"{type(self).__name__} makes only a workload fixed in full without a trace;"
                " override generate"
            )
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        inputs: dict[str, Any] = {}
        for name, arg in self.definition.inputs.items():  # its order, so the seed draws the same
            value = workload.inputs[name]
            if isinstance(value, ScalarValue):
                inputs[name] = value.value
            elif isinstance(value, TensorValue) and isinstance(arg, Tensor):
                if value.dtype is None:
                    inputs[name] = None
                elif value.dtype.is_floating_point:
                    shape = [sizes[axis.name] for axis in arg.shape]
                    inputs[name] = torch.randn(shape, generator=generator).to(value.dtype)
                else:
                    raise NotImplementedError(
                        f"{type(self).__name__} cannot make {name} of {value.dtype}; override generate"
                    )
        return [inputs]
