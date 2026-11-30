# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any, final

import torch

from aklr.core.operator.definition import Tensor
from aklr.core.operator.workload import FixedValue, ScalarValue, TensorValue, Workload


class Initializer:
    """Turns a workload into the inputs given to the kernel, the reference and the baseline: one group or
    more, each holding every input by name. An operator overrides generate; make checks what it makes.
    """

    @final
    def make(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        """generate's groups, checked: at least one, each holding exactly the definition's inputs and
        reading back as a workload this one contains.
        """
        groups = self.generate(workload, seed)
        if not groups:
            raise ValueError(f"{type(self).__name__} made no inputs for {workload.operator}")
        for group in groups:
            if set(group) != set(workload.definition.inputs):
                raise ValueError(
                    f"{type(self).__name__} made inputs {sorted(group)}, "
                    f"not the definition's {sorted(workload.definition.inputs)}"
                )
            made = type(workload).from_call(workload.operator, workload.definition, group)
            if not workload.contains(made):
                raise ValueError(f"{type(self).__name__} made inputs outside the workload: {made.to_json()}")
        return groups

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        """At least one group of inputs, the same for the same seed; what cannot be made raises. By default,
        one group for a workload fixed in full without a trace: each scalar its value, each tensor passed
        random on the default device, floating point only. An operator with more to it overrides this.
        """
        if workload.trace is not None or not workload.is_fixed():
            raise NotImplementedError(
                f"{type(self).__name__} makes only a workload fixed in full without a trace;"
                " override generate"
            )
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        inputs: dict[str, Any] = {}
        for name, arg in workload.definition.inputs.items():  # its order, so the seed draws the same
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
