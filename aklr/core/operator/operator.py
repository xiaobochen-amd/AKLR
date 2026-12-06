# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import enum
from typing import Any, final

import torch

from aklr.core.operator.baseline import Baseline
from aklr.core.operator.definition import Definition, Scalar, Tensor
from aklr.core.operator.initializer import Initializer
from aklr.core.operator.reference import Reference
from aklr.core.operator.workload import FixedValue, RangeValue, ScalarValue, TensorValue, Value, Workload

# an attribute set on a tensor is a mark if of one of these, as aiter's is_shuffled is; a function is none
MARK_TYPES = (bool, int, str, type(None))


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

    @classmethod
    def accepts(cls, call: dict[str, Any]) -> bool:
        """Whether the call, its inputs as Definition.bind puts them, is one of this operator's, by its
        Definition: an input left out only where optional, a tensor of one of its dtypes and with its dims,
        tensors agreeing on the axes they share, a scalar no tensor and one of its values. Which sizes are
        taken is the kernels' to say, not this. The runtime asks once per fingerprint, and leaves a call not
        accepted to the engine. An operator overrides this for what its Definition cannot say, such as a
        mark the engine's function reads off a tensor, with super().accepts(call) and its own; it goes by
        nothing the fingerprint leaves out, a tensor's values least of all.
        """
        for name, arg in cls.definition.inputs.items():
            value = call[name]
            if value is None:
                if not arg.optional:
                    return False
            elif isinstance(arg, Tensor):
                if not isinstance(value, torch.Tensor) or value.dtype not in arg.dtypes:
                    return False
            elif isinstance(value, torch.Tensor) or (arg.values and value not in arg.values):
                return False
        try:
            cls.axis_sizes(call)
        except ValueError:
            return False
        return True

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
    def workload_from_call(cls, call: dict[str, Any]) -> Workload:
        """The workload a call the operator accepts reads as, its inputs as Definition.bind puts them: each
        input as it is, each axis as the tensors passed have it, so fixed in full.
        """
        inputs: dict[str, Value] = {}
        for name, arg in cls.definition.inputs.items():
            value = call[name]
            if isinstance(arg, Tensor):
                inputs[name] = TensorValue(dtype=None if value is None else value.dtype)
            else:
                inputs[name] = ScalarValue(value=value)
        axes: dict[str, Value] = {name: FixedValue(size=size) for name, size in cls.axis_sizes(call).items()}
        return Workload(operator=cls.name, axes=axes, inputs=inputs)

    @classmethod
    def workload_from_json(cls, data: dict[str, Any]) -> Workload:
        """A workload of this operator from JSON, checked against the Definition: the axes and inputs it
        has, the dtypes and values it allows, and a trace unless fixed in full.
        """
        if data["operator"] != cls.name:
            raise ValueError(f"a workload of {data['operator']}, not {cls.name}")
        axes, inputs, traces = data.get("axes", {}), data.get("inputs", {}), data.get("traces", [])
        if not isinstance(traces, list) or not all(isinstance(trace, str) for trace in traces):
            raise ValueError(f"traces {traces!r} is not a list of files")
        workload = Workload(
            operator=cls.name,
            axes={name: _axis_from_json(name, value, cls.definition) for name, value in axes.items()},
            inputs={name: _input_from_json(name, value, cls.definition) for name, value in inputs.items()},
            traces=list(traces),
        )
        if not workload.traces and not cls.is_fixed(workload):
            raise ValueError(f"{cls.name}: a workload not fixed in full needs a trace")
        return workload

    @classmethod
    def is_fixed(cls, workload: Workload) -> bool:
        """Whether the workload is fixed in full: every input written, and every axis of the tensors passed
        written as one size, what a call reads as.
        """
        passed = [
            arg
            for name, arg in cls.definition.inputs.items()
            if isinstance(arg, Tensor) and workload.inputs.get(name) != TensorValue(dtype=None)
        ]
        return (
            set(workload.inputs) == set(cls.definition.inputs)
            and set(workload.axes) == {axis.name for arg in passed for axis in arg.shape}
            and all(isinstance(value, FixedValue) for value in workload.axes.values())
        )

    @final
    @classmethod
    def inputs_from_workload(cls, workload: Workload, seed: int) -> list[dict[str, Any]]:
        """The groups of inputs its Initializer makes for the workload, the same for the same seed, checked:
        at least one, each holding exactly the Definition's inputs, a call the operator accepts, and reading
        back as a workload this one contains.
        """
        made_by = cls.initializer.__name__
        groups = cls.initializer(cls.definition).generate(workload, seed)
        if not groups:
            raise ValueError(f"{made_by} made no inputs for {workload.operator}")
        for group in groups:
            if set(group) != set(cls.definition.inputs):
                raise ValueError(
                    f"{made_by} made inputs {sorted(group)}, "
                    f"not the definition's {sorted(cls.definition.inputs)}"
                )
            if not cls.accepts(group):
                raise ValueError(f"{made_by} made inputs {cls.name} does not accept")
            made = cls.workload_from_call(group)
            if not workload.contains(made):
                raise ValueError(f"{made_by} made inputs outside the workload: {made.to_json()}")
        return groups

    @classmethod
    def infer_outputs(cls, inputs: dict[str, Any]) -> dict[str, torch.Tensor]:
        """The outputs for these inputs as meta tensors: shape and dtype, no data, no device. It only
        infers; the framework allocates from what it returns. inputs holds every input by name, the ones
        left out at their default. By default an output's axes are read off the input tensors and its
        dtype is its only allowed one; an operator overrides this when that is not enough.
        """
        sizes = cls.axis_sizes(inputs)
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

    @classmethod
    def axis_sizes(cls, inputs: dict[str, Any]) -> dict[str, int]:
        """The size of each axis, as the tensors among these inputs have it. Raises ValueError where a tensor
        has other dims than its input is defined with, or two tensors size one axis differently.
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
        return sizes


def _tensor_key(tensor: torch.Tensor) -> tuple[Any, ...]:
    """What of a tensor a call is accepted or a kernel picked by, or a compiler makes a version per."""
    attributes = tensor.__dict__
    return (
        tensor.shape,
        tensor.dtype,
        tensor.stride(),  # triton: an int is 1, divisible by 16, or neither
        tensor.device,  # triton keeps its versions per device
        tensor.data_ptr() % 16 == 0,  # triton: an address divisible by 16 or not
        tensor.untyped_storage().nbytes() <= 2**31 - 1,  # triton on AMD: within 2 GB or not
        # its marks: an engine's function may compute otherwise for them, and accepts may go by them
        tuple(sorted(item for item in attributes.items() if type(item[1]) in MARK_TYPES))
        if attributes
        else (),
    )


def _axis_from_json(name: str, data: dict[str, Any], definition: Definition) -> Value:
    axis_names = {
        axis.name for arg in definition.inputs.values() if isinstance(arg, Tensor) for axis in arg.shape
    }
    if name in axis_names:
        if list(data) == ["fixed"]:
            return FixedValue(size=data["fixed"])
        if list(data) == ["range"] and data["range"][0] <= data["range"][1]:
            return RangeValue(min=data["range"][0], max=data["range"][1])
    raise ValueError(
        f"axis {name}: {data} must be an axis of the definition, fixed or a range with min <= max"
    )


def _input_from_json(name: str, data: dict[str, Any], definition: Definition) -> Value:
    arg = definition.inputs.get(name)
    if isinstance(arg, Tensor) and list(data) == ["tensor"]:
        tensor = data["tensor"]  # {"dtype": name}; None for one not passed
        if tensor is None or list(tensor) == ["dtype"]:
            dtype = None if tensor is None else _dtype(tensor["dtype"])
            if dtype in arg.dtypes or (dtype is None and arg.optional):
                return TensorValue(dtype=dtype)
    if isinstance(arg, Scalar) and list(data) == ["scalar"]:
        value = _decode(arg.type, data["scalar"])
        if not arg.values or value in arg.values or (value is None and arg.optional):
            return ScalarValue(value=value)
    raise ValueError(f"input {name}: {data} is not what the definition allows")


def _decode(kind: type, value: Any) -> Any:
    """A scalar of this type from what JSON holds of it, the inverse of workload's _encode."""
    if value is None:
        return None
    if kind is torch.dtype:
        return _dtype(value)
    if issubclass(kind, enum.Enum):
        if value not in kind.__members__:
            raise ValueError(f"{value!r} is not a member of {kind.__name__}")
        return kind[value]
    if kind is tuple:
        return tuple(value)
    return value


def _dtype(name: str) -> torch.dtype:
    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"{name!r} is not a torch dtype")
    return dtype
