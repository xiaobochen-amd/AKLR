# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import enum
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import torch

from aklr.core.operator.definition import Definition, Scalar, Tensor


class Value(ABC):
    """What one axis or one input of a workload is."""

    def contains(self, other: "Value") -> bool:
        """Whether other, a call's value and so a fixed one, is within this one: by default, the same."""
        return other == self

    @abstractmethod
    def to_json(self) -> dict[str, Any]: ...


@dataclass(frozen=True, kw_only=True)
class FixedValue(Value):
    """An axis of one size."""

    size: int

    def to_json(self) -> dict[str, Any]:
        return {"fixed": self.size}


@dataclass(frozen=True, kw_only=True)
class RangeValue(Value):
    """An axis of any size from min to max, both included."""

    min: int
    max: int

    def contains(self, other: Value) -> bool:
        return isinstance(other, FixedValue) and self.min <= other.size <= self.max

    def to_json(self) -> dict[str, Any]:
        return {"range": [self.min, self.max]}


@dataclass(frozen=True, kw_only=True)
class TensorValue(Value):
    """A tensor input of one dtype; None for one not passed."""

    dtype: torch.dtype | None

    def to_json(self) -> dict[str, Any]:
        return {"tensor": None if self.dtype is None else {"dtype": _encode(self.dtype)}}


@dataclass(frozen=True, kw_only=True)
class ScalarValue(Value):
    """A scalar input of one value."""

    value: Any

    def to_json(self) -> dict[str, Any]:
        return {"scalar": _encode(self.value)}


@dataclass(frozen=True, kw_only=True)
class Workload:
    """An operator's Definition inputs specialized: each axis to a FixedValue or a RangeValue, each input
    to a TensorValue or a ScalarValue. What is not written is not compared. A workload not fixed in full
    brings a trace, which its operator's Initializer makes the test inputs from. A call reads as a
    workload fixed in full, and kernels are picked by the workloads containing it.
    """

    operator: str  # source.name@version
    definition: Definition = field(repr=False, compare=False)  # what this specializes; not in JSON
    axes: dict[str, Value]
    inputs: dict[str, Value]
    trace: str | None = None  # a file in the operator's directory

    @classmethod
    def from_call(cls, operator: str, definition: Definition, call: dict[str, Any]) -> "Workload":
        """The workload of a call, which holds the inputs by name: each input as it is, each axis as the
        tensors passed have it. An operator whose calls read otherwise overrides this.
        """
        axes: dict[str, Value] = {}
        inputs: dict[str, Value] = {}
        for name, arg in definition.inputs.items():
            value = call.get(name)
            if isinstance(arg, Tensor):
                inputs[name] = TensorValue(dtype=None if value is None else value.dtype)
                if value is not None:
                    sizes = zip(arg.shape, value.shape, strict=True)
                    axes |= {axis.name: FixedValue(size=size) for axis, size in sizes}
            else:
                inputs[name] = ScalarValue(value=value)
        return cls(operator=operator, definition=definition, axes=axes, inputs=inputs)

    @classmethod
    def from_json(cls, operator: str, definition: Definition, data: dict[str, Any]) -> "Workload":
        """A workload from JSON, checked against its operator: the axes and inputs it has, the dtypes and
        values it allows, and a trace unless fixed in full.
        """
        if data["operator"] != operator:
            raise ValueError(f"a workload of {data['operator']}, not {operator}")
        axes, inputs = data.get("axes", {}), data.get("inputs", {})
        workload = cls(
            operator=operator,
            definition=definition,
            axes={name: _axis_from_json(name, value, definition) for name, value in axes.items()},
            inputs={name: _input_from_json(name, value, definition) for name, value in inputs.items()},
            trace=data.get("trace"),
        )
        if workload.trace is None and not workload.is_fixed():
            raise ValueError(f"{operator}: a workload not fixed in full needs a trace")
        return workload

    def to_json(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "operator": self.operator,
            "axes": {name: value.to_json() for name, value in self.axes.items()},
            "inputs": {name: value.to_json() for name, value in self.inputs.items()},
        }
        if self.trace is not None:
            data["trace"] = self.trace
        return data

    def contains(self, other: "Workload") -> bool:
        """Whether every value written here contains other's; other without that axis or input does not
        match. Both fixed in full, it is whether they are equal. At run time, other is what a call reads as.
        """
        return other.operator == self.operator and all(
            name in theirs and value.contains(theirs[name])
            for ours, theirs in ((self.axes, other.axes), (self.inputs, other.inputs))
            for name, value in ours.items()
        )

    def is_fixed(self) -> bool:
        """Every input written, and every axis of the tensors passed written as one size: what a call
        reads as.
        """
        passed = [
            arg
            for name, arg in self.definition.inputs.items()
            if isinstance(arg, Tensor) and self.inputs.get(name) != TensorValue(dtype=None)
        ]
        return (
            set(self.inputs) == set(self.definition.inputs)
            and set(self.axes) == {axis.name for arg in passed for axis in arg.shape}
            and all(isinstance(value, FixedValue) for value in self.axes.values())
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


def _encode(value: Any) -> Any:
    """A value as JSON holds it: a dtype's or an enum's name, a tuple as a list."""
    if isinstance(value, torch.dtype):
        return str(value).removeprefix("torch.")
    if isinstance(value, enum.Enum):
        return value.name
    if isinstance(value, tuple):
        return list(value)
    return value


def _decode(kind: type, value: Any) -> Any:
    """The inverse of _encode for a scalar of this type."""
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
