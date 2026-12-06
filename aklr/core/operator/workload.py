# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import enum
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import torch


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
    brings a trace or several, which its operator's Initializer makes the test inputs from: several where
    calls of one shape differ in their values, which a kernel is not picked by, so one kernel runs them all.
    A call reads as a workload fixed in full, and kernels are picked by the workloads containing it. It is
    data alone: its operator reads a call or JSON as one, and tells whether it is fixed in full.
    """

    operator: str  # source.name@version
    axes: dict[str, Value]
    inputs: dict[str, Value]
    traces: list[str] = field(default_factory=list)  # files in the operator's directory

    def to_json(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "operator": self.operator,
            "axes": {name: value.to_json() for name, value in self.axes.items()},
            "inputs": {name: value.to_json() for name, value in self.inputs.items()},
        }
        if self.traces:
            data["traces"] = list(self.traces)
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


def _encode(value: Any) -> Any:
    """A value as JSON holds it: a dtype's or an enum's name, a tuple as a list."""
    if isinstance(value, torch.dtype):
        return str(value).removeprefix("torch.")
    if isinstance(value, enum.Enum):
        return value.name
    if isinstance(value, tuple):
        return list(value)
    return value
