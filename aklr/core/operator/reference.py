# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import torch


class Criterion(ABC):
    """How a kernel's tensor is judged against the right one."""

    def compare(self, actual: torch.Tensor, expected: torch.Tensor) -> tuple[float | None, str | None]:
        """The measured value, and why actual is wrong; None when it is right. A tensor of another shape,
        dtype or device is wrong and not measured."""
        got = (tuple(actual.shape), actual.dtype, actual.device)
        want = (tuple(expected.shape), expected.dtype, expected.device)
        if got != want:
            return None, f"{got}, expected {want}"
        value = self.measure(actual, expected)
        return value, None if self.passes(value) else f"{value:.4g} against {self}"

    @abstractmethod
    def measure(self, actual: torch.Tensor, expected: torch.Tensor) -> float:
        """How far apart the two are, in this criterion's terms, e.g. SNR in dB."""

    @abstractmethod
    def passes(self, value: float) -> bool:
        """Whether a measured value meets the criterion."""


@dataclass(frozen=True, kw_only=True)
class SNRCriterion(Criterion):
    """Right when the signal-to-noise ratio is at least min_db."""

    min_db: float

    def measure(self, actual: torch.Tensor, expected: torch.Tensor) -> float:
        """In dB, from float64 sums, so squares of large values do not overflow."""
        if torch.equal(actual, expected):
            return math.inf
        noise = (actual.double() - expected.double()).square().mean()
        signal = expected.double().square().mean()
        return (10 * torch.log10(signal / noise)).item()

    def passes(self, value: float) -> bool:
        return value >= self.min_db


@dataclass(frozen=True, kw_only=True)
class ToleranceCriterion(Criterion):
    """Right when every element is within atol + rtol * |expected| of the expected one."""

    atol: float
    rtol: float

    def measure(self, actual: torch.Tensor, expected: torch.Tensor) -> int:
        """The number of elements beyond atol + rtol * |expected|."""
        close = torch.isclose(actual.double(), expected.double(), rtol=self.rtol, atol=self.atol)
        return int((~close).sum())

    def passes(self, value: float) -> bool:
        return value == 0


@dataclass(frozen=True, kw_only=True)
class EqualCriterion(Criterion):
    """Right when every element equals the expected one; NaN equals nothing."""

    def measure(self, actual: torch.Tensor, expected: torch.Tensor) -> int:
        """The number of elements that differ."""
        return int((actual != expected).sum())

    def passes(self, value: float) -> bool:
        return value == 0


@dataclass(frozen=True, kw_only=True)
class Correctness:
    """What check finds, by name."""

    metrics: dict[str, float]
    failures: dict[str, str]

    @property
    def passed(self) -> bool:
        return not self.failures


class Reference(ABC):
    """The right answer of an operator, and the check of a kernel's tensors against it."""

    criteria: dict[str, dict[torch.dtype, Criterion]]  # name -> dtype -> criterion

    @abstractmethod
    def run(self, *args: Any, **kwargs: Any) -> Any:
        """The right answer, called as the operator's function is, on its own copy of the inputs: it
        returns what the function returns and writes the inputs the function writes."""

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """Each tensor in criteria, the kernel's against the reference's. actual and expected hold every
        input and output by name, after the kernel and the reference ran. Two Nones are right."""
        metrics: dict[str, float] = {}
        failures: dict[str, str] = {}
        for name, by_dtype in self.criteria.items():
            if name not in expected:
                raise KeyError(f"{name}: not an input or output")
            if actual[name] is None or expected[name] is None:
                if actual[name] is not expected[name]:
                    failures[name] = (
                        f"{type(actual[name]).__name__}, expected {type(expected[name]).__name__}"
                    )
                continue
            dtype = expected[name].dtype
            if dtype not in by_dtype:
                raise KeyError(f"{name}: no criterion for {dtype}")
            value, failure = by_dtype[dtype].compare(actual[name], expected[name])
            if value is not None:
                metrics[name] = value
            if failure:
                failures[name] = failure
        return Correctness(metrics=metrics, failures=failures)
