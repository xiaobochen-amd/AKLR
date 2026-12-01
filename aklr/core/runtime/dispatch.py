# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from aklr.core.kernel import Kernel, build
from aklr.core.operator import Operator
from aklr.core.runtime.table import Row, read_table

_tables: dict[tuple[type[Operator], torch.device], tuple[Row, ...]] = {}  # read the first time asked
_built: dict[str, Callable[..., Any]] = {}  # kernel id -> its function, built the first time it is picked


@dataclass(frozen=True, kw_only=True)
class Choice:
    """The kernel picked for a call, and its function, called as the operator's function is."""

    kernel: Kernel
    run: Callable[..., Any]


def select(operator: type[Operator], args: tuple[Any, ...], kwargs: dict[str, Any]) -> Choice | None:
    """The kernel to run this call of the operator with: of those qualified here on a workload containing
    the call, the fastest; None if there is none. It runs nothing.
    """
    call = operator.definition.bind(args, kwargs)
    device = next(
        value.device for value in call.values() if isinstance(value, torch.Tensor) and value.is_cuda
    )
    workload = operator.workload.from_call(operator.name, operator.definition, call)
    if (operator, device) not in _tables:
        _tables[operator, device] = read_table(operator, device)
    rows = [row for row in _tables[operator, device] if row.workload.contains(workload)]
    if not rows:
        return None
    kernel = max(rows, key=lambda row: row.speedup).kernel
    if kernel.id not in _built:
        _built[kernel.id] = build(kernel)
    return Choice(kernel=kernel, run=_built[kernel.id])
