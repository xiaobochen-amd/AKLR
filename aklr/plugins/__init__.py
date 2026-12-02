# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The engines' plugins, and every operator defined under them by name: evaluation looks up a kernel file's
operator here, the aiter plugin the operators it serves.
"""

import functools
import importlib
import pkgutil
from collections.abc import Iterator

from aklr.core.operator import Operator


def find_operator(name: str) -> type[Operator]:
    """The operator of this name (source.name@version), as a kernel file names it."""
    operators = all_operators()
    if name not in operators:
        raise ValueError(f"no operator is named {name}")
    return operators[name]


@functools.cache
def all_operators() -> dict[str, type[Operator]]:
    """Every operator by name. A name must start with its source, and no two may be one."""
    operators: dict[str, type[Operator]] = {}
    for source, operator in _defined_operators():
        if not operator.name.startswith(f"{source}."):
            raise ValueError(f"{operator} is named {operator.name}, which must start with {source}.")
        if operator.name in operators:
            raise ValueError(f"{operator.name} names both {operators[operator.name]} and {operator}")
        operators[operator.name] = operator
    return operators


def _defined_operators() -> Iterator[tuple[str, type[Operator]]]:
    """Each operator defined in an operator.py under aklr/plugins, with its source, the engine of its plugin:
    aklr.plugins.aiter.gemm.operator -> aiter.
    """
    for module in pkgutil.walk_packages(__path__, f"{__name__}."):
        if not module.name.endswith(".operator"):
            continue
        source = module.name.split(".")[2]
        for value in vars(importlib.import_module(module.name)).values():
            if isinstance(value, type) and issubclass(value, Operator) and value.__module__ == module.name:
                yield source, value
