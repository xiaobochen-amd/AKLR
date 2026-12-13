# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""sglang's kernel functions that AKLR serves. Each is a function under sglang.kernels.ops, and an operator
serving it is that function: its inputs are the function's parameters. Which function an operator is, its
own operator.py says, with sgl_kernel_hook above the class; the Operator itself knows nothing of sglang. This
module gathers the hooks, keeps those for the sglang installed, and installs them.
"""

import functools
import importlib
import importlib.util
import inspect
import pkgutil
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

from aklr.core.logger import logger
from aklr.core.operator import Operator, Scalar
from aklr.core.platform.env import env_flag
from aklr.core.platform.versions import unsatisfied_requirements
from aklr.core.runtime import dispatcher

NAMESPACE = "sglang.kernels.ops."  # where sglang's runtime calls its kernels from


@dataclass(frozen=True, kw_only=True)
class SglKernelHook:
    """An operator serving one of sglang's kernel functions. One whose target is no public name under
    sglang.kernels.ops raises.
    """

    target: str  # the function, by its full name
    operator: type[Operator]
    version: str  # the sglang versions where target names that function, as a requires has them: "==1.0.0"

    def __post_init__(self) -> None:
        if not self.target.startswith(NAMESPACE) or self.target.rpartition(".")[2].startswith("_"):
            raise ValueError(f"{self.target} is not a public function under {NAMESPACE}")


T = TypeVar("T", bound=type[Operator])
_declared: list[SglKernelHook] = []


def sgl_kernel_hook(*, target: str, version: str) -> Callable[[T], T]:
    """Above an Operator in its operator.py: declares that it serves target in these versions of sglang. The
    operator is left as it is.
    """

    def declare(operator: T) -> T:
        _declared.append(SglKernelHook(target=target, operator=operator, version=version))
        return operator

    return declare


def declared_hooks() -> list[SglKernelHook]:
    """The hooks of the operators defined under this directory, in the operator.py of each directory that
    has one, which are imported for it. A hook declared elsewhere is not among them.
    """
    for module in pkgutil.iter_modules(__path__, f"{__name__}."):
        if module.ispkg and importlib.util.find_spec(f"{module.name}.operator"):
            importlib.import_module(f"{module.name}.operator")
    return [hook for hook in _declared if hook.operator.__module__.startswith(f"{__name__}.")]


def register() -> None:
    """Has sglang wrap the function of each hook declared, by its HookRegistry: a call runs the kernel AKLR
    picks for it, and sglang's own function where AKLR has none. A hook for another sglang than the one
    installed, or whose operator's requires the installed libraries miss, is left out. A function the
    operator is not, or that two hooks name, raises, and none is wrapped. Does nothing with AKLR_PLUGIN or
    AKLR_PLUGIN_SGLANG at 0. sglang applies the hooks once its plugins are loaded.
    """
    if not (env_flag("AKLR_PLUGIN") and env_flag("AKLR_PLUGIN_SGLANG")):
        return
    from sglang.srt.plugins.hook_registry import (  # on use: AKLR also loads without sglang
        HookRegistry,
        HookType,
    )

    served: dict[str, type[Operator]] = {}  # by the function
    for hook in declared_hooks():
        # once each: the two mostly miss the same version
        unsatisfied = dict.fromkeys(
            unsatisfied_requirements({"sglang": hook.version})
            + unsatisfied_requirements(hook.operator.requires)
        )
        if unsatisfied:
            logger.info("%s is not served: %s", hook.operator.name, "; ".join(unsatisfied))
            continue
        if hook.target in served:
            raise ValueError(f"{hook.target} is named by two hooks")
        _check(hook.target, hook.operator)
        served[hook.target] = hook.operator
    for target, operator in served.items():
        HookRegistry.register(target, _around(operator), HookType.AROUND)
        logger.info("%s serves %s", operator.name, target)


def _check(target: str, operator: type[Operator]) -> None:
    """Raises unless target is a function that the operator is: its parameters the operator's inputs, by
    name and in order, and one sglang may leave out left out at the same value by both. So what sglang
    passes is handed to the operator as it is.
    """
    function = pkgutil.resolve_name(target)
    if not inspect.isfunction(function):
        raise ValueError(f"{target} is not a function")
    parameters = inspect.signature(function).parameters
    inputs = operator.definition.inputs
    if list(inputs) != list(parameters):
        raise ValueError(f"{operator.name} takes {list(inputs)}, {target} takes {list(parameters)}")
    for name, parameter in parameters.items():
        if parameter.default is inspect.Parameter.empty:
            continue
        arg = inputs[name]
        default = arg.default if isinstance(arg, Scalar) else None
        if not arg.optional or default != parameter.default:
            raise ValueError(f"{target} leaves {name} out at {parameter.default!r}, {operator.name} does not")


def _around(operator: type[Operator]) -> Callable[..., Any]:
    """What sglang calls in place of a function, with the function first (HookType.AROUND): the operator's
    kernel for the call, else sglang's own function.
    """

    @functools.cache  # made at the first call: sglang's function is not known before
    def served(original: Callable[..., Any]) -> Callable[..., Any]:
        return dispatcher(operator, original)

    def around(original: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        return served(original)(*args, **kwargs)

    return around
