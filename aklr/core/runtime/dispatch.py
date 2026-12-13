# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import inspect
import itertools
import re
import types
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import torch

from aklr.core.kernel import Kernel, build
from aklr.core.operator import Definition, Operator, Tensor
from aklr.core.platform.device import arch
from aklr.core.runtime.table import Row, read_table


@dataclass(frozen=True, kw_only=True)
class Choice:
    """The kernel picked for a call, and its function, called as the operator's function is. The kernel is
    built the first time the function is called, not when picked, so a kernel failing to build fails the
    call that runs it: aiter swallows what select raises, running its own, but not what the kernel raises.
    """

    kernel: Kernel
    run: Callable[..., Any]


_tables: dict[tuple[type[Operator], str], tuple[Row, ...]] = {}  # by operator and arch, read when first asked
_without: dict[type[Operator], bool] = {}  # whether no GPU of this process has a kernel of the operator
_chosen: dict[tuple[type[Operator], tuple[Any, ...]], Choice | None] = {}  # by operator and fingerprint
_runs: dict[str, Callable[..., Any]] = {}  # a kernel's code hash -> its function, built on its first call
_dispatchers = itertools.count()  # numbers the functions dispatcher makes, for their custom ops' names


def dispatcher(operator: type[Operator], fallback: Callable[..., Any]) -> Callable[..., Any]:
    """The operator's function, called as the engine's is: the kernel select picks, else fallback. While
    torch.compile traces, it is a torch custom op (custom_op), which the compiler does not trace into, so
    the pick is made at each call, not fixed in what it compiles. Otherwise it is the plain function: the
    custom op would cost a call 14 us. An operator that custom_op makes none of is the plain function
    alone: traced, select gives None, and the fallback is what is compiled. Each call of dispatcher makes a
    custom op of its own name: an operator may be given several fallbacks, one for each layer of a model,
    and torch keeps one custom op to a name, the last made.
    """

    def plain(*args: Any, **kwargs: Any) -> Any:
        choice = select(operator, args, kwargs)
        return (fallback if choice is None else choice.run)(*args, **kwargs)

    op = custom_op(operator, plain, f"{operator.name}_dispatcher{next(_dispatchers)}")
    if op is None:
        return plain

    def function(*args: Any, **kwargs: Any) -> Any:
        return (op if torch.compiler.is_compiling() else plain)(*args, **kwargs)

    return function


def custom_op(operator: type[Operator], fn: Callable[..., Any], name: str) -> Callable[..., Any] | None:
    """fn, called as the operator's function is, as a torch custom op, aklr::<name>: the compiler takes it
    whole and learns its outputs from infer_outputs. None for an operator with an optional output, a custom
    op returning a tensor or None not being one torch has. dispatcher makes one of what it picks; evaluation
    one of a kernel's function, to run it as compiled code does.
    """
    definition = operator.definition
    if any(output.optional for output in definition.outputs.values()):
        return None
    if definition.inputs.keys() & definition.outputs.keys():
        raise NotImplementedError(
            f"{operator.name} returns an input it writes into, which a custom op may not"
        )

    def body(*args: Any, **kwargs: Any) -> Any:  # fn in a function of its own, which the signature is set on
        return fn(*args, **kwargs)

    body.__signature__ = _signature(definition)  # type: ignore[attr-defined]  # a function's type has none
    mutable = [key for key, arg in definition.inputs.items() if isinstance(arg, Tensor) and arg.mutable]
    identifier = re.sub(r"\W", "_", name)  # aiter.gemm@2 -> aiter_gemm_2
    op = torch.library.custom_op(f"aklr::{identifier}", body, mutates_args=mutable)

    @op.register_fake
    def fake(*args: Any, **kwargs: Any) -> Any:
        call = definition.bind(args, kwargs)
        device = _device(call)
        outputs = [
            torch.empty(out.shape, dtype=out.dtype, device=device)
            for out in operator.infer_outputs(call).values()
        ]
        if len(outputs) == 1:
            return outputs[0]
        return tuple(outputs) or None  # no output: the function returns nothing

    return op


def _signature(definition: Definition) -> inspect.Signature:
    """The function's parameters as definition has them, typed for torch to read
    the custom op's schema off.
    """
    parameters = []
    for name, arg in definition.inputs.items():
        kind = torch.Tensor if isinstance(arg, Tensor) else arg.type
        default = None if isinstance(arg, Tensor) else arg.default
        parameters.append(
            inspect.Parameter(
                name,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                annotation=kind | None if arg.optional and default is None else kind,
                default=default if arg.optional else inspect.Parameter.empty,
            )
        )
    count = len(definition.outputs)
    returns = torch.Tensor if count == 1 else types.GenericAlias(tuple, (torch.Tensor,) * count)
    return inspect.Signature(parameters, return_annotation=returns)


def select(operator: type[Operator], args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> Choice | None:
    """The kernel to run this call of the operator with: of those qualified here on a workload containing
    the call, the fastest, a workload fixed in full before one with ranges; None if there is none, or the
    operator does not support the call. It runs and builds nothing. What a call with the same fingerprint was
    given is given again. None while torch.compile traces, so no pick is fixed in what it compiles; and None,
    not kept, for a call first seen while a CUDA graph is captured on its device, its kernel not yet run and
    so not compiled. An operator with no kernel qualified on any GPU of this process is given None as soon
    as its call is bound, the call not looked at: an engine asks at every call.
    """
    if torch.compiler.is_compiling():
        return None
    call = operator.definition.bind(args, kwargs)
    if operator not in _without:
        gpus = [torch.device("cuda", index) for index in range(torch.cuda.device_count())]
        _without[operator] = not any(_table(operator, gpu) for gpu in gpus)
    if _without[operator]:
        return None
    key = (operator, operator.fingerprint(call))
    if key not in _chosen:
        device = _device(call)
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                return None
        _chosen[key] = _choose(operator, call, device)
    return _chosen[key]


def _choose(operator: type[Operator], call: dict[str, Any], device: torch.device) -> Choice | None:
    """What select gives a call whose fingerprint it has not seen."""
    if not operator.supports(call):
        return None
    workload = operator.workload_from_call(call)
    rows = [row for row in _table(operator, device) if row.workload.contains(workload)]
    # a workload fixed in full first: its speedup was measured at this very call, a range's is an average
    rows = [row for row in rows if operator.is_fixed(row.workload)] or rows
    if not rows:
        return None
    kernel = max(rows, key=lambda row: row.speedup).kernel
    code_hash = kernel.code_hash()  # not its id: two kernels may have one
    if code_hash not in _runs:
        _runs[code_hash] = _built_on_first_call(kernel)
    return Choice(kernel=kernel, run=_runs[code_hash])


def _table(operator: type[Operator], device: torch.device) -> tuple[Row, ...]:
    """The operator's table on the device, which is that of every device of its arch."""
    key = (operator, arch(device))
    if key not in _tables:
        _tables[key] = read_table(operator, device)
    return _tables[key]


def _device(call: dict[str, Any]) -> torch.device:
    """The device of the call's first tensor on a GPU."""
    return next(value.device for value in call.values() if isinstance(value, torch.Tensor) and value.is_cuda)


def _built_on_first_call(kernel: Kernel) -> Callable[..., Any]:
    """The kernel's function, the kernel built the first time it is called (see Choice)."""
    function: Callable[..., Any] | None = None

    def run(*args: Any, **kwargs: Any) -> Any:
        nonlocal function
        if function is None:
            function = build(kernel)
        return function(*args, **kwargs)

    return run
