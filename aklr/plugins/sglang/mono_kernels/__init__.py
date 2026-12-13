# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Models AKLR serves a whole step of, through sglang's mono-kernel entry
(sglang.kernels.plugin_kernels.amd), which a server started with --enable-amd-monokernel uses. Each model
has a directory here: its __init__.py declares it with sgl_mono_kernel, and its spec.py holds SPEC, the
MonoSpec sglang imports when a server of the model starts. A directory may declare its model's draft model
too, which sglang loads as a model of its own: its SPEC is in another module of the directory. This module
gathers the declarations, keeps those for the sglang installed, and registers them. A spec picks the
kernels of its model's parts with choose_kernels.
"""

import importlib
import inspect
import json
import logging
import os
import pkgutil
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from aklr.core.logger import logger
from aklr.core.operator import DistOperator, FixedValue
from aklr.core.platform.device import arch
from aklr.core.platform.env import env_flag
from aklr.core.platform.versions import unsatisfied_requirements
from aklr.core.runtime import select
from aklr.core.runtime.table import read_table

BACKEND = "amd"  # the backend --enable-amd-monokernel serves
CHECK_ENV = "AKLR_PLUGIN_SGLANG_MONO_CHECK"  # the check switch (is_checking)


@dataclass(frozen=True, kw_only=True)
class SglMonoKernel:
    """A model AKLR has a mono kernel for."""

    package: str  # the model's directory here, as a module
    architecture: str  # the model's HF architecture
    # its HF model type: sglang finds a spec registered with one before a spec for the architecture alone
    model_type: str
    version: str  # the sglang versions the spec is written for, as a requires has them: "==1.0.0"
    spec: str = "spec"  # the module of the directory that holds its spec: <package>.<spec>:SPEC

    @property
    def path(self) -> str:
        """Its spec, as sglang imports it."""
        return f"{self.package}.{self.spec}:SPEC"


_declared: list[SglMonoKernel] = []


def sgl_mono_kernel(
    *, package: str, architecture: str, model_type: str, version: str, spec: str = "spec"
) -> None:
    """In a model's __init__.py, package its __name__: declares the model, or its draft model, whose spec
    is in another module than spec.py.
    """
    _declared.append(
        SglMonoKernel(
            package=package, architecture=architecture, model_type=model_type, version=version, spec=spec
        )
    )


def declared_models() -> list[SglMonoKernel]:
    """The models declared in the directories here; one declared elsewhere is not among them."""
    for module in pkgutil.iter_modules(__path__, f"{__name__}."):
        if module.ispkg:
            importlib.import_module(module.name)
    return [model for model in _declared if model.package.startswith(f"{__name__}.")]


def register() -> None:
    """Registers with sglang the spec of each model declared, for the sglang installed. Nothing with
    AKLR_PLUGIN or AKLR_PLUGIN_SGLANG at 0.
    """
    if not (env_flag("AKLR_PLUGIN") and env_flag("AKLR_PLUGIN_SGLANG")):
        return
    from sglang.kernels.plugin_kernels.amd.spec import register as register_spec

    for model in declared_models():
        unsatisfied = unsatisfied_requirements({"sglang": model.version})
        if unsatisfied:
            logger.info("%s has no mono kernel here: %s", model.architecture, "; ".join(unsatisfied))
            continue
        register_spec(
            backend=BACKEND, architecture=model.architecture, path=model.path, model_type=model.model_type
        )
        logger.info("%s has a mono kernel: %s", model.architecture, model.path)


def conflict_reasons(hf_config: Any) -> list[str]:
    """Why a server of the model cannot start, as a spec's config_disable_reasons gives it: another plugin
    has a mono kernel for the model too, and the user is to choose one. Nothing where AKLR's is the only.
    """
    from sglang.kernels.plugin_kernels.amd.spec import spec_registered

    # AKLR registers with a model type, so a spec for the architecture alone is another plugin's
    if not spec_registered(backend=BACKEND, architectures=hf_config.architectures, model_type=None):
        return []
    return [
        f"another plugin has a mono kernel for {hf_config.architectures} too: choose one with"
        " SGLANG_PLUGINS, the plugins sglang loads; AKLR's is aklr"
    ]


def is_checking() -> bool:
    """Whether the check switch, AKLR_PLUGIN_SGLANG_MONO_CHECK, is on: 1, or 0, its default; anything else
    raises. With it a model's steps are computed by sglang's own code, and each part AKLR has a kernel for by
    the kernel too, on the same inputs, and the two compared in the log (the model's check.py).
    """
    value = os.environ.get(CHECK_ENV, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{CHECK_ENV}={value!r}: a switch is 0 or 1")
    return value == "1"


def choose_kernels(operator: type[DistOperator], calls: Mapping[str, dict[str, Any]]) -> Callable[..., Any]:
    """For a spec's build, which every rank runs at once: what tells a call of the operator, by its inputs'
    names, the function of its kernel, called by those names too. calls stand for the calls the steps the
    spec serves make, each its weights and tensors of a step's shapes, under a name an error tells it by,
    such as "4 rows". The runtime is to pick the same kernel for each on every rank, and a step's call is
    to be like one of them, of the same fingerprint: else this raises, on every rank alike, telling why, so
    that no step is left to sglang's own code unseen. Each kernel is run here on its call, so it is compiled
    and set up before sglang captures its graphs.

    With the check switch on (is_checking) nothing raises: what has no kernel is logged, and its call told
    None.
    """
    check = is_checking()
    picked = {name: select(operator, (), call) for name, call in calls.items()}
    mine = {
        name: f"kernel {choice.kernel.id} of code {choice.kernel.code_hash()}"
        if choice
        else _missing_kernel_reason(operator, calls[name])
        for name, choice in picked.items()
    }
    of_ranks: list[dict[str, str]] = [{}] * dist.get_world_size()
    dist.all_gather_object(of_ranks, mine)
    runs, ids = {}, {}
    missing: dict[str, list[str]] = {}  # why -> the calls without a kernel for it
    for name, choice in picked.items():
        told = list(dict.fromkeys(other[name] for other in of_ranks))
        # one rank on a kernel that waits for the others, they on another, would wait for ever
        if choice is None or len(told) > 1:
            why = told[0] if len(told) == 1 else "the ranks differ: " + " | ".join(told)
            missing.setdefault(why, []).append(name)
        else:
            choice.run(**calls[name])
            runs[_fingerprint(operator, calls[name])], ids[name] = choice.run, choice.kernel.id
    # the check's log is for whoever switched it on to see
    if ids:
        logger.log(logging.WARNING if check else logging.INFO, "%s: kernels %s", operator.name, ids, rank=0)
    if missing:
        text = f"{operator.name} has no kernel for " + "; ".join(
            f"{', '.join(names)}: {why}" for why, names in missing.items()
        )
        if not check:
            raise RuntimeError(
                f"{text}. AKLR does not leave a step it took to sglang's own code. AKLR_LOG_LEVEL=INFO logs"
                f" how the kernels were read; {CHECK_ENV}=1 starts the server on sglang's own code, to"
                " compare"
                " with it the kernels there are."
            )
        logger.warning(text, rank=0)

    def kernel_of(**inputs: Any) -> Any:
        key = _fingerprint(operator, inputs)
        if key in runs or check:
            return runs.get(key)
        names = ("ranks", *operator.definition.inputs)  # as a DistOperator's fingerprint has them
        unlike = [
            [
                f"{name} is {now}, was {then}"
                for name, now, then in zip(names, key, other, strict=True)
                if now != then
            ]
            for other in runs
        ]
        raise RuntimeError(
            f"{operator.name}: a step calls it unlike any call a kernel was picked for when the server"
            f" started, so there is no kernel for it: {'; '.join(sorted(unlike, key=len)[0])}"
        )

    return kernel_of


def _missing_kernel_reason(operator: type[DistOperator], call: dict[str, Any]) -> str:
    """Why the runtime picks no kernel for the call, as far as the files it reads tell (read_table)."""
    unsatisfied = unsatisfied_requirements(operator.requires)
    if unsatisfied:
        return "; ".join(unsatisfied)
    bound = operator.definition.bind((), call)
    device = next(value.device for value in bound.values() if isinstance(value, torch.Tensor))
    qualified = {row.kernel.id for row in read_table(operator, device)}
    if qualified:
        if not operator.supports(bound):
            return "the operator does not support the call"
        return (
            f"its kernels ({', '.join(sorted(qualified))}) are qualified on other workloads than this call's"
        )
    directory, told = Path(inspect.getfile(operator)).parent, []
    for path in sorted((directory / "impls" / arch(device)).glob("*.json")):
        data = json.loads(path.read_text())
        results = directory / "results" / arch(device) / f"{path.stem}.results.json"
        if data["operator"] != operator.name:
            continue
        if not results.exists():
            why = f"it has no results file, {results}"
        else:
            why = "; ".join(unsatisfied_requirements(data["requires"])) or (
                "its results do not qualify it: they are of other code, or a required task did not pass"
            )
        told.append(f"kernel {path.stem}: {why}")
    return "; ".join(told) or f"there is no kernel of it in {directory / 'impls' / arch(device)}"


def evaluated_sizes(operator: type[DistOperator], device: torch.device) -> dict[str, int]:
    """The axes the operator's kernels on the device were evaluated at one size of, and that size. A call
    that stands for a step's takes them for what sglang sizes by its server (a cache, a table), which the
    runtime picks a kernel by, though the kernel reads it whatever its size: the operator's fingerprint
    leaves that size out.
    """
    return {
        name: value.size
        for row in read_table(operator, device)
        for name, value in row.workload.axes.items()
        if isinstance(value, FixedValue)
    }


def _fingerprint(operator: type[DistOperator], inputs: dict[str, Any]) -> tuple[Any, ...]:
    return operator.fingerprint(operator.definition.bind((), inputs))
