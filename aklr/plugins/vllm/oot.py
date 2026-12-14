# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The registration custom_ops/ and pluggable_layers/ share.

vLLM keeps one table of out-of-tree (OOT) classes for its CustomOps and its PluggableLayers
(vllm/model_executor/custom_op.py): wherever it creates a class named there, the object is of the class
registered. This module imports the files that declare such subclasses, checks them, and registers them.
A subclass that is not what its declaration says raises, and vLLM does not start.
"""

import importlib
import importlib.util
import inspect
import pkgutil
import sys
from dataclasses import dataclass

from aklr.core.logger import logger
from aklr.core.platform.versions import unsatisfied_requirements, version


@dataclass(frozen=True, kw_only=True)
class OotClass:
    """A subclass declared to take the place of one of vLLM's classes."""

    target: str  # the __name__ of vLLM's class
    cls: type  # the subclass
    version: str  # the vLLM versions the subclass is written for, as a requires has them: "==0.35.0"


def register_declared(package: str, file: str, declared: list[OotClass], base: type, method: str) -> None:
    """Registers with vLLM the subclasses declared in the directories of package, each in its <file>.py.

    base is CustomOp or PluggableLayer. method is the method of vLLM's class whose parameters the
    subclass's forward is to take. A subclass for another vLLM than the one installed is left out.

    Raises, and nothing is registered, for: a file that does not import, a subclass that fails _original's
    check, a target two subclasses name, a target another plugin has registered. Registering again changes
    nothing.
    """
    from vllm.model_executor.custom_op import op_registry_oot  # on use: AKLR also loads without vLLM

    found: list[OotClass] = []
    for module in pkgutil.iter_modules(sys.modules[package].__path__, f"{package}."):
        name = f"{module.name}.{file}"
        if not module.ispkg or importlib.util.find_spec(name) is None:
            continue
        importlib.import_module(name)
        declared_here = [oot for oot in declared if oot.cls.__module__ == name]
        if not declared_here:
            logger.info("%s is not served: it declares no class with vllm %s", name, version("vllm"))
        found += declared_here

    served: dict[str, tuple[type, type]] = {}  # by the target: the subclass, and vLLM's class
    for oot in found:
        unsatisfied = unsatisfied_requirements({"vllm": oot.version})
        if unsatisfied:
            logger.info("%s is not served: %s", _name(oot.cls), "; ".join(unsatisfied))
            continue
        if oot.target in served:
            raise ValueError(f"{oot.target} is named by {_name(served[oot.target][0])} and {_name(oot.cls)}")
        registered = op_registry_oot.get(oot.target)
        if registered not in (None, oot.cls):
            raise ValueError(
                f"another plugin has a class for {oot.target} too, {_name(registered)}: choose one with"
                " VLLM_PLUGINS, the plugins vLLM loads; AKLR's is aklr"
            )
        served[oot.target] = (oot.cls, _original(oot, base, method))
    for target, (cls, original) in served.items():
        if target not in op_registry_oot:
            base.register_oot(cls, name=target)  # type: ignore[attr-defined]  # vLLM's base class
            # register_oot names the subclass by target. vLLM's custom_ops setting ("+silu_and_mul") goes
            # by the name the original is registered under, so the subclass keeps that one.
            if hasattr(original, "name"):
                cls.name = original.name  # type: ignore[attr-defined]  # vLLM's name of a class
        logger.info("%s serves %s", _name(cls), _name(original))


def _original(oot: OotClass, base: type, method: str) -> type:
    """vLLM's class that the declared subclass takes the place of.

    Raises ValueError unless the subclass inherits a class of vLLM's that is named target and is a base,
    and its forward takes the parameters of that class's method, by name, kind and default.
    """
    for parent in oot.cls.__mro__[1:]:
        if parent.__name__ == oot.target and parent.__module__.startswith("vllm."):
            break
    else:
        raise ValueError(f"{_name(oot.cls)} inherits no class of vLLM's named {oot.target}")
    if not issubclass(parent, base):
        raise ValueError(f"{_name(parent)} is no {base.__name__}")
    takes, wanted = _parameters(oot.cls, "forward"), _parameters(parent, method)
    if takes != wanted:
        raise ValueError(f"{_name(oot.cls)}.forward takes {takes}, {oot.target}.{method} takes {wanted}")
    return parent


def _parameters(cls: type, method: str) -> inspect.Signature:
    """The parameters a method of cls is called with: without self, and without annotations."""
    if not callable(getattr(cls, method, None)):
        raise ValueError(f"{_name(cls)} has no {method}")
    parameters = list(inspect.signature(getattr(cls, method)).parameters.values())
    if not isinstance(inspect.getattr_static(cls, method), (staticmethod, classmethod)):
        parameters = parameters[1:]  # self
    return inspect.Signature([p.replace(annotation=inspect.Parameter.empty) for p in parameters])


def _name(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"
