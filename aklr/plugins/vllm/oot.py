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
from types import FunctionType

from aklr.core.logger import logger
from aklr.core.platform.versions import unsatisfied_requirements, version


@dataclass(frozen=True, kw_only=True)
class OotClass:
    """A subclass declared to take the place of one of vLLM's classes."""

    target: str  # vLLM's class, by its full name: the module that defines it, and its name
    cls: type  # the subclass
    version: str  # the vLLM versions the subclass is written for, as a requires has them: "==0.35.0"


def register_declared(package: str, file: str, declared: list[OotClass], base: type, method: str) -> None:
    """Registers with vLLM the subclasses declared in the directories of package, each in its <file>.py.

    base is CustomOp or PluggableLayer. method is the method of vLLM's class whose parameters a
    subclass's forward is to take. A subclass for another vLLM than the one installed is left out.

    Raises, and nothing is registered, for: a file that does not import, a subclass that fails _original's
    check, a class's name two subclasses are for, a class another plugin has registered. Registering again
    changes nothing.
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

    # by the name of vLLM's class, which vLLM's table goes by: the subclass, and vLLM's class
    served: dict[str, tuple[type, type]] = {}
    for oot in found:
        unsatisfied = unsatisfied_requirements({"vllm": oot.version})
        if unsatisfied:
            logger.info("%s is not served: %s", _name(oot.cls), "; ".join(unsatisfied))
            continue
        original = _original(oot, base, method)
        name = original.__name__
        if name in served:
            raise ValueError(f"{name} is named by {_name(served[name][0])} and {_name(oot.cls)}")
        registered = op_registry_oot.get(name)
        if registered not in (None, oot.cls):
            raise ValueError(
                f"another plugin has a class for {name} too, {_name(registered)}: choose one with"
                " VLLM_PLUGINS, the plugins vLLM loads; AKLR's is aklr"
            )
        served[name] = (oot.cls, original)
    for name, (cls, original) in served.items():
        if name not in op_registry_oot:
            base.register_oot(cls, name=name)  # type: ignore[attr-defined]  # vLLM's base class
            # register_oot names the subclass by name. vLLM's custom_ops setting ("+silu_and_mul") goes
            # by the name the original is registered under, so the subclass keeps that one.
            if hasattr(original, "name"):
                cls.name = original.name  # type: ignore[attr-defined]  # vLLM's name of a class
        logger.info("%s serves %s", _name(cls), _name(original))


def _original(oot: OotClass, base: type, method: str) -> type:
    """vLLM's class that the declared subclass takes the place of.

    Raises ValueError unless the subclass inherits a class of vLLM's whose full name is target and that
    is a base, and each method it defines, but __init__, is a method of that class, with its parameters by
    name, kind and default; it defines one at the least. Its forward is to take the parameters of that
    class's method: a CustomOp's own forward takes any.
    """
    for parent in oot.cls.__mro__[1:]:
        if _name(parent) == oot.target and parent.__module__.startswith("vllm."):
            break
    else:
        raise ValueError(f"{_name(oot.cls)} inherits no class of vLLM's named {oot.target}")
    if not issubclass(parent, base):
        raise ValueError(f"{_name(parent)} is no {base.__name__}")
    defined = [
        name
        for name, value in vars(oot.cls).items()
        if name != "__init__" and isinstance(value, (FunctionType, staticmethod, classmethod))
    ]
    if not defined:
        raise ValueError(f"{_name(oot.cls)} overrides no method of {oot.target}")
    for name in defined:
        of = method if name == "forward" else name
        if not callable(getattr(parent, of, None)):
            raise ValueError(f"{_name(oot.cls)} defines {name}, which {oot.target} has not")
        takes, wanted = _parameters(oot.cls, name), _parameters(parent, of)
        if takes != wanted:
            raise ValueError(f"{_name(oot.cls)}.{name} takes {takes}, {oot.target}.{of} takes {wanted}")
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
