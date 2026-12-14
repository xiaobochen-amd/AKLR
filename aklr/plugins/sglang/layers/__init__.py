# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""sglang's layers that AKLR serves: the classes its models share, under sglang.srt.layers, such as
SiluAndMul. A file of sglang's has a directory here, of its name, which its classes share: activation/ for
sglang/srt/layers/activation.py.
- operator.py holds the Operators, which know nothing of sglang;
- layer.py holds a subclass of each of sglang's classes served, declared with sgl_layer. It overrides the
  methods of sglang's class that its Operator serves, and nothing else of it.

sglang puts the subclass in the place of its class (HookType.REPLACE): whatever builds the class
afterwards builds the subclass. A class sglang derived from it before is another class, and stays
sglang's.
"""

import importlib
import importlib.util
import inspect
import pkgutil
from collections.abc import Callable
from dataclasses import dataclass
from types import FunctionType
from typing import TypeVar

from aklr.core.logger import logger
from aklr.core.platform.env import env_flag
from aklr.core.platform.versions import unsatisfied_requirements, version

NAMESPACE = "sglang.srt.layers."  # where sglang keeps the layers its models share

T = TypeVar("T", bound=type)


@dataclass(frozen=True, kw_only=True)
class SglLayer:
    """A subclass declared to take the place of one of sglang's layer classes."""

    target: str  # sglang's class, by its full name: the module that defines it, and its name
    cls: type  # the subclass
    version: str  # the sglang versions the subclass is written for, as a requires has them: "==1.0.0"

    @property
    def path(self) -> str:
        """The subclass as "module:name"."""
        return f"{self.cls.__module__}:{self.cls.__qualname__}"


_declared: list[SglLayer] = []


def sgl_layer(*, target: str, version: str) -> Callable[[T], T]:
    """A class decorator for layer.py: declares that the class takes the place of sglang's class target,
    in these versions of sglang.
    """

    def declare(cls: T) -> T:
        _declared.append(SglLayer(target=target, cls=cls, version=version))
        return cls

    return declare


def declared_layers() -> list[SglLayer]:
    """The layers declared in the layer.py of each directory here. One declared elsewhere is not among
    them. A layer.py that declares none for the sglang installed is logged.
    """
    found: list[SglLayer] = []
    for module in pkgutil.iter_modules(__path__, f"{__name__}."):
        name = f"{module.name}.layer"
        if not module.ispkg or importlib.util.find_spec(name) is None:
            continue
        importlib.import_module(name)
        declared_here = [layer for layer in _declared if layer.cls.__module__ == name]
        if not declared_here:
            logger.info("%s is not served: it declares no class with sglang %s", name, version("sglang"))
        found += declared_here
    return found


def register() -> None:
    """Has sglang put each subclass declared in the place of its target, by its HookRegistry. A subclass
    for another sglang than the one installed is left out. Nothing with AKLR_PLUGIN=0 or
    AKLR_PLUGIN_SGLANG=0. sglang applies the hooks once its plugins are loaded.

    Raises, and no class is replaced, for: a layer.py that does not import, a target two subclasses name,
    a subclass that fails _check.
    """
    if not (env_flag("AKLR_PLUGIN") and env_flag("AKLR_PLUGIN_SGLANG")):
        return
    from sglang.srt.plugins.hook_registry import (  # on use: AKLR also loads without sglang
        HookRegistry,
        HookType,
    )

    served: dict[str, SglLayer] = {}  # by the target
    for layer in declared_layers():
        unsatisfied = unsatisfied_requirements({"sglang": layer.version})
        if unsatisfied:
            logger.info("%s is not served: %s", layer.path, "; ".join(unsatisfied))
            continue
        if layer.target in served:
            raise ValueError(f"{layer.target} is named by {served[layer.target].path} and {layer.path}")
        _check(layer)
        served[layer.target] = layer
    for target, layer in served.items():
        HookRegistry.register(target, layer.cls, HookType.REPLACE)
        logger.info("%s serves %s", layer.path, target)


def _check(layer: SglLayer) -> None:
    """Raises ValueError unless the subclass may take the place of its target:
    - the target is a public class under sglang.srt.layers, named by the module that defines it;
    - the subclass inherits it, and nothing else;
    - what the subclass defines passes _check_defined.
    """
    if not layer.target.startswith(NAMESPACE) or layer.target.rpartition(".")[2].startswith("_"):
        raise ValueError(f"{layer.path}: {layer.target} is not a public class under {NAMESPACE}")
    try:
        original = pkgutil.resolve_name(layer.target)
    except (ImportError, AttributeError):
        raise ValueError(f"{layer.path}: sglang has no {layer.target}") from None
    if not isinstance(original, type) or f"{original.__module__}.{original.__qualname__}" != layer.target:
        raise ValueError(f"{layer.path}: {layer.target} is not a class, named by the module that defines it")
    if layer.cls.__bases__ != (original,):
        raise ValueError(f"{layer.path} is not a subclass of {layer.target} alone")
    _check_defined(layer, original)


def _check_defined(layer: SglLayer, original: type) -> None:
    """Raises ValueError unless what the subclass defines of its target, original, is methods alone:
    - each method it defines, but __init__, is a method of the target, with its parameters by name, kind
      and default. It defines one at the least;
    - it does not define forward where the target is a BaseFusedOp: sglang has such a class override the
      forward_<backend or platform> its forward picks, so that its backend switches keep working;
    - it sets no attribute the target has, such as a BaseFusedOp's priority, which orders the backends its
      forward picks from. A name of its own, such as a constant, it may set.
    """
    from sglang.kernels.fused_op import BaseFusedOp  # on use: AKLR also loads without sglang

    methods = []
    for name, value in vars(layer.cls).items():
        if isinstance(value, (FunctionType, staticmethod, classmethod)):
            if name != "__init__":
                methods.append(name)
        # not what Python itself puts in a class: its __doc__ and the like, and an abstract base class's data
        elif not (name.startswith("__") or name == "_abc_impl") and hasattr(original, name):
            raise ValueError(
                f"{layer.path} sets {name}, which is {layer.target}'s: only its methods may be overridden"
            )
    if not methods:
        raise ValueError(f"{layer.path} overrides no method of {layer.target}")
    for name in methods:
        if name == "forward" and issubclass(original, BaseFusedOp):
            raise ValueError(
                f"{layer.path} defines forward: {layer.target} is a BaseFusedOp, of which the"
                " forward_<backend or platform> that sglang's forward picks is the one to override"
            )
        if not callable(getattr(original, name, None)):
            raise ValueError(f"{layer.path} defines {name}, which {layer.target} has not")
        takes, wanted = _parameters(layer.cls, name), _parameters(original, name)
        if takes != wanted:
            raise ValueError(f"{layer.path}.{name} takes {takes}, {layer.target}.{name} takes {wanted}")


def _parameters(cls: type, method: str) -> inspect.Signature:
    """The parameters a method of cls is called with: without self, and without annotations."""
    parameters = list(inspect.signature(getattr(cls, method)).parameters.values())
    if not isinstance(inspect.getattr_static(cls, method), (staticmethod, classmethod)):
        parameters = parameters[1:]  # self
    return inspect.Signature([p.replace(annotation=inspect.Parameter.empty) for p in parameters])
