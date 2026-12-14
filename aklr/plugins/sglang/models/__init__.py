# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The models AKLR has a class of its own for, which sglang builds in place of its own for the model's
architecture (ModelRegistry.register). Each model has a directory here. Its model.py holds the class, a
subclass of sglang's, declared with sgl_model, and names it in EntryClass, as sglang's own model files name
theirs.
"""

import importlib
import importlib.util
import pkgutil
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

from aklr.core.logger import logger
from aklr.core.platform.env import env_flag
from aklr.core.platform.versions import unsatisfied_requirements, version

T = TypeVar("T", bound=type)


@dataclass(frozen=True, kw_only=True)
class SglModel:
    """A model class declared to take the place of sglang's for an architecture."""

    # the model's HF architecture, which sglang finds its class by. The class has it as its name.
    architecture: str
    cls: type  # the class
    version: str  # the sglang versions the class is written for, as a requires has them: "==1.0.0"

    @property
    def path(self) -> str:
        """The class as "module:name"."""
        return f"{self.cls.__module__}:{self.cls.__name__}"

    @property
    def package(self) -> str:
        """The class's directory, as a module: what sglang is given, and reads the EntryClass of."""
        return self.cls.__module__.rpartition(".")[0]


_declared: list[SglModel] = []


def sgl_model(*, architecture: str, version: str) -> Callable[[T], T]:
    """A class decorator for model.py: declares that the class takes the place of sglang's for the
    architecture, in these versions of sglang.
    """

    def declare(cls: T) -> T:
        _declared.append(SglModel(architecture=architecture, cls=cls, version=version))
        return cls

    return declare


def declared_models() -> list[SglModel]:
    """The models declared in the model.py of each directory here. One declared elsewhere is not among
    them. A model.py that declares none for the sglang installed is logged.
    """
    found: list[SglModel] = []
    for module in pkgutil.iter_modules(__path__, f"{__name__}."):
        name = f"{module.name}.model"
        if not module.ispkg or importlib.util.find_spec(name) is None:
            continue
        importlib.import_module(name)
        declared_here = [model for model in _declared if model.cls.__module__ == name]
        if not declared_here:
            logger.info("%s is not served: it declares no class with sglang %s", name, version("sglang"))
        found += declared_here
    return found


def register() -> None:
    """Registers with sglang the class of each model declared. A class for another sglang than the one
    installed is left out. Nothing with AKLR_PLUGIN=0 or AKLR_PLUGIN_SGLANG=0.

    Raises, and nothing is registered, for: a model.py that does not import, an architecture two classes
    name, an architecture sglang has no model of, an architecture another plugin has registered, a class
    that does not inherit sglang's for its architecture, a directory whose EntryClass names other classes
    than those it declares for the sglang installed. Registering again changes nothing.
    """
    if not (env_flag("AKLR_PLUGIN") and env_flag("AKLR_PLUGIN_SGLANG")):
        return
    # on use: AKLR also loads without sglang. This imports every model sglang has, as its own loader does.
    from sglang.srt.models.registry import ModelRegistry, import_model_classes

    served: dict[str, SglModel] = {}  # by the architecture
    for model in declared_models():
        unsatisfied = unsatisfied_requirements({"sglang": model.version})
        if unsatisfied:
            logger.info("%s is not served: %s", model.path, "; ".join(unsatisfied))
            continue
        if model.architecture in served:
            raise ValueError(
                f"{model.architecture} is named by {served[model.architecture].path} and {model.path}"
            )
        if model.architecture not in ModelRegistry.get_supported_archs():
            raise ValueError(f"{model.path}: sglang has no model of architecture {model.architecture}")
        registered = ModelRegistry.models[model.architecture]
        if registered is not model.cls:
            # sglang's own is a class of its package, or its path
            where = registered if isinstance(registered, str) else registered.__module__
            if not where.startswith("sglang."):
                raise ValueError(
                    f"another plugin has a class for {model.architecture} too, {registered}: choose one"
                    " with SGLANG_PLUGINS, the plugins sglang loads; AKLR's is aklr"
                )
            if isinstance(registered, type) and not issubclass(model.cls, registered):
                raise ValueError(f"{model.path} does not inherit sglang's {registered}")
        served[model.architecture] = model
    packages = dict.fromkeys(model.package for model in served.values())
    for package in packages:
        declares = {name: model.cls for name, model in served.items() if model.package == package}
        # sglang registers what a directory's EntryClass names, each class for the architecture of its name
        if import_model_classes(package, strict=True) != declares:
            raise ValueError(
                f"{package}: its EntryClass is to name the classes it declares for the sglang installed,"
                f" each of its architecture's name: {sorted(declares)}"
            )
    for package in packages:
        ModelRegistry.register(package, overwrite=True, strict=True)
    for architecture, model in served.items():
        logger.info("%s serves %s", model.path, architecture)
