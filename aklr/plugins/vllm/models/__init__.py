# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The models AKLR has a class of its own for, which vLLM builds in place of its own for the model's
architecture (ModelRegistry.register_model). Each model has a directory here. Its model.py holds the
class, a subclass of vLLM's, declared with vllm_model.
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
class VllmModel:
    """A model class declared to take the place of vLLM's for an architecture."""

    architecture: str  # the model's HF architecture, which vLLM finds its class by
    cls: type  # the class
    version: str  # the vLLM versions the class is written for, as a requires has them: "==0.35.0"

    @property
    def path(self) -> str:
        """The class as "module:name", which vLLM is given and imports it by."""
        return f"{self.cls.__module__}:{self.cls.__name__}"


_declared: list[VllmModel] = []


def vllm_model(*, architecture: str, version: str) -> Callable[[T], T]:
    """A class decorator for model.py: declares that the class takes the place of vLLM's for the
    architecture, in these versions of vLLM.
    """

    def declare(cls: T) -> T:
        _declared.append(VllmModel(architecture=architecture, cls=cls, version=version))
        return cls

    return declare


def declared_models() -> list[VllmModel]:
    """The models declared in the model.py of each directory here. One declared elsewhere is not among
    them. A model.py that declares none for the vLLM installed is logged.
    """
    found: list[VllmModel] = []
    for module in pkgutil.iter_modules(__path__, f"{__name__}."):
        name = f"{module.name}.model"
        if not module.ispkg or importlib.util.find_spec(name) is None:
            continue
        importlib.import_module(name)
        declared_here = [model for model in _declared if model.cls.__module__ == name]
        if not declared_here:
            logger.info("%s is not served: it declares no class with vllm %s", name, version("vllm"))
        found += declared_here
    return found


def register() -> None:
    """Registers with vLLM the class of each model declared. A class for another vLLM than the one
    installed is left out. Nothing with AKLR_PLUGIN=0 or AKLR_PLUGIN_VLLM=0.

    Raises, and nothing is registered, for: a model.py that does not import, an architecture two classes
    name, an architecture vLLM has no model of, an architecture another plugin has registered. Registering
    again changes nothing.
    """
    if not (env_flag("AKLR_PLUGIN") and env_flag("AKLR_PLUGIN_VLLM")):
        return
    from vllm import ModelRegistry  # on use: AKLR also loads without vLLM

    served: dict[str, VllmModel] = {}  # by the architecture
    for model in declared_models():
        unsatisfied = unsatisfied_requirements({"vllm": model.version})
        if unsatisfied:
            logger.info("%s is not served: %s", model.path, "; ".join(unsatisfied))
            continue
        if model.architecture in served:
            raise ValueError(
                f"{model.architecture} is named by {served[model.architecture].path} and {model.path}"
            )
        if model.architecture not in ModelRegistry.get_supported_archs():
            raise ValueError(f"{model.path}: vLLM has no model of architecture {model.architecture}")
        registered = ModelRegistry.models[model.architecture]
        # vLLM's own class is registered by its module's name, as AKLR's is. A plugin's may be a class.
        module = getattr(registered, "module_name", "")
        if not (module.startswith("vllm.") or module == model.cls.__module__):
            raise ValueError(
                f"another plugin has a class for {model.architecture} too, {registered}: choose one with"
                " VLLM_PLUGINS, the plugins vLLM loads; AKLR's is aklr"
            )
        served[model.architecture] = model
    for architecture, model in served.items():
        ModelRegistry.register_model(architecture, model.path)
        logger.info("%s serves %s", model.path, architecture)
