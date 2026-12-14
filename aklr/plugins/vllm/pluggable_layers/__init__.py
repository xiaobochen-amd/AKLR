# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""vLLM's PluggableLayers that AKLR serves, such as GateLinear. Each has a directory here:
- operator.py holds the Operator, which knows nothing of vLLM;
- pluggable_layer.py holds a subclass of vLLM's class whose forward is the Operator's function, declared
  with vllm_pluggable_layer.
"""

from collections.abc import Callable
from typing import TypeVar

from aklr.core.platform.env import env_flag
from aklr.plugins.vllm.oot import OotClass, register_declared

T = TypeVar("T", bound=type)
_declared: list[OotClass] = []


def vllm_pluggable_layer(*, target: str, version: str) -> Callable[[T], T]:
    """A class decorator for pluggable_layer.py: declares that the class takes the place of vLLM's class
    named target, in these versions of vLLM.
    """

    def declare(cls: T) -> T:
        _declared.append(OotClass(target=target, cls=cls, version=version))
        return cls

    return declare


def register() -> None:
    """Registers the subclasses declared with vLLM (PluggableLayer.register_oot). Nothing with
    AKLR_PLUGIN=0 or AKLR_PLUGIN_VLLM=0.
    """
    if not (env_flag("AKLR_PLUGIN") and env_flag("AKLR_PLUGIN_VLLM")):
        return
    from vllm.model_executor.custom_op import PluggableLayer  # on use: AKLR also loads without vLLM

    register_declared(__name__, "pluggable_layer", _declared, PluggableLayer, "forward")
