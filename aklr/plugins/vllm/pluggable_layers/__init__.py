# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""vLLM's PluggableLayers that AKLR serves, such as GateLinear. A file of vLLM's has a directory here, of
its name, which its classes share: gate_linear/ for vLLM's layers/fused_moe/router/gate_linear.py.
- operator.py holds the Operators, which know nothing of vLLM;
- pluggable_layer.py holds a subclass of each of vLLM's classes served, declared with vllm_pluggable_layer.
  It overrides the methods of vLLM's class that its Operator serves, and nothing else of it.
"""

from collections.abc import Callable
from typing import TypeVar

from aklr.core.platform.env import env_flag
from aklr.plugins.vllm.oot import OotClass, register_declared

T = TypeVar("T", bound=type)
_declared: list[OotClass] = []


def vllm_pluggable_layer(*, target: str, version: str) -> Callable[[T], T]:
    """A class decorator for pluggable_layer.py: declares that the class takes the place of vLLM's class
    target, named in full, in these versions of vLLM.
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
