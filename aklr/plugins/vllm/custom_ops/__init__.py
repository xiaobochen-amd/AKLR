# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""vLLM's CustomOps that AKLR serves, such as SiluAndMul. A file of vLLM's has a directory here, of its
name, which its classes share: activation/ for vllm/model_executor/layers/activation.py.
- operator.py holds the Operators, which know nothing of vLLM;
- custom_op.py holds a subclass of each of vLLM's classes served, declared with vllm_custom_op. It overrides
  the methods of vLLM's class that its Operator serves, and nothing else of it.
"""

from collections.abc import Callable
from typing import TypeVar

from aklr.core.platform.env import env_flag
from aklr.plugins.vllm.oot import OotClass, register_declared

T = TypeVar("T", bound=type)
_declared: list[OotClass] = []


def vllm_custom_op(*, target: str, version: str) -> Callable[[T], T]:
    """A class decorator for custom_op.py: declares that the class takes the place of vLLM's class
    target, named in full, in these versions of vLLM.
    """

    def declare(cls: T) -> T:
        _declared.append(OotClass(target=target, cls=cls, version=version))
        return cls

    return declare


def register() -> None:
    """Registers the subclasses declared with vLLM (CustomOp.register_oot). Nothing with AKLR_PLUGIN=0 or
    AKLR_PLUGIN_VLLM=0.

    A CustomOp's own forward takes any arguments, so a subclass's forward is checked against vLLM's
    forward_native; any other method it overrides against vLLM's of that name.
    """
    if not (env_flag("AKLR_PLUGIN") and env_flag("AKLR_PLUGIN_VLLM")):
        return
    from vllm.model_executor.custom_op import CustomOp  # on use: AKLR also loads without vLLM

    register_declared(__name__, "custom_op", _declared, CustomOp, "forward_native")
