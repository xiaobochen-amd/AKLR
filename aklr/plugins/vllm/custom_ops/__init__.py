# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""vLLM's CustomOps that AKLR serves: the classes of vllm/model_executor/layers/ that any model uses, such
as SiluAndMul. Each has a directory here. Its operator.py holds the Operator, which knows nothing of vLLM;
its custom_op.py holds a subclass of vLLM's class whose forward is the Operator's function, declared with
vllm_custom_op above the class. This module gathers the declarations and has oot register them.
"""

from collections.abc import Callable
from typing import TypeVar

from aklr.core.platform.env import switched_on
from aklr.plugins.vllm.oot import OotClass, install_declared

T = TypeVar("T", bound=type)
_declared: list[OotClass] = []


def vllm_custom_op(*, target: str, version: str) -> Callable[[T], T]:
    """Above a subclass of one of vLLM's CustomOps in its custom_op.py: declares that it takes the place of
    target, vLLM's class by its name, in these versions of vLLM. The subclass is left as it is.
    """

    def declare(cls: T) -> T:
        _declared.append(OotClass(target=target, cls=cls, version=version))
        return cls

    return declare


def install() -> None:
    """Has vLLM create the subclass declared in each directory here wherever it creates the class the
    subclass names (CustomOp.register_oot): a call of its forward runs the kernel AKLR picks for it, and
    vLLM's own forward where AKLR has none. A CustomOp's own forward takes any arguments, so the
    subclass's is checked against vLLM's forward_native. Nothing with AKLR_PLUGIN or AKLR_PLUGIN_VLLM at 0.
    """
    if not (switched_on("AKLR_PLUGIN") and switched_on("AKLR_PLUGIN_VLLM")):
        return
    from vllm.model_executor.custom_op import CustomOp  # on use: AKLR also loads without vLLM

    install_declared(__name__, "custom_op", _declared, CustomOp, "forward_native")
