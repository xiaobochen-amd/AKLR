# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Models AKLR serves a whole step of, through sglang's mono-kernel entry
(sglang.kernels.plugin_kernels.amd), which a server started with --enable-amd-monokernel uses. Each model
has a directory here: its __init__.py declares it with sgl_mono_kernel, and its spec.py holds SPEC, the
MonoSpec sglang imports when a server of the model starts. This module gathers the declarations, keeps
those for the sglang installed, and registers them. Nothing else of sglang is touched.
"""

import importlib
import pkgutil
from dataclasses import dataclass
from typing import Any

from aklr.core.logger import logger
from aklr.core.platform.env import switched_on
from aklr.core.platform.versions import unmet

BACKEND = "amd"  # the backend --enable-amd-monokernel serves


@dataclass(frozen=True, kw_only=True)
class SglMonoKernel:
    """A model AKLR has a mono kernel for."""

    package: str  # the model's directory here, as a module: its spec is <package>.spec:SPEC
    architecture: str  # the model's HF architecture
    # its HF model type: sglang finds a spec registered with one before a spec for the architecture alone
    model_type: str
    version: str  # the sglang versions the spec is written for, as a requires has them: "==1.0.0"


_declared: list[SglMonoKernel] = []


def sgl_mono_kernel(*, package: str, architecture: str, model_type: str, version: str) -> None:
    """In a model's __init__.py, package its __name__: declares the model."""
    _declared.append(
        SglMonoKernel(package=package, architecture=architecture, model_type=model_type, version=version)
    )


def declared() -> list[SglMonoKernel]:
    """The models declared in the directories here; one declared elsewhere is not among them."""
    for module in pkgutil.iter_modules(__path__, f"{__name__}."):
        if module.ispkg:
            importlib.import_module(module.name)
    return [model for model in _declared if model.package.startswith(f"{__name__}.")]


def install() -> None:
    """Registers with sglang the spec of each model declared, for the sglang installed. Nothing with
    AKLR_PLUGIN or AKLR_PLUGIN_SGLANG at 0.
    """
    if not (switched_on("AKLR_PLUGIN") and switched_on("AKLR_PLUGIN_SGLANG")):
        return
    from sglang.kernels.plugin_kernels.amd.spec import register

    for model in declared():
        missed = unmet({"sglang": model.version})
        if missed:
            logger.info("%s has no mono kernel here: %s", model.architecture, "; ".join(missed))
            continue
        register(
            backend=BACKEND,
            architecture=model.architecture,
            path=f"{model.package}.spec:SPEC",
            model_type=model.model_type,
        )
        logger.info("%s has a mono kernel: %s.spec:SPEC", model.architecture, model.package)


def served_by_another(hf_config: Any) -> list[str]:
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
