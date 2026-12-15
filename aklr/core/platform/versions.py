# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The versions of the libraries installed here, and whether they meet a requires such as
{"aiter": "==0.1.30"}, which names each library as it is imported.
"""

import functools
from importlib import metadata
from pathlib import Path

import torch
from packaging.specifiers import SpecifierSet

DISTRIBUTIONS = {"aiter": "amd-aiter"}  # a library's pip name, where it is not the name it is imported by


@functools.cache
def version(name: str) -> str | None:
    """The installed version of the library imported as name, None when it is not installed. Read from
    what pip recorded, not by importing it: importing aiter or vLLM is slow and loads much else. hip, which
    is no library, is at the version of the HIP torch was built with, and not installed where hip kernels
    cannot be compiled: without ROCm's hipcc, or ninja.
    """
    if name == "hip":
        if torch.version.hip is None:
            return None
        from torch.utils import cpp_extension  # imports setuptools, which is slow

        rocm = cpp_extension.ROCM_HOME
        if rocm is None or not Path(rocm, "bin", "hipcc").is_file() or not cpp_extension.is_ninja_available():
            return None
        return torch.version.hip.split("-")[0]  # 7.15.26333-abc -> 7.15.26333
    try:
        return metadata.version(DISTRIBUTIONS.get(name, name))
    except metadata.PackageNotFoundError:
        return None


def unsatisfied_requirements(requires: dict[str, str]) -> list[str]:
    """What the installed libraries miss of requires, such as "aiter 0.1.29 is not ==0.1.30"; empty when
    they meet it. Versions are compared whole, whichever packaging is installed: 0.1.28.post1 is not
    0.1.28, and a dev build such as 0.1.31.dev5 comes between 0.1.30 and 0.1.31.
    """
    unsatisfied = []
    for name, specifier in requires.items():
        installed = version(name)
        if installed is None:
            unsatisfied.append(f"{name} is not installed, {specifier} is required")
        elif not SpecifierSet(specifier).contains(installed, prereleases=True):
            unsatisfied.append(f"{name} {installed} is not {specifier}")
    return unsatisfied
