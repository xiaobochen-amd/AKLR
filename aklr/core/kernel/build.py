# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import hashlib
import importlib
import json
import os
import shutil
import sys
import tempfile
import types
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any

from aklr.core.kernel.kernel import Kernel


class Builder(ABC):
    """Turns one language's kernels into callables, from the sources build has written to a directory. A
    language can be built once it has a Builder in BUILDERS.
    """

    @abstractmethod
    def load(self, kernel: Kernel, directory: Path) -> Callable[..., Any]:
        """The kernel's entry, ready to call. Raises what loading raises, leaving nothing half loaded."""


class PythonBuilder(Builder):
    """triton and flydsl: imports the entry, the directory as a package named after it. They compile on the
    first call, into their own caches.
    """

    def load(self, kernel: Kernel, directory: Path) -> Callable[..., Any]:
        package = f"_aklr_{directory.name}"
        if package not in sys.modules:
            sys.modules[package] = types.ModuleType(package)
            sys.modules[package].__path__ = [str(directory)]
        file, _, function = kernel.entry.partition("::")
        module = ".".join(PurePosixPath(file).with_suffix("").parts)  # a/b.py -> a.b
        try:
            return getattr(importlib.import_module(f"{package}.{module}"), function)
        except Exception:
            for name in [name for name in sys.modules if name == package or name.startswith(f"{package}.")]:
                del sys.modules[name]
            raise


BUILDERS: dict[str, Builder] = {"triton": PythonBuilder(), "flydsl": PythonBuilder()}


def build(kernel: Kernel) -> Callable[..., Any]:
    """The kernel's entry, ready to call: its sources written once to a directory named after their hash,
    under $AKLR_KERNEL_CACHE_DIR (~/.cache/aklr/kernels by default), then loaded by its language's Builder.
    """
    builder = BUILDERS.get(kernel.language)
    if builder is None:
        raise NotImplementedError(f"cannot build {kernel.language} kernels yet")
    key = json.dumps([kernel.language, kernel.entry, kernel.sources], sort_keys=True)
    root = Path(os.environ.get("AKLR_KERNEL_CACHE_DIR", Path.home() / ".cache" / "aklr" / "kernels"))
    directory = root / hashlib.sha256(key.encode()).hexdigest()[:16]
    if not directory.exists():
        _write(kernel.sources, directory)
    return builder.load(kernel, directory)


def _write(sources: dict[str, str], directory: Path) -> None:
    """sources into directory, whole or not at all: written beside it, then renamed into place, so no
    process sees half of them; of processes writing at once, the first to rename wins. Readable by all,
    which mkdtemp's directory is not, so a cache one user builds serves another.
    """
    directory.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{directory.name}.", dir=directory.parent))
    try:
        for path, source in sources.items():
            (temporary / path).parent.mkdir(parents=True, exist_ok=True)
            (temporary / path).write_text(source, encoding="utf-8")
        temporary.chmod(0o755)
        temporary.rename(directory)
    except OSError:
        shutil.rmtree(temporary, ignore_errors=True)
        if not directory.exists():
            raise
