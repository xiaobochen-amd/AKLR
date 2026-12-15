# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import hashlib
import importlib
import inspect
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

import filelock
import torch

from aklr.core.kernel.kernel import Kernel


class Builder(ABC):
    """Turns one language's kernels into callables, from the sources build has written to a directory. A
    language can be built once it has a Builder in BUILDERS.
    """

    @abstractmethod
    def load(self, kernel: Kernel, directory: Path) -> Callable[..., Any]:
        """The kernel's entry, ready to call, its parameters and their defaults what inspect.signature reads.
        Raises what loading raises, leaving nothing half loaded.
        """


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


class HipBuilder(Builder):
    """hip: compiles the .hip sources, the others their headers, into a torch extension for the kernel's
    arch, and loads it; the entry is the op of that name its file registers, by
    TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m). A library is of the torch and the ROCm that compiled it
    as well, so each of them has its own directory under the kernel's. Of processes compiling one at once,
    the first does and the others wait.
    """

    FLAGS = ("-O3",)

    def __init__(self) -> None:
        self._ops: dict[str, Callable[..., Any]] = {}  # a library's entry, by the library's name

    def load(self, kernel: Kernel, directory: Path) -> Callable[..., Any]:
        name = f"aklr_hip_{directory.name}"  # the library's, and the namespace of its ops
        if name not in self._ops:  # once in a process: a second library of one name aborts it
            self._ops[name] = self._op(name, kernel, directory)
        return self._ops[name]

    def _op(self, name: str, kernel: Kernel, directory: Path) -> Callable[..., Any]:
        compiled_by = [torch.__version__, torch.version.hip, self.FLAGS]  # torch's version names its ROCm's
        key = hashlib.sha256(json.dumps([compiled_by, kernel.arch]).encode()).hexdigest()[:16]
        library, compiled = directory / key / f"{name}.so", directory / key / "compiled"
        if not compiled.exists():
            with filelock.FileLock(directory / f"{key}.lock"):
                if not compiled.exists():
                    self._compile(name, kernel, library.parent)
                    compiled.touch()  # last, so a compiling that died is done again
        torch.ops.load_library(library)
        file, _, function = kernel.entry.partition("::")
        try:
            op = getattr(getattr(torch.ops, name), function).default
        except AttributeError:
            raise ValueError(
                f"{file} registers no op {function} by TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m)"
            ) from None
        positional, empty = inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.empty
        op.__signature__ = inspect.Signature(  # what the op was registered to take
            [
                inspect.Parameter(
                    a.name, positional, default=a.default_value if a.has_default_value() else empty
                )
                for a in op._schema.arguments
            ]
        )
        return op

    def _compile(self, name: str, kernel: Kernel, directory: Path) -> None:
        from torch.utils import cpp_extension  # imports setuptools, which is slow

        # a copy to compile from: torch writes its rewritten sources beside them
        _write(kernel.sources, directory / "src")
        (directory / "lock").unlink(missing_ok=True)  # torch's own, left by a compiling that died
        archs = os.environ.get("PYTORCH_ROCM_ARCH")
        os.environ["PYTORCH_ROCM_ARCH"] = kernel.arch  # unset, torch compiles for more archs than this
        try:
            cpp_extension.load(
                name=name,
                sources=[
                    str(directory / "src" / path) for path in sorted(kernel.sources) if path.endswith(".hip")
                ],
                extra_include_paths=[str(directory / "src")],
                extra_cuda_cflags=list(self.FLAGS),
                build_directory=str(directory),
                is_python_module=False,
            )
        finally:
            if archs is None:
                del os.environ["PYTORCH_ROCM_ARCH"]
            else:
                os.environ["PYTORCH_ROCM_ARCH"] = archs


BUILDERS: dict[str, Builder] = {"triton": PythonBuilder(), "flydsl": PythonBuilder(), "hip": HipBuilder()}


def build(kernel: Kernel) -> Callable[..., Any]:
    """The kernel's entry, ready to call: its sources written once to a directory named after its code_hash,
    under $AKLR_KERNEL_CACHE_DIR (~/.cache/aklr/kernels by default), then loaded by its language's Builder.
    """
    builder = BUILDERS[kernel.language]
    root = Path(os.environ.get("AKLR_KERNEL_CACHE_DIR", Path.home() / ".cache" / "aklr" / "kernels"))
    directory = root / kernel.code_hash()[:16]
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
