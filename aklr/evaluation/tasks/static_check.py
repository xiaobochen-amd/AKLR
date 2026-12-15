# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import ast
import re
from collections.abc import Iterator

from aklr.core.kernel import Kernel, TaskResult
from aklr.core.operator import Operator
from aklr.evaluation.tasks.base import Task

# AKLR's own code, and the engines: a kernel calling the function it replaces would be asked for again
NOT_IMPORTED = ("aklr", "aiter", "sglang", "vllm")
# calls whose effect is the whole process's: torch's settings and random state, files, the terminal, exiting
PROCESS_WIDE = (  # each a prefix of what is called
    *("torch.set_", "torch.cuda.set_", "torch.use_deterministic_algorithms", "torch.cuda.stream"),
    *("torch.manual_seed", "torch.seed", "torch.cuda.manual_seed", "torch.cuda.seed"),
    *("torch.save", "torch.load"),
)
PROCESS_WIDE_BUILTINS = ("open", "print", "input", "breakpoint", "exit", "quit")
# a hip kernel's: what is not code, each macro that registers ops, and the two uses of them a kernel may make
COMMENT_OR_LITERAL = re.compile(r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'", re.DOTALL)
REGISTERING = re.compile(r"\bTORCH_LIBRARY\w*")
EXPAND = re.compile(
    r"#\s*define\s+TORCH_LIBRARY_EXPAND\s*\(\s*(\w+)\s*,\s*(\w+)\s*\)\s*TORCH_LIBRARY\s*\(\s*\1\s*,\s*\2\s*\)"
)
REGISTRATION = re.compile(r"\bTORCH_LIBRARY_EXPAND\s*\(\s*TORCH_EXTENSION_NAME\s*,\s*\w+\s*\)")


class StaticCheckTask(Task):
    """What a kernel's sources show without being run. Its Python ones: that they parse; that the entry is
    a function taking the operator's inputs, by name and in order; that they import neither AKLR nor an
    engine; and that they leave the process as it was, with no global or nonlocal statement and no call
    in PROCESS_WIDE. A hip kernel's: that they register ops once, in the entry's file and under the name
    the library is built by, as a second registration under one name aborts the process loading it. It
    runs none of the kernel's code and needs no GPU, so it goes first.
    """

    name = "static_check"
    needs_gpu = False

    def run(
        self,
        kernels: list[Kernel],
        operators: dict[str, type[Operator]],
        devices: list[int],
        seeds: list[int],
    ) -> dict[str, list[TaskResult]]:
        results = {}
        for kernel in kernels:
            found = _rejections(kernel, operators[kernel.id])
            result = TaskResult(task=self.name, passed=not found, metrics={}, reason="; ".join(found) or None)
            results[kernel.id] = [result] * len(kernel.workloads)
        return results


def _rejections(kernel: Kernel, operator: type[Operator]) -> list[str]:
    """What is wrong with the kernel's sources, each as file:line: what."""
    trees, rejections = {}, []
    for path, source in kernel.sources.items():
        if path.endswith(".py"):
            try:
                trees[path] = ast.parse(source)
            except SyntaxError as e:
                rejections.append(f"{path}:{e.lineno}: does not parse: {e.msg}")
    file, _, name = kernel.entry.partition("::")
    if file in trees:
        rejections += [f"{file}:{line}: {what}" for line, what in _entry(trees[file], name, operator)]
    for path, tree in trees.items():
        found = sorted({*_imports(tree), *_process_wide(tree)})
        rejections += [f"{path}:{line}: {what}" for line, what in found]
    if kernel.language == "hip":
        for path, source in kernel.sources.items():
            rejections += [f"{path}:{line}: {what}" for line, what in _registrations(source, path == file)]
    return rejections


def _entry(tree: ast.Module, name: str, operator: type[Operator]) -> Iterator[tuple[int, str]]:
    function = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name), None)
    if function is None:
        yield 1, f"no function {name} at its top level"
        return
    args = function.args
    taken = [arg.arg for arg in (*args.args, *args.kwonlyargs)]
    inputs = list(operator.definition.inputs)
    if taken != inputs or args.posonlyargs or args.vararg or args.kwarg:
        yield (
            function.lineno,
            f"{name} must take the operator's inputs, by name and in order: {', '.join(inputs)}",
        )


def _registrations(source: str, is_entry: bool) -> Iterator[tuple[int, str]]:
    registered = "TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m)"
    code = COMMENT_OR_LITERAL.sub(lambda found: re.sub(r"[^\n]", " ", found[0]), source)  # lines kept
    registrations = [found.span() for found in REGISTRATION.finditer(code)] if is_entry else []
    allowed = registrations + [found.span() for found in EXPAND.finditer(code)]
    for found in REGISTERING.finditer(code):
        if not any(start <= found.start() < end for start, end in allowed):
            line = code.count("\n", 0, found.start()) + 1
            yield line, f"{found[0]} other than as {registered} in the entry's file"
    if is_entry and len(registrations) != 1:
        yield 1, f"registers ops {len(registrations)} times, not once, by {registered}"


def _imports(tree: ast.Module) -> Iterator[tuple[int, str]]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            modules = [node.module]
        else:
            continue
        for module in modules:
            if module.partition(".")[0] in NOT_IMPORTED:
                yield node.lineno, f"imports {module}"


def _process_wide(tree: ast.Module) -> Iterator[tuple[int, str]]:
    imported: dict[str, str] = {}  # a name an import gives another thing -> the thing, such as t -> torch
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.asname: alias.name for alias in node.names if alias.asname}
        elif isinstance(node, ast.ImportFrom) and not node.level:
            imported |= {alias.asname or alias.name: f"{node.module}.{alias.name}" for alias in node.names}
    for node in ast.walk(tree):
        if isinstance(node, ast.Global | ast.Nonlocal):
            yield node.lineno, f"a {type(node).__name__.lower()} statement"
        elif isinstance(node, ast.Call):
            called = _dotted(node.func, imported)
            if called is not None and (called in PROCESS_WIDE_BUILTINS or called.startswith(PROCESS_WIDE)):
                yield node.lineno, f"calls {called}"


def _dotted(node: ast.expr, imported: dict[str, str]) -> str | None:
    """What an expression such as t.cuda.manual_seed names, t standing for what it was imported as."""
    attributes = []
    while isinstance(node, ast.Attribute):
        attributes.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    return ".".join([imported.get(node.id, node.id), *reversed(attributes)])
