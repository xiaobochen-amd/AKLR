# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tell a reviewer that a pull request changes the framework or a result file.

A pull request that adds an operator, a model or a kernel changes files of ALLOWED alone. Every other file
is the framework's. A result file is written by CI alone.

The check only tells. It fails so that a reviewer sees it, and whether the changes are meant is the
reviewer's to say. docs/ci.md tells where it runs.

Usage: git diff --name-only --no-renames main...HEAD | python3 .github/scripts/check_changes.py
"""

import re
import sys

# What a pull request may change: the directories of operators and of models, a module each line, and the
# lists of what the plugins take over. `*` is one directory or file name, `**` is whatever is below.
ALLOWED = (
    "aklr/plugins/aiter/*/**",
    "aklr/plugins/sglang/kernels/*/**",
    "aklr/plugins/sglang/layers/*/**",
    "aklr/plugins/sglang/models/*/**",
    "aklr/plugins/sglang/monokernels/*/**",
    "aklr/plugins/vllm/custom_ops/*/**",
    "aklr/plugins/vllm/pluggable_layers/*/**",
    "aklr/plugins/vllm/models/*/**",
    "aklr/plugins/*/PLUGIN_LIST.md",
)
RESULTS_DIRECTORY = "results"


def _as_regex(pattern: str) -> re.Pattern[str]:
    pieces = {"**": ".+", "*": "[^/]+"}
    return re.compile("".join(pieces.get(part, re.escape(part)) for part in re.split(r"(\*\*|\*)", pattern)))


_ALLOWED = tuple(_as_regex(pattern) for pattern in ALLOWED)


def is_allowed(path: str) -> bool:
    """Tell whether a file is one a pull request may change: it matches a pattern of ALLOWED.

    Args:
        path: The file, from the repository's root, with `/` between its parts.
    """
    return any(pattern.fullmatch(path) for pattern in _ALLOWED)


def is_result(path: str) -> bool:
    """Tell whether a file is under a results directory.

    Args:
        path: The file, from the repository's root, with `/` between its parts.
    """
    return RESULTS_DIRECTORY in path.split("/")[:-1]


def main(paths: list[str]) -> int:
    """Write what a reviewer has to look at, as Markdown: a GitHub job shows it as its summary.

    Args:
        paths: The files the pull request changes. A file renamed is given by both of its names.

    Returns:
        The process exit code: 1 if a file of the framework or a result file is changed, else 0.
    """
    framework = sorted({path for path in paths if not is_allowed(path)})
    results = sorted({path for path in paths if is_allowed(path) and is_result(path)})
    if not framework and not results:
        sys.stdout.write(
            "Change check: the pull request changes no file of the framework and no result file.\n"
        )
        return 0
    lines = ["### Change check: a reviewer has to look at these files", ""]
    if framework:
        lines += ["Outside the directories of operators and of models, so the framework's:", ""]
        lines += [f"- `{path}`" for path in framework]
        lines.append("")
    if results:
        lines += ["Result files, which only CI writes:", ""]
        lines += [f"- `{path}`" for path in results]
        lines.append("")
    lines.append("The check only tells. Whether these changes are meant is the reviewer's to say.")
    sys.stdout.write("\n".join(lines) + "\n")
    return 1


if __name__ == "__main__":
    sys.exit(main([line.strip() for line in sys.stdin if line.strip()]))
