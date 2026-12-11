# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The checks of scripts/lint, each run as pre-commit runs it: on files, telling by its exit code."""

import subprocess
import sys
from pathlib import Path

import pytest

LINT = Path(__file__).parents[2] / "scripts" / "lint"
HEADER = (
    "# SPDX-License-Identifier: MIT\n"
    "# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.\n"
)


def run_check(script: str, tmp_path: Path, source: str) -> subprocess.CompletedProcess:
    file = tmp_path / "checked.py"
    file.write_text(source)
    return subprocess.run([sys.executable, LINT / script, file], capture_output=True, text=True, check=False)


@pytest.mark.parametrize(
    "line",
    [
        "import os  # noqa: F401 - the test imports it for its side effect",
        "import os  # noqa: F401, E402 - after the skip",
        "x: int = ''  # type: ignore[assignment]  # the test needs a wrong type",
        "text = 'a string that says # noqa is not a comment'",
        "x = 1  # an ordinary comment",
    ],
)
def test_a_suppression_with_its_rule_and_reason_passes(tmp_path, line):
    assert run_check("check_suppression_reasons.py", tmp_path, line + "\n").returncode == 0


@pytest.mark.parametrize(
    ("line", "told"),
    [
        ("import os  # noqa", "# noqa: <rule> - <reason>"),
        ("import os  # noqa: F401", "# noqa: <rule> - <reason>"),
        ("# ruff: noqa: F401", "# noqa: <rule> - <reason>"),
        ("x: int = ''  # type: ignore", "# type: ignore[<code>]  # <reason>"),
        ("x: int = ''  # type: ignore[assignment]", "# type: ignore[<code>]  # <reason>"),
    ],
)
def test_a_suppression_without_a_rule_or_a_reason_fails_telling_its_line(tmp_path, line, told):
    result = run_check("check_suppression_reasons.py", tmp_path, "x = 0\n" + line + "\n")
    assert result.returncode == 1
    assert "checked.py:2:" in result.stderr
    assert told in result.stderr


@pytest.mark.parametrize("before", ["", "#!/usr/bin/env python3\n"])
def test_a_file_that_starts_with_the_license_header_passes(tmp_path, before):
    assert run_check("check_license_header.py", tmp_path, before + HEADER + "\nx = 1\n").returncode == 0


@pytest.mark.parametrize(
    "source",
    [
        "",
        "x = 1\n",
        "\n" + HEADER,
        HEADER.splitlines()[0] + "\n",
        HEADER.replace("Advanced Micro Devices", "Someone"),
    ],
)
def test_a_file_without_the_license_header_fails(tmp_path, source):
    result = run_check("check_license_header.py", tmp_path, source)
    assert result.returncode == 1
    assert "checked.py:1:" in result.stderr
