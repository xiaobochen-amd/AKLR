# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the framework asks of where it runs: a switch in the environment, and the versions installed."""

from importlib import metadata

import pytest
import torch

from aklr.core.platform.env import env_flag
from aklr.core.platform.versions import unsatisfied_requirements, version

SWITCH = "AKLR_TEST_SWITCH"


@pytest.mark.parametrize(
    ("value", "default", "on"),
    [(None, True, True), (None, False, False), ("1", False, True), ("0", True, False)],
)
def test_a_switch_is_what_it_is_set_to_and_its_default_where_it_is_not_set(monkeypatch, value, default, on):
    monkeypatch.delenv(SWITCH, raising=False)
    if value is not None:
        monkeypatch.setenv(SWITCH, value)
    assert env_flag(SWITCH, default=default) is on


def test_a_switch_set_to_anything_but_0_or_1_raises(monkeypatch):
    monkeypatch.setenv(SWITCH, "yes")
    with pytest.raises(ValueError, match=f"{SWITCH}='yes': a switch is 0 or 1"):
        env_flag(SWITCH)


def test_what_the_installed_libraries_miss_of_a_requires_is_told():
    installed = version("torch")
    assert installed == metadata.version("torch") and version("no_such_library") is None
    assert unsatisfied_requirements({"torch": ">=0"}) == []
    assert unsatisfied_requirements({"torch": "==0.0.1", "no_such_library": ">=1"}) == [
        f"torch {installed} is not ==0.0.1",
        "no_such_library is not installed, >=1 is required",
    ]


@pytest.mark.parametrize(
    ("built_with", "hipcc", "ninja", "installed"),
    [
        ("7.15.26333-abc", True, True, "7.15.26333"),
        (None, True, True, None),  # torch is not built with HIP
        ("7.15.26333-abc", False, True, None),  # nothing to compile a hip kernel with
        ("7.15.26333-abc", True, False, None),
    ],
)
def test_hip_is_at_the_version_torch_was_built_with_and_not_installed_where_it_cannot_be_compiled(
    monkeypatch, tmp_path, built_with, hipcc, ninja, installed
):
    from torch.utils import cpp_extension

    if hipcc:
        (tmp_path / "bin").mkdir()
        (tmp_path / "bin" / "hipcc").write_text("")
    monkeypatch.setattr(torch.version, "hip", built_with)
    monkeypatch.setattr(cpp_extension, "ROCM_HOME", str(tmp_path))
    monkeypatch.setattr(cpp_extension, "is_ninja_available", lambda: ninja)
    try:
        version.cache_clear()
        assert version("hip") == installed
    finally:
        version.cache_clear()  # what the tests after ask is read anew


@pytest.mark.parametrize(
    ("built_with", "tools", "installed"),
    [
        ("7.15.26333-abc", ("clang", "ld.lld", "llvm-readelf"), "7.15.26333"),
        (None, ("clang", "ld.lld", "llvm-readelf"), None),  # torch is not built with HIP
        ("7.15.26333-abc", ("clang", "llvm-readelf"), None),  # nothing to link a code object with
        ("7.15.26333-abc", (), None),
    ],
)
def test_asm_is_at_the_version_torch_was_built_with_and_not_installed_where_it_cannot_be_assembled(
    monkeypatch, tmp_path, built_with, tools, installed
):
    from torch.utils import cpp_extension

    (tmp_path / "lib" / "llvm" / "bin").mkdir(parents=True)
    for tool in tools:
        (tmp_path / "lib" / "llvm" / "bin" / tool).write_text("")
    monkeypatch.setattr(torch.version, "hip", built_with)
    monkeypatch.setattr(cpp_extension, "ROCM_HOME", str(tmp_path))
    try:
        version.cache_clear()
        assert version("asm") == installed
    finally:
        version.cache_clear()  # what the tests after ask is read anew
