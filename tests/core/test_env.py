# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest

from aklr.core.platform.env import env_flag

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
