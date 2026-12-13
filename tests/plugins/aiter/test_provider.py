# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The aiter plugin's provider: an operator serves an aiter function, and its inputs are to be the function's
parameters. Run where an aiter with plugins is installed.
"""

import importlib
import inspect
from types import SimpleNamespace

import pytest

from aklr.core.platform.versions import unsatisfied_requirements
from aklr.plugins import all_operators
from aklr.plugins.aiter import enable_aiter_provider

plugin = pytest.importorskip("aiter.plugin")
provider = importlib.import_module("aklr.plugins.aiter.provider")  # after the skip: it imports aiter


def test_each_operator_of_the_plugin_is_served():
    ours = {
        operator
        for operator in all_operators().values()
        if operator.name.startswith("aiter.") and not unsatisfied_requirements(operator.requires)
    }
    assert ours
    for operator in ours:  # each is checked: aiter has its function's parameters
        assert provider._function_and_version(operator.name)[0] in plugin._routed_ops
    assert set(provider.Provider().operators.values()) == ours


@pytest.mark.parametrize(
    ("function", "served"),
    [
        (lambda a, b, negate=False: None, True),
        (lambda a, b: None, False),  # negate is missing
        (lambda b, a, negate=False: None, False),  # another order
    ],
)
def test_an_operator_whose_inputs_are_not_the_functions_parameters_raises(
    operator, monkeypatch, function, served
):
    operator.name = "aiter.made_up@1"
    monkeypatch.setattr(provider, "all_operators", lambda: {operator.name: operator})
    routed = SimpleNamespace(contract=inspect.signature(function))
    monkeypatch.setitem(plugin._routed_ops, "made_up", routed)
    if served:
        assert provider.Provider().operators == {("made_up", 1): operator}
        return
    with pytest.raises(ValueError, match=r"aiter\.made_up@1 takes .* aiter's made_up takes"):
        provider.Provider()
    with pytest.raises(ValueError, match="aiter's made_up takes"):  # an engine's plugin does not start
        enable_aiter_provider("a test")
