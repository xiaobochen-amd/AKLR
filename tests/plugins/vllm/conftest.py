# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the vLLM plugin's tests share. Each test module skips itself where vLLM is not installed, so vLLM is
imported here inside the fixtures only.
"""

import importlib
import shutil
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from aklr.plugins.vllm import custom_ops, models, oot, pluggable_layers

PLUGIN = Path(custom_ops.__file__).parents[1]  # aklr/plugins/vllm


@pytest.fixture(autouse=True)
def vllm_as_it_was():
    """After the test vLLM's registries hold what they held before it: what a test registers is gone. So is
    what a test declares; what the plugin's own directories declare stays, as they are imported once.
    """
    from vllm import ModelRegistry
    from vllm.model_executor.custom_op import op_registry_oot

    declared = [(module, list(module._declared)) for module in (custom_ops, pluggable_layers, models)]
    classes, architectures = dict(op_registry_oot), dict(ModelRegistry.models)
    yield
    op_registry_oot.clear()
    op_registry_oot.update(classes)
    ModelRegistry.models.clear()
    ModelRegistry.models.update(architectures)
    for module, its in declared:
        module._declared[:] = [one for one in module._declared if one in its or _of_the_plugin(one)]


def _of_the_plugin(declaration) -> bool:
    """Whether a declaration is one of a directory of the plugin, and not of a test."""
    return declaration.cls.__module__.startswith("aklr.plugins.vllm.")


@pytest.fixture
def vllm_config():
    """A vLLM config left as it is, set as the current one: vLLM reads it where it builds a class of its
    own. Its compilation settings are those of the first config a process sets, which vLLM keeps.
    """
    from vllm.config import VllmConfig, set_current_vllm_config

    with set_current_vllm_config(VllmConfig()) as config:
        yield config


@pytest.fixture
def one_gpu(vllm_config, tmp_path):
    """vLLM's group of a model's GPUs, of this process alone, which a linear layer asks its place in."""
    from vllm.distributed.parallel_state import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.platforms import current_platform

    init_distributed_environment(
        world_size=1,
        rank=0,
        distributed_init_method=f"file://{tmp_path / 'store'}",  # torch.distributed's, a file for one process
        local_rank=0,
        backend=current_platform.dist_backend,
    )
    initialize_model_parallel(1, 1)
    yield
    cleanup_dist_env_and_memory()


@pytest.fixture
def logged(monkeypatch):
    """The lines the plugin logs while it registers, as text."""
    lines: list[str] = []
    log = SimpleNamespace(info=lambda text, *values: lines.append(text % values))
    monkeypatch.setattr(oot, "logger", log)
    monkeypatch.setattr(models, "logger", log)
    return lines


def _copied(directory: str, to: Path, monkeypatch) -> ModuleType:
    """The operator.py of a directory of the plugin, imported from a copy in a directory of the test's
    own: the operator defined there is the same but for where its kernels are read from.
    """
    to.mkdir()
    shutil.copy(PLUGIN / directory / "operator.py", to)
    monkeypatch.syspath_prepend(to.parent)
    return importlib.import_module(f"{to.name}.operator")


@pytest.fixture
def silu_operator(tmp_path, monkeypatch):
    """The SiluAndMul operator with no kernel but those the test puts in its directory, which
    AklrSiluAndMul is given in place of the plugin's.
    """
    from aklr.plugins.vllm.custom_ops.silu_and_mul import custom_op

    directory = tmp_path.with_name(f"{tmp_path.name}_silu")
    module = _copied("custom_ops/silu_and_mul", directory, monkeypatch)
    monkeypatch.setattr(custom_op, "operator", module)
    yield module.SiluAndMul
    del sys.modules[f"{directory.name}.operator"], sys.modules[directory.name]


@pytest.fixture
def gate_operator(tmp_path, monkeypatch):
    """The GateLinear operator with no kernel but those the test puts in its directory, which
    AklrGateLinear is given in place of the plugin's.
    """
    from aklr.plugins.vllm.pluggable_layers.gate_linear import pluggable_layer

    directory = tmp_path.with_name(f"{tmp_path.name}_gate")
    module = _copied("pluggable_layers/gate_linear", directory, monkeypatch)
    monkeypatch.setattr(pluggable_layer, "operator", module)
    yield module.GateLinear
    del sys.modules[f"{directory.name}.operator"], sys.modules[directory.name]
