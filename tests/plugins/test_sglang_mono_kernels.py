# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""AKLR's mono kernels for sglang: what is registered with sglang, and what it runs."""

import importlib
from types import SimpleNamespace

import pytest

sglang_spec = pytest.importorskip("sglang.kernels.plugin_kernels.amd.spec")

from aklr.plugins.sglang import mono_kernels  # noqa: E402 - after the skip
from aklr.plugins.sglang.mono_kernels.glm53.spec import SPEC  # noqa: E402

GLM53 = SimpleNamespace(architectures=["GlmMoeDsaForCausalLM"], model_type="glm_moe_dsa")
GLM53_PACKAGE = "aklr.plugins.sglang.mono_kernels.glm53"


@pytest.fixture(autouse=True)
def registry(monkeypatch):
    """sglang's registry of specs, empty for the test."""
    monkeypatch.setattr(sglang_spec, "_REGISTRY", {})


def found(config=GLM53):
    return sglang_spec.find_spec(
        backend="amd", architectures=config.architectures, isa="gfx950", model_type=config.model_type
    )[0]


def test_the_models_declared_are_registered_with_sglang():
    mono_kernels.install()
    assert found() is SPEC


def test_nothing_is_registered_with_the_plugin_switched_off(monkeypatch):
    monkeypatch.setenv("AKLR_PLUGIN_SGLANG", "0")
    mono_kernels.install()
    assert found() is None


def test_a_model_declared_for_another_sglang_is_not_registered(monkeypatch):
    (glm53,) = mono_kernels.declared()
    other = mono_kernels.SglMonoKernel(**(vars(glm53) | {"version": "==0.0.1"}))
    monkeypatch.setattr(mono_kernels, "declared", lambda: [other])
    mono_kernels.install()
    assert found() is None


@pytest.mark.parametrize("model", mono_kernels.declared(), ids=lambda model: model.architecture)
def test_a_model_another_plugin_serves_too_is_refused_when_its_server_starts(model):
    spec = importlib.import_module(f"{model.package}.spec").SPEC
    config = SimpleNamespace(architectures=[model.architecture], model_type=model.model_type)
    mono_kernels.install()
    assert spec.config_disable_reasons(None, config) == []
    sglang_spec.register(backend="amd", architecture=model.architecture, path="other.spec:SPEC")
    assert found(config) is spec  # AKLR's is the one sglang finds, and it refuses to start
    (reason,) = spec.config_disable_reasons(None, config)
    assert "SGLANG_PLUGINS" in reason


def test_a_model_declared_outside_the_directory_is_not_taken():
    mono_kernels.sgl_mono_kernel(package="elsewhere.model", architecture="A", model_type="a", version=">=0")
    try:
        assert [model.package for model in mono_kernels.declared()] == [GLM53_PACKAGE]
    finally:
        mono_kernels._declared.pop()


def test_a_step_routed_to_glm53s_runs_sglangs_own_forward():
    class Model:
        def forward(self, input_ids, positions, forward_batch):
            return "own", input_ids, positions, forward_batch

    built = SPEC.build(Model(), GLM53, None)
    assert built.forward(None, 1, 2, forward_batch=3) == ("own", 1, 2, 3)
