# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""GLM-5.3's mono kernel, so far its frame alone: sglang hands it the model's decode and verify steps, and
it runs sglang's own forward on each.
"""

from typing import Any

from sglang.kernels.plugin_kernels.amd.spec import (
    BuildContext,
    DeviceLimits,
    Feature,
    MonoSpec,
    Numerics,
    NumericsKind,
    Plan,
    Requirements,
)

from aklr.plugins.sglang.mono_kernels import served_by_another

ROWS = tuple(range(1, 81))  # a step's rows: up to 20 requests of 4 tokens, as the cookbook serves the model
TP_SIZES = (8,)


class Built:
    """What sglang runs a step it routes here with."""

    def __init__(self, model: Any) -> None:
        self._forward = model.forward  # sglang's own: build is called before sglang puts its dispatch there

    def forward(self, plan: Plan, *args: Any, **kwargs: Any) -> Any:
        return self._forward(*args, **kwargs)


def _build(model: Any, hf_config: Any, context: BuildContext) -> Built:
    return Built(model)


SPEC = MonoSpec(
    name="aklr_glm53",
    # resident_blocks: the compute units a kernel's launch takes, none while there is no kernel
    devices={"gfx950": DeviceLimits(widths=ROWS, tp_sizes=TP_SIZES, resident_blocks=0)},
    features=frozenset({Feature.SPECULATIVE_DECODING}),
    requires=Requirements(),
    numerics=Numerics(kind=NumericsKind.BITWISE),
    model_disable_reasons=lambda model, hf_config, copies: [],
    build=_build,
    api_version=1,  # sglang's MONOKERNEL_API_VERSION
    config_disable_reasons=lambda cfg, hf_config: served_by_another(hf_config),
)
