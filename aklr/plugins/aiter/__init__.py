# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from importlib.util import find_spec

from aklr.core.logger import logger
from aklr.core.platform.env import switched_on


def enable_aiter_provider(source: str) -> None:
    """Enables AKLR's aiter provider in this process, ahead of the providers already enabled; source is what
    aiter records as having enabled it. Does nothing with AKLR_PLUGIN or AKLR_PLUGIN_AITER at 0, or without an
    aiter that has plugins (before 0.1.30); an aiter that fails to import raises, and so does an operator
    whose inputs are not its aiter function's parameters. Calling it again changes nothing.
    """
    if not (switched_on("AKLR_PLUGIN") and switched_on("AKLR_PLUGIN_AITER")):
        return
    # looking for aiter.plugin imports aiter, which takes seconds and a GPU
    if find_spec("aiter") is None or find_spec("aiter.plugin") is None:
        logger.info("no aiter with plugins here: AKLR serves none of aiter's functions")
        return
    from aiter import plugin

    from aklr.plugins.aiter.provider import Provider

    Provider()  # what it raises stops the engine here: aiter, making its own, would skip AKLR with a warning
    enabled = [name for name in plugin.status()["enabled"] if name != Provider.name]
    plugin.configure(source=source, enable=[Provider.name, *enabled])
