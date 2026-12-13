# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import inspect
import json
from dataclasses import dataclass
from pathlib import Path

import torch

from aklr.core.kernel import Kernel, KernelResults, qualified, speedup
from aklr.core.logger import logger
from aklr.core.operator import Operator, Workload
from aklr.core.platform.device import arch
from aklr.core.platform.versions import unsatisfied_requirements


@dataclass(frozen=True, kw_only=True)
class Row:
    """A workload a kernel is qualified on here, and how many times as fast as the baseline it is there."""

    kernel: Kernel
    workload: Workload
    speedup: float


def read_table(operator: type[Operator], device: torch.device) -> tuple[Row, ...]:
    """A row per workload the operator's kernels are qualified on, read from impls/<arch>/ and results/<arch>/
    beside the file defining the operator, arch the device's: no other arch's kernels are read. A kernel
    counts if it is of this operator (several may share a directory), the installed libraries meet its
    requires and the operator's, and its results are of its code as it is now; measured on any machine of
    the arch.
    """
    unsatisfied = unsatisfied_requirements(operator.requires)
    if unsatisfied:
        logger.info("%s is not used: %s", operator.name, "; ".join(unsatisfied))
        return ()
    directory = Path(inspect.getfile(operator)).parent
    device_arch = arch(device)
    rows = []
    for path in sorted((directory / "impls" / device_arch).glob("*.json")):
        data = json.loads(path.read_text())
        if data["operator"] != operator.name:
            continue
        kernel = Kernel.from_json(path.stem, operator, data)
        if kernel.arch != device_arch:
            raise ValueError(f"{path}: the kernel is for {kernel.arch}, its directory for {device_arch}")
        reasons = unsatisfied_requirements(kernel.requires)
        results_path = directory / "results" / device_arch / f"{kernel.id}.results.json"
        results = (
            KernelResults.from_json(operator, json.loads(results_path.read_text()))
            if results_path.exists()
            else None
        )
        if results is None:
            reasons.append("it has no results")
        elif results.hashes.get("kernel") != kernel.code_hash():
            reasons.append("its results are of other code")
        if results is None or reasons:
            logger.info("kernel %s is not used: %s", kernel.id, "; ".join(reasons))
            continue
        for result in results.results:
            times = speedup(result)
            if times is not None and qualified(result) and result.workload in kernel.workloads:
                rows.append(Row(kernel=kernel, workload=result.workload, speedup=times))
    return tuple(rows)
