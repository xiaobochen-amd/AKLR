# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import math
import statistics
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

ROTATING_BUFFER_MB = 1024  # inputs a timing rotates through, several times MI355X's 256 MB of cache
WARMUP_CALLS = 10
REPLAYS = 20


@dataclass(frozen=True, kw_only=True)
class Performance:
    """What profile measures: one call's milliseconds, and what the operator works out from them."""

    ms: float
    metrics: dict[str, float]


class Baseline(ABC):
    """What the engine runs without AKLR, and how one call is timed; the kernel is timed the same way."""

    @abstractmethod
    def run(self, *args: Any, **kwargs: Any) -> Any:
        """What the engine runs without AKLR, called as the operator's function is, on its own copy of the
        inputs: it returns what the function returns and writes the inputs the function writes.
        """

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """fn(**inputs) timed in a CUDA graph. After WARMUP_CALLS plain calls, the graph calls fn once on
        each of enough copies of inputs to fill ROTATING_BUFFER_MB, so no call finds its inputs in the
        cache. The graph is replayed REPLAYS times, each timed; one call's ms is the median replay
        divided by the number of copies. An operator timed otherwise overrides this.
        """
        size = sum(v.nbytes for v in inputs.values() if isinstance(v, torch.Tensor))
        copies = [
            {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
            for _ in range(math.ceil(ROTATING_BUFFER_MB * 2**20 / size))
        ]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for i in range(WARMUP_CALLS):
                fn(**copies[i % len(copies)])
        graph = torch.cuda.CUDAGraph()
        # captured on the stream warmed up on: some libraries keep state per stream
        with torch.cuda.graph(graph, stream=stream):
            results = [fn(**c) for c in copies]  # kept: each call writes outputs of its own, not one reused
        del results
        graph.replay()
        events = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(REPLAYS)
        ]
        for start, end in events:
            start.record()
            graph.replay()
            end.record()
        torch.cuda.synchronize()
        ms = statistics.median(start.elapsed_time(end) for start, end in events) / len(copies)
        return Performance(ms=ms, metrics=self.metrics(inputs, ms))

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """What the operator works out from one call's ms on inputs, e.g. TFLOPS; nothing by default."""
        return {}
