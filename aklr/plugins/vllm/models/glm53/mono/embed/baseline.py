# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import DistBaseline


class Glm53EmbedBaseline(DistBaseline):
    """vLLM's embed_tokens: a VocabParallelEmbedding as a server of several ranks builds it, its forward run
    on this rank's rows of the table, which ends in its TP group's all_reduce. setup makes the group as a
    server makes its own, with the communicators a server's has.
    """

    group: Any = None
    layer: Any = None  # the VocabParallelEmbedding, built at the first call: its sizes are the call's

    @classmethod
    def setup(cls) -> None:
        # on use: AKLR also loads without vLLM
        from vllm.distributed.parallel_state import init_model_parallel_group

        ranks = list(range(dist.get_world_size()))
        cls.group = init_model_parallel_group([ranks], torch.cuda.current_device(), "nccl", group_name="tp")

    @classmethod
    def teardown(cls) -> None:
        cls.group.destroy()
        cls.group = cls.layer = None

    def run(self, input_ids: torch.Tensor, embed_weight: torch.Tensor) -> torch.Tensor:
        cls = type(self)
        if cls.layer is None:
            from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding

            vocab_rows, d_model = embed_weight.shape
            cls.layer = VocabParallelEmbedding(
                dist.get_world_size() * vocab_rows,
                d_model,
                params_dtype=embed_weight.dtype,
                parallel_group=cls.group,
            )
        cls.layer.weight.data = embed_weight  # the layer's own table is this call's, not copied
        return cls.layer(input_ids)
