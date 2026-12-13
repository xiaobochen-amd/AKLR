# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, RangeValue, Workload
from aklr.plugins.vllm.models.glm53.mono.layers.reference import (
    BLOCK,
    BLOCK_SLOTS,
    FP8,
    FP8_MAX,
    INDEX_TOPK,
    ROUTED,
    ROW_PADDING,
    SHUFFLED,
    TILE,
)

# the sizes a workload may leave open: a server's KV cache and rotary table are as large as it is started
# with. Here they are these, or what the fullest step of the workload's traces needs where that is more.
BLOCKS = 1024
N_POSITIONS = 8192
ROPE_BASE = 8000000.0  # GLM-5.3's
EXPERTS_AT_ONCE = 32
# A weight's size: each 128 x 128 block's scale is that of unit gain times 2 ** u, u uniform over GAIN_SPAN
# below the weight's most. The scales are drawn below unit gain: at unit gain the experts add twice the
# stream to it, and the fp8 rounding of their inputs turns any two right kernels' last bits into percents of
# layer_out. q_b and the absorb weights are drawn an octave higher, at unit gain in the mean, which keeps the
# attention at a tenth of the stream. It can be no more and layer_out still be judged: vLLM rounds the
# attention's query to E4M3, so two right attentions are some 26 dB apart.
GAIN_SPAN = 3.0
ATTENTION_MOST = 1.0
# A row's 8 routed experts are its own draw: its stream is moved within the router's rows' span so that
# those experts' logits are drawn in ROUTE_LOGITS and the others' are 0. Of a normal stream's 256 scores the
# 8th and the 9th are often a thousandth apart, less than a bf16 router GEMM is from the exact product, and
# a row routed to another expert is another row.
ROUTE_LOGITS = (2.5, 4.5)


class Glm53LayerInitializer(Initializer):
    """A group for each step of the workload's traces (_steps), shaped as vLLM's tensors are, of any of
    GLM-5.3's three kinds of decoder layer: it makes the inputs the definition lists, each drawn the same way
    whichever the kind.

    A trace is of a model and its traffic, as sglang's layers' are: its first line what the model fixes,
    then a line per step, each row's [q, kv]. A step is a decode step, a row a request: q is 1, and kv the
    keys the row sees. A row of q 0 is a padding row, which vLLM fills a step up to the rows of its CUDA
    graph with: its kv is 0, or 1 where the step is a graph's capture, whose rows are all padding.

        {"model": "zai-org/GLM-5.3", "topk": 2048}
        [[1, 18]]
        [[1, 3000], [1, 40], [0, 0], [0, 0]]
        [[0, 1], [0, 1]]

    The same on every rank, drawn on the CPU from the seed: the stream, the rows' positions, slots, block
    tables and lengths, the KV cache and the index cache (vLLM's ranks hold the same entries: qkv_a and the
    indexer are replicated), the rotary table, the norms, qkv_a, the indexer's weights, the router and its
    bias. Each rank's own: q_b, w_uk_t, w_uv, o_proj and the experts or the dense MLP, its shard of them.
    The weights are the same in every group.

    Of a layer with experts the stream is normal but for its part in the router's rows' span, which gives
    each row 8 experts of its own draw (ROUTE_LOGITS), routes with a margin no rounding crosses.

    A request's row is at position kv - 1 and sees kv keys, its own the last; it is written at its
    position's slot of the request's block table, whose entries past the context are vLLM's null block, 0,
    and no two requests share a block. A padding row is at position 0, its slot -1 and its block table all
    the null block. A row of more than 2048 keys has its top-k chosen by score,
    another's is every key. A layer handed its top-k (topk_indices) is handed what an indexer leaves: of a
    row of more than 2048 keys the positions of 2048 of them in any order, of another every key's in order,
    then -1.

    Weights are normal at fan_in ** -0.5; an fp8 one is in E4M3 at each 128 x 128 block's amax / 448, as a
    checkpoint's are, its scales then drawn apart (GAIN_SPAN), a linear's with vLLM's padding after each
    row, the experts' shuffled as vLLM hands them to aiter; a cached KV entry is normal, a cached index key
    normal at its own power-of-two scale, as the layer writes them. A cache lies in a storage of a block
    more on either side (_between_blocks), which a call is to leave as it is: a padding row's slot is in
    the block before.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        names = self.definition.inputs
        indexes, has_experts, handed = (
            "index_k_cache" in names,
            "w13_weight" in names,
            "topk_indices" in names,
        )
        steps = _steps(workload)
        # a block more than the fullest step's: block 0 is vLLM's null block
        fullest = 1 + max(sum(-(-kv // BLOCK_SLOTS) for q, kv in step if q) for step in steps)
        n = {
            "blocks": max(BLOCKS, fullest),
            "max_blocks": max(1, *(-(-kv // BLOCK_SLOTS) for step in steps for _, kv in step)),
            "n_positions": max(N_POSITIONS, max(kv for step in steps for _, kv in step)),
        }
        n |= {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        # the weights first, then the steps in turn: every tensor is drawn in this order from the two
        # generators, and another order gives a seed other groups
        draws = _Draws(seed)
        weights = _weights(n, draws, indexes, has_experts)
        span = _router_span(weights) if has_experts else None
        groups = []
        for step in steps:
            inputs = _step_inputs(step, n, draws.shared, handed, span)
            group = {name: value.to(draws.device) for name, value in inputs.items()} | weights
            groups.append({name: group[name] for name in names})
        return groups


class _Draws:
    """The two generators a rank draws its tensors from, and the draws made of them: shared is on the CPU and
    seeded alike on every rank, own is on the device and seeded by the rank.
    """

    def __init__(self, seed: int) -> None:
        self.device = torch.get_default_device()
        rank = torch.distributed.get_rank()
        self.shared = torch.Generator().manual_seed(seed)  # on the CPU, so the same on every rank
        self.own = torch.Generator(device=self.device).manual_seed(seed + 1 + rank)

    def normal(self, *shape: int, of: torch.Generator) -> torch.Tensor:
        return torch.randn(*shape, generator=of, device=of.device).to(self.device)

    def norm_weight(self, size: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return (1 + 0.1 * self.normal(size, of=self.shared)).to(dtype)

    def gain(self, shape: torch.Size, of: torch.Generator, most: float) -> torch.Tensor:
        log2 = most - GAIN_SPAN * torch.rand(shape, generator=of, device=of.device)
        return torch.pow(2.0, log2).to(self.device)

    def fp8_weights(
        self, count: int, rows: int, cols: int, of: torch.Generator, most: float = 0.0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(weights [count, rows, cols] in E4M3, row-major, their blocks' scales)."""
        weight, scale = _fp8_blocks(self.normal(count, rows, cols, of=of) * cols**-0.5)
        return weight, scale * self.gain(scale.shape, of, most)

    def linear(
        self, rows: int, cols: int, of: torch.Generator, most: float = 0.0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """An fp8 linear's (weight, scale) as vLLM holds them: ROW_PADDING bytes after each row."""
        weight, scale = self.fp8_weights(1, rows, cols, of, most)
        padded = torch.zeros(rows, cols + ROW_PADDING, dtype=FP8, device=self.device)
        padded[:, :cols] = weight[0]
        return padded[:, :cols], scale[0]

    def experts(self, count: int, rows: int, cols: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Every expert's (weight, scale) of one of its two linears, the weights shuffled and marked."""
        some = [self.fp8_weights(n, rows, cols, self.own) for n in _counts(count)]
        weight = torch.cat([_shuffled(weight) for weight, _ in some])
        setattr(weight, SHUFFLED, True)
        return weight, torch.cat([scale for _, scale in some])

    def absorbed(self, heads: int, d_nope: int, d_v: int, kv_lora: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(w_uk_t [heads, d_nope, kv_lora], w_uv [heads, kv_lora, d_v]) as vLLM holds them: views of one
        tensor [heads, d_nope + d_v, kv_lora] in bf16, kv_b_proj's weight.
        """
        weight = self.normal(heads, d_nope + d_v, kv_lora, of=self.own) * kv_lora**-0.5
        weight = (weight * self.gain(torch.Size(()), self.own, ATTENTION_MOST)).to(torch.bfloat16)
        return weight[:, :d_nope], weight[:, d_nope:].transpose(1, 2)


def _between_blocks(cache: torch.Tensor) -> torch.Tensor:
    """cache [blocks, ...] as it lies in a server's memory, other bytes before it and after it: in a
    storage that holds a block of zeros on either side.
    """
    whole = torch.zeros(len(cache) + 2, *cache.shape[1:], dtype=cache.dtype, device=cache.device)
    whole[1:-1] = cache
    return whole[1:-1]


def _weights(n: dict[str, int], draws: _Draws, indexes: bool, has_experts: bool) -> dict[str, torch.Tensor]:
    """A layer's weights, caches and table, the same in every group: n are the sizes of the axes."""
    half, d_model = n["d_rope"] // 2, n["d_model"]
    angles = torch.arange(n["n_positions"])[:, None] * ROPE_BASE ** (-torch.arange(half) / half)
    weights: dict[str, torch.Tensor] = {}
    weights["qkv_a_weight"], weights["qkv_a_scale"] = draws.linear(n["qkv_a_rows"], d_model, draws.shared)
    if indexes:
        weights["wq_b_weight"], weights["wq_b_scale"] = draws.linear(
            n["index_q_rows"], n["q_lora"], draws.shared
        )
        wk = draws.normal(n["d_index"], d_model, of=draws.shared) * d_model**-0.5
    weights["q_b_weight"], weights["q_b_scale"] = draws.linear(
        n["q_b_rows"], n["q_lora"], draws.own, ATTENTION_MOST
    )
    weights["o_weight"], weights["o_scale"] = draws.linear(d_model, n["o_cols"], draws.own)
    weights["w_uk_t"], weights["w_uv"] = draws.absorbed(n["heads"], n["d_nope"], n["d_v"], n["kv_lora"])
    if has_experts:
        weights["w13_weight"], weights["w13_scale"] = draws.experts(n["experts"], n["gate_up_rows"], d_model)
        weights["w2_weight"], weights["w2_scale"] = draws.experts(n["experts"], d_model, n["d_inter"])
    else:
        weights["gate_up_weight"], weights["gate_up_scale"] = draws.linear(
            n["gate_up_rows"], d_model, draws.own
        )
        weights["down_weight"], weights["down_scale"] = draws.linear(d_model, n["d_inter"], draws.own)
    slots = n["blocks"] * BLOCK_SLOTS
    if indexes:
        keys = draws.normal(slots, n["d_index"], of=draws.shared)
        key_scales = torch.ldexp(
            torch.ones_like(keys[:, 0]), torch.ceil(torch.log2(keys.abs().amax(-1) / FP8_MAX))
        )
        # a block: its keys' values in 16 x 16 tiles [key // 16, value // 16, key % 16, value % 16], then
        # the scales
        tiles = (
            (keys / key_scales[:, None])
            .to(FP8)
            .view(-1, BLOCK_SLOTS // TILE, TILE, n["d_index"] // TILE, TILE)
        )
        values = tiles.permute(0, 1, 3, 2, 4).reshape(n["blocks"], -1).view(torch.uint8)
        scales = key_scales.view(n["blocks"], BLOCK_SLOTS).view(torch.uint8)
        weights["index_k_cache"] = _between_blocks(
            torch.cat([values, scales], dim=1).view(n["blocks"], BLOCK_SLOTS, -1)
        )
    entries = draws.normal(slots, n["kv_bytes"], of=draws.shared).to(FP8)
    weights["kv_cache"] = _between_blocks(
        entries.view(torch.uint8).view(n["blocks"], BLOCK_SLOTS, n["kv_bytes"])
    )
    weights["cos_sin_cache"] = (
        torch.cat([angles.cos(), angles.sin()], dim=1).to(torch.bfloat16).to(draws.device)
    )
    weights["input_norm_weight"] = draws.norm_weight(d_model)
    weights["q_a_norm_weight"] = draws.norm_weight(n["q_lora"])
    weights["kv_a_norm_weight"] = draws.norm_weight(n["kv_lora"])
    if indexes:
        gates = draws.normal(n["index_k_rows"] - n["d_index"], d_model, of=draws.shared) * 0.02
        weights["wk_weights_proj_weight"] = torch.cat([wk, gates]).to(torch.bfloat16)
        weights["k_norm_weight"] = draws.norm_weight(n["d_index"], torch.float32)
        weights["k_norm_bias"] = 0.1 * draws.normal(n["d_index"], of=draws.shared)
    weights["post_norm_weight"] = draws.norm_weight(d_model)
    if has_experts:
        weights["router_weight"] = (draws.normal(n["routed"], d_model, of=draws.shared) * d_model**-0.5).to(
            torch.bfloat16
        )
        # centred on 0 and narrow beside the scores' spread: it moves most rows' picks, yet keeps the
        # routes spread over the experts
        weights["correction_bias"] = draws.normal(n["routed"], of=draws.shared) * d_model**-0.5
    return weights


def _router_span(weights: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """(router, onto): the router's rows as the stream meets them, past post_norm's weight, and what turns
    logits into the stream that has them.
    """
    router = (weights["router_weight"].float() * weights["post_norm_weight"].float()).cpu()
    return router, torch.linalg.solve(router @ router.T, router)


def _step_inputs(
    step: list[tuple[int, int]],
    n: dict[str, int],
    shared: torch.Generator,
    handed: bool,
    span: tuple[torch.Tensor, torch.Tensor] | None,
) -> dict[str, torch.Tensor]:
    """What a step gives a layer, on the CPU: its rows' stream, positions, slots and block table, and its
    lengths or top-k where the layer takes them. span is _router_span's of a layer with experts.
    """
    d_model = n["d_model"]
    rows = len(step)
    # each request's blocks that hold keys; a padding row's keys are the null block's
    used = [-(-kv // BLOCK_SLOTS) if q else 0 for q, kv in step]
    if max(kv for _, kv in step) > min(n["n_positions"], n["max_blocks"] * BLOCK_SLOTS):
        raise ValueError(
            f"{step}: a request of more keys than the {n['n_positions']} positions or the"
            f" {n['max_blocks']} blocks of a block table"
        )
    if sum(used) > n["blocks"] - 1:
        raise ValueError(f"{step}: {sum(used)} blocks, more than the {n['blocks'] - 1} there are")
    blocks = 1 + torch.randperm(n["blocks"] - 1, generator=shared, device="cpu")  # 0 is vLLM's null block
    block_table = torch.zeros(rows, n["max_blocks"], dtype=torch.int32, device="cpu")
    first = 0
    for r, count in enumerate(used):
        block_table[r, :count] = blocks[first : first + count].to(torch.int32)
        first += count
    positions = torch.tensor([kv - 1 if q else 0 for q, kv in step], device="cpu")
    of_block = block_table[torch.arange(rows, device="cpu"), positions // BLOCK_SLOTS].long()
    slots = of_block * BLOCK_SLOTS + positions % BLOCK_SLOTS
    seq_lens = torch.tensor([kv for _, kv in step], dtype=torch.int32, device="cpu")
    inputs = {
        "positions": positions,
        "slot_mapping": slots.masked_fill(torch.tensor([q == 0 for q, _ in step], device="cpu"), -1),
        "block_table": block_table,
        "seq_lens": seq_lens,
    }
    if handed:
        inputs["topk_indices"] = _handed_on(seq_lens.long(), shared)
    if span is not None:
        router, onto = span
        experts = torch.stack(
            [torch.randperm(n["routed"], generator=shared, device="cpu")[:ROUTED] for _ in range(rows)]
        )
        least, most = ROUTE_LOGITS
        drawn = least + (most - least) * torch.rand(rows, ROUTED, generator=shared, device="cpu")
        logits = torch.zeros(rows, n["routed"], device="cpu").scatter_(1, experts, drawn)
        stream = torch.randn(rows, d_model, generator=shared, device="cpu")
        stream = stream - (stream @ router.T - logits) @ onto
    else:
        stream = torch.randn(rows, d_model, generator=shared, device="cpu")
    inputs["hidden_states"] = stream.to(torch.bfloat16)
    return inputs


def _handed_on(seq_lens: torch.Tensor, draw: torch.Generator) -> torch.Tensor:
    """The top-k an indexer leaves the layers after it, [rows, INDEX_TOPK]: of a row of more keys than
    INDEX_TOPK, the positions of that many of them, drawn, in the order drawn; of another, every key's
    position in order, then -1.
    """
    top = torch.full((len(seq_lens), INDEX_TOPK), -1, dtype=torch.int32, device="cpu")
    for r, keys in enumerate(seq_lens.tolist()):
        if keys > INDEX_TOPK:
            taken = torch.randperm(keys, generator=draw, device="cpu")[:INDEX_TOPK]
        else:
            taken = torch.arange(keys, device="cpu")
        top[r, : len(taken)] = taken.to(torch.int32)
    return top


def _counts(experts: int) -> list[int]:
    """experts in EXPERTS_AT_ONCE's: an fp32 draft of every expert at once would not fit beside the rest."""
    return [min(EXPERTS_AT_ONCE, experts - at) for at in range(0, experts, EXPERTS_AT_ONCE)]


def _fp8_blocks(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(weights, scales) of fp32 weights [e, n, k]: each in E4M3 at its 128 x 128 block's amax / 448; the
    blocks' scales [e, n / 128, k / 128], the last rows' block the shorter where n is no multiple of 128.
    """
    e, n, k = weight.shape
    padded = torch.zeros(e, -(-n // BLOCK) * BLOCK, k, device=weight.device)
    padded[:, :n] = weight
    scale = padded.view(e, -1, BLOCK, k // BLOCK, BLOCK).abs().amax((2, 4)) / FP8_MAX
    blocks = scale.repeat_interleave(BLOCK, 1)[:, :n].repeat_interleave(BLOCK, 2)
    return (weight / blocks).to(FP8), scale


def _shuffled(weight: torch.Tensor) -> torch.Tensor:
    """fp8 weights [e, n, k] in 16 x 16 tiles, as aiter's shuffle_weight leaves them."""
    e, n, k = weight.shape
    tiles = weight.view(e, n // TILE, TILE, k // (2 * TILE), 2, TILE)
    return tiles.permute(0, 1, 3, 4, 2, 5).contiguous().view(e, n, k)


def _steps(workload: Workload) -> list[list[tuple[int, int]]]:
    """The steps the workload is made at, each its requests' (q, kv): every step of its traces, files
    beside this one. Raises ValueError where a step is none the workload has or none a server hands over:
    its rows outside the workload's, or a row that is neither a request's, with a key at least, nor a
    padding row, with one at the most.
    """
    if not workload.traces:
        raise NotImplementedError("how many rows a step has and how many keys each sees, is in a trace")
    rows = workload.axes["rows"]
    if isinstance(rows, FixedValue):
        least, most = rows.size, rows.size
    elif isinstance(rows, RangeValue):
        least, most = rows.min, rows.max
    else:
        raise ValueError(f"rows {rows} is neither a size nor a range of sizes")
    steps = []
    for trace in workload.traces:
        lines = (Path(__file__).parent / trace).read_text().splitlines()
        _, *its_steps = (json.loads(line) for line in lines if line.strip())
        for step in its_steps:
            if not least <= len(step) <= most:
                raise ValueError(
                    f"{trace}: {step}: {len(step)} rows, and the workload's are {least} to {most}"
                )
            if any(not ((q == 1 and kv >= 1) or (q == 0 and kv in (0, 1))) for q, kv in step):
                raise ValueError(
                    f"{trace}: {step}: a row is a request's, [1, its keys], or a padding row, [0, 0 or 1]"
                )
            steps.append([(q, kv) for q, kv in step])
    return steps
