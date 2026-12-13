# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import contextlib
import copy
import json
import math
import os
import statistics
import tempfile
import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import DistBaseline
from aklr.core.operator.baseline import REPLAYS, ROTATING_BUFFER_MB, WARMUP_CALLS, Performance
from aklr.plugins.vllm.models.glm53.mono.layers.reference import (
    BLOCK,
    EPS,
    INDEX_DIM,
    INDEX_TOPK,
    ROPE_DIM,
    ROUTED,
    ROUTED_SCALE,
)

# the settings of the servers the operators are defined for, which vLLM reads from the environment
SETTINGS = {"VLLM_ROCM_USE_AITER": "1", "VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS": "1"}
# What such a server is started with, beyond its model: vLLM sizes a layer's buffers by them, and picks the
# indexer's top-k kernel by the longest context it may meet. No tensor of a call tells them.
MAX_MODEL_LEN = 1048576  # GLM-5.3's max_position_embeddings
MAX_BATCHED_TOKENS = 16384  # vLLM's own choice on these GPUs
MAX_SEQS = 1024
KV_CACHE_DTYPE = "fp8_e4m3"
# GLM-5.3's layers: 78, the first 3 dense, an indexer in those and in every fourth from layer 6 on. A layer
# of each kind stands for the kind, one that has a layer before it: a model's first is run another way.
LAYERS = 78
DENSE_LAYERS = 3
DENSE_INDEX_LAYER, MOE_LAYER, MOE_INDEX_LAYER = 1, 3, 6
INDEX_HEADS = 32
# the tensors a step gives a layer beside the stream: what a server derives a step's metadata from
STEP = ("positions", "slot_mapping", "block_table", "seq_lens", "topk_indices")
# the default device of a server's worker: what vLLM's code makes without naming a device is the host's
HOST = torch.device("cpu")
# where vLLM's DeepseekV32DecoderLayer holds each weight of a call, and the rotary table
HELD = {
    "input_norm_weight": "input_layernorm.weight",
    "qkv_a_weight": "self_attn.fused_qkv_a_proj.weight",
    "qkv_a_scale": "self_attn.fused_qkv_a_proj.weight_scale_inv",
    "q_a_norm_weight": "self_attn.q_a_layernorm.weight",
    "kv_a_norm_weight": "self_attn.kv_a_layernorm.weight",
    "q_b_weight": "self_attn.q_b_proj.weight",
    "q_b_scale": "self_attn.q_b_proj.weight_scale_inv",
    "w_uk_t": "self_attn.W_UK_T",
    "w_uv": "self_attn.W_UV",
    "o_weight": "self_attn.o_proj.weight",
    "o_scale": "self_attn.o_proj.weight_scale_inv",
    "post_norm_weight": "post_attention_layernorm.weight",
    "wq_b_weight": "self_attn.indexer.wq_b.weight",
    "wq_b_scale": "self_attn.indexer.wq_b.weight_scale_inv",
    "wk_weights_proj_weight": "self_attn.indexer.wk_weights_proj.weight",
    "k_norm_weight": "self_attn.indexer.k_norm.weight",
    "k_norm_bias": "self_attn.indexer.k_norm.bias",
    "gate_up_weight": "mlp.gate_up_proj.weight",
    "gate_up_scale": "mlp.gate_up_proj.weight_scale_inv",
    "down_weight": "mlp.down_proj.weight",
    "down_scale": "mlp.down_proj.weight_scale_inv",
    "router_weight": "mlp.gate.weight",
    "correction_bias": "mlp.gate.e_score_correction_bias",
    "w13_weight": "mlp.experts.routed_experts.w13_weight",
    "w13_scale": "mlp.experts.routed_experts.w13_weight_scale_inv",
    "w2_weight": "mlp.experts.routed_experts.w2_weight",
    "w2_scale": "mlp.experts.routed_experts.w2_weight_scale_inv",
    "cos_sin_cache": "self_attn.rotary_emb.cos_sin_cache",
}


@dataclass(frozen=True)
class _Built:
    """A layer of vLLM's, built for the calls of one kind and sizes."""

    layer: Any  # the DeepseekV32DecoderLayer
    config: Any  # the VllmConfig it is built under, a server's
    held: dict[str, tuple[Any, str]]  # each of HELD's names the layer has: its (module, attribute)
    nothing: dict[int, torch.Tensor]  # by rows: zeros, what a rank hands a layer's first launch to sum


class Glm53LayerBaseline(DistBaseline):
    """Any of GLM-5.3's three kinds of decoder layer as a vLLM 0.35.0 server of several ranks runs it in a
    decode step: vLLM's own DeepseekV32DecoderLayer, built as such a server builds it (fp8 weights, an fp8
    KV cache, --linear-backend aiter --moe-backend aiter, SETTINGS in the environment), its forward called
    on the operator's tensors. Which kind is read off the inputs: the layer has an indexer where it is given
    an index cache, experts where it is given theirs, else the dense MLP.

    A layer is built at the first call of its kind and sizes (_built), from GLM-5.3's config.json at the
    sizes of the call's tensors and what a server is started with (MAX_MODEL_LEN, MAX_BATCHED_TOKENS,
    MAX_SEQS), and vLLM's own post-load processing is run on it, so its modules are in the state a server's
    are. Each call then points the layer's parameters, its rotary table and its caches at the call's
    tensors: nothing is copied, and a weight may be another tensor at every call.

    A server's layer after the first takes the stream as the layer before left it, the ranks' MLP outputs
    not yet summed, and its first launch, fused_allreduce_rms_norm, sums them, adds the residual and
    normalizes; it leaves its own MLP outputs to the next layer's first launch. The operator's stream is
    whole, so here every rank hands that launch zeros beside the stream: the sum is the stream, bit for
    bit, and the input norm is the one a server's layer gets. Its MLP outputs are summed by the launch the
    next layer would make, whose norm nobody reads. So a call makes three such launches where a server's
    layer makes two.

    The layer is not called as a model's first layer is, on a stream with nothing to sum: vLLM's plain
    RMSNorm, which that one runs, rounds twice, bf16(bf16(x r) w), and the launch a server's other layers
    get their norm from rounds once, bf16(x r w), as the Reference does. The two differ in the last bit of
    three values of ten, and the fp8 GEMM after the norm turns such a bit into a whole E4M3 step of its
    input: qkv_a's output is then 36 dB from the Reference's, not 47, and all after it follows. Beyond the
    rows aiter's one-stage kernel takes (it takes 8 of GLM-5.3's on 8 ranks, not 16) vLLM sums and then
    normalizes with the RMSNorm that rounds twice, in a server as here.

    What a server derives once a step for all its layers is not this layer's work. The metadata of the
    attention and of the indexer are built by vLLM's own builders, once for each step given (_step), and
    held while its tensors live: a call's work is the layer's forward and the sum after it, the pointing
    apart, which launches nothing. A layer handed its top-k reads no positions in a server: the layer that
    selected turned them into KV slots, in its own forward, and left the slots in the step's metadata.
    Here the layer finds them not yet turned at a step's first call and turns them itself, with vLLM's
    kernel, into the metadata; every later call of the step finds them there, as a server's layer does.
    So a step's first call is no call to time, and one met first inside a CUDA graph's capture raises.

    A layer that selects writes its top-k into the buffer a server's layers share; here the buffer is a
    tensor of the call's own, [rows, 2048], which the call returns: no copy.

    The forward context names the step one of a full CUDA graph, as a server runs every decode step of
    the rows served (its graphs are FULL_DECODE_ONLY): vLLM then picks the indexer's top-k kernel by
    MAX_MODEL_LEN, not by the step's longest context.

    setup sets SETTINGS, makes vLLM's groups as a server's worker makes them (init_distributed_environment
    on torch.distributed's group, initialize_model_parallel), and the workspace manager; teardown undoes
    them all, and drops the layers built.
    """

    group: Any = None  # vLLM's GroupCoordinator of the ranks
    stream: torch.cuda.Stream | None = None  # the one every graph of this process is captured on
    undo: Any = None  # what teardown undoes, a contextlib.ExitStack
    layers: dict[tuple[Any, ...], _Built] = {}
    # by a step's block table's id: (its tensors, each a weak reference and the version met, the layer,
    # the metadata derived)
    steps: dict[int, tuple[list[tuple[Any, int]], _Built, dict[str, Any]]] = {}

    @classmethod
    def setup(cls) -> None:
        # on use: AKLR also loads without vLLM
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
        from vllm.distributed import parallel_state
        from vllm.v1.worker import workspace

        ranks, device = dist.get_world_size(), torch.cuda.current_device()
        cls.undo = contextlib.ExitStack()
        cls.undo.callback(rocm_aiter_ops.refresh_env_variables)
        cls.undo.callback(_set_environment, {name: os.environ.get(name) for name in SETTINGS})
        _set_environment(SETTINGS)
        rocm_aiter_ops.refresh_env_variables()  # vLLM read the settings when it was imported
        config = VllmConfig(parallel_config=ParallelConfig(tensor_parallel_size=ranks))
        with HOST, set_current_vllm_config(config):
            parallel_state.init_distributed_environment(ranks, dist.get_rank(), local_rank=device)
            cls.undo.callback(_leave_world)
            parallel_state.initialize_model_parallel(ranks)
            cls.undo.callback(parallel_state.destroy_model_parallel)
            cls.group = parallel_state.get_tp_group()
            workspace.init_workspace_manager(torch.device("cuda", device))
            cls.undo.callback(workspace.reset_workspace_manager)

    @classmethod
    def teardown(cls) -> None:
        from vllm.model_executor.layers import rotary_embedding

        # vLLM keeps every rotary module it makes, and the layers' holds a call's table
        made = rotary_embedding._ROPE_DICT
        tables = {id(built.layer.self_attn.rotary_emb) for built in cls.layers.values()}
        for key in [key for key, module in made.items() if id(module) in tables]:
            del made[key]
        cls.steps.clear()
        cls.layers.clear()
        cls.undo.close()
        cls.group = cls.undo = None

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """As DistBaseline's, but the graph is captured as a server captures its own: inside its group's
        graph_capture, and every graph of the process on one stream. vLLM's wvSplitKrc keeps a workspace
        for each stream a graph with it is captured on, of which it has 8, and raises at the ninth.
        """
        from vllm.distributed.parallel_state import GraphCaptureContext

        size = sum(v.nbytes for v in inputs.values() if isinstance(v, torch.Tensor))
        copies = [copy.deepcopy(inputs) for _ in range(math.ceil(ROTATING_BUFFER_MB * 2**20 / size))]
        cls = type(self)
        if cls.stream is None:
            cls.stream = torch.cuda.Stream()
        stream = cls.stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for i in range(WARMUP_CALLS):
                fn(**copies[i % len(copies)])
        graph = torch.cuda.CUDAGraph()
        with (
            type(self).group.graph_capture(GraphCaptureContext(stream)),
            torch.cuda.graph(graph, stream=stream),
        ):
            results = [fn(**c) for c in copies]
        del results
        dist.barrier()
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

    def run(self, **c: Any) -> Any:
        from vllm.config import CUDAGraphMode, set_current_vllm_config
        from vllm.forward_context import set_forward_context
        from vllm.models.common.ops.fused_allreduce_rms_norm import fused_allreduce_rms_norm

        built = self._built(c)
        layer, attention = built.layer, built.layer.self_attn
        for name, (module, attribute) in built.held.items():
            held = getattr(module, attribute)
            if isinstance(held, torch.nn.Parameter):
                held.data = c[name]
            else:
                setattr(module, attribute, c[name])
        attention.bind_kv_cache(c["kv_cache"])
        rows = c["positions"].shape[0]
        handed = "topk_indices" in c
        if handed:
            attention.impl.topk_indices_buffer = c["topk_indices"]
        else:
            attention.indexer.k_cache.bind_kv_cache(c["index_k_cache"])
            top = torch.empty((rows, INDEX_TOPK), dtype=torch.int32, device=c["positions"].device)
            for holder in (attention, attention.indexer, attention.indexer_op):
                holder.topk_indices_buffer = top
        metadata = self._step(built, c)
        nothing = built.nothing.get(rows)
        if nothing is None:
            nothing = built.nothing[rows] = torch.zeros_like(c["hidden_states"])
        with (
            HOST,
            set_current_vllm_config(built.config),
            set_forward_context(
                metadata,
                built.config,
                num_tokens=rows,
                cudagraph_runtime_mode=CUDAGraphMode.FULL,
                slot_mapping=dict.fromkeys(metadata, c["slot_mapping"]),
            ),
        ):
            own, stream = layer(c["positions"], nothing, c["hidden_states"])
            # the next layer's boundary: its input norm rides on the sum, and its weight is any layer's
            _, out = fused_allreduce_rms_norm(own, stream, layer.input_layernorm)
        return out if handed else (out, top)

    @classmethod
    def _built(cls, c: dict[str, Any]) -> _Built:
        """vLLM's layer for the call: of its kind and sizes, built at the first such call."""
        ranks = dist.get_world_size()
        indexes, has_experts = "index_k_cache" in c, "w13_weight" in c
        index = DENSE_INDEX_LAYER if not has_experts else MOE_INDEX_LAYER if indexes else MOE_LAYER
        hf_config = _hf_config(c, ranks)
        key = (index, c["kv_cache"].shape[1], json.dumps(hf_config, sort_keys=True))
        if key not in cls.layers:
            cls.layers[key] = _build(index, hf_config, ranks, c["kv_cache"].shape[1], set(c))
        return cls.layers[key]

    @classmethod
    def _step(cls, built: _Built, c: dict[str, Any]) -> dict[str, Any]:
        """What a server derives once a step, for all its layers, from the step's tensors: the metadata of
        the layer's attention and, where it has one, of its indexer, by the layer names vLLM's forward
        context holds them by. Built by vLLM's own builders, as its model runner calls them for a decode
        step of a row a request; the builders are the step's own, since a builder's metadata is views of
        its buffers. Derived once for a step's tensors and held while they live and are not written.
        """
        from vllm.config import set_current_vllm_config
        from vllm.v1.attention.backend import CommonAttentionMetadata

        tensors = [c[name] for name in STEP if name in c]
        table = c["block_table"]
        held = cls.steps.get(id(table))
        if held is not None and held[1] is built:
            met = zip(held[0], tensors, strict=True)
            if all(of() is tensor and version == tensor._version for (of, version), tensor in met):
                return held[2]
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "a step is met first inside a CUDA graph's capture: its metadata is derived outside a"
                " server's graphs, so it is to be called once before"
            )
        attention = built.layer.self_attn
        rows = c["positions"].shape[0]
        seq_lens = c["seq_lens"] if "seq_lens" in c else (c["positions"] + 1).to(torch.int32)
        starts = torch.arange(rows + 1, dtype=torch.int32, device="cpu")
        common = CommonAttentionMetadata(
            query_start_loc=starts.to(table.device),
            query_start_loc_cpu=starts,
            seq_lens=seq_lens,
            seq_lens_cpu_upper_bound=seq_lens.cpu(),
            num_reqs=rows,
            num_actual_tokens=rows,
            max_query_len=1,
            max_seq_len=int(seq_lens.max()),
            block_table_tensor=table,
            slot_mapping=c["slot_mapping"],
        )
        caches: list[tuple[Any, str, dict[str, int]]] = [(attention, attention.layer_name, {})]
        if attention.indexer is not None:
            k_cache = attention.indexer.k_cache
            caches.append((k_cache, k_cache.prefix, {"block_table_width": table.shape[1]}))
        metadata = {}
        with HOST, set_current_vllm_config(built.config):
            for cache, name, more in caches:
                builder = cache.get_attn_backend().get_builder_cls()(
                    cache.get_kv_cache_config(built.config).spec, [name], built.config, table.device, **more
                )
                metadata[name] = builder.build(0, common)
        for key in [key for key, (its, _, _) in cls.steps.items() if any(of() is None for of, _ in its)]:
            del cls.steps[key]
        cls.steps[id(table)] = (
            [(weakref.ref(tensor), tensor._version) for tensor in tensors],
            built,
            metadata,
        )
        return metadata


def _hf_config(c: dict[str, Any], ranks: int) -> dict[str, Any]:
    """GLM-5.3's config.json, what vLLM reads of it for a layer, at the sizes of the call's tensors; what
    the call's kind has no tensor of is GLM-5.3's own.
    """
    heads, d_nope, kv_lora = c["w_uk_t"].shape
    config = {
        "architectures": ["GlmMoeDsaForCausalLM"],
        "model_type": "glm_moe_dsa",
        "dtype": "bfloat16",
        "num_hidden_layers": LAYERS,
        "max_position_embeddings": MAX_MODEL_LEN,
        "hidden_size": c["hidden_states"].shape[1],
        "hidden_act": "silu",
        "rms_norm_eps": EPS,
        "num_attention_heads": heads * ranks,
        "num_key_value_heads": heads * ranks,
        "q_lora_rank": c["q_a_norm_weight"].shape[0],
        "kv_lora_rank": kv_lora,
        "qk_nope_head_dim": d_nope,
        "qk_rope_head_dim": ROPE_DIM,
        "qk_head_dim": d_nope + ROPE_DIM,
        "head_dim": d_nope,
        "v_head_dim": c["w_uv"].shape[2],
        "rope_interleave": True,
        "rope_parameters": {"rope_theta": 8000000, "rope_type": "default"},
        "index_topk": INDEX_TOPK,
        "index_head_dim": INDEX_DIM,
        "index_n_heads": INDEX_HEADS,
        "indexer_rope_interleave": True,
        "index_topk_freq": 4,
        "index_skip_topk_offset": DENSE_LAYERS,
        "indexer_types": [
            "full" if n < DENSE_LAYERS or (n - DENSE_LAYERS) % 4 == 3 else "shared" for n in range(LAYERS)
        ],
        "first_k_dense_replace": DENSE_LAYERS,
        "moe_layer_freq": 1,
        "mlp_layer_types": ["dense"] * DENSE_LAYERS + ["sparse"] * (LAYERS - DENSE_LAYERS),
        "intermediate_size": 12288,
        "moe_intermediate_size": 2048,
        "n_routed_experts": 256,
        "n_shared_experts": 1,
        "num_experts_per_tok": ROUTED,
        "routed_scaling_factor": ROUTED_SCALE,
        "moe_router_dtype": "float32",
        "n_group": 1,
        "topk_group": 1,
        "topk_method": "noaux_tc",
        "scoring_func": "sigmoid",
        "norm_topk_prob": True,
        "quantization_config": {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "activation_scheme": "dynamic",
            "weight_block_size": [BLOCK, BLOCK],
        },
    }
    if "wk_weights_proj_weight" in c:
        config["index_head_dim"] = c["k_norm_weight"].shape[0]
        config["index_n_heads"] = c["wk_weights_proj_weight"].shape[0] - c["k_norm_weight"].shape[0]
    if "w13_weight" in c:
        config["n_routed_experts"] = c["router_weight"].shape[0]
        config["n_shared_experts"] = c["w13_weight"].shape[0] - c["router_weight"].shape[0]
        config["moe_intermediate_size"] = c["w2_weight"].shape[2] * ranks
    else:
        config["intermediate_size"] = c["down_weight"].shape[1] * ranks
    return config


def _build(index: int, hf_config: dict[str, Any], ranks: int, block_slots: int, names: set[str]) -> _Built:
    """Layer index of a model of hf_config as a server of ranks ranks builds it on this rank, the KV
    cache's blocks of block_slots slots: vLLM's own configs, the model's read from a config.json written
    for the while, the layer built as vLLM's loader builds a model's and processed as it processes one
    whose weights are loaded. The weights are a call's, given already so: names are the call's inputs.
    """
    from vllm.config import (
        CacheConfig,
        KernelConfig,
        ModelConfig,
        ParallelConfig,
        SchedulerConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.models.deepseek_v32.amd.model import DeepseekV32DecoderLayer
    from vllm.utils.torch_utils import set_default_torch_dtype

    device = torch.device("cuda", torch.cuda.current_device())
    with tempfile.TemporaryDirectory() as directory:
        (Path(directory) / "config.json").write_text(json.dumps(hf_config))
        model_config = ModelConfig(model=directory)
    config = VllmConfig(
        model_config=model_config,
        cache_config=CacheConfig(cache_dtype=KV_CACHE_DTYPE, block_size=block_slots),
        parallel_config=ParallelConfig(tensor_parallel_size=ranks),
        scheduler_config=SchedulerConfig(
            max_model_len=model_config.max_model_len,
            is_encoder_decoder=False,
            max_num_batched_tokens=MAX_BATCHED_TOKENS,
            max_num_seqs=MAX_SEQS,
        ),
        kernel_config=KernelConfig(linear_backend="aiter", moe_backend="aiter"),
    )
    # the buffer a server's layers share; a call puts its own in its place
    top = torch.empty((MAX_BATCHED_TOKENS, hf_config["index_topk"]), dtype=torch.int32, device=device)
    with HOST, set_current_vllm_config(config), set_default_torch_dtype(model_config.dtype):
        with device:
            layer = DeepseekV32DecoderLayer(config, f"model.layers.{index}", topk_indices_buffer=top)
        process_weights_after_loading(layer, model_config, device)
    held = {}
    for name in names & set(HELD):
        module, _, attribute = HELD[name].rpartition(".")
        held[name] = (layer.get_submodule(module), attribute)
    return _Built(layer=layer, config=config, held=held, nothing={})


def _set_environment(values: Mapping[str, str | None]) -> None:
    """Each name of values at its value in the environment, or out of it at None."""
    for name, value in values.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


def _leave_world() -> None:
    """Undoes vLLM's init_distributed_environment, but for torch.distributed's own group, which is not
    vLLM's to destroy here: destroy_distributed_environment would.
    """
    from vllm.distributed import parallel_state

    parallel_state._WORLD.destroy()
    parallel_state._WORLD = None
    parallel_state._NODE_COUNT = None
