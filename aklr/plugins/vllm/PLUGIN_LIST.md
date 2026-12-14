# vLLM plugin 的清单

这份清单可以随时增删。怎么接、规则是什么，见 [README.md](README.md)。查的是 vLLM `0.35.0`。

- **哪些重点模型用到**：GLM-5.3 是起服务查的，其余模型是读代码标的，空着不代表用不到。DSV4 是 DeepSeek-V4 Flash，DSV4.1 是 DeepSeek-V4.1 Flash，K3 是 Kimi-K3 和 Kimi-K3.1，M3 是 MiniMax-M3。
- **AKLR**：接了就填。

## 1 `custom_ops/`：通用的算子类，60 个

| 类 | 在 vLLM 的哪个文件 | `forward` 的参数 | 哪些重点模型用到 | AKLR |
|---|---|---|---|---|
| `FastGELU` | `model_executor/layers/activation.py` | `x` |  | |
| `FatreluAndMul` | `model_executor/layers/activation.py` | `x` |  | |
| `GELU` | `model_executor/layers/activation.py` | `x` |  | |
| `GELUTanh` | `model_executor/layers/activation.py` | `x` |  | |
| `GeluAndMul` | `model_executor/layers/activation.py` | `x` |  | |
| `GeluAndMulSparse` | `model_executor/layers/activation.py` | `x` |  | |
| `MulAndSilu` | `model_executor/layers/activation.py` | `x` |  | |
| `NewGELU` | `model_executor/layers/activation.py` | `x` |  | |
| `QuickGELU` | `model_executor/layers/activation.py` | `x` |  | |
| `ReLUSquaredActivation` | `model_executor/layers/activation.py` | `x` |  | |
| `SiluAndMul` | `model_executor/layers/activation.py` | `x` | GLM-5.3、DSV4、DSV4.1、K3、Muse | `custom_ops/silu_and_mul/`，gfx942 有 1 个 kernel |
| `SiluAndMulWithClamp` | `model_executor/layers/activation.py` | `x` | DSV4、DSV4.1 | |
| `SituAndMul` | `model_executor/layers/activation.py` | `x` | K3 | |
| `SwigluOAIAndMul` | `model_executor/layers/activation.py` | `x` |  | |
| `SwigluStepAndMul` | `model_executor/layers/activation.py` | `x` |  | |
| `XIELU` | `model_executor/layers/activation.py` | `input` |  | |
| `_DecodeConcatQuantFP8` | `model_executor/layers/attention/mla_attention.py` | `decode_ql_nope`、`decode_q_pe`、`scale`、`scale_ub` | GLM-5.3 | |
| `MMEncoderAttention` | `model_executor/layers/attention/mm_encoder_attention.py` | `query`、`key`、`value`、`cu_seqlens`、`max_seqlen`、`sequence_lengths` | DSV4.1、K3、Muse | |
| `StaticSinkAttention` | `model_executor/layers/attention/static_sink_attention.py` | `query`、`key`、`value`、`output_shape` |  | |
| `Conv2dLayer` | `model_executor/layers/conv.py` | `x` | K3 | |
| `Conv3dLayer` | `model_executor/layers/conv.py` | `x` |  | |
| `ConvLayerBase` | `model_executor/layers/conv.py` | 任意 |  | |
| `FusedMoEModularMethod` | `model_executor/layers/fused_moe/fused_moe_modular_method.py` | 任意 |  | |
| `GroupedTopk` | `model_executor/layers/fused_moe/router/grouped_topk_router.py` | `hidden_states`、`gating_output`、`e_score_correction_bias` |  | |
| `UnquantizedFusedMoEMethod` | `model_executor/layers/fused_moe/unquantized_fused_moe_method.py` | `layer`、`x`、`topk_weights`、`topk_ids`、`shared_experts`、`shared_experts_input` | DSV4、DSV4.1、Muse | |
| `FusedMMInputNorm` | `model_executor/layers/fusion/mm_input_norm.py` | `pixel_values`、`visual_dtype` | DSV4.1 | |
| `HpcRopeNorm` | `model_executor/layers/hpc/rope_norm.py` | `qkv`、`layer_name` |  | |
| `GemmaRMSNorm` | `model_executor/layers/layernorm.py` | `x`、`residual` |  | |
| `LayerNorm` | `model_executor/layers/layernorm.py` | `x` | GLM-5.3 | |
| `RMSNorm` | `model_executor/layers/layernorm.py` | `x`、`residual` | GLM-5.3、DSV4、DSV4.1、K3、Muse | |
| `RMSNormGated` | `model_executor/layers/layernorm.py` | `x`、`z` |  | |
| `ChunkGatedDeltaRule` | `model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` | `q`、`k`、`v`、`g` 等 13 个 |  | |
| `Mixer2RMSNormGated` | `model_executor/layers/mamba/mamba_mixer2.py` | `x`、`gate` |  | |
| `HCHeadOp` | `model_executor/layers/mhc.py` | 任意 | DSV4 | |
| `MHCFusedPostPreOp` | `model_executor/layers/mhc.py` | `x`、`residual`、`post_layer_mix`、`comb_res_mix` 等 16 个 | DSV4 | |
| `MHCPostOp` | `model_executor/layers/mhc.py` | `x`、`residual`、`post_layer_mix`、`comb_res_mix` | DSV4、DSV4.1 | |
| `MHCPreDelayedOp` | `model_executor/layers/mhc.py` | `residual`、`fn`、`hc_scale`、`hc_base` 等 17 个 | DSV4.1 | |
| `MHCPreOp` | `model_executor/layers/mhc.py` | `residual`、`fn`、`hc_scale`、`hc_base` 等 12 个 | DSV4 | |
| `MiniMaxText01RMSNormTP` | `model_executor/layers/minimax_rms_norm/rms_norm_tp.py` | 任意 |  | |
| `QuantFP8` | `model_executor/layers/quantization/input_quant_fp8.py` | `x`、`scale`、`scale_ub`、`use_triton` | GLM-5.3 | |
| `RocmSparseAttnIndexer` | `model_executor/layers/rocm_paged_mxfp4_indexer.py` | `hidden_states`、`q_quant`、`k`、`weights` | DSV4、DSV4.1 | |
| `BailingMRotaryEmbedding` | `model_executor/layers/rotary_embedding/bailing_mrope.py` | `positions`、`query`、`key`、`offsets` |  | |
| `RotaryEmbedding` | `model_executor/layers/rotary_embedding/base.py` | `positions`、`query`、`key` | GLM-5.3、DSV4、DSV4.1、Muse | |
| `RotaryEmbeddingBase` | `model_executor/layers/rotary_embedding/base.py` | 任意 |  | |
| `ApplyRotaryEmb` | `model_executor/layers/rotary_embedding/common.py` | `x`、`cos`、`sin` | GLM-5.3、K3 | |
| `DeepseekScalingRotaryEmbedding` | `model_executor/layers/rotary_embedding/deepseek_scaling_rope.py` | `positions`、`query`、`key`、`offsets` |  | |
| `DeepseekV4ScalingRotaryEmbedding` | `model_executor/layers/rotary_embedding/deepseek_scaling_rope.py` | `positions`、`query`、`key`、`offsets`、`inverse` |  | |
| `DynamicNTKAlphaRotaryEmbedding` | `model_executor/layers/rotary_embedding/dynamic_ntk_alpha_rope.py` | `positions`、`query`、`key` |  | |
| `DynamicNTKScalingRotaryEmbedding` | `model_executor/layers/rotary_embedding/dynamic_ntk_scaling_rope.py` | `positions`、`query`、`key` |  | |
| `Ernie4_5_VLRotaryEmbedding` | `model_executor/layers/rotary_embedding/ernie45_vl_rope.py` | `positions`、`query`、`key` |  | |
| `FourierRotaryEmbedding` | `model_executor/layers/rotary_embedding/fope.py` | `positions`、`query`、`key`、`offsets` |  | |
| `Gemma4RotaryEmbedding` | `model_executor/layers/rotary_embedding/gemma4_rope.py` | `positions`、`query`、`key` |  | |
| `LinearScalingRotaryEmbedding` | `model_executor/layers/rotary_embedding/linear_scaling_rope.py` | `positions`、`query`、`key` |  | |
| `Llama3RotaryEmbedding` | `model_executor/layers/rotary_embedding/llama3_rope.py` | `positions`、`query`、`key` |  | |
| `Llama4VisionRotaryEmbedding` | `model_executor/layers/rotary_embedding/llama4_vision_rope.py` | `query`、`key` |  | |
| `MRotaryEmbedding` | `model_executor/layers/rotary_embedding/mrope.py` | `positions`、`query`、`key`、`offsets` |  | |
| `NTKScalingRotaryEmbedding` | `model_executor/layers/rotary_embedding/ntk_scaling_rope.py` | `positions`、`query`、`key` |  | |
| `YaRNScalingRotaryEmbedding` | `model_executor/layers/rotary_embedding/yarn_scaling_rope.py` | `positions`、`query`、`key` |  | |
| `SparseAttnIndexer` | `model_executor/layers/sparse_attn_indexer.py` | `hidden_states`、`q_quant`、`k`、`weights` | GLM-5.3、DSV4、DSV4.1、K3 | |
| `FusedRMSNormGated` | `third_party/flash_linear_attention/ops/kda.py` | `x`、`g`、`residual`、`prenorm`、`residual_in_fp32` | K3 | |

## 2 `pluggable_layers/`：通用的层类，39 个

| 类 | 在 vLLM 的哪个文件 | `forward` 的参数 | 哪些重点模型用到 | AKLR |
|---|---|---|---|---|
| `SubstitutedRoutedExperts` | `model_executor/layers/fused_moe/expert_substitution.py` | 任意 |  | |
| `RoutedExperts` | `model_executor/layers/fused_moe/routed_experts.py` | 任意 | GLM-5.3、DSV4、DSV4.1、K3、Muse、M3 | |
| `AiterSharedRoutedFusedMoERouter` | `model_executor/layers/fused_moe/router/aiter_shared_routed_fused_moe_router.py` | 没有自己的 `forward` |  | |
| `BaseRouter` | `model_executor/layers/fused_moe/router/base_router.py` | 没有自己的 `forward` | Muse | |
| `CPURouter` | `model_executor/layers/fused_moe/router/cpu_router.py` | 没有自己的 `forward` |  | |
| `CustomRoutingRouter` | `model_executor/layers/fused_moe/router/custom_routing_router.py` | 没有自己的 `forward` |  | |
| `FusedMoERouter` | `model_executor/layers/fused_moe/router/fused_moe_router.py` | 没有自己的 `forward` | K3、Muse | |
| `FusedTopKBiasRouter` | `model_executor/layers/fused_moe/router/fused_topk_bias_router.py` | 没有自己的 `forward` |  | |
| `FusedTopKRouter` | `model_executor/layers/fused_moe/router/fused_topk_router.py` | 没有自己的 `forward` |  | |
| `GateLinear` | `model_executor/layers/fused_moe/router/gate_linear.py` | `x` | GLM-5.3、DSV4、DSV4.1、K3、Muse、M3 | `pluggable_layers/gate_linear/`，gfx942 有 2 个 kernel，接 64 行以内的 |
| `GroupedTopKRouter` | `model_executor/layers/fused_moe/router/grouped_topk_router.py` | 没有自己的 `forward` | GLM-5.3 | |
| `RoutingSimulatorRouter` | `model_executor/layers/fused_moe/router/routing_simulator_router.py` | 没有自己的 `forward` | K3、Muse | |
| `ZeroExpertRouter` | `model_executor/layers/fused_moe/router/zero_expert_router.py` | 没有自己的 `forward` | K3、Muse | |
| `MoERunner` | `model_executor/layers/fused_moe/runner/moe_runner.py` | `hidden_states`、`router_logits`、`input_ids`、`shared_experts_input` | GLM-5.3、K3、Muse | |
| `MoERunnerInterface` | `model_executor/layers/fused_moe/runner/moe_runner_interface.py` | `hidden_states`、`router_logits`、`input_ids`、`shared_experts_input` | K3、Muse | |
| `ColumnParallelLinear` | `model_executor/layers/linear.py` | `input_` | GLM-5.3、DSV4、DSV4.1、K3、Muse | |
| `DCPGroupColumnParallelLinear` | `model_executor/layers/linear.py` | `input_` |  | |
| `KimiK3MergedQKVGateLinear` | `model_executor/layers/linear.py` | `input_` | K3 | |
| `LinearBase` | `model_executor/layers/linear.py` | 没有自己的 `forward` | DSV4、DSV4.1、K3、Muse | |
| `MergedColumnParallelLinear` | `model_executor/layers/linear.py` | `input_` | GLM-5.3、DSV4、DSV4.1、K3、Muse、M3 | |
| `MinimaxM3QKVParallelLinearWithIndexer` | `model_executor/layers/linear.py` | `input_` | M3 | |
| `QKVParallelLinear` | `model_executor/layers/linear.py` | `input_` | DSV4.1、K3、Muse、M3 | |
| `ReplicatedLinear` | `model_executor/layers/linear.py` | `x` | GLM-5.3、DSV4、DSV4.1、K3、Muse、M3 | |
| `RowParallelLinear` | `model_executor/layers/linear.py` | `input_` | GLM-5.3、DSV4、DSV4.1、K3、Muse、M3 | |
| `StackedColumnParallelLinear` | `model_executor/layers/linear.py` | `input_` | DSV4、DSV4.1 | |
| `LogitsProcessor` | `model_executor/layers/logits_processor.py` | `lm_head`、`hidden_states`、`embedding_bias`、`skip_gather` | GLM-5.3、DSV4、DSV4.1、K3、Muse、M3 | |
| `GatedDeltaNetAttention` | `model_executor/layers/mamba/gdn/base.py` | 没有自己的 `forward` | K3 | |
| `KimiGatedDeltaNetAttention` | `model_executor/layers/mamba/gdn/kimi_gdn_linear_attn.py` | `hidden_states`、`positions` | K3 | |
| `_KimiGDNMergedColumnParallelLinear` | `model_executor/layers/mamba/gdn/kimi_gdn_linear_attn.py` | `input_` | K3 | |
| `OlmoHybridGatedDeltaNetAttention` | `model_executor/layers/mamba/gdn/olmo_gdn_linear_attn.py` | `hidden_states` |  | |
| `QwenGatedDeltaNetAttention` | `model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` | `hidden_states` |  | |
| `BailingMoELinearAttention` | `model_executor/layers/mamba/linear/bailing_linear_attn.py` | `hidden_states`、`output`、`positions` |  | |
| `LinearAttention` | `model_executor/layers/mamba/linear/base.py` | 没有自己的 `forward` |  | |
| `MambaMixer2` | `model_executor/layers/mamba/mamba_mixer2.py` | `hidden_states`、`mup_vector` |  | |
| `ShortConv` | `model_executor/layers/mamba/short_conv.py` | `hidden_states`、`output` |  | |
| `MultiHeadLatentAttentionWrapper` | `model_executor/layers/mla.py` | `positions`、`hidden_states`、`llama_4_scaling`、`skip_o_proj` | K3 | |
| `VitMropeSetup` | `model_executor/layers/rotary_embedding/mrope_vit_setup.py` | `inv_freq_t`、`inv_freq_h`、`inv_freq_w`、`grid_thw`、`spatial_merge_size` |  | |
| `ParallelLMHead` | `model_executor/layers/vocab_parallel_embedding.py` | `input_` | GLM-5.3、DSV4、DSV4.1、K3、Muse、M3 | |
| `VocabParallelEmbedding` | `model_executor/layers/vocab_parallel_embedding.py` | `input_` | GLM-5.3、DSV4、DSV4.1、K3、Muse、M3 | |

## 3 `models/`：重点模型

文件相对 `vllm/models/`。

| 模型 | 架构名 | ROCm 上的模型类 | vLLM 自带的 AMD mono | AKLR |
|---|---|---|---|---|
| GLM-5.2、GLM-5.3 | `GlmMoeDsaForCausalLM` | `DeepseekV32ForCausalLM`，`deepseek_v32/amd/model.py` | 没有 | `models/glm53/`，模型由我们的类来搭。MoE 是我们的块（TP 8、不开 EP、用 aiter 的 MoE 时）：权重 FP8 的，gfx942 有 1 个 kernel，1 到 16 个 token 时跑它；权重 MXFP4 的（gfx950），还没有 kernel。mono（`--monokernel`，gfx950，权重 FP8）：接 1 到 16 行的 decode 步，embedding 有 1 个 kernel，三种解码层各有 1 个 |
| DeepSeek-V4 Flash | `DeepseekV4ForCausalLM` | `DeepseekV4ForCausalLM`，`deepseek_v4/amd/model.py` | 有 | |
| DeepSeek-V4.1 Flash | `DeepseekV41ForCausalLM`（按名字推的，没核实） | `DeepseekV41ForCausalLM`，`deepseek_v41/amd/vl_model.py` | 有 | |
| Kimi-K3 | `KimiK3ForConditionalGeneration`，里面的文本模型是 `KimiLinearForCausalLM` | `KimiK3ForConditionalGeneration`，`kimi_k3/amd/model.py`；`KimiLinearForCausalLM`，`kimi_k3/amd/linear.py` | 有 | |
| Kimi-K3.1 | `KimiK31ForConditionalGeneration`，文本模型同上 | 和 Kimi-K3 是同一个类 | 有 | |
| Muse | `MuseSparkForConditionalGeneration` | `MuseSparkForConditionalGeneration`，`muse_spark/amd/multimodal.py` | 有 | |
| MiniMax-M3 | `MiniMaxM3SparseForCausalLM`、`MiniMaxM3SparseForConditionalGeneration` | 同名的两个类，`minimax_m3/amd/model.py` | 有 | |

草稿模型：

| 模型 | 草稿模型的架构名 | ROCm 上的类 | 被编译 |
|---|---|---|---|
| GLM-5.2、GLM-5.3 | `DeepseekV32MTPModel` | `DeepseekV32MTP`，`deepseek_v32/amd/mtp.py` | 否 |
| DeepSeek-V4 Flash | `DeepSeekV4MTPModel`、`DSparkDraftModel` | `DeepSeekV4MTP`，`deepseek_v4/amd/mtp.py`；`DSparkDeepseekV4ForCausalLM`，`deepseek_v4/amd/dspark.py` | 否 |
| DeepSeek-V4.1 Flash | `DSparkV41DraftModel` | `DSparkDeepseekV4ForCausalLM`，`deepseek_v41/amd/dspark.py` | 否 |
| Kimi-K3、Kimi-K3.1 | `KimiK3MTPModel` | `KimiK3MTP`，`kimi_k3/amd/mtp.py` | 否 |
| Muse | `MuseSparkDSparkModel` | `MuseSparkDSparkForCausalLM`，`muse_spark/amd/dspark.py` | 是 |
| MiniMax-M3 | `MiniMaxM3MTP`、`DSparkMiniMaxDraftModel` | `MiniMaxM3MTP`，`minimax_m3/amd/mtp.py`；`MiniMaxM3DSparkForCausalLM`，`minimax_m3/common/dspark.py` | MTP 否，DSpark 是 |

模型自己的类（别的模块只列了 GLM-5.3 的）：

| 模型 | 算子类 | 层类 | 别的模块，只能在 `models/` 里换 |
|---|---|---|---|
| GLM-5.2、GLM-5.3 | | `DeepSeekV2FusedQkvAProjLinear`，在老的 `model_executor/models/deepseek_v2.py` 里 | `DeepseekV32DecoderLayer`、`DeepseekV32MLAAttention`、`DeepseekV32ROCmIndexer`、`DeepseekV32ROCmIndexerCache`，在 `deepseek_v32/amd/` 里；`DeepseekV2MoE`、`DeepseekV2MLP`，在老的 `model_executor/models/deepseek_v2.py` 里 |
| DeepSeek-V4 Flash | | `DeepseekV4HeterogeneousSharedRoutedExperts`、`DeepseekV4GroupedWoA`、`DeepseekV4CompressorKVScoreLinear` | |
| DeepSeek-V4.1 Flash | `Gfx942SparseAttnIndexer` | 用 DeepSeek-V4 Flash 的那三个 | |
| Kimi-K3、Kimi-K3.1 | | `KimiK3DeltaAttention`、`ROCmLatentMoERunner`、`KimiRoutedInputLinear`、`KimiK3MultiHeadLatentAttentionWrapper` | |
| Muse | `MuseSparkUnquantizedFusedMoE` | `MuseMoERunner`、`MuseSparkRoutedExperts`、`MuseSparkQKVOGateParallelLinear`、`MuseSparkConsolidatedRoutedExperts`、`MuseSparkRouter`（没有自己的 `forward`） | |
| MiniMax-M3 | | | |
