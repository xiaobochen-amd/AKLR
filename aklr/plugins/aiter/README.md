# sglang、vLLM 用到的 aiter 算子

sglang `v0.5.23` 用到 97 个，vLLM `v0.34.0` 用到 117 个，两边都用 50 个，合起来 164 个（不含 sglang 的扩散模型部分）。aiter `a6c759b1` 的 plugin 能换其中 33 个，◐ 是只有部分参数能换。

优先级看[重点模型](../../../README.md)在 MI355X 上的默认配置（权重用模型自己的精度，KV cache FP8，TP8，vLLM 打开 aiter），只算引擎直接调用的算子：

- P0（59 个）：默认就会走到。“默认走到的重点模型”一列里，(s) 是只有 sglang 走到，(v) 是只有 vLLM 走到。
- P1（50 个）：要换配置才走到，比如打开某个开关、换后端、图像请求。
- P2（55 个）：重点模型都走不到。

Kimi-K3.1 在这两个版本的 sglang、vLLM 上都跑不起来，没有算进来。

| # | 优先级 | 类别 | 算子 | sglang | vLLM | aiter plugin | 默认走到的重点模型 | AKLR support |
|---|---|---|---|---|---|---|---|---|
| 1 | P0 | 注意力 MHA / 分页 | `flash_attn_varlen_func`（CK） | ✓ | ✓ | ✓ | GLM-5.2、GLM-5.3、Kimi-K3(v) |  |
| 2 | P0 | 注意力 MHA / 分页 | Triton `unified_attention` | ✓ | ✓ |  | Muse(s) |  |
| 3 | P0 | MLA | `mla_decode_fwd` | ✓ | ✓ | ✓ | GLM-5.2(v)、GLM-5.3(v)、Kimi-K3(v) |  |
| 4 | P0 | MLA | `mla_prefill_ps_asm_fwd` | ✓ | ✓ | ✓ | Kimi-K3(v) |  |
| 5 | P0 | MLA | `mla_reduce_v1` | ✓ | ✓ | ✓ | Kimi-K3(v) |  |
| 6 | P0 | MLA | `get_mla_metadata_v1` | ✓ | ✓ |  | GLM-5.2(v)、GLM-5.3(v)、Kimi-K3(v) |  |
| 7 | P0 | MLA | `get_ps_metadata_v1` | ✓ | ✓ |  | Kimi-K3(v) |  |
| 8 | P0 | MLA | `gather_kv_b_proj` |  | ✓ |  | Kimi-K3(v) |  |
| 9 | P0 | MLA | `fused_mla_prefill_qkv_fp8` |  | ✓ |  | Kimi-K3(v) |  |
| 10 | P0 | 稀疏 / indexer | `deepgemm_fp8_paged_mqa_logits` | ✓ | ✓ | ✓ | GLM-5.2、GLM-5.3、DeepSeek-V4 Flash(s)、DeepSeek-V4.1 Flash(v) |  |
| 11 | P0 | 稀疏 / indexer | `top_k_per_row_decode` |  | ✓ | ✓ | GLM-5.2(v)、GLM-5.3(v)、DeepSeek-V4 Flash(v)、DeepSeek-V4.1 Flash(v) |  |
| 12 | P0 | 稀疏 / indexer | `pa_sparse_prefill_opus` | ✓ | ✓ |  | DeepSeek-V4 Flash(v)、DeepSeek-V4.1 Flash(v) |  |
| 13 | P0 | 稀疏 / indexer | `fp8_mqa_logits` | ✓ | ✓ |  | GLM-5.2、GLM-5.3、DeepSeek-V4 Flash(v)、DeepSeek-V4.1 Flash(v) |  |
| 14 | P0 | 稀疏 / indexer | `pa_decode_sparse` | ✓ |  |  | DeepSeek-V4 Flash(s)、DeepSeek-V4.1 Flash(s) |  |
| 15 | P0 | 稀疏 / indexer | `flydsl_pa_mqa_logits_fp4` | ✓ |  |  | DeepSeek-V4.1 Flash(s) |  |
| 16 | P0 | 稀疏 / indexer | `flydsl_pa_mqa_logits_fp4_prefill` | ✓ |  |  | DeepSeek-V4.1 Flash(s) |  |
| 17 | P0 | 稀疏 / indexer | `top_k_per_row_prefill` |  | ✓ |  | GLM-5.2(v)、GLM-5.3(v)、DeepSeek-V4 Flash(v)、DeepSeek-V4.1 Flash(v) |  |
| 18 | P0 | KV 写入 / RoPE / QK norm | `indexer_k_quant_and_cache` | ✓ |  |  | GLM-5.2(s)、GLM-5.3(s) |  |
| 19 | P0 | KV 写入 / RoPE / QK norm | `cp_gather_indexer_k_quant_cache` | ✓ |  |  | GLM-5.2(s)、GLM-5.3(s) |  |
| 20 | P0 | KV 写入 / RoPE / QK norm | `fused_qk_rope_cat_and_cache_mla` | ✓ |  |  | GLM-5.2(s)、GLM-5.3(s) |  |
| 21 | P0 | KV 写入 / RoPE / QK norm | `fused_fp8_bmm_rope_cat_and_cache_mla` | ✓ |  |  | GLM-5.2(s)、GLM-5.3(s) |  |
| 22 | P0 | KV 写入 / RoPE / QK norm | `get_rope` | ✓ |  |  | GLM-5.2(s)、GLM-5.3(s) |  |
| 23 | P0 | KV 写入 / RoPE / QK norm | `fused_qk_rmsnorm` | ✓ |  |  | GLM-5.2(s)、Kimi-K3(s) |  |
| 24 | P0 | KV 写入 / RoPE / QK norm | `fused_qk_rope_concat_and_cache_mla` |  | ✓ |  | Kimi-K3(v) |  |
| 25 | P0 | 线性注意力 | `fused_recurrent_kda_packed_decode` |  | ✓ | ✓ | Kimi-K3(v) |  |
| 26 | P0 | 线性注意力 | `causal_conv1d_split_qkv_triton_tile_fn` |  | ✓ | ✓ | Kimi-K3(v) |  |
| 27 | P0 | 线性注意力 | `chunk_kda` |  | ✓ |  | Kimi-K3(v) |  |
| 28 | P0 | MoE | `fused_moe` | ✓ | ✓ | ◐ | GLM-5.2、GLM-5.3、DeepSeek-V4 Flash、DeepSeek-V4.1 Flash、Kimi-K3、MiniMax-M3(v) |  |
| 29 | P0 | MoE | `biased_grouped_topk` | ✓ | ✓ | ✓ | GLM-5.2、GLM-5.3、Kimi-K3、MiniMax-M3(v) |  |
| 30 | P0 | MoE | `topk_gating` | ✓ | ✓ | ✓ | DeepSeek-V4 Flash(s)、DeepSeek-V4.1 Flash(s) |  |
| 31 | P0 | MoE | `_moe_sorting_impl` | ✓ |  |  | GLM-5.2(s)、GLM-5.3(s)、DeepSeek-V4 Flash(s)、DeepSeek-V4.1 Flash(s)、Kimi-K3(s) |  |
| 32 | P0 | MoE | `fused_dynamic_mxfp8_quant_moe_sort` | ✓ |  |  | DeepSeek-V4 Flash(s)、DeepSeek-V4.1 Flash(s) |  |
| 33 | P0 | MoE | `moe_sum` | ✓ |  |  | MiniMax-M3(s) |  |
| 34 | P0 | GEMM | `tgemm.mm` | ✓ | ✓ | ✓ | GLM-5.2、GLM-5.3、DeepSeek-V4 Flash、DeepSeek-V4.1 Flash、Kimi-K3、Muse、MiniMax-M3 |  |
| 35 | P0 | GEMM | Triton `gemm_a16w16` | ✓ | ✓ | ◐ | GLM-5.2(s)、Kimi-K3、Muse(s)、MiniMax-M3(s) |  |
| 36 | P0 | GEMM | `gemm_a8w8_blockscale` | ✓ | ✓ | ✓ | GLM-5.3(v)、DeepSeek-V4 Flash(v) |  |
| 37 | P0 | GEMM | `gemm_a8w8_blockscale_bpreshuffle` | ✓ | ✓ | ✓ | GLM-5.3(s)、DeepSeek-V4 Flash |  |
| 38 | P0 | GEMM | Triton `gemm_a8w8_blockscale` | ✓ | ✓ | ✓ | DeepSeek-V4 Flash(v) |  |
| 39 | P0 | GEMM | `batched_gemm_a8w8_mxscale` | ✓ | ✓ | ✓ | DeepSeek-V4 Flash(s) |  |
| 40 | P0 | GEMM | `batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant` | ✓ | ✓ |  | GLM-5.2(s)、GLM-5.3(s) |  |
| 41 | P0 | Norm / 融合 | `rmsnorm2d_fwd_with_add` | ✓ | ✓ | ✓ | GLM-5.2、GLM-5.3 |  |
| 42 | P0 | Norm / 融合 | `mhc_pre` | ✓ | ✓ | ✓ | DeepSeek-V4 Flash |  |
| 43 | P0 | Norm / 融合 | `mhc_post` | ✓ | ✓ | ✓ | DeepSeek-V4 Flash、DeepSeek-V4.1 Flash |  |
| 44 | P0 | Norm / 融合 | `mhc_fused_post_pre` | ✓ | ✓ | ◐ | DeepSeek-V4 Flash |  |
| 45 | P0 | Norm / 融合 | `rmsnorm2d_fwd` | ✓ |  | ✓ | GLM-5.2(s)、DeepSeek-V4 Flash(s)、DeepSeek-V4.1 Flash(s)、Kimi-K3(s) |  |
| 46 | P0 | Norm / 融合 | `rms_norm` |  | ✓ | ✓ | GLM-5.2(v)、GLM-5.3(v)、DeepSeek-V4 Flash(v)、DeepSeek-V4.1 Flash(v)、Kimi-K3(v) |  |
| 47 | P0 | Norm / 融合 | `fused_rms_fp8_group_quant` | ✓ | ✓ |  | GLM-5.3(s)、DeepSeek-V4 Flash(s) |  |
| 48 | P0 | Norm / 融合 | `layernorm2d_fwd` | ✓ |  |  | GLM-5.2(s)、GLM-5.3(s) |  |
| 49 | P0 | Norm / 融合 | `fused_flatten_fp8_group_quant` | ✓ |  |  | GLM-5.3(s) |  |
| 50 | P0 | Norm / 融合 | `_fused_qk_rmsnorm` |  | ✓ |  | Kimi-K3(v) |  |
| 51 | P0 | Norm / 融合 | `fused_qk_rmsnorm_group_quant` |  | ✓ |  | DeepSeek-V4 Flash(v) |  |
| 52 | P0 | Norm / 融合 | `mhc_fused_post_pre_delayed_rmsnorm` |  | ✓ |  | DeepSeek-V4.1 Flash(v) |  |
| 53 | P0 | 量化 | `get_hip_quant` | ✓ | ✓ | ◐ | GLM-5.3、DeepSeek-V4 Flash |  |
| 54 | P0 | 量化 | `static_per_tensor_quant` | ✓ | ✓ |  | Muse(s) |  |
| 55 | P0 | 激活 | `fused_clamp_act_mul` | ✓ | ✓ |  | DeepSeek-V4 Flash(s) |  |
| 56 | P0 | 激活 | `fused_sigmoid_mul` |  | ✓ |  | Kimi-K3(v) |  |
| 57 | P0 | 采样 | `greedy_sample` | ✓ |  |  | GLM-5.2(s)、GLM-5.3(s)、DeepSeek-V4 Flash(s)、DeepSeek-V4.1 Flash(s)、Kimi-K3(s)、Muse(s)、MiniMax-M3(s) |  |
| 58 | P0 | 通信 | `CustomAllreduce` | ✓ | ✓ |  | GLM-5.2、GLM-5.3、DeepSeek-V4 Flash、DeepSeek-V4.1 Flash、Kimi-K3、Muse、MiniMax-M3(v) |  |
| 59 | P0 | 其它 | 权重重排（shuffle 系列） | ✓ | ✓ |  | GLM-5.2、GLM-5.3、DeepSeek-V4 Flash、DeepSeek-V4.1 Flash、Kimi-K3、MiniMax-M3(v) |  |
| 60 | P1 | 注意力 MHA / 分页 | `flash_attn_varlen_fp8_pertensor_func` | ✓ | ✓ |  |  |  |
| 61 | P1 | 注意力 MHA / 分页 | `pa_decode_gluon` | ✓ | ✓ |  |  |  |
| 62 | P1 | 注意力 MHA / 分页 | `mha_batch_prefill_func` | ✓ |  |  |  |  |
| 63 | P1 | 注意力 MHA / 分页 | `paged_attention_ragged` | ✓ |  |  |  |  |
| 64 | P1 | 注意力 MHA / 分页 | `flash_attn_with_kvcache` |  | ✓ |  |  |  |
| 65 | P1 | 注意力 MHA / 分页 | `torch.ops.aiter.paged_attention_v1` |  | ✓ |  |  |  |
| 66 | P1 | 注意力 MHA / 分页 | `paged_attention_common` |  | ✓ |  |  |  |
| 67 | P1 | MLA | `mla_gluon` | ✓ | ✓ | ◐ |  |  |
| 68 | P1 | MLA | Triton `mla_decode_fwd` |  | ✓ |  |  |  |
| 69 | P1 | 稀疏 / indexer | `mla_decode_fwd_v4_nm` | ✓ |  | ✓ |  |  |
| 70 | P1 | 稀疏 / indexer | `pa_sparse_prefill_fp8_opus` | ✓ |  |  |  |  |
| 71 | P1 | 稀疏 / indexer | `flydsl_mla_decode_fwd_v4_nm` | ✓ |  |  |  |  |
| 72 | P1 | 稀疏 / indexer | `flydsl_mla_v4_decode_fused` | ✓ |  |  |  |  |
| 73 | P1 | 稀疏 / indexer | `rope_rotate_activation` | ✓ |  |  |  |  |
| 74 | P1 | 稀疏 / indexer | `sparse_mla_fwd` |  | ✓ |  |  |  |
| 75 | P1 | 稀疏 / indexer | `pa_prefill_sparse` |  | ✓ |  |  |  |
| 76 | P1 | 稀疏 / indexer | `flydsl_fp8_mqa_logits` |  | ✓ |  |  |  |
| 77 | P1 | 稀疏 / indexer | `pa_mqa_logits_mxfp4` |  | ✓ |  |  |  |
| 78 | P1 | 稀疏 / indexer | `pa_sparse_block_score_decode` |  | ✓ |  |  |  |
| 79 | P1 | 稀疏 / indexer | `pa_sparse_block_score_prefill` |  | ✓ |  |  |  |
| 80 | P1 | 稀疏 / indexer | `pa_sparse_block_topk` |  | ✓ |  |  |  |
| 81 | P1 | 稀疏 / indexer | `pa_sparse_block_topk_cp` |  | ✓ |  |  |  |
| 82 | P1 | KV 写入 / RoPE / QK norm | `fused_qknorm_idxrqknorm` | ✓ | ✓ |  |  |  |
| 83 | P1 | KV 写入 / RoPE / QK norm | `indexer_qk_rope_quant_and_cache` | ✓ |  |  |  |  |
| 84 | P1 | KV 写入 / RoPE / QK norm | `rmsnorm_rope_rotate_activation_fp4quant_kvcache` | ✓ |  |  |  |  |
| 85 | P1 | KV 写入 / RoPE / QK norm | `fused_qk_norm_rope_group_quant` | ✓ |  |  |  |  |
| 86 | P1 | KV 写入 / RoPE / QK norm | `k_norm_rope_mxfp4_cache` |  | ✓ |  |  |  |
| 87 | P1 | KV 写入 / RoPE / QK norm | `q_rope_mxfp4_quant` |  | ✓ |  |  |  |
| 88 | P1 | KV 写入 / RoPE / QK norm | `reshape_and_cache` |  | ✓ |  |  |  |
| 89 | P1 | 线性注意力 | `fused_recurrent_kda` |  | ✓ | ✓ |  |  |
| 90 | P1 | 线性注意力 | `kimi_k3_kda_decode` | ✓ |  |  |  |  |
| 91 | P1 | MoE | `MegaMoEV2` | ✓ | ✓ |  |  |  |
| 92 | P1 | MoE | Triton `routing` | ✓ | ✓ |  |  |  |
| 93 | P1 | MoE | `flydsl_a16w4_gemm1/2` |  | ✓ |  |  |  |
| 94 | P1 | MoE | `moe_gemm_a16w4` |  | ✓ |  |  |  |
| 95 | P1 | MoE | `routing_from_hash` |  | ✓ |  |  |  |
| 96 | P1 | GEMM | `batched_gemm_bf16` | ✓ |  |  |  |  |
| 97 | P1 | GEMM | `wvSpltK` | ✓ |  |  |  |  |
| 98 | P1 | GEMM | `batched_gemm_a16wfp4` |  | ✓ |  |  |  |
| 99 | P1 | Norm / 融合 | Triton `mhc_post_pre` | ✓ |  |  |  |  |
| 100 | P1 | Norm / 融合 | `mhc_pre_big_fuse` |  | ✓ |  |  |  |
| 101 | P1 | Norm / 融合 | `mhc_pre_gemm_sqrsum` |  | ✓ |  |  |  |
| 102 | P1 | Norm / 融合 | `mhc_fused_post_pre_gemm_sqrsum` |  | ✓ |  |  |  |
| 103 | P1 | 量化 | `inverse_rope_group_quant` | ✓ | ✓ | ✓ |  |  |
| 104 | P1 | 量化 | `per_group_quant_hip` | ✓ |  | ✓ |  |  |
| 105 | P1 | 量化 | `pertoken_quant` |  | ✓ | ✓ |  |  |
| 106 | P1 | 量化 | `dynamic_mxfp4_quant` | ✓ | ✓ |  |  |  |
| 107 | P1 | 激活 | `silu_and_mul` | ✓ |  |  |  |  |
| 108 | P1 | 通信 | `QuickAllReduceInt4` |  | ✓ |  |  |  |
| 109 | P1 | 其它 | Triton `conv2d` | ✓ |  |  |  |  |
| 110 | P2 | 注意力 MHA / 分页 | `pa_fwd_asm` |  | ✓ | ✓ |  |  |
| 111 | P2 | 注意力 MHA / 分页 | Triton `flash_attn_varlen_func` |  | ✓ |  |  |  |
| 112 | P2 | MLA | `mla_prefill_fwd` | ✓ |  |  |  |  |
| 113 | P2 | MLA | `flydsl_flash_attn_fp8_func` |  | ✓ |  |  |  |
| 114 | P2 | 稀疏 / indexer | `mla_decode_fwd_v4_nm_ps` | ✓ |  | ✓ |  |  |
| 115 | P2 | KV 写入 / RoPE / QK norm | `fused_qk_norm_rope_cache_pts_quant_shuffle` | ✓ | ✓ |  |  |  |
| 116 | P2 | KV 写入 / RoPE / QK norm | `fused_qk_norm_mrope_3d_cache_pts_quant_shuffle` | ✓ | ✓ |  |  |  |
| 117 | P2 | KV 写入 / RoPE / QK norm | `fused_qk_rope_cat` | ✓ |  |  |  |  |
| 118 | P2 | KV 写入 / RoPE / QK norm | `fused_attention_qk_norm_rope` | ✓ |  |  |  |  |
| 119 | P2 | KV 写入 / RoPE / QK norm | `rope_cached_thd_positions_offsets_2c_fwd_inplace` |  | ✓ |  |  |  |
| 120 | P2 | KV 写入 / RoPE / QK norm | `fused_qk_rope_reshape_and_cache` |  | ✓ |  |  |  |
| 121 | P2 | KV 写入 / RoPE / QK norm | `fused_qkv_split_qk_norm_rope_cache` |  | ✓ |  |  |  |
| 122 | P2 | 线性注意力 | `chunk_gated_delta_rule_opt_vk` |  | ✓ |  |  |  |
| 123 | P2 | 线性注意力 | `fused_reshape_causal_conv1d_update_single_token` |  | ✓ |  |  |  |
| 124 | P2 | 线性注意力 | `fused_rearrange_sigmoid_gated_delta_rule` |  | ✓ |  |  |  |
| 125 | P2 | MoE | `fused_topk` | ✓ | ✓ |  |  |  |
| 126 | P2 | MoE | Triton `moe_gemm_a8w4` | ✓ | ✓ |  |  |  |
| 127 | P2 | MoE | `downcast_to_static_fp8` | ✓ | ✓ |  |  |  |
| 128 | P2 | MoE | `asm_moe_tkw1` |  | ✓ |  |  |  |
| 129 | P2 | MoE | `topk_softmax` |  | ✓ |  |  |  |
| 130 | P2 | MoE | `grouped_topk` |  | ✓ |  |  |  |
| 131 | P2 | MoE | `moe_sorting` |  | ✓ |  |  |  |
| 132 | P2 | MoE | `moe_gemm_a4w4` |  | ✓ |  |  |  |
| 133 | P2 | GEMM | `gemm_a8w8_bpreshuffle` | ✓ | ✓ | ✓ |  |  |
| 134 | P2 | GEMM | `gemm_a4w4` | ✓ | ✓ |  |  |  |
| 135 | P2 | GEMM | Triton `gemm_afp4wfp4` | ✓ | ✓ |  |  |  |
| 136 | P2 | GEMM | `gemm_afp4wfp4_pre_quant` | ✓ |  |  |  |  |
| 137 | P2 | GEMM | `fused_gemm_afp4wfp4_split_cat` | ✓ |  |  |  |  |
| 138 | P2 | GEMM | `batched_gemm_afp4wfp4_pre_quant` | ✓ |  |  |  |  |
| 139 | P2 | GEMM | `gemm_a8w8_CK` |  | ✓ |  |  |  |
| 140 | P2 | GEMM | `hipb_mm` |  | ✓ |  |  |  |
| 141 | P2 | GEMM | Triton `gemm_a8w8_blockscale_preshuffle` |  | ✓ |  |  |  |
| 142 | P2 | GEMM | `gemm_a8wfp4` |  | ✓ |  |  |  |
| 143 | P2 | GEMM | `gemm_afp4wfp4_preshuffle` |  | ✓ |  |  |  |
| 144 | P2 | Norm / 融合 | `fused_add_rmsnorm_pad` | ✓ | ✓ |  |  |  |
| 145 | P2 | Norm / 融合 | Triton `rms_norm` | ✓ |  |  |  |  |
| 146 | P2 | Norm / 融合 | Triton `rmsnorm2d_fwd_with_add` | ✓ |  |  |  |  |
| 147 | P2 | Norm / 融合 | `add_rmsnorm_quant` | ✓ |  |  |  |  |
| 148 | P2 | Norm / 融合 | `rmsnorm_quant` | ✓ |  |  |  |  |
| 149 | P2 | Norm / 融合 | `fused_rms_mxfp4_quant` | ✓ |  |  |  |  |
| 150 | P2 | Norm / 融合 | `fused_flatten_mxfp4_quant` | ✓ |  |  |  |  |
| 151 | P2 | Norm / 融合 | `rmsnorm2d_fwd_with_dynamicquant` |  | ✓ |  |  |  |
| 152 | P2 | Norm / 融合 | `rmsnorm2d_fwd_with_add_dynamicquant` |  | ✓ |  |  |  |
| 153 | P2 | Norm / 融合 | `fused_rms_fp8_per_tensor_static_quant` |  | ✓ |  |  |  |
| 154 | P2 | Norm / 融合 | `fused_rms_gated_fp8_group_quant` |  | ✓ |  |  |  |
| 155 | P2 | Norm / 融合 | `fused_qk_rmsnorm_per_token_quant` |  | ✓ |  |  |  |
| 156 | P2 | Norm / 融合 | `fused_rmsnorm_add_rmsnorm` |  | ✓ |  |  |  |
| 157 | P2 | 量化 | `per_1x32_f4_quant_hip` | ✓ | ✓ |  |  |  |
| 158 | P2 | 量化 | `dynamic_per_tensor_quant` | ✓ | ✓ |  |  |  |
| 159 | P2 | 量化 | `dynamic_per_token_scaled_quant` | ✓ | ✓ |  |  |  |
| 160 | P2 | 量化 | `per_token_quant_hip` | ✓ |  |  |  |  |
| 161 | P2 | 量化 | `act_mul_and_fp8_group_quant` |  | ✓ |  |  |  |
| 162 | P2 | 量化 | `dynamic_mxfp8_quant` |  | ✓ |  |  |  |
| 163 | P2 | 量化 | `per_1x32_i4_quant` |  | ✓ |  |  |  |
| 164 | P2 | 通信 | `qr_all_reduce_rmsnorm` |  | ✓ |  |  |  |
