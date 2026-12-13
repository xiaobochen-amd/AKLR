# aiter plugin 的清单

这份清单可以随时增删。怎么接、规则是什么，见 [README.md](README.md)。SGLang `1.0.0` 和 vLLM `0.35.0` 用到的 aiter 算子，215 个，aiter 的 plugin 能换其中 45 个。

- **SGLang、vLLM**：这个引擎用到。
- **aiter plugin**：✓ 是每次调用都能换，◐ 是只有一部分调用能换，空着是不能换。后面是它在 aiter plugin 里的 op 名和版本。
- **哪些重点模型调到**：`(s)` 是只在 SGLang 上调到，`(v)` 是只在 vLLM 上调到，不带括号是两边都调到。SGLang 上只查了 aiter plugin 能换的算子，其余的空着不代表没调到。
- **AKLR**：接了就填。

| # | 类别 | 算子 | 在 aiter 的哪个文件 | SGLang | vLLM | aiter plugin | 哪些重点模型调到 | AKLR |
|---|---|---|---|---|---|---|---|---|
| 1 | 注意力 MHA / 分页 | `flash_attn_varlen_func` | `ops/mha.py` | ✓ | ✓ | ✓ `flash_attn_varlen@1` | GLM-5.3 |  |
| 2 | 注意力 MHA / 分页 | `pa_fwd_asm` | `ops/attention.py` |  | ✓ | ◐ `pa_fwd@2` |  |  |
| 3 | 注意力 MHA / 分页 | `paged_attention_common` | `ops/attention.py` |  | ✓ | ◐ `pa_fwd@2` |  |  |
| 4 | 注意力 MHA / 分页 | `flash_attn_varlen_fp8_pertensor_func` | `ops/mha.py` | ✓ | ✓ |  |  |  |
| 5 | 注意力 MHA / 分页 | `flash_attn_varlen_func` | `ops/triton/attention/mha.py` |  | ✓ |  |  |  |
| 6 | 注意力 MHA / 分页 | `flash_attn_with_kvcache` | `ops/triton/attention/mha_v3.py` |  | ✓ |  |  |  |
| 7 | 注意力 MHA / 分页 | `flydsl_flash_attn_fp8_func` | `ops/flydsl/kernels/flash_attn_func_fp8_gfx950.py` |  | ✓ |  |  |  |
| 8 | 注意力 MHA / 分页 | `fused_attention_qk_norm_rope` | `ops/triton/attention/fused_attention_qk_norm_rope.py` | ✓ |  |  |  |  |
| 9 | 注意力 MHA / 分页 | `mha_batch_prefill_func` | `ops/mha.py` | ✓ |  |  |  |  |
| 10 | 注意力 MHA / 分页 | `mha_varlen_fwd` | `ops/mha.py` |  | ✓ |  |  |  |
| 11 | 注意力 MHA / 分页 | `pa_decode_gluon` | `ops/triton/gluon/pa_decode_gluon.py` | ✓ | ✓ |  |  |  |
| 12 | 注意力 MHA / 分页 | `paged_attention_ragged` | `ops/attention.py` | ✓ |  |  |  |  |
| 13 | 注意力 MHA / 分页 | `torch.ops.aiter.paged_attention_v1` |  |  | ✓ |  |  |  |
| 14 | 注意力 MHA / 分页 | `unified_attention` | `ops/triton/attention/unified_attention.py` | ✓ | ✓ |  |  |  |
| 15 | MLA | `mla_decode_fwd` | `mla.py` | ✓ | ✓ | ✓ `mla_decode_fwd@1` | GLM-5.3(v) | `mla/`，gfx950 有 1 个 kernel |
| 16 | MLA | `mla_reduce_v1` | `ops/attention.py` | ✓ | ✓ | ✓ `mla_reduce@1` | GLM-5.3(v) |  |
| 17 | MLA | `get_mla_metadata_v1` | `ops/attention.py` | ✓ | ✓ |  | GLM-5.3(v) |  |
| 18 | MLA | `mla_decode_fwd_v4_nm` | `mla.py` | ✓ |  | ✓ `mla_decode_fwd_v4_nm@1` |  |  |
| 19 | MLA | `mla_decode_fwd_v4_nm_ps` | `mla.py` | ✓ |  | ✓ `mla_decode_fwd_v4_nm_ps@1` |  |  |
| 20 | MLA | `mla_gluon` | `ops/triton/gluon/mla_gluon.py` | ✓ | ✓ | ◐ `mla_paged_decode@1` |  |  |
| 21 | MLA | `mla_prefill_ps_asm_fwd` | `ops/attention.py` | ✓ | ✓ | ✓ `mla_prefill_ps@1` |  |  |
| 22 | MLA | `fused_bf16_bmm_cat_quant_pad_mla` | `ops/triton/fusions/fused_bf16_bmm_cat_quant_pad_mla.py` |  | ✓ |  |  |  |
| 23 | MLA | `fused_mla_prefill_qkv_fp8` | `ops/triton/fusions/fused_mla_prefill_qkv_fp8.py` |  | ✓ |  |  |  |
| 24 | MLA | `gather_kv_b_proj` | `ops/triton/gather_kv_b_proj.py` |  | ✓ |  |  |  |
| 25 | MLA | `get_ps_metadata_v1` | `ops/attention.py` | ✓ | ✓ |  |  |  |
| 26 | MLA | `mla_decode_fwd` | `ops/triton/attention/mla.py` | ✓ | ✓ |  |  |  |
| 27 | MLA | `mla_prefill_fwd` | `mla.py` | ✓ |  |  |  |  |
| 28 | 稀疏 / indexer | `deepgemm_fp8_paged_mqa_logits` | `ops/triton/attention/pa_mqa_logits.py` | ✓ | ✓ | ✓ `fp8_paged_mqa_logits@1` | GLM-5.3 |  |
| 29 | 稀疏 / indexer | `flydsl_fp8_mqa_logits` | `ops/flydsl/fp8_mqa_logits_kernels.py` | ✓ | ✓ |  | GLM-5.3(v) |  |
| 30 | 稀疏 / indexer | `pa_prefill_sparse` | `ops/triton/attention/pa_prefill_sparse.py` | ✓ | ✓ | ◐ `mla_paged_decode@1` |  |  |
| 31 | 稀疏 / indexer | `pa_sparse_prefill_fp8_opus` | `ops/pa_sparse_prefill_opus.py` | ✓ |  | ◐ `mla_sparse_prefill_v4@1` |  |  |
| 32 | 稀疏 / indexer | `pa_sparse_prefill_opus` | `ops/pa_sparse_prefill_opus.py` | ✓ | ✓ | ◐ `mla_sparse_prefill@2` |  |  |
| 33 | 稀疏 / indexer | `top_k_per_row_decode` | `ops/topk.py` |  | ✓ | ✓ `top_k_per_row_decode@1` |  |  |
| 34 | 稀疏 / indexer | `deepgemm_fp8_paged_mqa_logits_persistent_schedule` | `ops/triton/attention/pa_mqa_logits.py` | ✓ |  |  |  |  |
| 35 | 稀疏 / indexer | `deepgemm_fp8_paged_mqa_logits_stage1` | `ops/triton/attention/pa_mqa_logits.py` |  | ✓ |  |  |  |
| 36 | 稀疏 / indexer | `flydsl_pa_mqa_logits_fp4` | `ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4.py` | ✓ |  |  |  |  |
| 37 | 稀疏 / indexer | `flydsl_pa_mqa_logits_fp4_prefill` | `ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4_prefill.py` | ✓ | ✓ |  |  |  |
| 38 | 稀疏 / indexer | `flydsl_pa_mqa_logits_fp4_rowgroup` | `ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4_rowgroup.py` | ✓ | ✓ |  |  |  |
| 39 | 稀疏 / indexer | `fp8_mqa_logits` | `ops/triton/attention/fp8_mqa_logits.py` | ✓ | ✓ |  |  |  |
| 40 | 稀疏 / indexer | `pa_decode_sparse` | `ops/triton/attention/pa_decode_sparse.py` | ✓ |  |  |  |  |
| 41 | 稀疏 / indexer | `pa_sparse_block_score_decode` | `ops/msa_attention.py` |  | ✓ |  |  |  |
| 42 | 稀疏 / indexer | `pa_sparse_block_score_prefill` | `ops/msa_attention.py` |  | ✓ |  |  |  |
| 43 | 稀疏 / indexer | `pa_sparse_block_topk` | `ops/msa_attention.py` |  | ✓ |  |  |  |
| 44 | 稀疏 / indexer | `pa_sparse_block_topk_cp` | `ops/msa_attention.py` |  | ✓ |  |  |  |
| 45 | 稀疏 / indexer | `sparse_mla_fwd` | `ops/triton/attention/sparse_mla.py` |  | ✓ |  |  |  |
| 46 | 稀疏 / indexer | `top_k_per_row_prefill` | `ops/topk.py` |  | ✓ |  |  |  |
| 47 | KV 写入 / RoPE / QK norm | `inverse_rope_group_quant` | `ops/inverse_rope_group_quant.py` | ✓ | ✓ | ◐ `inverse_rope_group_quant@2` |  |  |
| 48 | KV 写入 / RoPE / QK norm | `cp_gather_indexer_k_quant_cache` | `ops/cache.py` | ✓ |  |  |  |  |
| 49 | KV 写入 / RoPE / QK norm | `fused_fp8_bmm_rope_cat_and_cache_mla` | `ops/triton/fusions/fused_bmm_rope_kv_cache.py` | ✓ |  |  |  |  |
| 50 | KV 写入 / RoPE / QK norm | `fused_qk_norm_mrope_3d_cache_pts_quant_shuffle` | `ops/fused_qk_norm_mrope_cache_quant.py` | ✓ | ✓ |  |  |  |
| 51 | KV 写入 / RoPE / QK norm | `fused_qk_norm_rope_cache_pts_quant_shuffle` | `ops/fused_qk_norm_rope_cache_quant.py` | ✓ | ✓ |  |  |  |
| 52 | KV 写入 / RoPE / QK norm | `fused_qk_norm_rope_group_quant` | `ops/fused_qk_norm_rope_cache_quant.py` | ✓ |  |  |  |  |
| 53 | KV 写入 / RoPE / QK norm | `_fused_qk_rmsnorm` | `ops/fused_qk_norm_rope_cache_quant.py` |  | ✓ |  |  |  |
| 54 | KV 写入 / RoPE / QK norm | `fused_qk_rmsnorm` | `ops/fused_qk_rmsnorm_group_quant.py` | ✓ |  |  |  |  |
| 55 | KV 写入 / RoPE / QK norm | `fused_qk_rmsnorm_group_quant` | `ops/fused_qk_rmsnorm_group_quant.py` |  | ✓ |  |  |  |
| 56 | KV 写入 / RoPE / QK norm | `fused_qk_rmsnorm_per_token_quant` | `ops/fused_qk_rmsnorm_group_quant.py` |  | ✓ |  |  |  |
| 57 | KV 写入 / RoPE / QK norm | `fused_qk_rope_cat` | `ops/triton/fusions/fused_qk_concat.py` | ✓ |  |  |  |  |
| 58 | KV 写入 / RoPE / QK norm | `fused_qk_rope_cat_and_cache_mla` | `ops/triton/fusions/fused_kv_cache.py` | ✓ |  |  |  |  |
| 59 | KV 写入 / RoPE / QK norm | `fused_qk_rope_concat_and_cache_mla` | `ops/cache.py` |  | ✓ |  |  |  |
| 60 | KV 写入 / RoPE / QK norm | `fused_qk_rope_reshape_and_cache` | `ops/triton/fusions/fused_kv_cache.py` |  | ✓ |  |  |  |
| 61 | KV 写入 / RoPE / QK norm | `fused_qknorm_idxrqknorm` | `ops/fused_qknorm_idxrqknorm.py` | ✓ | ✓ |  |  |  |
| 62 | KV 写入 / RoPE / QK norm | `fused_qkv_split_qk_norm_rope_cache` | `ops/triton/rope/fused_qkv_split_qk_norm_rope_cache.py` |  | ✓ |  |  |  |
| 63 | KV 写入 / RoPE / QK norm | `get_rope` | `rotary_embedding.py` | ✓ |  |  |  |  |
| 64 | KV 写入 / RoPE / QK norm | `indexer_k_quant_and_cache` | `ops/cache.py` | ✓ |  |  |  |  |
| 65 | KV 写入 / RoPE / QK norm | `indexer_qk_rope_quant_and_cache` | `ops/cache.py` | ✓ |  |  |  |  |
| 66 | KV 写入 / RoPE / QK norm | `k_norm_rope_mxfp4_cache` | `ops/triton/fusions/k_norm_rope_mxfp4_cache.py` |  | ✓ |  |  |  |
| 67 | KV 写入 / RoPE / QK norm | `q_rope_mxfp4_quant` | `ops/triton/rope/q_rope_mxfp4_quant.py` |  | ✓ |  |  |  |
| 68 | KV 写入 / RoPE / QK norm | `reshape_and_cache` | `ops/cache.py` |  | ✓ |  |  |  |
| 69 | KV 写入 / RoPE / QK norm | `rmsnorm_rope_rotate_activation_fp4quant_kvcache` | `ops/quant.py` | ✓ |  |  |  |  |
| 70 | KV 写入 / RoPE / QK norm | `rope_cached_thd_positions_2c_fwd` | `ops/triton/rope/rope.py` |  | ✓ |  |  |  |
| 71 | KV 写入 / RoPE / QK norm | `rope_cached_thd_positions_offsets_2c_fwd_inplace` | `ops/triton/rope/rope.py` |  | ✓ |  |  |  |
| 72 | KV 写入 / RoPE / QK norm | `rope_rotate_activation` | `ops/quant.py` | ✓ |  |  |  |  |
| 73 | MoE | `biased_grouped_topk` | `ops/topk.py` | ✓ | ✓ | ✓ `biased_grouped_topk@1` | GLM-5.3 |  |
| 74 | MoE | `fused_moe` | `fused_moe.py` | ✓ | ✓ | ◐ `fused_moe@2` | GLM-5.3 |  |
| 75 | MoE | `asm_moe_tkw1` | `fused_moe_bf16_asm.py` |  | ✓ | ◐ `fused_moe@2` |  |  |
| 76 | MoE | `fused_dynamic_mxfp4_quant_moe_sort` | `ops/quant.py` | ✓ |  | ◐ `per_group_quant@1` |  |  |
| 77 | MoE | `fused_dynamic_mxfp8_quant_moe_sort` | `ops/quant.py` | ✓ |  | ◐ `per_group_quant@1` |  |  |
| 78 | MoE | `topk_gating` | `ops/topk.py` | ✓ | ✓ | ✓ `topk_gating@1` |  |  |
| 79 | MoE | `downcast_to_static_fp8` | `ops/triton/moe/quant_moe.py` | ✓ | ✓ |  |  |  |
| 80 | MoE | `flydsl_a16w4_gemm1` | `ops/flydsl/kernels/moe_2stage_a16wmix/__init__.py` |  | ✓ |  |  |  |
| 81 | MoE | `flydsl_a16w4_gemm2` | `ops/flydsl/kernels/moe_2stage_a16wmix/__init__.py` |  | ✓ |  |  |  |
| 82 | MoE | `flydsl_moe_fused_quant_preshuffle` | `ops/flydsl/moe_kernels.py` | ✓ |  |  |  |  |
| 83 | MoE | `flydsl_moe_gather_reduce` | `ops/flydsl/grouped_moe_gfx1250.py` | ✓ |  |  |  |  |
| 84 | MoE | `flydsl_moe_stage1` | `ops/flydsl/moe_kernels.py` | ✓ |  |  |  |  |
| 85 | MoE | `flydsl_moe_stage2` | `ops/flydsl/moe_kernels.py` | ✓ | ✓ |  |  |  |
| 86 | MoE | `_flydsl_stage1_wrapper` | `fused_moe.py` |  | ✓ |  |  |  |
| 87 | MoE | `_flydsl_stage2_wrapper` | `fused_moe.py` |  | ✓ |  |  |  |
| 88 | MoE | `fused_dynamic_mx_quant_moe_sort_hip` | `ops/quant.py` |  | ✓ |  |  |  |
| 89 | MoE | `fused_moe_2stages` | `fused_moe.py` |  | ✓ |  |  |  |
| 90 | MoE | `fused_topk` | `fused_moe.py` | ✓ | ✓ |  |  |  |
| 91 | MoE | `grouped_topk` | `ops/topk.py` |  | ✓ |  |  |  |
| 92 | MoE | `MegaMoEGfx1250` | `ops/flydsl/kernels/mega_moe_gfx1250/mega_moe.py` | ✓ |  |  |  |  |
| 93 | MoE | `MegaMoEV2` | `ops/flydsl/kernels/mega_moe/mega_moe_v2.py` | ✓ | ✓ |  |  |  |
| 94 | MoE | `moe_gemm_a16w4` | `ops/triton/moe/moe_op_gemm_a16w4.py` |  | ✓ |  |  |  |
| 95 | MoE | `moe_gemm_a4w4` | `ops/triton/moe/moe_op_gemm_a4w4.py` |  | ✓ |  |  |  |
| 96 | MoE | `moe_gemm_a8w4` | `ops/triton/moe/moe_op_gemm_a8w4.py` | ✓ | ✓ |  |  |  |
| 97 | MoE | `moe_gemm_a8w8` | `ops/triton/moe/moe_op_gemm_a8w8.py` |  | ✓ |  |  |  |
| 98 | MoE | `moe_mxfp4_sort` | `utility/fp4_utils.py` | ✓ |  |  |  |  |
| 99 | MoE | `moe_situ_epilogue` | `ops/triton/moe/moe_situ_epilogue.py` |  | ✓ |  |  |  |
| 100 | MoE | `moe_sorting` | `fused_moe.py` | ✓ | ✓ |  |  |  |
| 101 | MoE | `_moe_sorting_impl` | `fused_moe.py` | ✓ |  |  |  |  |
| 102 | MoE | `moe_sum` | `ops/moe_op.py` | ✓ |  |  |  |  |
| 103 | MoE | `_mxfp4_a4w4_stage1_fw` | `fused_moe.py` |  | ✓ |  |  |  |
| 104 | MoE | `mxfp4_moe_sort_fwd` | `ops/quant.py` |  | ✓ |  |  |  |
| 105 | MoE | `mxfp4_quant` | `ops/triton/moe/moe_op_gemm_a4w4.py` |  | ✓ |  |  |  |
| 106 | MoE | `routing` | `ops/triton/moe/moe_routing/routing.py` |  | ✓ |  |  |  |
| 107 | MoE | `routing_from_hash` | `ops/triton/moe/moe_routing/routing.py` |  | ✓ |  |  |  |
| 108 | MoE | `_run_moe_reduction` | `ops/flydsl/moe_kernels.py` | ✓ |  |  |  |  |
| 109 | MoE | `topk_softmax` | `ops/moe_op.py` |  | ✓ |  |  |  |
| 110 | GEMM | `gemm_a8w8_blockscale` | `ops/gemm_op_a8w8.py` | ✓ | ✓ | ✓ `gemm_a8w8_blockscale@1` | GLM-5.3(v) | `gemm/`，gfx942 有 7 个 kernel，一种形状一个，接 32 行以内的 |
| 111 | GEMM | `gemm_a8w8_blockscale_bpreshuffle` | `ops/gemm_op_a8w8.py` | ✓ | ✓ | ◐ `gemm_a8w8_blockscale_bpreshuffle@2` | GLM-5.3(s) | `gemm/`，gfx950 有 2 个 kernel，gfx942 有 1 个 |
| 112 | GEMM | `tgemm.mm` | `tuned_gemm.py` | ✓ | ✓ | ✓ `gemm_a16w16@1` | GLM-5.3(s) |  |
| 113 | GEMM | `batched_gemm_a8w8_mxscale` | `ops/batched_gemm_op_a8w8.py` | ✓ | ✓ | ✓ `batched_gemm_a8w8_mxscale@1` |  |  |
| 114 | GEMM | `batched_gemm_a8w8_mxscale_bpreshuffle` | `ops/batched_gemm_op_a8w8.py` | ✓ | ✓ | ✓ `batched_gemm_a8w8_mxscale_bpreshuffle@1` |  |  |
| 115 | GEMM | `gemm_a16w16` | `ops/triton/gemm/basic/gemm_a16w16.py` | ✓ | ✓ | ◐ `gemm_a16w16_activation@1` |  |  |
| 116 | GEMM | `gemm_a16w16_` | `ops/triton/gemm/basic/gemm_a16w16.py` | ✓ |  | ◐ `gemm_a16w16_activation@1` |  |  |
| 117 | GEMM | `gemm_a8w8_blockscale` | `ops/triton/gemm/basic/gemm_a8w8_blockscale.py` | ✓ | ✓ | ◐ `gemm_a8w8_blockscale_out@1` |  |  |
| 118 | GEMM | `gemm_a8w8_bpreshuffle` | `ops/gemm_op_a8w8.py` | ✓ | ✓ | ✓ `gemm_a8w8_bpreshuffle@1` |  |  |
| 119 | GEMM | `batched_gemm_a16wfp4` | `ops/triton/gemm/batched/batched_gemm_a16wfp4.py` |  | ✓ |  |  |  |
| 120 | GEMM | `batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant` | `ops/triton/gemm/batched/batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant.py` | ✓ | ✓ |  |  |  |
| 121 | GEMM | `batched_gemm_afp4wfp4_pre_quant` | `ops/triton/gemm/batched/batched_gemm_afp4wfp4_pre_quant.py` | ✓ |  |  |  |  |
| 122 | GEMM | `batched_gemm_bf16` | `ops/triton/gemm/batched/batched_gemm_bf16.py` | ✓ | ✓ |  |  |  |
| 123 | GEMM | `fused_gemm_afp4wfp4_split_cat` | `ops/triton/gemm/fused/fused_gemm_afp4wfp4_split_cat.py` | ✓ |  |  |  |  |
| 124 | GEMM | `gemm_a16w16` | `ops/flydsl/gemm_a16w16_gfx1250.py` | ✓ |  |  |  |  |
| 125 | GEMM | `gemm_a16w16` | `ops/flydsl/kernels/gemm_a16w16_gfx950.py` | ✓ |  |  |  |  |
| 126 | GEMM | `gemm_a4w4` | `ops/gemm_op_a4w4.py` | ✓ | ✓ |  |  |  |
| 127 | GEMM | `gemm_a8w8` | `ops/triton/gemm/basic/gemm_a8w8.py` |  | ✓ |  |  |  |
| 128 | GEMM | `gemm_a8w8_blockscale_preshuffle` | `ops/triton/gemm/basic/gemm_a8w8_blockscale.py` |  | ✓ |  |  |  |
| 129 | GEMM | `gemm_a8w8_CK` | `ops/gemm_op_a8w8.py` | ✓ | ✓ |  |  |  |
| 130 | GEMM | `gemm_a8w8_ck` | `ops/gemm_op_a8w8.py` | ✓ |  |  |  |  |
| 131 | GEMM | `gemm_a8w8_mxfp8_bpreshuffle` | `ops/gemm_op_a8w8.py` |  | ✓ |  |  |  |
| 132 | GEMM | `gemm_a8wfp4` | `ops/triton/gemm/basic/gemm_a8wfp4.py` |  | ✓ |  |  |  |
| 133 | GEMM | `gemm_afp4wfp4` | `ops/triton/gemm/basic/gemm_afp4wfp4.py` | ✓ | ✓ |  |  |  |
| 134 | GEMM | `gemm_afp4wfp4_pre_quant` | `ops/triton/gemm/basic/gemm_afp4wfp4_pre_quant_atomic.py` | ✓ |  |  |  |  |
| 135 | GEMM | `gemm_afp4wfp4_preshuffle` | `ops/triton/gemm/basic/gemm_afp4wfp4.py` | ✓ | ✓ |  |  |  |
| 136 | GEMM | `gemm_afp8wfp8` | `ops/triton/gemm/basic/gemm_afp8wfp8.py` |  | ✓ |  |  |  |
| 137 | GEMM | `hipb_mm` | `ops/gradlib.py` |  | ✓ |  |  |  |
| 138 | GEMM | `wvSpltK` | `ops/custom.py` | ✓ |  |  |  |  |
| 139 | Norm / 融合 | `rms_norm` | `ops/rmsnorm.py` |  | ✓ | ✓ `rmsnorm@2` | GLM-5.3(v) |  |
| 140 | Norm / 融合 | `rmsnorm2d_fwd` | `ops/rmsnorm.py` | ✓ |  | ✓ `rmsnorm@2` | GLM-5.3(s) |  |
| 141 | Norm / 融合 | `rmsnorm2d_fwd_with_add` | `ops/rmsnorm.py` | ✓ | ✓ | ✓ `rmsnorm_with_add@1` | GLM-5.3 |  |
| 142 | Norm / 融合 | `mega_mhc` | `ops/mega_mhc.py` |  | ✓ | ◐ `rmsnorm@2` |  |  |
| 143 | Norm / 融合 | `mhc_fused_post_pre` | `ops/mhc.py` | ✓ | ✓ | ◐ `mhc_fused_post_pre@1`、`mhc_post@1`、`mhc_pre@1` |  |  |
| 144 | Norm / 融合 | `mhc_post` | `ops/mhc.py` | ✓ | ✓ | ✓ `mhc_post@1` |  |  |
| 145 | Norm / 融合 | `mhc_pre` | `ops/mhc.py` | ✓ | ✓ | ✓ `mhc_pre@1` |  |  |
| 146 | Norm / 融合 | `add_rmsnorm_quant` | `ops/rmsnorm.py` | ✓ |  |  |  |  |
| 147 | Norm / 融合 | `flydsl_gr_two_stage_combine_and_mix` | `ops/flydsl/kernels/hyper_connection_gated_residual/op.py` |  | ✓ |  |  |  |
| 148 | Norm / 融合 | `fused_add_rmsnorm_pad` | `ops/triton/normalization/fused_add_rmsnorm_pad.py` | ✓ | ✓ |  |  |  |
| 149 | Norm / 融合 | `fused_flatten_fp8_group_quant` | `ops/triton/quant/fused_fp8_quant.py` | ✓ |  |  |  |  |
| 150 | Norm / 融合 | `fused_flatten_mxfp4_quant` | `ops/triton/quant/fused_mxfp4_quant.py` | ✓ |  |  |  |  |
| 151 | Norm / 融合 | `fused_rms_fp8_group_quant` | `ops/triton/quant/fused_fp8_quant.py` | ✓ | ✓ |  |  |  |
| 152 | Norm / 融合 | `fused_rms_fp8_per_tensor_static_quant` | `ops/triton/quant/fused_fp8_quant.py` |  | ✓ |  |  |  |
| 153 | Norm / 融合 | `fused_rms_gated_fp8_group_quant` | `ops/triton/quant/fused_fp8_quant.py` |  | ✓ |  |  |  |
| 154 | Norm / 融合 | `fused_rms_mxfp4_quant` | `ops/triton/quant/fused_mxfp4_quant.py` | ✓ |  |  |  |  |
| 155 | Norm / 融合 | `fused_rmsnorm_add_rmsnorm` | `ops/triton/normalization/fused_rmsnorm_add_rmsnorm.py` |  | ✓ |  |  |  |
| 156 | Norm / 融合 | `hc_mix` | `ops/flydsl/hc_mix.py` | ✓ |  |  |  |  |
| 157 | Norm / 融合 | `layernorm2d_fwd` | `ops/norm.py` | ✓ |  |  |  |  |
| 158 | Norm / 融合 | `mhc_fused_post_pre_delayed` | `ops/mhc.py` |  | ✓ |  |  |  |
| 159 | Norm / 融合 | `mhc_fused_post_pre_delayed_rmsnorm` | `ops/triton/fusions/mhc_fused_post_pre_delayed_rmsnorm.py` |  | ✓ |  |  |  |
| 160 | Norm / 融合 | `mhc_fused_post_pre_gemm_sqrsum` | `ops/mhc.py` |  | ✓ |  |  |  |
| 161 | Norm / 融合 | `mhc_post_pre` | `ops/triton/fusions/mhc.py` | ✓ |  |  |  |  |
| 162 | Norm / 融合 | `mhc_pre_big_fuse` | `ops/mhc.py` |  | ✓ |  |  |  |
| 163 | Norm / 融合 | `mhc_pre_gemm_sqrsum` | `ops/mhc.py` |  | ✓ |  |  |  |
| 164 | Norm / 融合 | `rms_norm` | `ops/triton/normalization/rmsnorm.py` | ✓ |  |  |  |  |
| 165 | Norm / 融合 | `rmsnorm2d_fwd_with_add` | `ops/triton/normalization/rmsnorm.py` | ✓ |  |  |  |  |
| 166 | Norm / 融合 | `rmsnorm2d_fwd_with_add_dynamicquant` | `ops/rmsnorm.py` |  | ✓ |  |  |  |
| 167 | Norm / 融合 | `rmsnorm2d_fwd_with_dynamicquant` | `ops/rmsnorm.py` |  | ✓ |  |  |  |
| 168 | Norm / 融合 | `rmsnorm_quant` | `ops/rmsnorm.py` | ✓ |  |  |  |  |
| 169 | 量化 | `get_hip_quant` | `ops/quant.py` | ✓ | ✓ | ◐ `per_group_quant@1` | GLM-5.3 |  |
| 170 | 量化 | `per_group_quant_hip` | `ops/quant.py` | ✓ | ✓ | ✓ `per_group_quant@1` | GLM-5.3 |  |
| 171 | 量化 | `per_1x32_f4_quant_hip` | `ops/quant.py` | ✓ | ✓ | ◐ `per_group_quant@1` |  |  |
| 172 | 量化 | `per_1x32_mx_quant_hip` | `ops/quant.py` | ✓ | ✓ | ◐ `per_group_quant@1` |  |  |
| 173 | 量化 | `pertoken_quant` | `ops/quant.py` |  | ✓ | ✓ `pertoken_quant@1` |  |  |
| 174 | 量化 | `act_mul_and_fp8_group_quant` | `ops/triton/fusions/activation.py` |  | ✓ |  |  |  |
| 175 | 量化 | `dynamic_mxfp4_quant` | `ops/triton/quant/quant.py` | ✓ | ✓ |  |  |  |
| 176 | 量化 | `dynamic_mxfp8_quant` | `ops/triton/quant/quant.py` |  | ✓ |  |  |  |
| 177 | 量化 | `dynamic_per_tensor_quant` | `ops/quant.py` | ✓ | ✓ |  |  |  |
| 178 | 量化 | `dynamic_per_token_scaled_quant` | `ops/quant.py` | ✓ | ✓ |  |  |  |
| 179 | 量化 | `per_token_quant_hip` | `ops/quant.py` | ✓ |  |  |  |  |
| 180 | 量化 | `static_per_tensor_quant` | `ops/quant.py` | ✓ | ✓ |  |  |  |
| 181 | 线性注意力 | `causal_conv1d_split_qkv_triton_tile_fn` | `ops/triton/gated_delta_net/causal_conv1d_prefill.py` |  | ✓ | ✓ `causal_conv1d_split_qkv@1` |  |  |
| 182 | 线性注意力 | `fused_recurrent_kda` | `ops/triton/attention/kda.py` |  | ✓ | ✓ `fused_recurrent_kda@1` |  |  |
| 183 | 线性注意力 | `fused_recurrent_kda_packed_decode` | `ops/triton/attention/kda.py` |  | ✓ | ✓ `fused_recurrent_kda_packed_decode@1` |  |  |
| 184 | 线性注意力 | `build_gated_delta_rule_prefill_metadata` | `ops/prefill_batch_metadata.py` |  | ✓ |  |  |  |
| 185 | 线性注意力 | `causal_conv1d_update_sglang_flydsl` | `ops/flydsl/causal_conv1d_update_kernels.py` | ✓ |  |  |  |  |
| 186 | 线性注意力 | `chunk_gated_delta_rule_fwd_h_flydsl_opt` | `ops/flydsl/linear_attention_prefill_kernels.py` |  | ✓ |  |  |  |
| 187 | 线性注意力 | `chunk_gated_delta_rule_opt_vk` | `ops/triton/gated_delta_net/gated_delta_rule.py` |  | ✓ |  |  |  |
| 188 | 线性注意力 | `chunk_kda` | `ops/triton/attention/chunk_kda.py` |  | ✓ |  |  |  |
| 189 | 线性注意力 | `flydsl_gdr_mtp_sglang` | `ops/flydsl/linear_attention_kernels.py` | ✓ |  |  |  |  |
| 190 | 线性注意力 | `fused_gdn_decode_qkvz` | `ops/triton/gated_delta_net/fused_gdn_decode_qkvz.py` |  | ✓ |  |  |  |
| 191 | 线性注意力 | `fused_rearrange_sigmoid_gated_delta_rule` | `ops/triton/gated_delta_net/fused_rearrange_sigmoid_gdr.py` |  | ✓ |  |  |  |
| 192 | 线性注意力 | `fused_reshape_causal_conv1d_update_single_token` | `ops/triton/conv/causal_conv1d_update_single_token.py` |  | ✓ |  |  |  |
| 193 | 线性注意力 | `gdn_prepare_fwd_flydsl` | `ops/flydsl/linear_attention_prefill_kernels.py` |  | ✓ |  |  |  |
| 194 | 激活 | `fused_clamp_act_mul` | `ops/triton/fusions/fused_clamp_act_mul.py` | ✓ | ✓ |  |  |  |
| 195 | 激活 | `fused_sigmoid_mul` | `ops/triton/fusions/fused_sigmoid_mul.py` |  | ✓ |  |  |  |
| 196 | 激活 | `silu_and_mul` | `ops/activation.py` | ✓ |  |  |  |  |
| 197 | 激活 | `swiglu_mul_batch` | `ops/flydsl/kernels/act.py` |  | ✓ |  |  |  |
| 198 | 采样 | `greedy_sample` | `ops/sample.py` | ✓ |  |  |  |  |
| 199 | 通信 | `CustomAllreduce` | `dist/device_communicators/custom_all_reduce.py` | ✓ | ✓ |  | GLM-5.3(v) |  |
| 200 | 通信 | `qr_all_reduce_rmsnorm` | `ops/quick_all_reduce.py` |  | ✓ |  |  |  |
| 201 | 通信 | `QuickAllReduceInt4` | `ops/flydsl/quick_allreduce.py` |  | ✓ |  |  |  |
| 202 | 权重重排（加载时） | `shuffle_weight` | `ops/shuffle.py` | ✓ | ✓ |  | GLM-5.3(v) |  |
| 203 | 权重重排（加载时） | `e8m0_shuffle` | `utility/fp4_utils.py` | ✓ | ✓ |  |  |  |
| 204 | 权重重排（加载时） | `mega_mhc_shuffle_fn` | `ops/mega_mhc.py` |  | ✓ |  |  |  |
| 205 | 权重重排（加载时） | `moe_shuffle_scale` | `ops/shuffle.py` | ✓ |  |  |  |  |
| 206 | 权重重排（加载时） | `moe_shuffle_weight` | `ops/shuffle.py` | ✓ |  |  |  |  |
| 207 | 权重重排（加载时） | `moe_weight_decode_view` | `ops/triton/utils/shuffle.py` | ✓ | ✓ |  |  |  |
| 208 | 权重重排（加载时） | `pack_hc_weights` | `ops/flydsl/hc_mix.py` | ✓ |  |  |  |  |
| 209 | 权重重排（加载时） | `pack_int8_to_packed_int4` | `ops/shuffle.py` |  | ✓ |  |  |  |
| 210 | 权重重排（加载时） | `shuffle_scale` | `ops/shuffle.py` | ✓ | ✓ |  |  |  |
| 211 | 权重重排（加载时） | `shuffle_scale_a16w4` | `ops/shuffle.py` | ✓ | ✓ |  |  |  |
| 212 | 权重重排（加载时） | `shuffle_scale_for_int4` | `ops/shuffle.py` |  | ✓ |  |  |  |
| 213 | 权重重排（加载时） | `shuffle_scale_moe` | `ops/triton/utils/shuffle.py` |  | ✓ |  |  |  |
| 214 | 权重重排（加载时） | `shuffle_weight_a16w4` | `ops/shuffle.py` | ✓ | ✓ |  |  |  |
| 215 | 其它 | `conv2d` | `ops/triton/conv/conv2d.py` | ✓ |  |  |  |  |
