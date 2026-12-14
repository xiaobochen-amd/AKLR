# SGLang plugin 的清单

这份清单可以随时增删。怎么接、规则是什么，见 [README.md](README.md)。SGLang 调用的 aiter 函数见 [../aiter/PLUGIN_LIST.md](../aiter/PLUGIN_LIST.md)。

## 1 `kernels/`

能接的是 `sglang.kernels.ops` 下名字不以下划线开头的函数，SGLang 1.0.0 里有 2538 个，不逐个列。接了的：

| 函数 | 哪些重点模型调到 | AKLR |
|---|---|---|
| `sglang.kernels.ops.attention.dsa.triton_sparse_mla.triton_sparse_mla_fwd` | GLM-5.3 | `kernels/sparse_mla/`，gfx950 有 1 个 kernel |

## 2 `layers/`

能接的是 `sglang.srt.layers` 下名字不以下划线开头的类，不逐个列。接了的：

| 类 | 哪些重点模型调到 | AKLR |
|---|---|---|
| `sglang.srt.layers.activation.SiluAndMul` | GLM-5.3（前 3 层的 dense MLP） | `layers/activation/`：`forward_cuda` 由 Operator `sglang.silu_and_mul@1` 接管，gfx942 有 1 个 kernel |

## 3 `models/`

| 模型 | SGLang 里的架构名 | AKLR |
|---|---|---|
| GLM-5.3 | `GlmMoeDsaForCausalLM` | `models/glm53/`：模型类、里面的模型、解码层、MoE（FP8 权重）是我们的类。MoE 的 `forward` 由 Operator `sglang.glm53_moe_fp8@1` 接管，gfx942 有 1 个 kernel（1 到 16 行） |

## 4 `monokernels/`

| 模型 | SGLang 里的架构名 | AKLR |
|---|---|---|
| GLM-5.3 | `GlmMoeDsaForCausalLM` | `monokernels/glm53/` |
| GLM-5.3 的草稿模型 | `GlmMoeDsaForCausalLMNextN` | `monokernels/glm53/` |

GLM-5.3 做了的模块：

| 目录 | Operator | kernel |
|---|---|---|
| `embed/` | `sglang.glm53_embed@1` | gfx950 有 1 个 |
| `layers/` | `sglang.glm53_dense_index_layer@1` | gfx950 有 1 个 |
| `layers/` | `sglang.glm53_moe_index_layer@1` | gfx950 有 1 个 |
| `layers/` | `sglang.glm53_moe_layer@1` | gfx950 有 1 个 |
| `head/` | `sglang.glm53_head@1` | gfx950 有 1 个 |
| `nextn_entry/` | `sglang.glm53_nextn_entry@1` | gfx950 有 1 个 |
