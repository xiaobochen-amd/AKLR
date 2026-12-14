# AKLR 的 plugins

把 AKLR 的 kernel 接进 aiter、SGLang 和 vLLM，不改它们的代码。

## 1 目录

| 目录 | 接管什么 | 约束 | 状态 |
|---|---|---|---|
| `aiter/` | aiter 的一个函数 | 有 | 已有 |
| `sglang/kernels/` | SGLang 的一个 kernel 函数 | 有 | 已有 |
| `sglang/monokernels/` | 一个模型的整步推理 | 有 | 已有 |
| `sglang/layers/` | 各模型共用的一个层的类 | 有 | 已有 |
| `sglang/models/` | 一个模型的模型类 | 边界有（按架构名换模型类），里面的规则还没定 | 已有：GLM-5.3。模型类、解码层、MoE 是我们的类；MoE（FP8）在 MI300X 上 1 到 16 行走我们的 kernel |
| `vllm/custom_ops/` | vLLM 的一个算子类 | 有 | 已有 |
| `vllm/pluggable_layers/` | vLLM 的一个层的类 | 有 | 已有 |
| `vllm/models/` | 一个模型自己的一切 | 边界有，里面归模型自己 | 已有：GLM-5.3。MoE 是我们的块；整步接管（`--monokernel`）接 1 到 16 行的 decode 步，embedding 和解码层是我们的 kernel |

用法和规则见 [aiter/README.md](aiter/README.md)、[sglang/README.md](sglang/README.md)、[vllm/README.md](vllm/README.md)。

能接什么、接了什么，见 [aiter/PLUGIN_LIST.md](aiter/PLUGIN_LIST.md)、[sglang/PLUGIN_LIST.md](sglang/PLUGIN_LIST.md)、[vllm/PLUGIN_LIST.md](vllm/PLUGIN_LIST.md)。

## 2 原则

- **有约束的**：接管的形式固定，规则写清楚，由框架检查。
- **没约束的**：现在还做不到固定的形式，先放进来。要求只有两条：不影响框架，不影响其他模块。
- 约束一点一点加，不求一次做完。现在没约束的模块，以后也要约束好。
- **属于一个模块的，归这个模块自己。** 不为了少写代码去共用。它里面怎么组织是它自己的事，乱也只乱它自己。框架只管 core 和模块之间的边界。
