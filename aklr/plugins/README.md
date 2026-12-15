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

## 2 各模块共用的写法

每个模块目录的 `__init__.py` 只放三样，名字的起法也一样：

| 是什么 | 名字 | 例子 |
|---|---|---|
| 一条声明的记录 | 引擎加东西 | `AiterOp`、`SglKernel`、`SglLayer`、`SglModel`、`SglMonokernel`、`VllmCustomOp`、`VllmPluggableLayer`、`VllmModel` |
| 声明用的装饰器 | 记录的名字，小写 | `@aiter_op`、`@sgl_kernel`、`@sgl_layer`、`@vllm_custom_op` |
| 收集和登记 | `declared()`、`register()` | aiter 的登记叫 `enable_aiter_provider` |

- 各模块一样的那部分只写一份，在 `declare.py`：收集各目录里的声明，看版本对不对得上，写日志，检查子类重写的方法。
- 每个模块自己的：怎么检查，怎么向引擎登记。
- 日志只有两种：`<谁> serves <接管了什么>`，`<谁> is not served: <原因>`。我们的类写成 `模块:类名`。
- 子类直接继承引擎的类，中间不隔别的类。
- 例外：`sglang/monokernels` 的声明是一次函数调用，不是装饰器。它声明的是一个对象，SGLang 用到时才导入，没有类可以写在上面。

## 3 原则

- **有约束的**：接管的形式固定，规则写清楚，由框架检查。
- **没约束的**：现在还做不到固定的形式，先放进来。要求只有两条：不影响框架，不影响其他模块。
- 约束一点一点加，不求一次做完。现在没约束的模块，以后也要约束好。
- **属于一个模块的，归这个模块自己。** 不为了少写代码去共用。它里面怎么组织是它自己的事，乱也只乱它自己。框架只管 core 和模块之间的边界。
- **闭环的单位是算子的目录。** 一个目录加上 core，就是写和改这个算子要看的全部。同一个目录里的几个 Operator 可以共用目录内的私有代码；跨目录不共用，哪怕重复。
