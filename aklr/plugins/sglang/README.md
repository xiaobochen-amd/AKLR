# AKLR 的 SGLang plugin

让 SGLang 用 AKLR 的 kernel 代替它自己的实现。不改 SGLang 的代码，SGLang 的启动方式也不变。

## 1 使用

装好 AKLR（见仓库根目录的 README），SGLang 照常启动。SGLang 启动时会自己加载这个 plugin。

如果设了 SGLang 的 plugin 白名单，把 `aklr` 加进去：

```bash
SGLANG_PLUGINS=aklr sglang serve ...
```

确认生效：加 `AKLR_LOG_LEVEL=INFO` 启动，日志里会写出接管了什么。例如：

```
sglang.triton_sparse_mla_fwd@1 serves sglang.kernels.ops.attention.dsa.triton_sparse_mla.triton_sparse_mla_fwd
GlmMoeDsaForCausalLM has a mono kernel: aklr.plugins.sglang.mono_kernels.glm53.spec:SPEC
```

没有接管的也会写出原因，比如 SGLang 的版本不符。

开关：

| 环境变量 | 作用 | 默认 |
|---|---|---|
| `AKLR_PLUGIN` | 设为 0：关闭整个 AKLR | 1 |
| `AKLR_PLUGIN_SGLANG` | 设为 0：关闭 `kernels/` 和 `mono_kernels/`。aiter 的函数仍由 aiter plugin 接管 | 1 |
| `AKLR_PLUGIN_SGLANG_MONO_CHECK` | 设为 1：打开 `mono_kernels/` 的对照开关，开发时用，见 [mono_kernels/README.md](mono_kernels/README.md) 第 7 节 | 0 |
| `AKLR_LOG_LEVEL` | 设为 `INFO`：日志里写出接管了什么、没接管的原因 | `WARNING` |

## 2 两种接管方式

| 目录 | 接管什么 | 什么时候生效 | 文档 |
|---|---|---|---|
| `kernels/` | SGLang 的一个 kernel 函数（`sglang.kernels.ops` 下的） | 装好就生效 | [kernels/README.md](kernels/README.md) |
| `mono_kernels/` | 一个模型的整步推理 | 启动 SGLang 时加 `--enable-amd-monokernel` | [mono_kernels/README.md](mono_kernels/README.md) |

要加新的 kernel，先看它属于哪一种，再看对应的文档。

SGLang 调用的 aiter 函数不在这里，由 AKLR 的 aiter plugin 接管（`aklr/plugins/aiter`）。这个 plugin 加载时会一并启用它。

## 3 原则

两种方式都要遵守。各自的规则写在各自的文档里。

1. Operator 只描述计算。它接管 SGLang 的哪段代码，在 Operator 之外声明。
2. 接管的对象必须是 SGLang 中一个完整的、有名字的单位，并且整个接管。
3. 不允许：
   - 修改 SGLang 的流程或配置。
   - 把一个 Operator 拆到多个钩子上，在钩子之间传递状态。
   - 挂在构造函数或录制 CUDA graph 的函数上。
   - 绕过 Operator 直接调用 kernel。

## 4 工作方式

SGLang 启动时，通过入口点 `sglang.srt.plugins` 在每个进程里调用 `aklr.plugins.sglang:register`。它做三件事：启用 aiter plugin，安装 `kernels/` 的钩子，登记 `mono_kernels/` 的模型。

## 5 TODO：layers、models、speculative

还有三种接管方式没有实现，还要设计：

| 目录 | 接管什么 | SGLang 中的位置 |
|---|---|---|
| `layers/` | 各模型共用的层 | `sglang.srt.layers` |
| `models/` | 某个模型自己的层 | `sglang.srt.models` |
| `speculative/` | 投机解码的模块 | `sglang.srt.speculative` |

初步的想法，没有定：接管某一层的 `forward`。例如 GLM-5.3 的 MoE 层，把路由、top-k 和专家计算合成一个 Operator。和 `kernels/` 的区别是，权重和配置保存在层对象上，所以 plugin 要多做两件事：判断一次调用能不能由 Operator 处理；从层对象中取出 Operator 的输入。
