# AKLR 针对 SGLang 的 Plugin

让 SGLang 在运行时用 AKLR 的 kernel 替换它自己的实现。AKLR 没有合适的 kernel 时，SGLang 照常运行自己的代码。不需要修改 SGLang 的代码。

## 1 使用

安装 AKLR 后自动生效：SGLang 启动时，通过入口点 `sglang.srt.plugins` 在每个进程里调用 `aklr.plugins.sglang:register`。

开关：

| 环境变量 | 设为 0 时 |
|---|---|
| `AKLR_PLUGIN` | 关闭整个 AKLR |
| `AKLR_PLUGIN_SGLANG` | 关闭本 plugin |

日志：设置 `AKLR_LOG_LEVEL=INFO` 后，会记录替换了哪些函数，以及哪些因版本不符而没有替换。

## 2 设计

### 2.1 分层

按替换对象的大小分三层，每层对应 SGLang 中的一块代码。Operator 放在哪个目录，就只能替换对应位置的代码。

| 层 | 目录 | 替换的对象 | SGLang 中的位置 | 状态 |
|---|---|---|---|---|
| kernel | `kernels/` | 一个 kernel 函数 | `sglang.kernels.ops` | 已实现 |
| mono-kernel | `mono_kernels/` | 模型的一个完整 step | mono-kernel 入口 | 只接通了入口，见 4 |
| 层 | `layers/` | 各模型共用的层 | `sglang.srt.layers` | 未实现 |
| 层 | `models/` | 某个模型自己的层 | `sglang.srt.models` | 未实现 |
| 层 | `speculative/` | 投机解码的模块 | `sglang.srt.speculative` | 未实现 |

SGLang 调用的 aiter 函数不属于本 plugin，由 AKLR 的 aiter plugin 处理（见 `aklr/plugins/aiter`）。`register` 会同时启用它。

### 2.2 原则

1. Operator 只描述计算。它替换 SGLang 的哪段代码，在 Operator 之外声明，不是 Operator 的字段。
2. 替换的对象必须是 SGLang 中一个完整的、有名字的单位，并且整个替换。
3. 以下做法不允许：
   - 修改 SGLang 的流程或配置。
   - 把一个 Operator 拆到多个钩子上，在钩子之间传递状态。
   - 挂在构造函数或录制 CUDA graph 的函数上。
   - 绕过 Operator 直接调用 kernel。

## 3 kernels

替换 `sglang.kernels.ops` 下的一个函数。本节的做法只适用于这一层。

### 3.1 工作方式

1. Operator 与被替换的函数一一对应：Operator 的输入就是函数的参数，Operator 的 baseline 就是调用这个函数。
2. SGLang 启动时，`kernels.install()` 收集所有 Operator 声明的函数，通过 SGLang 的 `HookRegistry` 包装它们。
3. 此后 SGLang 每次调用这些函数：AKLR 有合适的 kernel 就运行 kernel，否则运行 SGLang 原来的函数。

### 3.2 添加一个 Operator

1. 在 `kernels/` 下新建一个目录，包含 `operator.py`、`reference.py`、`baseline.py`、`initializer.py`、`workloads/`、`impls/`、`results/`，与 aiter plugin 的 Operator 相同。
2. 在 `operator.py` 中，用 `sgl_kernel_hook` 装饰 Operator：

```python
from aklr.plugins.sglang.kernels import sgl_kernel_hook


@sgl_kernel_hook(
    target="sglang.kernels.ops.attention.dsa.triton_sparse_mla.triton_sparse_mla_fwd",
    version="==1.0.0",
)
class SparseMlaFwd(Operator):
    ...
```

| 参数 | 含义 |
|---|---|
| `target` | 被替换函数的完整路径 |
| `version` | 该路径在哪些 SGLang 版本中指向这个函数，写法与 Operator 的 `requires` 相同 |

不需要修改其他文件。同一个函数在不同 SGLang 版本中路径不同时，在同一个 Operator 上写多个 `sgl_kernel_hook`。

### 3.3 规则

1. `sgl_kernel_hook` 只做声明，不修改 Operator。
2. `target` 必须是 `sglang.kernels.ops` 下的函数，且函数名不以下划线开头。
3. Operator 的输入必须与函数的参数一致：名称、顺序、默认值。
4. 同一个 SGLang 版本下，一个函数只能由一个 Operator 替换。
5. 只有 `version` 和 Operator 的 `requires` 都与已安装的 SGLang 相符时才替换，否则运行 SGLang 原来的函数。
6. 违反第 2 条时，import 这个 `operator.py` 就报错。
7. 违反第 3、4 条时，`install()` 报错，并且不替换任何函数。SGLang 不会因此停止启动，只在启动日志中记录这个错误。

## 4 mono_kernels

替换模型的一个完整 step，通过 SGLang 的 mono-kernel 入口实现。

现在只接通了入口：GLM-5.3 的 step 交给 AKLR 后，AKLR 原样运行 SGLang 自己的 forward，还没有替换任何一层。

### 4.1 使用

启动 SGLang 时加 `--enable-amd-monokernel`。

如果 sgl-amd-mono 也给同一个模型提供 mono-kernel，SGLang 会拒绝启动，并提示二选一。用 SGLang 的环境变量 `SGLANG_PLUGINS` 指定加载哪些 plugin（逗号分隔），AKLR 的名字是 `aklr`：

```bash
SGLANG_PLUGINS=aklr sglang serve ... --enable-amd-monokernel
```

不加 `--enable-amd-monokernel` 时，两者可以同时安装，互不影响。

### 4.2 工作方式

1. 每个模型一个目录 `mono_kernels/<模型>/`。它的 `__init__.py` 用 `sgl_mono_kernel` 声明这个模型：HF 的 architecture、model_type、适用的 SGLang 版本。
2. `mono_kernels/__init__.py` 收集这些声明，把版本相符的登记给 SGLang。
3. SGLang 启动时 import `mono_kernels/<模型>/spec.py` 里的 `SPEC`（一个 `MonoSpec`），用它检查配置，不满足则拒绝启动。
4. 模型加载完成后，SGLang 调用 `SPEC.build`，并把 decode 和 target_verify 两种 step 交给它返回的对象执行。其他 step 以及它不支持的 batch 大小，仍由 SGLang 执行。

### 4.3 规则

1. 只使用这个入口，不修改 SGLang 或 aiter 的其他函数，不修改环境变量。
2. 声明里必须写 model_type。SGLang 优先使用带 model_type 的规格，这样别的 plugin 给同一个 architecture 登记的规格不会和 AKLR 的互相覆盖。
3. 每个 `SPEC` 的 `config_disable_reasons` 必须包含 `served_by_another` 的结果。4.1 里的“拒绝启动”就是它给出的。

### 4.4 未实现

用 AKLR 的 kernel 替换模型的各类层。

## 5 layers、models、speculative

未实现，以下是设计。

替换某一层的 `forward`。例如 GLM-5.3 的 MoE 层，把路由、top-k 和专家计算合成一个 Operator。

与 kernels 的区别：权重和配置保存在层对象上，因此 plugin 需要额外做两件事：判断一次调用能否由 Operator 处理；从层对象中取出 Operator 的输入。
