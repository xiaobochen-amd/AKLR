# AKLR 的 aiter plugin

用 AKLR 的 kernel 接管 aiter 的函数。不改 aiter 的代码。要 aiter `0.1.30` 以上，plugin 的接口从这个版本才有。

aiter 调用这个函数时，AKLR 有合格的 kernel 就运行 kernel，没有就运行 aiter 原来的。没有合格的 kernel 时，aiter 的行为和不装 AKLR 时一样。

## 1 使用

装好 AKLR（见仓库根目录的 README），SGLang、vLLM 照常启动。AKLR 的 SGLang plugin 和 vLLM plugin 加载时会启用它。

不经过引擎、直接用 aiter 时，要自己启用：

```python
from aklr.plugins.aiter import enable_aiter_provider

enable_aiter_provider("<谁启用的>")
```

确认生效：

```python
from aiter import plugin

plugin.status()["enabled"]   # ('aklr',)
plugin.validate("aklr")      # 每个 op 是 'ok'，problems 是空的
```

加 `AKLR_LOG_LEVEL=INFO`，日志里会写出接管了什么，没接管的写原因：

```
aiter.gemm_a8w8_blockscale@1 serves aiter's gemm_a8w8_blockscale, version 1
```

开关：

| 环境变量 | 作用 | 默认 |
|---|---|---|
| `AKLR_PLUGIN` | 设为 0：关闭整个 AKLR | 1 |
| `AKLR_PLUGIN_AITER` | 设为 0：关闭 aiter plugin | 1 |
| `AITER_PLUGINS` | aiter 自己的开关。设为 0：aiter 不问任何 plugin | 不设 |

## 2 加一个 Operator

一个 Operator 接管 aiter plugin 里的一个 op。下面以 `gemm/` 为例，它接管 `gemm_a8w8_blockscale` 和 `gemm_a8w8_blockscale_bpreshuffle`。

**第 1 步：建目录。** 在 `aiter/` 下。一个目录可以放一个 Operator，也可以放相近的几个：

```
aiter/gemm/
├── operator.py
├── reference.py
├── baseline.py
├── initializer.py
├── workloads/glm53.json     这个函数在真实服务里录到的 workload，供写 kernel 的人参考
├── traces/                  评测用的 trace
├── impls/gfx942/<编号>.json            kernel
└── results/gfx942/<编号>.results.json  评测结果
```

不用改这个目录以外的文件。

**第 2 步：写 Operator，在它上面用 `@aiter_op` 声明它接管哪个 op。** 输入必须和 aiter 这个函数的参数一样：名字、顺序。

```python
@aiter_op(target="gemm_a8w8_blockscale", op_version=1, version=">=0.1.30")
class GemmA8W8Blockscale(Operator):
    name = "aiter.gemm_a8w8_blockscale@1"
    requires = {"aiter": ">=0.1.30"}
    definition = Definition(...)
    reference = GemmA8W8BlockscaleReference
    baseline = GemmA8W8BlockscaleBaseline
    initializer = GemmA8W8BlockscaleInitializer
```

- `target`：aiter plugin 里的 op 名。
- `op_version`：aiter 给这个 op 编的版本号。aiter 改了这个函数的参数或算法，就把它加一。aiter 问的是"这个 op 的这个版本你接不接"，所以函数变了以后 AKLR 自动不接；函数没变，aiter 升级后 kernel 照样可用。
- `version`：这个 Operator 给哪些版本的 aiter 用。
- op 名和它的版本号见 [PLUGIN_LIST.md](PLUGIN_LIST.md) 的"aiter plugin"一栏。
- Operator 的名字按惯例写成 `aiter.<op>@<版本>`，它只是名字，接管哪个 op 由 `@aiter_op` 决定。

**第 3 步：写 Reference、Baseline、Initializer。**

- Reference 给出正确结果，并写明 kernel 的结果离它多远算对。
- Baseline 调用 aiter 原来的函数。
- Initializer 按 trace 给评测造输入。

**第 4 步：写 kernel，评测。** kernel 文件放在 `impls/<架构>/` 下。

```bash
python -m aklr evaluate \
    --kernels aklr/plugins/aiter/gemm/impls/gfx942/32f29bb3.json \
    --repeats 3 --out <目录>
```

评测合格、结果文件在 `results/<架构>/` 下，运行时才会选中这个 kernel。合格的标准见 `aklr/evaluation/README.md`。

**第 5 步：在真实服务里验证。** 打开和关闭 AKLR（`AKLR_PLUGIN=0`）各起一次服务，比整体的速度和准确率。

## 3 规则

1. 只能接 aiter plugin 能换的 op：[PLUGIN_LIST.md](PLUGIN_LIST.md) 里"aiter plugin"一栏有 ✓ 或 ◐ 的。◐ 的只有一部分调用会交给 AKLR。
2. `@aiter_op` 里的 op 名和版本号和 aiter 的一致。不一致的，aiter 不会把调用交过来，`plugin.validate("aklr")` 会报出来。
3. Operator 的输入必须和 aiter 这个函数的参数一致：名字、顺序。启用时检查，不一致的报错：vLLM 起不来；SGLang 把这个错误记进启动日志，照常启动，AKLR 不生效。
4. 一个 op 的一个版本只能由一个 Operator 接管，两个都声明的报错。
5. 只有 `@aiter_op` 的 `version` 和 Operator 的 `requires` 都和装的库相符时才接管。

## 4 工作方式

1. aiter 通过入口点 `aiter.plugins` 找到 AKLR。找到不等于启用：要引擎在进程里启用它，AKLR 的 SGLang plugin 和 vLLM plugin 做的就是这件事。
2. 启用后，aiter 每次调用一个能换的函数之前，先问 AKLR。AKLR 按这次调用的输入找合格的 kernel，找到就交给 aiter 运行，找不到 aiter 就跑自己的。
3. 两种情况 AKLR 不接：
   - 模型被 torch.compile 编译，而 aiter 没有把这个函数包成 torch 自定义算子。见 [../vllm/README.md](../vllm/README.md) 第 5 节。
   - 录 CUDA graph 时第一次遇到的调用。

## 5 清单

SGLang、vLLM 用到的 aiter 算子，aiter 的 plugin 能换哪些，AKLR 接了哪些，见 [PLUGIN_LIST.md](PLUGIN_LIST.md)。
