# kernels

用 AKLR 的 kernel 接管 SGLang 的一个 kernel 函数（`sglang.kernels.ops` 下的）。

SGLang 调用这个函数时，AKLR 有合格的 kernel 就运行 kernel，没有就运行 SGLang 原来的函数。没有合格的 kernel 时，SGLang 的行为和不装 AKLR 时一样。

## 1 使用

装好 AKLR 就生效，不用加启动参数。

确认生效：加 `AKLR_LOG_LEVEL=INFO` 启动 SGLang，每个接管的函数在日志里有一行。例如：

```
sglang.triton_sparse_mla_fwd@1 serves sglang.kernels.ops.attention.dsa.triton_sparse_mla.triton_sparse_mla_fwd
```

没有接管的也有一行，写明原因，比如 SGLang 的版本不符。

关闭：`AKLR_PLUGIN_SGLANG=0`。

## 2 加一个 Operator

一个 Operator 接管一个函数。下面以 `sparse_mla/` 为例，它接管 `triton_sparse_mla_fwd`。

**第 1 步：建目录。** 在 `kernels/` 下，一个 Operator 一个目录：

```
kernels/sparse_mla/
├── operator.py
├── reference.py
├── baseline.py
├── initializer.py
├── workloads/glm53.json     这个函数在真实服务里录到的 workload，供写 kernel 的人参考
├── traces/                  评测用的 trace
├── impls/gfx950/<编号>.json            kernel
└── results/gfx950/<编号>.results.json  评测结果
```

不用改这个目录以外的文件。

**第 2 步：写 Operator，声明它接管哪个函数。** 输入必须和函数的参数完全一样：名字、顺序、默认值。

```python
from aklr.plugins.sglang.kernels import sgl_kernel_hook


@sgl_kernel_hook(
    target="sglang.kernels.ops.attention.dsa.triton_sparse_mla.triton_sparse_mla_fwd",
    version="==1.0.0",
)
class SparseMlaFwd(Operator):
    name = "sglang.triton_sparse_mla_fwd@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(...)
    reference = SparseMlaFwdReference
    baseline = SparseMlaFwdBaseline
    initializer = SparseMlaFwdInitializer
```

| 参数 | 含义 |
|---|---|
| `target` | 被接管函数的完整路径 |
| `version` | 这个路径在哪些 SGLang 版本里指向这个函数，写法和 `requires` 一样 |

同一个函数在不同 SGLang 版本里路径不同时，在同一个 Operator 上写多个 `sgl_kernel_hook`。

**第 3 步：写 Reference、Baseline、Initializer。**

- Reference 给出正确结果，并写明 kernel 的结果离它多远算对。
- Baseline 调用 SGLang 原来的函数。
- Initializer 按 trace 给评测造输入。trace 是从真实服务里录的，每行一个 step。例如 `sparse_mla` 的 trace，每行写每个请求的行数和它的 KV 长度：

  ```
  [[4, 60875], [4, 74491]]
  ```

**第 4 步：写 kernel，评测。** kernel 文件放在 `impls/<架构>/` 下。

```bash
python -m aklr evaluate \
    --kernels aklr/plugins/sglang/kernels/sparse_mla/impls/gfx950/832a714f.json \
    --repeats 3 --out <目录>
```

评测合格、结果文件在 `results/<架构>/` 下，运行时才会选中这个 kernel。合格的标准见 `aklr/evaluation/README.md`。

**第 5 步：在真实服务里验证。**

1. 启动日志里有这个函数的 `serves` 一行。
2. 打开和关闭 AKLR（`AKLR_PLUGIN=0`）各起一次服务，比整体的速度和准确率。

## 3 规则

1. `target` 必须是 `sglang.kernels.ops` 下的函数，函数名不以下划线开头。否则 import 这个 `operator.py` 就报错。
2. Operator 的输入必须和函数的参数一致：名字、顺序、默认值。
3. 同一个 SGLang 版本下，一个函数只能由一个 Operator 接管。
4. 违反第 2、3 条时，安装钩子的函数（`register()`）报错，一个函数都不接管。SGLang 照常启动，只在启动日志里记下这个错误。
5. 只有 `version` 和 Operator 的 `requires` 都和装的 SGLang 相符时才接管。否则运行 SGLang 原来的函数。
6. `sgl_kernel_hook` 只做声明，不改 Operator。

## 4 工作方式

1. SGLang 启动时，`kernels.register()` 找出这个目录下所有 Operator 声明的函数，通过 SGLang 的 `HookRegistry` 把它们包起来。
2. 之后 SGLang 每次调用这些函数，AKLR 先按这次调用的输入找合格的 kernel。找到就运行它，找不到就运行 SGLang 原来的函数。
