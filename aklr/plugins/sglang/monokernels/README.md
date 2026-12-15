# monokernels

用 AKLR 的 kernel 接管一个模型的整步推理。

SGLang 自己算一层，要依次启动很多个 kernel，中间还有跨卡的 all-reduce。这里把一个模块（token embedding、一层等）连同它的跨卡通信，放进每张卡的一次 kernel 启动里。

它走 SGLang 自带的 mono-kernel 入口（`--enable-amd-monokernel`），不改 SGLang 的代码。

这个目录下，一个子目录是一个模型。模型接管哪些 step、要求哪些启动参数，写在它的 `spec.py` 里。

## 1 使用

SGLang 原来怎么启动，现在还怎么启动，多加一个参数：

```bash
sglang serve <原来的参数> --enable-amd-monokernel
```

启动日志里有这样一行，就是生效了。它写明哪些 step 交给了 AKLR，其他 step 仍由 SGLang 自己算。以 GLM-5.3 为例：

```
monokernel aklr_glm53 on gfx950 runs target_verify steps of batch size [1, 2, 3, 4] x 4 tokens (4 of 14 captured decode graphs); every other step runs the standard path
```

草稿模型接管的 step 看 AKLR 自己的这一行（要加 `AKLR_LOG_LEVEL=INFO`）：

```
[aklr] GLM-5.3's draft model: draft extend steps, and draft decode steps that carry a top-k, of up to 16 rows run AKLR's kernels of its layer's input, of its layer and of its output layer; any other step runs sglang's own forward
```

SGLang 也会给草稿模型打一行 `monokernel aklr_glm53_nextn ... runs target_verify steps ...`。那一行是按主模型的 step 写的，不代表草稿模型。

用不了的时候，服务启动失败并报错。AKLR 不会悄悄退回 SGLang 自己的代码。

| 报错里有 | 原因 | 怎么办 |
|---|---|---|
| `--enable-amd-monokernel cannot run this setup:` | 启动参数不满足这个模型的要求 | 报错的下面几行列出了原因，按它改启动参数 |
| `another plugin has a mono kernel for ... too` | 别的 plugin（比如 sgl-amd-mono）也接管这个模型 | 启动时加 `SGLANG_PLUGINS=aklr`，只加载 AKLR |
| `... has no kernel for 4 rows, 8 rows: ...` | 某种模块在这些行数上没有可用的 kernel。行数是一个 step 里的 token 数 | 冒号后面是原因，按它处理。比如缺评测结果，就补上评测结果 |
| `no monokernel backend 'amd' is registered` 或 `has no spec for ...` | 装的 SGLang 不是 AKLR 支持的版本 | 加 `AKLR_LOG_LEVEL=INFO` 再启动，日志里写明要哪个版本 |

环境变量见 [../README.md](../README.md)。

## 2 工作方式

启动时：

1. AKLR 把模型登记给 SGLang。只登记 SGLang 版本相符的模型。
2. SGLang 读这个模型的 `SPEC`（在 `spec.py` 里），检查启动参数。`SPEC` 里写了接管哪些行数的 step。
3. 模型加载完，SGLang 调用 `SPEC.build`。AKLR 在这里给每种模块选好 kernel，并各运行一次，完成编译。
4. `SPEC.build` 返回一个 `MonoRunner` 对象。

每个 step：

1. SGLang 把属于 AKLR 的 step 交给 `MonoRunner.forward`。
2. `MonoRunner.forward` 是照着 SGLang 这个模型的 forward 写的。它按同样的顺序，一个模块一个模块地调用 kernel。
3. 没有做成模块的部分（比如最后的 norm），调用 SGLang 自己的。

草稿模型（推测解码里提出候选 token 的模型）是 SGLang 另外加载的一个模型，有自己的 `SPEC`。SGLang 的入口只把主模型的 step 交给 spec，不交草稿模型的。所以草稿模型的 `SPEC.build` 自己包住它的 forward：行数在支持范围内的草稿 step 用 kernel，其他 step 调用原来的 forward。

## 3 目录

```
monokernels/
├── __init__.py          声明和登记：sgl_monokernel、register
├── choose.py            各模型共用的代码：对照开关的名字，choose_kernels，evaluated_sizes
└── glm53/               一个模型
    ├── __init__.py      声明这个模型
    ├── spec.py          SPEC 和 MonoRunner
    ├── draft.py         草稿模型的 SPEC 和 DraftMonoRunner
    ├── check.py         对照开关
    ├── embed/           一种模块
    │   ├── operator.py
    │   ├── reference.py
    │   ├── baseline.py
    │   ├── initializer.py
    │   ├── traces/      评测用的 trace
    │   ├── impls/gfx950/<编号>.json            kernel
    │   └── results/gfx950/<编号>.results.json  评测结果
    ├── head/            输出层
    ├── nextn_entry/     草稿模型那一层的输入
    └── layers/          三种层
```

一个目录可以放一种模块，也可以放几种。怎么分由开发者决定。加新模型时，以 `glm53/` 为模板和样例。

## 4 加一种模块

模块是 SGLang forward 里一个完整的、有名字的单位，比如 `embed_tokens`、一层。一种模块对应一个 Operator。

下面以 `glm53/embed/` 为例。

**第 1 步：写 Operator。** 输入就是 SGLang 在这个位置手上的张量，每张卡各自的那一份。

```python
rows = Axis(name="rows", description="tokens of the step, a row each")
# vocab_rows、d_model 同样是 Axis


class Glm53Embed(DistOperator):
    name = "sglang.glm53_embed@1"        # sglang.<模型>_<模块>@<版本>
    requires = {"sglang": "==1.0.0"}     # 对照的 SGLang 版本
    definition = Definition(
        description="...",
        inputs={
            "input_ids": Tensor(shape=(rows,), dtypes=(torch.int64, torch.int32), description="..."),
            "embed_weight": Tensor(shape=(vocab_rows, d_model), dtypes=(torch.bfloat16,), description="..."),
        },
        outputs={
            "embeddings": Tensor(shape=(rows, d_model), dtypes=(torch.bfloat16,), description="...", mutable=True),
        },
    )
    reference = Glm53EmbedReference
    baseline = Glm53EmbedBaseline
    initializer = Glm53EmbedInitializer
```

`operator.py` 要一直能 import，因为评测和服务启动都会 import 它。所以先写它引用的三个文件，最后写它。

**第 2 步：写 Reference、Baseline、Initializer。**

- Reference 给出正确结果。用算子自己的精度算（SGLang 用 bf16，就用 bf16）。这个精度算不了时，才用 fp32。
- Reference 里还要写判据（`criteria`）：kernel 的结果离它多远算对。数字旁边写明依据，比如 SGLang 自己的代码离 Reference 有多远。
- 模块的输出里如果带着原样传下去的输入，只比模块自己算出来的部分。例如一层的输出 = 输入 + 这一层算出来的部分，比的是后者。
- Baseline 调用 SGLang 自己的函数。它要的通信环境在 `setup` 里搭，在 `teardown` 里拆。
- Initializer 按 trace 给评测造输入。trace 放在 `traces/` 下，一种并发一个文件，每行是一个 step，写每个请求的行数和上下文的 key 数。例如 `glm53/layers/traces/glm53.c2.mtp4.jsonl`（2 个并发，每个请求 4 行）：

  ```
  [[4, 16], [4, 1000]]
  [[4, 27676], [4, 223470]]
  ```

  trace 要覆盖模块会遇到的上下文长度。以 GLM-5.3 的层为例：2048 个 key 以内的（注意力读全部 key）和超过的（要按分数选 top-k）都要有，最长到模型支持的 1M。和上下文长度无关的模块（比如 `embed`），trace 里只列行数。

**第 3 步：写 kernel，评测。**

kernel 文件放在 `impls/<架构>/` 下。评测：

```bash
python -m aklr evaluate \
    --kernels aklr/plugins/sglang/monokernels/glm53/embed/impls/gfx950/59e2e041.json \
    --devices 0,1,2,3,4,5,6,7 --repeats 3 --out <目录>
```

评测合格、结果文件在 `results/<架构>/` 下，运行时才会选中这个 kernel。合格的标准见 `aklr/evaluation/README.md`。

**第 4 步：接进 `spec.py`。**

启动时选 kernel。每个行数给一次调用的输入，形状和真实的 step 一样：

```python
# MonoRunner.__init__
ids = {f"{rows} rows": torch.zeros(rows, dtype=torch.int64, device=self._embed_weight.device) for rows in widths}
self._embed_kernel = choose_kernels(Glm53Embed, {name: self._embed_call(of) for name, of in ids.items()})
```

每个 step，在 SGLang 调用这个模块的位置调用 kernel：

```python
# MonoRunner.forward
call = {"input_ids": input_ids, "embed_weight": self._embed_weight}
hidden_states = self._embed_kernel(**call)(**call)
```

`choose_kernels` 返回一个函数。给它一次调用的输入，它给出这次调用的 kernel。

新模块支持的行数比 `spec.py` 的 `SERVED_ROWS` 少时，把 `SERVED_ROWS` 改小。

**第 5 步：接进 `check.py`。** 在同一个位置先调用 SGLang 自己的模块，再用同一份输入调用 kernel，对比，写一行日志。返回 SGLang 的结果。

```python
# CheckedMonoRunner
def _embed(self, input_ids):
    theirs = self._model.model.embed_tokens(input_ids)
    if self._lines is not None:
        call = self._embed_call(input_ids)
        kernel = self._embed_kernel(**call)  # 没有 kernel 时是 None
        ...                           # kernel(**call) 和 theirs 对比
    return theirs
```

kernel 写过 SGLang 的 cache 的，对比完要把 SGLang 写的内容放回去。

**第 6 步：在真实服务里验证。**

1. 打开对照开关（见第 7 节），确认这个模块的每一行都有数字，并且不比其他模块低很多。
2. 带和不带 `--enable-amd-monokernel` 各起一次服务，比整体的速度和准确率。
3. `pytest tests/plugins/sglang/`、ruff、mypy 通过。

## 5 加一个模型

以 `glm53/` 为例。

**第 1 步：声明。** 在 `monokernels/<模型>/__init__.py` 里：

```python
from aklr.plugins.sglang.monokernels import sgl_monokernel

sgl_monokernel(
    package=__name__,
    architecture="GlmMoeDsaForCausalLM",  # HF 的 architecture
    model_type="glm_moe_dsa",             # HF 的 model_type，必须写
    version="==1.0.0",                    # 对照的 SGLang 版本，只写一个
)
```

模型带草稿模型时，在同一个 `__init__.py` 里再声明一次。`architecture` 写 SGLang 给草稿模型的名字，`spec` 写放它的 `SPEC` 的文件：

```python
sgl_monokernel(
    package=__name__,
    architecture="GlmMoeDsaForCausalLMNextN",
    model_type="glm_moe_dsa",
    version="==1.0.0",
    spec="draft",                         # SPEC 在 draft.py 里。不写就是 spec.py
)
```

**第 2 步：写 `spec.py`。**

```python
SPEC = MonoSpec(
    name="aklr_glm53",
    devices={"gfx950": DeviceLimits(widths=SERVED_ROWS, tp_sizes=TP_SIZES, resident_blocks=RESIDENT_BLOCKS)},
    features=frozenset({Feature.SPECULATIVE_DECODING}),
    requires=Requirements(),
    numerics=NUMERICS,
    model_disable_reasons=model_disable_reasons,
    build=_build,
    api_version=1,
    config_disable_reasons=config_disable_reasons,
)
```

| 字段 | 写什么 |
|---|---|
| `devices` | 每种架构接管哪些行数、支持哪些 TP 大小 |
| `config_disable_reasons` | 一个函数，返回这组启动参数下不能用的原因。必须包含 `conflict_reasons(hf_config)` 的结果 |
| `model_disable_reasons` | 一个函数，返回模型加载后不能用的原因。比如 logits 的算法和 kernel 的不一样 |
| `build` | 一个函数，返回 `MonoRunner`。对照开关打开时（`is_checking()`）返回 `CheckedMonoRunner` |

`MonoRunner.forward` 照着 SGLang 这个模型的 forward 写。参数是 `plan` 加上原 forward 的参数。只保留会走到的分支，去掉的分支用断言守住。

草稿模型的 `DraftMonoRunner` 同样照着草稿模型的 forward 写。它在构造时包住 `model.forward`，见 `glm53/draft.py`。

**第 3 步：写 `check.py`。** `CheckedMonoRunner` 继承 `MonoRunner`，把调用 kernel 的地方换成“SGLang 算，kernel 再算一遍，对比”。

**第 4 步：加测试。** 在 `tests/plugins/sglang/` 里，用假的层和假的 kernel 测 `MonoRunner` 的调用顺序。再记下 `MonoRunner.forward` 对照的那几个 SGLang 函数的源码哈希（见第 8 节）。

**第 5 步：按第 4 节，一种一种地加模块。**

## 6 规则

1. 只走 mono-kernel 入口。不改 SGLang 和 aiter 的函数、对象、环境变量。例外只有两处，做法和 sgl-amd-mono 相同：
   - 替换 logits processor 的 `_get_logits`。SGLang 的 forward 在 logits processor 内部算 logits，没有参数能把 kernel 的结果交进去。
   - 包住草稿模型的 `forward`。SGLang 的入口不把草稿模型的 step 交给 spec。

   两处都只在 AKLR 接管的 step 里起作用，其他 step 调用原来的函数。
2. SGLang 的张量（权重、KV cache、页表等）原样传给 Operator。不为了 kernel 方便改布局或精度。
3. 例外是 AKLR 的模块之间传的量。形式可以和 SGLang 的不同，但必须是同一个量，并在 Operator 的说明里写清楚。例如 SGLang 的层之间传“这一层的输出”和“residual”两部分，`glm53` 的层之间传两者的和。
4. 缺 kernel 就报错，不退回 SGLang 自己的代码。kernel 只在启动时选一次。`SPEC` 只声明每种模块都支持的行数。
5. 层要么全用 kernel，要么全不用。混用时，每个交界都要多跑一个 kernel 做转换。只写好一部分层时，用评测和对照开关验证，不接进服务。
6. `MonoRunner.forward` 对照 SGLang 的一个确切版本。声明里的 `version` 写成 `==x.y.z`，不写范围。
7. 声明里必须写 `model_type`。这样别的 plugin 登记的 spec 不会和 AKLR 的互相覆盖。
8. 多卡的 kernel 等别的卡的数据，最多等 60 秒。超时让进程报错退出，不带着没等到的数据往下算。
9. kernel 的源码不 import `aklr`、`aiter`、`sglang`、`vllm`。要用它们的辅助代码，就把文件拷进 kernel 的源码，保留文件头和许可证。
10. `tests/plugins/sglang/` 只测 `MonoRunner` 的调用顺序，用假的层和假的 kernel。真实的 kernel 由评测测。

## 7 对照开关

开发时用。服务照常由 SGLang 自己算，同时每个 kernel 用同一份输入再算一遍，两个结果的差距写进日志。

```bash
AKLR_PLUGIN_SGLANG_MONO_CHECK=1 sglang serve <原来的参数> --enable-amd-monokernel --disable-decode-cuda-graph
```

`--disable-decode-cuda-graph` 必须加。录进 CUDA graph 的 step，Python 代码只在录制时跑一次，之后没有机会对比。

输出每个 step 一段，每个模块一行。各列的意思在启动日志里。以 GLM-5.3 为例：

```
                        out dB (worst)    KV dB (worst)     index dB (worst)  top-k same
     embed              same
   0 dense_index_layer  no kernel
   1 dense_index_layer  no kernel
   2 dense_index_layer  no kernel
   3 moe_layer          43.2 (42.2)       37.0 (35.1)       -                 -
   4 moe_layer          33.5 (28.9)       33.0 (30.0)       -                 -
  ...
     head               92.2 (89.1)
```

草稿模型的 step 另外各有一段：

```
AKLR_PLUGIN_SGLANG_MONO_CHECK: draft model, DRAFT_EXTEND_V2 step 3 of 16 rows, AKLR's kernels against sglang's own on the same inputs
                        out dB (worst)    KV dB (worst)     index dB (worst)  top-k same
     nextn_entry        88.2 (82.9)
     moe_index_layer    21.0 (17.9)       36.6 (34.0)       same              100.0%
     head               91.4 (87.3)
```

草稿模型只有一层。它那一行的名字是这一步里它相当于主模型的哪种层：draft extend 步是 `moe_index_layer`，draft decode 步是 `moe_layer`。

- 没有 kernel 的模块不报错，这一行写 `no kernel`。所以只写好一种模块时就能用。
- 它只给数字，不判断对错。对错由评测判断。
- 每个模块都多算一遍，服务很慢。不要用它测速度。

## 8 换 SGLang 版本

一个模型只支持 SGLang 的一个版本。它写在两处：模型声明的 `version`，每个 Operator 的 `requires`。

换版本时：

1. 在新版本上跑测试：

   ```bash
   pytest tests/plugins/sglang/test_monokernels.py
   ```

   测试里记着 `MonoRunner.forward` 对照的 SGLang 函数的源码哈希。函数有改动，测试就失败。
2. 失败时，读 SGLang 改了什么，对照修改 `MonoRunner`，再把新的哈希写进测试。
3. 把 `version` 和各个 Operator 的 `requires` 改成新版本。不改的话，评测会跳过这些 kernel。
4. 重新评测每个 kernel。再按第 4 节第 6 步在真实服务里验证。

## 9 TODO

还要设计：

- SGLang 的版本管理：
  - 版本号相同、源码改过的 SGLang，识别不出来。
  - 不能同时支持 SGLang 的几个版本。
  - 版本号写在多处，换版本要逐个改。
  - 评测结果不记录当时的 SGLang 版本。换版本后，旧结果仍然会被采用。
