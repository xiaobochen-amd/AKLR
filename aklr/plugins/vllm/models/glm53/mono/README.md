# GLM-5.3 的 mono kernel（vLLM）

用 AKLR 的 kernel 接管 GLM-5.3 的整步推理。

vLLM 自己算一步，要依次启动很多个 kernel，中间还有跨卡的 all-reduce。这里把一个模块（token embedding、一层等）连同它的跨卡通信，放进每张卡的一次 kernel 启动里。

用 vLLM 官方的开关 `--monokernel` 打开，不改 vLLM 的代码。

做法和 SGLang 那边的 mono kernel 一样（[aklr/plugins/sglang/mono_kernels/README.md](../../../../sglang/mono_kernels/README.md)），文件名、类名、函数名也一样。不一样的地方只有入口，见第 2 节。

## 1 使用

vLLM 原来怎么启动，现在还怎么启动，多加一个参数：

```bash
vllm serve <原来的参数> --monokernel
```

要求的配置：

| 项 | 要求 |
|---|---|
| GPU | gfx950，如 MI355X |
| 并行 | `--tensor-parallel-size 8`，不开 pipeline parallel、data parallel、expert parallel |
| 权重 | FP8，scale 按 128×128 分块 |
| KV cache | `--kv-cache-dtype fp8_e4m3` |
| speculative decoding | 不开 |
| CUDA graph | decode 的 step 整步录图（`FULL`，vLLM 的默认），或者不录图（`--enforce-eager`）。只分段录图（`PIECEWISE`）不行：没有一个 step 会交给 mono |
| 编译 | 不用 `torch.compile` 编译整个模型（compilation mode 不是 `STOCK_TORCH_COMPILE`） |
| dual-batch overlap | 不开 |
| 权重的位置 | 留在 GPU 上不动：不开 sleep mode，不把权重卸到 CPU，不开权重更新。kernel 原地读权重 |

启动日志里有这样一行，就是生效了（要加 `AKLR_LOG_LEVEL=INFO`）。它写明哪些 step 交给了 AKLR，其他 step 仍由 vLLM 自己算：

```
[aklr] monokernel aklr_glm53 runs decode steps of up to 16 rows: AKLR's kernels of the embedding and of the layers, then vLLM's own final norm; every other step runs vLLM's own forward
```

用不了的时候，服务报错退出。AKLR 不会悄悄退回 vLLM 自己的代码。

报错的时刻：配置不满足、embedding 缺 kernel，是启动时。层缺 kernel，是第一个交给 mono 的 step：层的 kernel 在那时才选，因为 vLLM 在模型搭好以后才建 KV cache。vLLM 启动时录 CUDA graph，录之前先把这个 step 跑一遍，所以默认还是启动时报错；加了 `--enforce-eager` 不录图，就要到第一个请求才报错。

| 报错里有 | 原因 | 怎么办 |
|---|---|---|
| `--monokernel cannot run this setup:` | 配置不满足上面的要求 | 冒号后面列出了全部原因，按它改启动参数 |
| `... has no kernel for 4 rows, 8 rows: ...` | 某种模块在这些行数上没有可用的 kernel。行数是一个 step 里的 token 数 | 冒号后面是原因，按它处理。比如缺评测结果，就补上评测结果 |

不加 `--monokernel`，就没有 mono，这个目录里的代码不会跑。

环境变量见 [../../../README.md](../../../README.md)。

## 2 工作方式

SGLang 有官方的 mono-kernel 入口：它检查启动参数，模型加载完以后让我们选 kernel，每个 step 决定交不交给我们。vLLM 没有这样的入口，`--monokernel` 只是一个开关，vLLM 自带的各个模型自己读它。

所以入口做的事，这里由我们自己的模型类 `AklrGlm53Model`（[../model.py](../model.py)）做。别的都和 SGLang 那边一样：

| 什么时候 | SGLang 那边 | 这里 |
|---|---|---|
| 启动，检查配置 | sglang 的入口调 `config_disable_reasons` | `AklrGlm53Model.__init__` 调 `config_disable_reasons` |
| 模型加载完，选 kernel | sglang 的入口调 `SPEC.build`，得到 `MonoRunner` | `AklrGlm53Model.process_weights_after_loading` 调 `build`，得到 `MonoRunner` |
| 每个 step，交不交给 mono | sglang 的入口决定 | `AklrGlm53Model.forward` 问 `MonoRunner.supports_step` |
| 跑一个 step | `MonoRunner.forward` | `MonoRunner.forward` |

这里没有 `SPEC` 对象：它是 sglang 的入口要的格式。它里面的内容在 `spec.py` 里是几个普通的名字：`SERVED_ROWS`、`TP_SIZES`、`config_disable_reasons`、`build`。

启动时：

1. vLLM 用 `AklrGlm53Model` 搭模型。加了 `--monokernel`，它调 `config_disable_reasons`。有原因，服务起不来。
2. 权重加载完，vLLM 调模型的 `process_weights_after_loading`。它调 `build`。AKLR 在这里给 embedding 选好 kernel，每个行数各运行一次，完成编译。
3. `build` 返回一个 `MonoRunner` 对象。
4. 第一个交给 mono 的 step（默认是 vLLM 录 CUDA graph 之前的预热）：AKLR 给三种层选好 kernel，每个行数在这一层自己的 cache 上各运行一次，完成编译。这要等 vLLM 建好 KV cache。这个 step 正在被录进 CUDA graph 的话，报错。

每个 step：

1. `AklrGlm53Model.forward` 问 `MonoRunner.supports_step`。是纯 decode、行数在 `SERVED_ROWS` 里（1 到 16 行）、token 以 id 给出的 step，交给 `MonoRunner.forward`。其他 step 走 vLLM 的 forward。
2. `MonoRunner.forward` 是照着 vLLM 这个模型的 forward（`DeepseekV32Model.forward`）写的。它按同样的顺序，一个模块一个模块地跑。
3. 没有做成模块的部分，调用 vLLM 自己的。

`MonoRunner.forward` 到最后的 norm 为止，和 `DeepseekV32Model.forward` 一样。logits 是 vLLM 另一次调用算的。

`supports_step` 怎么判断：

- vLLM 不告诉模型这个 step 是 prefill 还是 decode。从这个 step 的 attention 元数据里读：`get_forward_context().attn_metadata`，里面有 `num_prefills` 和 `num_decodes`。
- 它只读每张卡上都一样的东西，所以各张卡的判断一样。
- 录进 CUDA graph 的 step，回放时不再经过 `forward`，录的时候走哪条路就是哪条路。vLLM 对这个模型只把整步的 decode 录成图（`FULL`），`supports_step` 照常判断。分段录的图（`PIECEWISE`）也会给带 prefill 的 step 回放，这种模式下不接。

## 3 目录

```
mono/
├── __init__.py          各文件共用的代码：对照开关的名字，choose_kernels，evaluated_sizes
├── spec.py              MonoRunner、build、config_disable_reasons
├── check.py             对照开关
├── embed/               一种模块
│   ├── operator.py
│   ├── reference.py
│   ├── baseline.py
│   ├── initializer.py
│   ├── traces/          评测用的 trace
│   ├── impls/gfx950/    kernel
│   └── results/gfx950/  kernel 的评测结果
└── layers/              三种层，三个 Operator，文件和 embed/ 一样
```

kernel 放在模块目录的 `impls/<架构>/<编号>.json`，它的评测结果放在 `results/<架构>/<编号>.results.json`。

一个目录可以放一种模块，也可以放几种。怎么分由开发者决定。

和 SGLang 那边的 `mono_kernels/glm53/` 对照：

| SGLang | 这里 | 说明 |
|---|---|---|
| `mono_kernels/__init__.py` | `mono/__init__.py` | `choose_kernels`、`is_checking`。登记模型的那部分这里没有：模型在 `../model.py` 里用 `@vllm_model` 声明 |
| `glm53/spec.py` | `mono/spec.py` | `MonoRunner`、`config_disable_reasons` |
| `glm53/check.py` | `mono/check.py` | `CheckedMonoRunner` |
| `glm53/embed/` | `mono/embed/` | Operator 的名字是 `vllm.glm53_embed@1` |
| `glm53/layers/` | `mono/layers/` | `vllm.glm53_dense_index_layer@1`、`vllm.glm53_moe_index_layer@1`、`vllm.glm53_moe_layer@1` |

## 4 加一种模块

模块是 vLLM forward 里一个完整的、有名字的单位，比如 `embed_tokens`、一层。一种模块对应一个 Operator。

下面以 `embed/` 为例。

**第 1 步：写 Operator。** 输入就是 vLLM 在这个位置手上的张量，每张卡各自的那一份。

```python
rows = Axis(name="rows", description="tokens of the step, a row each")
# vocab_rows、d_model 同样是 Axis


class Glm53Embed(DistOperator):
    name = "vllm.glm53_embed@1"          # vllm.<模型>_<模块>@<版本>
    requires = {"vllm": "==0.35.0"}      # 对照的 vLLM 版本
    definition = Definition(
        description="...",
        inputs={
            "input_ids": Tensor(shape=(rows,), dtypes=(torch.int32, torch.int64), description="..."),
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

`operator.py` 要一直能 import，因为评测和服务启动都会 import 它，评测的地方不一定装了 vLLM。所以它不 import vLLM。先写它引用的三个文件，最后写它。

**第 2 步：写 Reference、Baseline、Initializer。**

- Reference 给出正确结果。用算子自己的精度算（vLLM 用 bf16，就用 bf16）。这个精度算不了时，才用 fp32。
- Reference 里还要写判据（`criteria`）：kernel 的结果离它多远算对。数字旁边写明依据，比如 vLLM 自己的代码离 Reference 有多远。
- 模块的输出里如果带着原样传下去的输入，只比模块自己算出来的部分。
- Baseline 调用 vLLM 自己的这个模块。它要的通信环境在 `setup` 里搭，在 `teardown` 里拆。`embed/` 的 Baseline 搭一个 vLLM 的 TP group，建一个 vLLM 的 `VocabParallelEmbedding` 来跑。
- Initializer 按 trace 给评测造输入。trace 放在 `traces/` 下。和上下文长度无关的模块（比如 `embed`），trace 里只列行数：`embed/traces/rows_1_16.json`。和上下文长度有关的模块（层），trace 要覆盖模块会遇到的上下文长度。

**第 3 步：写 kernel，评测。**

kernel 文件放在 `impls/<架构>/` 下。评测：

```bash
python -m aklr evaluate \
    --kernels aklr/plugins/vllm/models/glm53/mono/embed/impls/gfx950/<编号>.json \
    --devices 0,1,2,3,4,5,6,7 --repeats 3 --out <目录>
```

评测合格、结果文件在 `results/<架构>/` 下，运行时才会选中这个 kernel。合格的标准见 `aklr/evaluation/README.md`。

**第 4 步：接进 `spec.py`。**

启动时选 kernel。每个行数给一次调用的输入，形状和真实的 step 一样：

```python
# MonoRunner.__init__
ids = {f"{rows} rows": torch.zeros(rows, dtype=torch.int32, device=self._embed_weight.device) for rows in widths}
self._embed_kernel = choose_kernels(Glm53Embed, {name: self._embed_call(of) for name, of in ids.items()})
```

每个 step，在 vLLM 调用这个模块的位置调用 kernel：

```python
# MonoRunner._embed，MonoRunner.forward 调它
call = {"input_ids": input_ids, "embed_weight": self._embed_weight}
return self._embed_kernel(**call)(**call)
```

`choose_kernels` 返回一个函数。给它一次调用的输入，它给出这次调用的 kernel。

新模块支持的行数比 `spec.py` 的 `SERVED_ROWS` 少时，把 `SERVED_ROWS` 改小。

**第 5 步：接进 `check.py`。** 在同一个位置先调用 vLLM 自己的模块，再用同一份输入调用 kernel，对比，写一行日志。返回 vLLM 的结果。

```python
# CheckedMonoRunner
def _embed(self, input_ids):
    theirs = self._model.embed_input_ids(input_ids)
    if self._lines is not None:
        call = self._embed_call(input_ids)
        kernel = self._embed_kernel(**call)  # 没有 kernel 时是 None
        ...                           # kernel(**call) 和 theirs 对比
    return theirs
```

kernel 写过 vLLM 的 cache 的，对比完要把 vLLM 写的内容放回去。

**第 6 步：在真实服务里验证。**

1. 打开对照开关（见第 6 节），确认这个模块的每一行都不是 `no kernel`，差距在它的判据以内。
2. 带和不带 `--monokernel` 各起一次服务，比整体的速度和准确率。
3. `pytest tests/plugins/vllm/`、ruff、mypy 通过。

## 5 规则

1. 只在自己的模型类里接。不改 vLLM 和 aiter 的函数、对象、环境变量。
2. vLLM 的张量（权重、KV cache 等）原样传给 Operator。不为了 kernel 方便改布局或精度。
3. 例外是 AKLR 的模块之间传的量。形式可以和 vLLM 的不同，但必须是同一个量，并在 Operator 的说明里写清楚。
4. 缺 kernel 就报错，不退回 vLLM 自己的代码。kernel 只选一次：embedding 的在启动时，层的在第一个交给 mono 的 step（见第 1 节）。`SERVED_ROWS` 只列每种模块都支持的行数。
5. 层要么全用 kernel，要么全不用。混用时，每个交界都要多做一次转换。只写好一部分层时，用评测和对照开关验证，不接进服务。
6. `MonoRunner.forward` 对照 vLLM 的一个确切版本。`requires` 和 `@vllm_model` 的 `version` 写成 `==x.y.z`，不写范围。
7. 多卡的 kernel 等别的卡的数据，最多等 60 秒。超时让进程报错退出，不带着没等到的数据往下算。
8. kernel 的源码不 import `aklr`、`aiter`、`sglang`、`vllm`。要用它们的辅助代码，就把文件拷进 kernel 的源码，保留文件头和许可证。
9. `MonoRunner`、`CheckedMonoRunner` 和各个模块不在 `tests/` 里写测试：它们经过真的 Operator。模块由评测验证，`MonoRunner` 由对照开关和真实服务验证（第 4 节第 6 步）。

## 6 对照开关

开发时用。服务照常由 vLLM 自己算，同时 embedding 的 kernel 用同一份输入再算一遍，两个结果的差距写进日志。

层的 kernel 不对比：层的 kernel 收的是完整的流，自己写这一层的 cache；vLLM 的层收的是分成两份的流，也写同一份 cache。打开对照开关时，层由 vLLM 自己算。

```bash
AKLR_PLUGIN_VLLM_MONO_CHECK=1 vllm serve <原来的参数> --monokernel --enforce-eager
```

`--enforce-eager` 必须加。录进 CUDA graph 的 step，Python 代码只在录制时跑一次，之后没有机会对比。

输出每个 step 一段，每个模块一行：

```
[aklr] AKLR_PLUGIN_VLLM_MONO_CHECK: step 1 of 2 rows, AKLR's kernels against vLLM's own on the same inputs
     embed              same
```

`embed` 这一行写的是 kernel 的结果和 vLLM 自己的差多少：`same` 是完全一样，`0.5 apart at the most` 是差得最多的一个值差 0.5，`no kernel` 是这个行数没有 kernel。

- 没有 kernel 的模块不报错。所以只写好一种模块时就能用。
- 每种行数只比前 10 个 step。
- 它只给数字，不判断对错。对错由评测判断。
- 多算一遍，又不用 CUDA graph，服务很慢。不要用它测速度。

## 7 换 vLLM 版本

这个模型只支持 vLLM 的一个版本。它写在两处：`../model.py` 里模型声明的 `version`，每个 Operator 的 `requires`。

换版本时：

1. 读新版本的 `DeepseekV32Model.forward`，看它和 `MonoRunner.forward` 对照的那一版差在哪。
2. 有改动时，对照修改 `MonoRunner`。
3. 把 `version` 和各个 Operator 的 `requires` 改成新版本。不改的话，评测会跳过这些 kernel。
4. 重新评测每个 kernel。再按第 4 节第 6 步在真实服务里验证。
