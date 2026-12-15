# GLM-5.3 的 mono kernel（vLLM）

用 AKLR 的 kernel 接管 GLM-5.3 的整步推理。

vLLM 自己算一步，要依次启动很多个 kernel，中间还有跨卡的 all-reduce。这里把一个模块（token embedding、一层等）连同它的跨卡通信，放进每张卡的一次 kernel 启动里。

用 vLLM 官方的开关 `--monokernel` 打开，不改 vLLM 的代码。

做法和 SGLang 那边的 mono kernel 一样（[aklr/plugins/sglang/monokernels/README.md](../../../../sglang/monokernels/README.md)），文件名、类名、函数名也一样。不一样的地方只有入口，见第 2 节。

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
| speculative decoding | 不开，或者 MTP（`--speculative-config.method mtp`），别的方法不行。开 MTP 时，mono 接主模型的 verify step；草稿模型由 vLLM 自己算 |
| CUDA graph | decode 的 step 整步录图（`FULL`，vLLM 的默认），或者不录图（`--enforce-eager`）。只分段录图（`PIECEWISE`）不行：没有一个 step 会交给 mono |
| 编译 | 不用 `torch.compile` 编译整个模型（compilation mode 不是 `STOCK_TORCH_COMPILE`） |
| dual-batch overlap | 不开 |
| 权重的位置 | 留在 GPU 上不动：不开 sleep mode，不把权重卸到 CPU，不开权重更新。kernel 原地读权重 |

启动日志里有这样一行，就是生效了（要加 `AKLR_LOG_LEVEL=INFO`）。它写明哪些 step 交给了 AKLR，其他 step 仍由 vLLM 自己算：

```
[aklr] monokernel aklr_glm53 runs decode steps of up to 16 rows, those that verify draft tokens among them: AKLR's kernels of the embedding and of the layers, then vLLM's own final norm; every other step, and a draft model, runs vLLM's own forward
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
   - 开了 MTP，主模型的 step 是 verify step：一个请求占几行（上一个 token 加草稿的 token）。vLLM 把它算作 decode step，所以也交给 mono。行数是所有请求的行加起来，还是不超过 16 行：5 个草稿 token 时一个请求 6 行，最多 2 个请求同时在跑的 step 交给 mono，再多就走 vLLM 的 forward。
   - 层的 kernel 要每一行自己的 block table 和能看到的 key 数。vLLM 已经按行展开好，放在 indexer 的元数据里（`.decode.block_table`、`.decode.seq_lens`），`spec.py` 的 `step_rows` 直接取它。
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
├── choose.py            各文件共用的代码：对照开关的名字，choose_kernels，evaluated_sizes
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

和 SGLang 那边的 `monokernels/glm53/` 对照：

| SGLang | 这里 | 说明 |
|---|---|---|
| `monokernels/choose.py` | `mono/choose.py` | `choose_kernels`、`is_checking`。`monokernels/__init__.py` 里登记模型的那部分这里没有：模型在 `../model.py` 里用 `@vllm_model` 声明 |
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
ids = {f"{rows} rows": torch.zeros(rows, dtype=torch.int32, device=self._embed_weight.device) for rows in served_rows}
self._embed_kernel = choose_kernels(
    Glm53Embed, {name: self._embed_call(input_ids) for name, input_ids in ids.items()}
)
```

每个 step，在 vLLM 调用这个模块的位置调用 kernel：

```python
# MonoRunner._embed，MonoRunner.forward 调它
call = self._embed_call(input_ids)  # {"input_ids": input_ids, "embed_weight": self._embed_weight}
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

开发时用。服务照常由 vLLM 自己算。被对比的 step 里，AKLR 的 kernel 用同一份输入也算一遍，差距写进日志。

```bash
AKLR_PLUGIN_VLLM_MONO_CHECK=1 vllm serve <原来的参数> --monokernel --enforce-eager
```

`--enforce-eager` 必须加。录进 CUDA graph 的 step，Python 代码只在录制时跑一次，之后没有机会对比。

比三样：

- embedding：kernel 和 vLLM 的 embedding。
- 每一层：把 vLLM 这一层收到的流给 kernel，比这一层往流里加了什么。同时 vLLM 自己的这一层在同一份输入上再算一遍，也比一次。
- 整步：全用 kernel 算一遍，和 vLLM 自己算的比（比最后 norm 的输出）。vLLM 自己的整步也再算一遍，比一次。

"vLLM 自己再算一遍"是参照：vLLM 的层同一份输入算两遍，结果就不一样。kernel 和 vLLM 的差距跟它差不多大，就是正常的。

kernel 也写这一层的 cache。所以每次都是 kernel 先算，vLLM 自己的最后算，cache 里留下的是 vLLM 写的。

输出每个被对比的 step 一段：

```
[aklr] AKLR_PLUGIN_VLLM_MONO_CHECK: step 1 of 2 rows, AKLR's kernels against vLLM's own on the same inputs
     embed               same
     the step            14.9 dB the kernels         12.4 dB vLLM's own again
     dense_index_layer@1 3 layers                    the kernel                  least 28.7 dB               median 29.7 dB
     dense_index_layer@1 3 layers                    vLLM's own again            least 28.4 dB               median 30.0 dB
     moe_layer@1         57 layers                   the kernel                  least 13.3 dB               median 24.4 dB
     moe_layer@1         57 layers                   vLLM's own again            least 15.1 dB               median 24.8 dB
   7 moe_layer@1         13.3 dB the kernel          28.6 dB vLLM's own again
```

- `embed`：`same` 是完全一样，`0.5 apart at the most` 是差得最多的一个值差 0.5，`no kernel` 是这个行数没有 kernel。
- dB 越大越接近，20 dB 是差十分之一。
- `the step`：整步。前一个数是 kernel 和 vLLM 的差距，后一个是 vLLM 自己两遍的差距。
- 每种层两行：这种层里差得最多的一层（`least`）和中位数（`median`）。
- 最后几行是这一步里 kernel 离 vLLM 最远的 8 层，前面的数字是第几层。

别的：

- 没有 kernel 的模块不报错。所以只写好一种模块时就能用。
- 每种行数先比前 10 个 step，以后每 100 个比 1 个，最多 40 个。
- 它只给数字，不判断对错。对错由评测判断。
- 被对比的 step 要算好几遍，又不用 CUDA graph，服务很慢。不要用它测速度。

## 7 换 vLLM 版本

这个模型只支持 vLLM 的一个版本。它写在两处：`../model.py` 里模型声明的 `version`，每个 Operator 的 `requires`。

换版本时：

1. 读新版本的 `DeepseekV32Model.forward`，看它和 `MonoRunner.forward` 对照的那一版差在哪。
2. 有改动时，对照修改 `MonoRunner`。
3. 把 `version` 和各个 Operator 的 `requires` 改成新版本。不改的话，评测会跳过这些 kernel。
4. 重新评测每个 kernel。再按第 4 节第 6 步在真实服务里验证。

## 8 层的评测：设计说明

`layers/` 的 Reference、Baseline、Initializer 为什么这样写。改这三个文件之前先读。

### 8.1 Baseline 怎么调用 vLLM 的层

Baseline 是 vLLM 自己的 `DeepseekV32DecoderLayer`，按 8 卡服务的方式搭一次，每次调用把层的参数、旋转表和 cache 指向这次调用的张量，不拷贝。

**交界处多一次 `fused_allreduce_rms_norm`。** 服务里，一层收到的流还没有加上前一层各卡的 MLP 输出。这一层的第一次 kernel 启动（`fused_allreduce_rms_norm`）把它们跨卡求和，加到流上，再做 norm。这一层自己的 MLP 输出留给下一层去加。Operator 的流是加好的完整的流。所以：

- 每张卡在流旁边交一份全零的 MLP 输出。求和以后还是原来的流，一位不差，norm 也和服务里的一样。
- 这一层自己的 MLP 输出，由下一层会做的那次启动求和。那次启动算出的 norm 没有人读。
- 一次调用因此有三次这样的启动，服务里的一层是两次。

**不按模型的第 0 层来调用。** 第 0 层的流没有东西要加，vLLM 对它用普通的 `RMSNorm`。普通的 `RMSNorm` 舍入两次：`bf16(bf16(x r) w)`。其他层用的那次启动只舍入一次：`bf16(x r w)`，Reference 也是这样算。两者在大约三成的值上差最后一位。norm 后面是 FP8 的 GEMM，它把这一位放大成输入的一整个 E4M3 台阶：`qkv_a` 的输出离 Reference 是 36 dB，不是 47 dB，后面全跟着变。所以三种层各选一个前面有层的层来代表。

aiter 的单段 kernel 只接一部分行数（8 卡上 GLM-5.3 是 8 行，不是 16 行）。超过时，vLLM 先求和，再用舍入两次的 `RMSNorm`。服务里是这样，Baseline 里也是这样。

**一个 step 的元数据只建一次。** attention 和 indexer 的元数据，服务里每个 step 建一次，所有层共用，不算某一层的工作。Baseline 用 vLLM 自己的 builder，对每个 step 的张量建一次（`_step`），这些张量还在、没被写过就一直用。

只拿 top-k 的层在服务里不读位置：选 top-k 的那一层已经把位置换成了 KV 的 slot，放在 step 的元数据里。Baseline 里，这种层在一个 step 的第一次调用时发现还没换，就自己用 vLLM 的 kernel 换好，放进元数据。所以：

- 一个 step 的第一次调用不能用来计时。
- 第一次调用落在 CUDA graph 的录制里会报错。

**forward context 写的是整步录图。** 服务把交给 mono 的 decode step 都整步录图（`FULL_DECODE_ONLY`）。这种情况下 vLLM 按 `MAX_MODEL_LEN` 选 indexer 的 top-k kernel，不按这个 step 里最长的上下文选。Baseline 要和它一致。

**top-k 的缓冲区是这次调用自己的张量。** 服务里，选 top-k 的层把结果写进各层共用的缓冲区。Baseline 把这个缓冲区换成调用自己的 `[rows, 2048]` 张量，直接返回，不拷贝。

**`setup` 和 `teardown`。** `setup` 设好 `SETTINGS` 里的环境变量，按服务的 worker 的方式建 vLLM 的 group（在 `torch.distributed` 的 group 上 `init_distributed_environment`，再 `initialize_model_parallel`），建 workspace manager。`teardown` 全部撤销，丢掉搭好的层。`torch.distributed` 自己的 group 不是 vLLM 的，不销毁（`_leave_world`）。

### 8.2 Initializer 怎么造输入

**trace 的文件。** 照 SGLang 那边层的 trace：一个场景一个文件，文件里的 step 结构一样，上下文长度用同样的 5 个（16、1000、27676、223470、381682）轮着取。

| 文件 | 场景 |
|---|---|
| `glm53.c1.mtp5.jsonl`、`glm53.c2.mtp5.jsonl` | 并发 1、2 的 verify step（MTP，5 个草稿 token，一个请求 6 行）。3 个请求是 18 行，超过 kernel 的 16 行，所以没有 c3、c4 |
| `glm53.decode.jsonl` | decode step，一个请求 1 行：1、2、3、4、8、16 个请求 |
| `glm53.padded.jsonl` | 只有 vLLM 才有的填充行：填到 CUDA graph 行数的 step，和录图时全是填充行的 step |

**trace 的格式。** 和 SGLang 那边一样。第一行是模型固定的量。后面一行一个 step，每个请求一项 `[q, kv]`：这个 step 里它有 q 行，它最后一行能看到 kv 个 key。

```
{"model": "zai-org/GLM-5.3", "topk": 2048}
[[1, 16]]
[[6, 16], [6, 1000]]
[[1, 1000], [1, 27676], [1, 223470], [0, 0]]
[[0, 1], [0, 1], [0, 1], [0, 1]]
[[0, 1], [0, 2], [0, 3], [0, 4], [0, 5], [0, 6]]
```

- decode step 的请求是 1 行，`q` 是 1。
- verify step（MTP）的请求是上一个 token 加草稿的 token，`q` 行。
- `[0, kv]` 是填充行：vLLM 用它把 step 填到 CUDA graph 的行数。它的 `kv` 是 0。
- 录图时的 step 全是填充行，`kv` 不是 0：decode 是 1；verify 是 1 到 q，一个请求的各行依次排。上面最后两行就是这两种。

**行的位置和 slot。** 一个请求的行在位置 `kv - q` 到 `kv - 1`。每一行能看到自己和自己之前的 key，同一个请求里排在前面的行也算。行写在它的位置对应的 slot 里，slot 从请求的 block table 来。block table 里超出上下文的项是 vLLM 的空 block（0 号）。两个请求不共用 block。填充行在位置 0，slot 是 -1，block table 全是空 block，它看到的是空 block 开头的 kv 个 key。

**交给层的 top-k（`topk_indices`）。** 和 indexer 留下的一样：

- key 多于 2048 个的行：其中 2048 个的位置，顺序任意。
- 其他行：每个 key 的位置，按顺序，后面补 -1。
- 一个请求有几行时，每一行拿到的位置里一定有它自己的位置和同请求前面几行的位置。这些是这个 step 正在写的 key。indexer 总会选到一个 token 最后的几个 key。

**哪些量各卡相同。** 输入都在 GPU 上生成。各卡相同的，每张卡用同一个种子的生成器抽，抽出来的值相同：流、行的位置、slot、block table、长度、KV cache、index cache、旋转表、各个 norm、`qkv_a`、indexer 的权重、router 和它的 bias。两个 cache 各卡相同，是因为 vLLM 里 `qkv_a` 和 indexer 每张卡都有完整的一份。各卡自己的一份：`q_b`、`w_uk_t`、`w_uv`、`o_proj`、experts 或 dense MLP。权重在每一组输入里都一样。

张量按固定的顺序从两个生成器里取：先权重，再各个 step。换顺序，同一个种子会得到另一组输入。

**权重的大小。** 权重是正态的，标准差 `fan_in ** -0.5`。FP8 的权重存成 E4M3，每个 128×128 的块的 scale 是这个块的最大绝对值除以 448，和 checkpoint 一样。然后各块的 scale 再乘 `2 ** u`，`u` 在 `GAIN_SPAN` 里均匀取，拉开各块的大小。

- scale 取在增益 1 以下。增益 1 时，experts 加到流上的量是流的两倍。它们的输入要舍入成 FP8，两个都对的 kernel 最后一位的差别会变成 `layer_out` 百分之几的差别，没法判。
- `q_b` 和 absorb 的两个权重高一个八度（`ATTENTION_MOST`），平均增益 1。这样 attention 的输出是流的十分之一。不能再大：vLLM 把 attention 的 query 舍入成 E4M3，两个都对的 attention 相差大约 26 dB。

linear 的权重每行后面带 vLLM 的 padding。experts 的权重按 vLLM 交给 aiter 的方式打乱。cache 里的 KV 项是正态的，index key 是正态的再乘它自己的 2 的幂的 scale，和层写进去的一样。

**路由（`ROUTE_LOGITS`）。** 有 experts 的层，流是正态的，只调整它在 router 各行张成的空间里的分量：每一行选中的 8 个 expert 是抽出来的，它们的 logit 取在 `ROUTE_LOGITS` 里，其他 expert 的 logit 是 0。原因：正态的流算出的 256 个分数里，第 8 和第 9 名经常只差千分之一，比 bf16 的 router GEMM 的误差还小。路由到另一个 expert 的行就是另一行，没法比。

**cache 两边各有一个 block 的零。** cache 放在一块更大的存储里，前后各多一个 block（`_between_blocks`）。调用不能改这两个 block。填充行的 slot 是 -1，正好落在前面那个 block 里。

### 8.3 Reference 怎么比

**`layer_out` 比的是层加到流上的部分**，即 `layer_out - hidden_states`。流是原样传下去的。把它算进去，同样大小的误差，在层加的量是流的五分之一时读作 38 dB，在层加的量和流一样大（只有几个 key 的上下文）时读作 28 dB。

**没有位置的行不比。** 填充行在填满的 step 里没有任何位置，它的输出没有定义：

- vLLM 自己的层，选 top-k 的那种，每次调用给它的值都不一样；只拿 top-k 的那种，给它的是只看 slot 0 的结果。
- Reference 的 `run` 给它的 attention 是 0。

**cache 只比字节不同的 slot（`_slots_apart`）。** 字节相同，值就相同。一个 step 每行只写一个 slot。服务的 cache 有几个 GiB，全部解码成 fp32、再转成判据用的 fp64，一次检查要几十 GiB。

`kv_cache` 比解码后的值。`index_k_cache` 比解码后的 key（值乘 scale）：同一个 key 存成另一个 2 的幂的 scale，算同一个 key。

**cache 外面的字节不能动（`_written_beside`）。** 填充行的 slot 是 -1，在 cache 的第一个字节之前。只比 cache 本身看不到写到那里的内容。

**`topk_indices` 的规则。** 排在第 2048 名附近的位置，两个 kernel 可能取不同的：投影的求和顺序不同，分数相近的位置谁先谁后都可能。所以：

- Reference 填满的行（没有 -1）：位置的顺序任意。分数离这一行第 2048 名不超过 `SWAP_WIDTH` 的位置，可以换成一个没选上、分数同样近的位置。
- Reference 没填满的行：必须一样，位置按顺序，后面是 -1。
- kernel 的 `topk_indices` 每一行都合乎这条规则时，`layer_out` 和"用 kernel 自己选的位置算出的层"比，不和 Reference 选的位置比。多看几个别的 KV 项，输出就不一样。
